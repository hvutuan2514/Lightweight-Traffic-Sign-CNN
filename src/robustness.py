"""Corruption benchmark: every model on identical corrupted copies of the test set.

Consistent experimental conditions
- One corrupted copy of the official test set is generated per (corruption,
  severity) with a fixed seed (src/corruptions.py: corrupt_images) and every
  model, including HOG + SVM, is evaluated on exactly those images.
- All models get the same 48x48 inputs, the same six corruptions and the same
  five severities; clean accuracy is measured on the same tensor.

Summary metrics (per run; "accuracy" can be swapped for macro-F1)
    clean                 accuracy on the clean test set
    mca                   mean corruption accuracy: mean over all 6 x 5 corrupted sets
    relative_robustness   mca / clean (1.0 = no loss under corruption)
    worst                 lowest per-corruption mean accuracy
    mce                   mean corruption error (Hendrycks & Dietterich, 2019): for each
                          corruption, sum of errors over severities divided by the same
                          sum for a reference model (Basic CNN), then averaged over
                          corruptions. Below 1 = fewer errors than the reference.
    relative_mce          the same, but counting only the errors added by the
                          corruption (corrupted error minus clean error)
"""

import json
import time

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.config import DATA_DIR, IMG_SIZE, PIPELINE_VERSION, RESULTS_DIR, SEED, get_device
from src.corruptions import CORRUPTIONS, SEVERITIES, corrupt_images
from src.data import load_gtsrb
from src.metrics import compute_metrics

ROBUSTNESS_PATH = RESULTS_DIR / "robustness.json"
REFERENCE_RUN = "basic_cnn"


def load_test_images(img_size=IMG_SIZE, cache=True, num_workers=2):
    """The official test set as tensors: {"images": uint8 (N, 3, H, W), "labels":
    int64 (N,), "orig_sizes": int64 (N, 2) original (width, height) of each crop}.

    Pixel values equal the test DataLoader's (Resize -> ToTensor) times 255, so
    clean results match the evaluation in training. Cached in data/cache/.
    """
    path = DATA_DIR / "cache" / f"gtsrb_test_{img_size}.pt"
    if cache and path.exists():
        return torch.load(path)

    _, test_set = load_gtsrb(img_size=img_size)
    images, labels = [], []
    for x, y in DataLoader(test_set, batch_size=512, num_workers=num_workers):
        images.append(x.mul(255).round().to(torch.uint8))
        labels.append(y)
    sizes = []
    for sample_path, _ in test_set._samples:
        with Image.open(sample_path) as image:
            sizes.append(image.size)

    data = {"images": torch.cat(images), "labels": torch.cat(labels).long(),
            "orig_sizes": torch.tensor(sizes, dtype=torch.long)}
    if cache:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(data, path)
    return data


def load_records(path=ROBUSTNESS_PATH):
    """Saved benchmark records of the current PIPELINE_VERSION (older ones are dropped)."""
    records = json.loads(path.read_text()) if path.exists() else []
    return [r for r in records if r.get("pipeline_version", 1) == PIPELINE_VERSION]


def _save_records(records, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(records))
    tmp.replace(path)


def run_benchmark(predictors, data, corruptions=CORRUPTIONS, severities=SEVERITIES, seed=SEED,
                  path=ROBUSTNESS_PATH, device=None, rerun=()):
    """Evaluate every predictor on the clean test set and on each corrupted copy.

    predictors  run -> callable(uint8 images) -> predicted labels
    data        output of load_test_images()
    rerun       runs whose saved results are discarded and recomputed

    Results are saved to `path` after every setting; settings already saved are
    skipped, so an interrupted benchmark resumes where it stopped. A run that was
    retrained after it was benchmarked (its results/<run>_val_metrics.json is newer
    than its records) is benchmarked again automatically.
    """
    device = device or get_device()
    images, labels = data["images"], data["labels"].numpy()
    records = load_records(path)
    file_time = path.stat().st_mtime if path.exists() else 0.0
    stale = set(rerun)
    for r in records:
        trained = RESULTS_DIR / f"{r['run']}_val_metrics.json"
        if r["run"] in predictors and trained.exists() \
                and trained.stat().st_mtime > r.get("benchmarked_at", file_time):
            stale.add(r["run"])
    if stale:
        print(f"Benchmarking again (retrained or requested): {', '.join(sorted(stale))}")
    records = [r for r in records if r["run"] not in stale]
    done = {(r["run"], r["corruption"], r["severity"], r["seed"]) for r in records}
    settings = [("clean", 0)] + [(c, s) for c in corruptions for s in severities]
    start = time.time()

    for k, (name, severity) in enumerate(settings, 1):
        todo = [run for run in predictors if (run, name, severity, seed) not in done]
        if not todo:
            continue
        t0 = time.time()
        x = images if name == "clean" else corrupt_images(images, name, severity, seed, device)
        scores = []
        for run in todo:
            m = compute_metrics(labels, predictors[run](x))
            records.append({"run": run, "corruption": name, "severity": severity, "seed": seed,
                            "pipeline_version": PIPELINE_VERSION, "benchmarked_at": time.time(),
                            "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                            "macro_precision": m["macro_precision"], "macro_recall": m["macro_recall"],
                            "per_class_recall": [round(v, 4) for v in m["per_class"]["recall"]]})
            scores.append(f"{run} {m['accuracy']:.3f}")
        _save_records(records, path)
        print(f"[{k}/{len(settings)}] {name} s{severity} ({time.time() - t0:.0f}s): "
              + " | ".join(scores), flush=True)

    print(f"Benchmark complete ({time.time() - start:.0f}s this session). Results: {path}")
    return records


def results_lookup(records, metric="accuracy", seed=SEED):
    """run -> {(corruption, severity): metric value}."""
    table = {}
    for r in records:
        if r["seed"] == seed:
            table.setdefault(r["run"], {})[(r["corruption"], r["severity"])] = r[metric]
    return table


def _complete(values, corruptions, severities):
    return ("clean", 0) in values and all((c, s) in values for c in corruptions for s in severities)


def summarize(records, metric="accuracy", reference=REFERENCE_RUN, corruptions=CORRUPTIONS,
              severities=SEVERITIES, seed=SEED):
    """One row per run with the summary metrics described in the module docstring,
    plus the mean per corruption (key = corruption name) and per severity
    ("severity_curve": severities 0-5 averaged over corruptions)."""
    table = results_lookup(records, metric, seed)
    ref = table.get(reference)
    ref_ok = ref is not None and _complete(ref, corruptions, severities)
    rows = []
    for run, values in table.items():
        if not _complete(values, corruptions, severities):
            print(f"[{run}] benchmark incomplete - not summarised")
            continue
        clean = values[("clean", 0)]
        per_corruption = {c: float(np.mean([values[(c, s)] for s in severities])) for c in corruptions}
        mca = float(np.mean(list(per_corruption.values())))
        worst = min(per_corruption, key=per_corruption.get)
        row = {"run": run, "clean": clean, "mca": mca, "relative_robustness": mca / clean,
               "worst_corruption": worst, "worst": per_corruption[worst], **per_corruption,
               "severity_curve": [clean] + [float(np.mean([values[(c, s)] for c in corruptions]))
                                            for s in severities]}
        if ref_ok:
            ce, rel_ce = [], []
            for c in corruptions:
                err = sum(1 - values[(c, s)] for s in severities)
                ref_err = sum(1 - ref[(c, s)] for s in severities)
                ce.append(err / ref_err if ref_err > 0 else np.nan)
                gap = sum(values[("clean", 0)] - values[(c, s)] for s in severities)
                ref_gap = sum(ref[("clean", 0)] - ref[(c, s)] for s in severities)
                rel_ce.append(gap / ref_gap if ref_gap > 0 else np.nan)
            row["mce"] = float(np.nanmean(ce)) if not np.all(np.isnan(ce)) else None
            row["relative_mce"] = float(np.nanmean(rel_ce)) if not np.all(np.isnan(rel_ce)) else None
        rows.append(row)
    return rows


def corruption_curves(records, run, metric="accuracy", corruptions=CORRUPTIONS,
                      severities=SEVERITIES, seed=SEED):
    """corruption -> [metric at severity 0 (clean), 1, ..., 5] for one run."""
    values = results_lookup(records, metric, seed).get(run, {})
    clean = values.get(("clean", 0))
    return {c: [clean] + [values.get((c, s)) for s in severities] for c in corruptions}


def per_class_robustness(records, run, corruptions=CORRUPTIONS, seed=SEED):
    """Per-class recall on clean images vs. averaged over all corrupted sets.
    Returns (clean_recall, corrupted_recall) as numpy arrays of length 43."""
    clean, corrupted = None, []
    for r in records:
        if r["run"] != run or r["seed"] != seed:
            continue
        if r["corruption"] == "clean":
            clean = np.array(r["per_class_recall"])
        elif r["corruption"] in corruptions:
            corrupted.append(r["per_class_recall"])
    if clean is None or not corrupted:
        raise ValueError(f"No benchmark results for run '{run}'.")
    return clean, np.mean(corrupted, axis=0)
