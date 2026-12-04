"""Run names, labels and metadata.

A *run* is one trained model. Its name is

    <model>[_aug][_<tag>][_seed<seed>]

for example basic_cnn, cnn_stn_attention_aug, cnn_stn_attention_aug_holdout,
cnn_stn_seed43. The seed suffix is left out for the default seed, so
single-seed results keep the plain model names. A *variant* is a run name
without the seed suffix: runs of one variant differ only in their random seed
and are averaged in the report tables.

A run counts as finished once results/<run>_val_metrics.json exists. That file
also stores the run's metadata (model, augmentation, seed, ...).
"""

import json

from src.config import PIPELINE_VERSION, RESULTS_DIR, SEED
from src.corruptions import CORRUPTIONS

MODEL_LABELS = {
    "basic_cnn": "Basic CNN",
    "cnn_stn": "CNN + STN",
    "cnn_attention": "CNN + attention",
    "cnn_stn_attention": "CNN + STN + attention",
    "resnet18": "ResNet-18 (pretrained)",
    "hog_svm": "HOG + SVM",
}
MODEL_ORDER = tuple(MODEL_LABELS)
ABLATION_MODELS = ("basic_cnn", "cnn_stn", "cnn_attention", "cnn_stn_attention")
PROPOSED_MODEL = "cnn_stn_attention"


def make_run_name(model, augment=False, tag=None, seed=SEED):
    name = model + ("_aug" if augment else "")
    if tag:
        name += f"_{tag}"
    if seed != SEED:
        name += f"_seed{seed}"
    return name


def run_meta(metrics):
    """Metadata of a run from its saved metrics JSON (older files lack some keys)."""
    cfg = metrics.get("cfg") or {}
    model = metrics.get("model", metrics["run"])
    augment = bool(metrics.get("augment", cfg.get("augment", False)))
    tag = metrics.get("tag")
    seed = metrics.get("seed", cfg.get("seed", SEED))
    aug_corruptions = metrics.get("aug_corruptions", cfg.get("aug_corruptions"))
    return {
        "run": metrics["run"],
        "model": model,
        "augment": augment,
        "tag": tag,
        "seed": seed,
        "aug_corruptions": list(aug_corruptions) if aug_corruptions else None,
        "variant": metrics.get("variant") or make_run_name(model, augment, tag),
    }


def held_out_corruptions(meta):
    """Corruptions a robustness-trained run never saw during training."""
    if not meta.get("augment") or not meta.get("aug_corruptions"):
        return []
    return [c for c in CORRUPTIONS if c not in meta["aug_corruptions"]]


def run_label(meta, with_seed=True):
    """Readable name, e.g. 'CNN + STN + attention (robust)'."""
    label = MODEL_LABELS.get(meta["model"], meta["model"])
    if meta.get("augment"):
        held_out = held_out_corruptions(meta)
        label += f" (robust, without {'/'.join(held_out)})" if held_out else " (robust)"
    elif meta.get("tag"):
        label += f" ({meta['tag']})"
    if with_seed and meta.get("seed", SEED) != SEED:
        label += f" [seed {meta['seed']}]"
    return label


def sort_key(meta):
    model = meta["model"]
    order = MODEL_ORDER.index(model) if model in MODEL_ORDER else len(MODEL_ORDER)
    return (order, bool(meta.get("augment")), meta.get("tag") or "", meta.get("seed", SEED), meta["run"])


def load_run_metrics(split="val", results_dir=RESULTS_DIR):
    """All results/<run>_<split>_metrics.json files of the current PIPELINE_VERSION,
    each with its metadata, in report order. Results of older pipelines are ignored."""
    rows = []
    for path in results_dir.glob(f"*_{split}_metrics.json"):
        metrics = json.loads(path.read_text())
        if metrics.get("pipeline_version", 1) != PIPELINE_VERSION:
            continue
        rows.append({**metrics, **run_meta(metrics)})
    return sorted(rows, key=sort_key)


def list_runs(results_dir=RESULTS_DIR):
    """Metadata of every finished run (deep models and HOG + SVM), in report order."""
    return [run_meta(m) for m in load_run_metrics("val", results_dir)]
