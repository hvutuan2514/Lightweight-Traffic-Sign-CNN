"""Tables for the report: merging saved results, averaging seeds, ablation
effects, and error analysis.

Everything works on plain lists of dicts ("rows"). The notebooks show them as
pandas DataFrames and export them as Markdown tables for the report.
"""

import math

import numpy as np

from src.classes import CLASS_GROUPS, CLASS_NAMES, CLASS_TO_GROUP
from src.runs import ABLATION_MODELS, load_run_metrics, run_label

# ----------------------------------------------------------------- formatting


def _missing(v):
    return v is None or (isinstance(v, float) and math.isnan(v))


def pct(v, digits=2):
    """0.98765 -> '98.77'."""
    return "-" if _missing(v) else f"{100 * v:.{digits}f}"


def pct_pm(row, key, digits=2):
    """Percentage with '± std' when the row averages several seeds."""
    std = row.get(f"{key}_std")
    return pct(row.get(key), digits) + ("" if _missing(std) else f" ± {100 * std:.{digits}f}")


def num(v, digits=2):
    if _missing(v):
        return "-"
    if isinstance(v, (int, np.integer)) or float(v).is_integer() and abs(v) >= 1000:
        return f"{int(v):,}"
    return f"{v:,.{digits}f}"


def markdown_table(rows, columns):
    """columns: list of (header, key or function(row) -> str)."""
    lines = ["| " + " | ".join(h for h, _ in columns) + " |",
             "|" + "|".join("---" for _ in columns) + "|"]
    for row in rows:
        cells = [col(row) if callable(col) else ("-" if _missing(row.get(col)) else str(row.get(col)))
                 for _, col in columns]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def display_rows(rows, columns):
    """The same table as a pandas DataFrame (for notebooks)."""
    import pandas as pd
    return pd.DataFrame([{h: (col(r) if callable(col) else r.get(col)) for h, col in columns}
                         for r in rows])


# ----------------------------------------------------------- merging results

def results_table(split="val"):
    """Headline metrics of every finished run on one split."""
    rows = []
    for m in load_run_metrics(split):
        rows.append({"label": run_label(m), "run": m["run"], "variant": m["variant"],
                     "parameters": m.get("parameters"), "best_epoch": m.get("best_epoch"),
                     "epochs_run": m.get("epochs_run"),
                     "train_min": (m["train_time_sec"] / 60) if m.get("train_time_sec") else None,
                     "accuracy": m["accuracy"], "macro_precision": m["macro_precision"],
                     "macro_recall": m["macro_recall"], "macro_f1": m["macro_f1"]})
    return rows


def merge_results(robustness_rows=(), efficiency=None, split="test"):
    """One row per run: metadata, clean metrics on `split`, robustness summary
    (prefixed rob_) and the efficiency of the run's architecture."""
    robustness = {r["run"]: r for r in robustness_rows}
    efficiency = efficiency or {}
    rows = []
    for m in load_run_metrics(split):
        row = {k: m.get(k) for k in ("run", "model", "variant", "augment", "tag", "seed",
                                     "aug_corruptions", "parameters", "accuracy", "macro_f1",
                                     "macro_precision", "macro_recall")}
        row["label"] = run_label(m, with_seed=False)
        for k, v in robustness.get(m["run"], {}).items():
            if k != "run":
                row[f"rob_{k}"] = v
        for k, v in efficiency.get(m["model"], {}).items():
            if k != "model":
                row[k] = v
        rows.append(row)
    return rows


def aggregate(rows, fields, key="variant"):
    """Average `fields` over rows that share `key` (the seeds of one variant).

    Other columns are taken from the first row. Adds n_seeds and <field>_std
    (sample standard deviation; None for a single seed).
    """
    groups = {}
    for r in rows:
        groups.setdefault(r[key], []).append(r)
    out = []
    for rs in groups.values():
        row = dict(rs[0], n_seeds=len(rs))
        for f in fields:
            vals = [r[f] for r in rs if not _missing(r.get(f))]
            row[f] = float(np.mean(vals)) if vals else None
            row[f"{f}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
        out.append(row)
    return out


def component_effects(values):
    """2x2 factorial ablation effects from {model: metric} for the four variants.

    stn          average gain from adding the STN (with and without attention)
    attention    average gain from adding attention (with and without the STN)
    interaction  (STN gain with attention) - (STN gain without attention);
                 > 0 means the two components help each other
    """
    if any(_missing(values.get(m)) for m in ABLATION_MODELS):
        return None
    b, s, a, sa = (values[m] for m in ABLATION_MODELS)
    return {"stn": ((s - b) + (sa - a)) / 2,
            "attention": ((a - b) + (sa - s)) / 2,
            "interaction": (sa - a) - (s - b)}


# ------------------------------------------------------------- error analysis

def per_class_rows(metrics):
    """Per-class precision / recall / F1 / support, with names and groups."""
    pc = metrics["per_class"]
    return [{"class": c, "name": CLASS_NAMES[c], "group": CLASS_TO_GROUP[c],
             "precision": pc["precision"][c], "recall": pc["recall"][c], "f1": pc["f1"][c],
             "support": pc["support"][c]} for c in range(len(CLASS_NAMES))]


def top_confusions(confusion, k=10):
    """The k most frequent (true -> predicted) mistakes."""
    cm = np.asarray(confusion)
    off = cm.copy()
    np.fill_diagonal(off, 0)
    support = cm.sum(axis=1)
    order = np.argsort(off, axis=None)[::-1][:k]
    rows = []
    for t, p in zip(*np.unravel_index(order, off.shape)):
        if off[t, p] == 0:
            break
        rows.append({"true": int(t), "predicted": int(p), "true_name": CLASS_NAMES[t],
                     "predicted_name": CLASS_NAMES[p], "count": int(off[t, p]),
                     "share_of_true_class": float(off[t, p] / support[t]),
                     "same_group": CLASS_TO_GROUP[t] == CLASS_TO_GROUP[p]})
    return rows


def error_breakdown(confusion):
    """Per class group: number of errors, error rate, and the share of those errors
    that went to another class of the same group (e.g. 50 km/h read as 30 km/h)."""
    cm = np.asarray(confusion)
    rows = []
    for group, classes in CLASS_GROUPS.items():
        classes = list(classes)
        sub = cm[classes]                                   # rows = true classes of this group
        total = int(sub.sum())
        errors = total - int(sum(cm[c, c] for c in classes))
        within = int(sub[:, classes].sum()) - int(sum(cm[c, c] for c in classes))
        rows.append({"group": group, "images": total, "errors": errors,
                     "error_rate": errors / total if total else None,
                     "within_group_share": within / errors if errors else None})
    return rows
