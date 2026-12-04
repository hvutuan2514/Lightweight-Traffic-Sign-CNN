"""Figures for the report (PNG). Every function saves to `path` (if given) and
returns the matplotlib Figure, so notebooks can show it with display(fig).

Uses matplotlib's Figure API directly (not pyplot), so making figures never
changes the plotting backend of a notebook that imports this module.

Colours come from a colour-blind-checked palette: categorical series use the
slots in fixed order (slot 1 first), magnitudes use a single-hue blue ramp,
and signed values (correlations) use blue <-> red with a grey midpoint. Text
always uses the ink colours, never a series colour.
"""

from pathlib import Path

import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter

SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
SURFACE = "#ffffff"
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
DEEMPHASIS = "#a3a3a3"      # marks that are shown for context, not identity

SEQUENTIAL = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
SEQUENTIAL_FROM_ZERO = LinearSegmentedColormap.from_list(   # zero recedes into the surface
    "seq_blue0", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list("div_blue_red", ["#ec4647", "#efefef", "#257de0"])

TRAIN_COLOR, VAL_COLOR = SERIES[0], SERIES[1]


# --------------------------------------------------------------------- helpers

def _style_axis(ax, title=None, xlabel=None, ylabel=None, grid="y"):
    ax.set_facecolor(SURFACE)
    if title:
        ax.set_title(title, color=INK, fontsize=10, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel, color=INK_SECONDARY, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK_SECONDARY, fontsize=9)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK_SECONDARY, labelsize=8, length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)


def _legend(ax_or_fig, **kwargs):
    return ax_or_fig.legend(frameon=False, fontsize=8, labelcolor=INK_SECONDARY, **kwargs)


def _title(fig, title):
    if title:
        fig.suptitle(title, color=INK, fontsize=11, x=0.01, ha="left")


def _save(fig, path):
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, facecolor=fig.get_facecolor(), bbox_inches="tight")
    return fig


def _to_hwc(image):
    """(C, H, W) tensor (float in [0, 1] or uint8) -> (H, W, C) numpy for imshow."""
    image = image.detach().cpu()
    if image.dtype == torch.uint8:
        image = image.float() / 255
    return image.permute(1, 2, 0).clamp(0, 1).numpy()


def _end_labels(ax, ends, min_gap_pt=10):
    """Direct labels at the right end of lines; labels that would overlap are
    spread apart vertically and joined to their line end by a thin leader."""
    fig = ax.figure
    to_pt = 72 / fig.dpi
    placed = sorted((ax.transData.transform((x, y))[1] * to_pt, label, x, y) for label, x, y in ends)
    targets = [p[0] for p in placed]
    for i in range(1, len(targets)):
        targets[i] = max(targets[i], targets[i - 1] + min_gap_pt)
    for (y_pt, label, x, y), target in zip(placed, targets):
        ax.annotate(label, xy=(x, y), xytext=(10, target - y_pt), textcoords="offset points",
                    va="center", fontsize=8, color=INK_SECONDARY, annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.8, shrinkA=0, shrinkB=3))


def _point_labels(ax, items, fontsize=8):
    """Label scatter points without overlaps: each label starts just right of its
    point and moves down until it clears the points and the labels already placed.
    A thin leader joins a moved label to its point. items: (text, x, y, colour)."""
    to_pt = 72 / ax.figure.dpi
    height = fontsize + 3

    def box_of(px, py, dy, text):
        return (px + 7, py + dy - height / 2, px + 7 + 0.55 * fontsize * len(text), py + dy + height / 2)

    def overlaps(a, b):
        return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]

    points = [(text, x, y, colour, *(v * to_pt for v in ax.transData.transform((x, y))))
              for text, x, y, colour in items]
    placed = [(px - 5, py - 5, px + 5, py + 5) for *_, px, py in points]     # the markers
    for text, x, y, colour, px, py in sorted(points, key=lambda p: -p[5]):
        dy = 0.0
        for _ in range(40):
            box = box_of(px, py, dy, text)
            if not any(overlaps(box, other) for other in placed):
                break
            dy -= height * 0.6
        placed.append(box_of(px, py, dy, text))
        ax.annotate(text, (x, y), xytext=(7, dy), textcoords="offset points", va="center",
                    fontsize=fontsize, color=colour, annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.8, shrinkA=0, shrinkB=4) if dy else None)


def _text_color_for(rgb):
    r, g, b = rgb[:3]
    return SURFACE if (0.2126 * r + 0.7152 * g + 0.0722 * b) < 0.45 else INK


# ------------------------------------------------------------------- training

def plot_history(history, path=None, title=None):
    """Loss, accuracy and validation macro-F1 per epoch; the best epoch is marked."""
    epochs = range(1, len(history["train_loss"]) + 1)
    best = history.get("best_epoch")

    fig = Figure(figsize=(13, 3.6), facecolor=SURFACE)
    axes = fig.subplots(1, 3)
    panels = [
        ("Loss", "Cross-entropy", "train_loss", "val_loss"),
        ("Accuracy", "Accuracy", "train_acc", "val_acc"),
    ]
    for ax, (name, ylabel, train_key, val_key) in zip(axes, panels):
        ax.plot(epochs, history[train_key], color=TRAIN_COLOR, linewidth=2, label="Train")
        ax.plot(epochs, history[val_key], color=VAL_COLOR, linewidth=2, label="Validation")
        _style_axis(ax, name, "Epoch", ylabel)
        _legend(ax)

    ax = axes[2]
    ax.plot(epochs, history["val_macro_f1"], color=VAL_COLOR, linewidth=2)
    _style_axis(ax, "Validation macro-F1", "Epoch", "Macro-F1")
    for a in axes:
        a.xaxis.set_major_locator(MaxNLocator(integer=True))

    if best:
        best_f1 = history["val_macro_f1"][best - 1]
        ax.scatter([best], [best_f1], s=40, color=VAL_COLOR, edgecolor=SURFACE,
                   linewidth=2, zorder=3)
        ax.annotate(f"best {best_f1:.4f} (epoch {best})", (best, best_f1),
                    xytext=(0, -16), textcoords="offset points", ha="center",
                    fontsize=8, color=INK_SECONDARY)
        for a in axes:
            a.axvline(best, color=AXIS, linewidth=1, zorder=0)

    _title(fig, title)
    fig.tight_layout()
    return _save(fig, path)


# --------------------------------------------------------------------- images

@torch.no_grad()
def plot_stn_examples(model, images, device, path=None, title=None, labels=None):
    """Top row: input images. Bottom row: the same images after the model's STN.

    images: float tensor (N, 3, H, W) in [0, 1]. labels: optional column titles.
    """
    model.eval()
    x = images.to(device).float()
    x_t = model.stn(x)
    n = len(x)

    fig = Figure(figsize=(1.3 * n, 3.1), facecolor=SURFACE)
    axes = fig.subplots(2, n, squeeze=False)
    for row, batch in enumerate((x, x_t)):
        for i in range(n):
            axes[row, i].imshow(_to_hwc(batch[i]))
            axes[row, i].axis("off")
    if labels:
        for i, label in enumerate(labels):
            axes[0, i].set_title(label, fontsize=7, color=INK_SECONDARY)
    axes[0, 0].text(-0.08, 0.5, "Input", transform=axes[0, 0].transAxes, rotation=90,
                    ha="right", va="center", fontsize=9, color=INK_SECONDARY)
    axes[1, 0].text(-0.08, 0.5, "After STN", transform=axes[1, 0].transAxes, rotation=90,
                    ha="right", va="center", fontsize=9, color=INK_SECONDARY)
    _title(fig, title)
    fig.tight_layout()
    return _save(fig, path)


def save_stn_examples(model, dataset, device, path=None, n=10):
    """plot_stn_examples on n images taken evenly through `dataset` (many classes)."""
    n = min(n, len(dataset))
    indices = torch.linspace(0, len(dataset) - 1, n).long().tolist()
    images = torch.stack([dataset[i][0] for i in indices])
    return plot_stn_examples(model, images, device, path)


def plot_image_grid(images, titles=None, ncols=8, path=None, title=None, cell=1.45):
    """Gallery of images (tensor (N, C, H, W) float or uint8, or a list of them)."""
    n = len(images)
    nrows = max(1, int(np.ceil(n / ncols)))
    fig = Figure(figsize=(cell * ncols, (cell + 0.35) * nrows), facecolor=SURFACE)
    axes = np.atleast_2d(fig.subplots(nrows, ncols, squeeze=False))
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i < n:
            ax.imshow(_to_hwc(images[i]))
            if titles:
                ax.set_title(titles[i], fontsize=6.5, color=INK_SECONDARY)
    _title(fig, title)
    fig.tight_layout()
    return _save(fig, path)


def plot_corruption_grid(image, corruptions, severities=(1, 2, 3, 4, 5), seed=0, path=None,
                         title=None):
    """One image under every corruption (rows) and severity (columns)."""
    from src.corruptions import corrupt

    x = image.float() / 255 if image.dtype == torch.uint8 else image.float()
    cols = [0, *severities]
    fig = Figure(figsize=(1.25 * len(cols) + 1.2, 1.3 * len(corruptions)), facecolor=SURFACE)
    axes = fig.subplots(len(corruptions), len(cols), squeeze=False)
    for i, name in enumerate(corruptions):
        for j, severity in enumerate(cols):
            generator = torch.Generator().manual_seed(seed)
            y = corrupt(x[None], name, severity, generator)[0]
            ax = axes[i, j]
            ax.imshow(_to_hwc(y))
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if i == 0:
                ax.set_title("clean" if severity == 0 else f"severity {severity}",
                             fontsize=8, color=INK_SECONDARY)
        axes[i, 0].set_ylabel(name.replace("_", " "), fontsize=8, color=INK_SECONDARY)
    _title(fig, title)
    fig.tight_layout()
    return _save(fig, path)


# ---------------------------------------------------------------------- lines

SEVERITY_TICKS = ["clean", "1", "2", "3", "4", "5"]


def plot_lines(series, path=None, title=None, xlabel="Severity", ylabel="Accuracy",
               xticklabels=SEVERITY_TICKS, percent=True):
    """One line per series (label -> values, plotted at x = 0, 1, ...). Colours
    follow the order of `series` (max 8); a legend is always shown and up to
    four lines are also labelled at their end."""
    if len(series) > len(SERIES):
        raise ValueError(f"At most {len(SERIES)} series - pass fewer runs.")
    fig = Figure(figsize=(7.2, 4.0), facecolor=SURFACE)
    ax = fig.subplots()
    ends = []
    for (label, values), color in zip(series.items(), SERIES):
        y = [np.nan if v is None else (100 * v if percent else v) for v in values]
        x = np.arange(len(y))
        ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=5,
                markeredgecolor=SURFACE, markeredgewidth=1.2, label=label)
        ends.append((label, x[-1], y[-1]))
    _style_axis(ax, None, xlabel, ylabel + (" (%)" if percent else ""))
    if xticklabels:
        ax.set_xticks(range(len(xticklabels)))
        ax.set_xticklabels(xticklabels)
    if len(series) <= 4:
        _legend(ax, loc="lower left")
    else:
        _legend(ax, loc="center left", bbox_to_anchor=(1.01, 0.5))
    _title(fig, title)
    fig.tight_layout()
    if len(series) <= 4:
        _end_labels(ax, [e for e in ends if not np.isnan(e[2])])    # after layout is final
    return _save(fig, path)


def plot_corruption_curves(curves, path=None, title=None, ylabel="Accuracy (%)"):
    """Small multiples: one panel per corruption, accuracy vs. severity.

    curves: label -> {corruption: [clean, s1, ..., s5]}. At most 3 series, so
    every pair of colours stays distinguishable for colour-blind readers.
    """
    if len(curves) > 3:
        raise ValueError("Small multiples show at most 3 series - pick the runs to compare.")
    corruptions = list(next(iter(curves.values())))
    ncols = 3
    nrows = int(np.ceil(len(corruptions) / ncols))
    fig = Figure(figsize=(11, 3.1 * nrows + 0.6), facecolor=SURFACE)
    axes = fig.subplots(nrows, ncols, sharey=True, squeeze=False)
    for ax, name in zip(axes.flat, corruptions):
        for (label, per_corruption), color in zip(curves.items(), SERIES):
            y = [np.nan if v is None else 100 * v for v in per_corruption[name]]
            ax.plot(range(len(y)), y, color=color, linewidth=2, marker="o", markersize=4.5,
                    markeredgecolor=SURFACE, markeredgewidth=1.0, label=label)
        _style_axis(ax, name.replace("_", " "), "Severity", None)
        ax.set_xticks(range(len(SEVERITY_TICKS)))
        ax.set_xticklabels(SEVERITY_TICKS)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel, color=INK_SECONDARY, fontsize=9)
    for ax in axes.flat[len(corruptions):]:
        ax.set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    _legend(fig, handles=handles, labels=labels, loc="upper right", ncol=len(curves),
            bbox_to_anchor=(1.0, 1.0))
    _title(fig, title)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return _save(fig, path)


# ------------------------------------------------------------------- heatmaps

def plot_heatmap(matrix, row_labels, col_labels, path=None, title=None, fmt="{:.1f}",
                 cmap="sequential", vmin=None, vmax=None, colorbar_label=None, scale=1.0):
    """Annotated heatmap. cmap: 'sequential' (magnitude) or 'diverging' (signed,
    centred on 0). Values are multiplied by `scale` for the cell labels only."""
    m = np.asarray(matrix, dtype=float)
    colormap = DIVERGING if cmap == "diverging" else SEQUENTIAL
    if cmap == "diverging":
        bound = vmax if vmax is not None else np.nanmax(np.abs(m), initial=0.0)
        bound = bound if np.isfinite(bound) and bound > 0 else 1.0
        vmin, vmax = -bound, bound
    fig = Figure(figsize=(1.0 * len(col_labels) + 3.2, 0.42 * len(row_labels) + 1.4),
                 facecolor=SURFACE)
    ax = fig.subplots()
    im = ax.imshow(np.ma.masked_invalid(m), cmap=colormap, vmin=vmin, vmax=vmax, aspect="auto")
    norm, cm = im.norm, im.cmap
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            if np.isnan(m[i, j]):
                ax.text(j, i, "-", ha="center", va="center", fontsize=8, color=INK_SECONDARY)
            else:
                ax.text(j, i, fmt.format(m[i, j] * scale), ha="center", va="center", fontsize=8,
                        color=_text_color_for(cm(norm(m[i, j]))))
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=30, ha="right")
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels)
    ax.tick_params(colors=INK_SECONDARY, labelsize=8, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    bar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=INK_SECONDARY, labelsize=7, length=0)
    if colorbar_label:
        bar.set_label(colorbar_label, color=INK_SECONDARY, fontsize=8)
    if title:
        ax.set_title(title, color=INK, fontsize=10, loc="left")
    fig.tight_layout()
    return _save(fig, path)


def plot_confusion_matrix(confusion, path=None, title=None):
    """Row-normalised confusion matrix with the diagonal hidden, so the colour
    shows where each class's errors go."""
    cm = np.asarray(confusion, dtype=float)
    rates = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    np.fill_diagonal(rates, np.nan)
    n = len(cm)
    colormap = SEQUENTIAL_FROM_ZERO.copy()
    colormap.set_bad(SURFACE)
    vmax = max(np.nanmax(rates), 1e-3)

    fig = Figure(figsize=(9.5, 8.4), facecolor=SURFACE)
    ax = fig.subplots()
    im = ax.imshow(np.ma.masked_invalid(rates), cmap=colormap,
                   norm=PowerNorm(gamma=0.5, vmin=0, vmax=vmax))
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(range(n), fontsize=6)
    ax.set_yticklabels(range(n), fontsize=6)
    ax.set_xlabel("Predicted class", color=INK_SECONDARY, fontsize=9)
    ax.set_ylabel("True class", color=INK_SECONDARY, fontsize=9)
    ax.tick_params(colors=INK_SECONDARY, length=0)
    for spine in ax.spines.values():
        spine.set_color(AXIS)
    bar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=INK_SECONDARY, labelsize=7, length=0)
    bar.set_label("Share of the true class predicted as this class", color=INK_SECONDARY, fontsize=8)
    if title:
        ax.set_title(title, color=INK, fontsize=10, loc="left")
    fig.tight_layout()
    return _save(fig, path)


# ---------------------------------------------------------- scatter and bars

def plot_tradeoff(points, xlabel, ylabel, path=None, title=None, logx=True, percent=True):
    """Scatter of models: each point is labelled with its name; points with
    highlight=True are drawn in the accent colour, the rest in grey.

    points: list of {"label", "x", "y", "highlight"}.
    """
    fig = Figure(figsize=(7.2, 4.4), facecolor=SURFACE)
    ax = fig.subplots()
    labels = []
    for p in points:
        if p.get("x") is None or p.get("y") is None:
            continue
        y = 100 * p["y"] if percent else p["y"]
        color = SERIES[0] if p.get("highlight") else DEEMPHASIS
        ax.scatter([p["x"]], [y], s=64, color=color, edgecolor=SURFACE, linewidth=2, zorder=3)
        labels.append((p["label"], p["x"], y, INK if p.get("highlight") else INK_SECONDARY))
    if logx:
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.6g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
    ax.margins(x=0.08, y=0.12)
    _style_axis(ax, None, xlabel, ylabel + (" (%)" if percent else ""), grid="both")
    _title(fig, title)
    fig.tight_layout()
    _point_labels(ax, labels)      # after the layout is final
    return _save(fig, path)


def plot_class_bars(labels, series, path=None, title=None, xlabel="F1 score", percent=True):
    """Horizontal grouped bars, one group per class (label), one bar per series
    (max 3). series: name -> list of values aligned with `labels`."""
    if len(series) > 3:
        raise ValueError("At most 3 series.")
    n, k = len(labels), len(series)
    # ~0.2 in per bar slot keeps each bar under 24 px at 150 dpi
    fig = Figure(figsize=(8, 0.2 * n * k + 0.12 * n + 1.3), facecolor=SURFACE)
    ax = fig.subplots()
    y = np.arange(n)
    step = 0.8 / k
    for i, ((name, values), color) in enumerate(zip(series.items(), SERIES)):
        v = [100 * x if percent else x for x in values]
        ax.barh(y + (i - (k - 1) / 2) * step, v, height=step * 0.62, color=color, label=name)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    _style_axis(ax, None, xlabel + (" (%)" if percent else ""), None, grid="x")
    if k > 1:
        _legend(ax, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=k)
    _title(fig, title)
    fig.tight_layout()
    return _save(fig, path)
