"""Natural adverse conditions inside the (unmodified) GTSRB test set.

The synthetic benchmark adds corruptions to clean images. To compare that with
real-world difficulty, the clean test images are also ranked by naturally
occurring properties, and accuracy on the hardest 10% is compared with
accuracy on the remaining 90%:

    low_light       darkest images (mean luminance)
    overexposed     brightest images (glare, washed-out signs)
    low_contrast    lowest RMS contrast (haze, dusk, faded signs)
    blurry          lowest variance of the Laplacian (motion / defocus blur)
    low_resolution  smallest original crops (distant signs, upscaled to 48x48)

These are real camera images, so they include effects that are hard to
simulate: sensor noise in the dark, compression, real blur kernels. They are
not labelled conditions, though. GTSRB has no weather labels, and the
properties overlap (e.g. small crops are also blurry once upscaled).
"""

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

CONDITIONS = {
    # condition: (image property, which tail is "hard")
    "low_light": ("brightness", "low"),
    "overexposed": ("brightness", "high"),
    "low_contrast": ("contrast", "low"),
    "blurry": ("sharpness", "low"),
    "low_resolution": ("resolution", "low"),
}

# Closest synthetic corruption for each natural condition (None = no counterpart).
SYNTHETIC_COUNTERPART = {
    "low_light": "brightness",
    "overexposed": "brightness",
    "low_contrast": "fog",
    "blurry": "motion_blur",
    "low_resolution": None,
}

_LAPLACIAN = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]).view(1, 1, 3, 3)


@torch.no_grad()
def image_properties(images, orig_sizes, batch_size=2048):
    """Per-image brightness, contrast, sharpness and original resolution.

    images: uint8 (N, 3, H, W); orig_sizes: (N, 2) original (width, height).
    """
    brightness, contrast, sharpness = [], [], []
    for i in range(0, len(images), batch_size):
        x = images[i:i + batch_size].float() / 255
        gray = 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]          # (B, H, W)
        brightness.append(gray.mean(dim=(1, 2)))
        contrast.append(gray.std(dim=(1, 2)))
        sharpness.append(F.conv2d(gray.unsqueeze(1), _LAPLACIAN).var(dim=(1, 2, 3)))
    return {
        "brightness": torch.cat(brightness).numpy(),
        "contrast": torch.cat(contrast).numpy(),
        "sharpness": torch.cat(sharpness).numpy(),
        "resolution": orig_sizes.min(dim=1).values.float().numpy(),
    }


def condition_masks(properties, fraction=0.10):
    """condition -> boolean mask of the hardest `fraction` of test images.

    Ties at the threshold (common for resolution) are included, so a subset
    can be slightly larger than `fraction`.
    """
    masks = {}
    for condition, (prop, tail) in CONDITIONS.items():
        values = properties[prop]
        if tail == "low":
            masks[condition] = values <= np.quantile(values, fraction)
        else:
            masks[condition] = values >= np.quantile(values, 1 - fraction)
    return masks


def condition_accuracy(predictions, labels, masks):
    """One row per run: accuracy on every hard subset, on the rest, and the drop.

    predictions: run -> predicted labels on the clean test set.
    """
    labels = np.asarray(labels)
    rows = []
    for run, preds in predictions.items():
        correct = np.asarray(preds) == labels
        row = {"run": run, "all": float(correct.mean())}
        for condition, mask in masks.items():
            row[condition] = float(correct[mask].mean())
            row[f"{condition}_rest"] = float(correct[~mask].mean())
            row[f"{condition}_drop"] = row[f"{condition}_rest"] - row[condition]
        rows.append(row)
    return rows


def synthetic_vs_natural(robustness_rows, natural_rows, corruptions, conditions=tuple(CONDITIONS)):
    """Spearman rank correlation, across runs, between robustness to each synthetic
    corruption and robustness to each natural condition.

    Both sides are measured as accuracy *drops*, so a model that is simply more
    accurate overall is not counted as more robust:
        synthetic drop = clean accuracy - mean accuracy under the corruption
        natural drop   = accuracy on the other 90% - accuracy on the hard 10%
    rho > 0: models that lose less under the synthetic corruption also lose less
    under the natural condition. Returns (rho matrix [corruption x condition], n_runs).
    """
    natural = {r["run"]: r for r in natural_rows}
    runs = [r for r in robustness_rows if r["run"] in natural]
    rho = np.full((len(corruptions), len(conditions)), np.nan)
    if len(runs) < 3:
        return rho, len(runs)
    for i, c in enumerate(corruptions):
        synthetic_drop = [r["clean"] - r[c] for r in runs]
        for j, cond in enumerate(conditions):
            natural_drop = [natural[r["run"]][f"{cond}_drop"] for r in runs]
            if np.ptp(synthetic_drop) > 0 and np.ptp(natural_drop) > 0:
                rho[i, j] = spearmanr(synthetic_drop, natural_drop)[0]
    return rho, len(runs)
