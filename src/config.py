"""Shared paths and training configuration.

Every deep model in the ablation study is trained from the same TrainConfig,
so differences in results come from the architecture, not the training setup.
Change defaults here, not inside individual scripts.
"""

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional, Tuple

import torch

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

# Checkpoints, results and figures go under TSR_OUTPUT_DIR when that environment
# variable is set (e.g. a Google Drive folder, so they survive a Colab runtime
# reset); otherwise they go inside the repository.
OUTPUT_DIR = Path(os.environ.get("TSR_OUTPUT_DIR") or ROOT)
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
RESULTS_DIR = OUTPUT_DIR / "results"
FIGURES_DIR = OUTPUT_DIR / "figures"

NUM_CLASSES = 43
IMG_SIZE = 48           # every model sees 48x48 RGB images in [0, 1]
SEED = 42
VAL_FRACTION = 0.10     # fraction of the official training set (by track) held out for validation

# Which official training set to use (src/data):
#   "full"   - the final GTSRB training set, 39,209 images (what the published results use)
#   "subset" - torchvision's 26,640-image IJCNN-2011 online-competition subset (pipeline v1)
TRAIN_SET = "full"

# Bumped whenever the data or training recipe changes. Saved with every result, so
# results from an older pipeline are retrained / re-benchmarked instead of reused.
#   v1: 26,640-image subset, 80/20 split, 30 epochs, no geometric augmentation
#   v2: full 39,209-image set, 90/10 split, random affine augmentation, label
#       smoothing 0.1, 50 epochs, ResNet-18 at 128x128, HOG_02 features (official
#       GTSRB HOG configuration, src/hog_svm.py) with C chosen on validation
PIPELINE_VERSION = 2


@dataclass
class TrainConfig:
    seed: int = SEED
    num_classes: int = NUM_CLASSES
    in_channels: int = 3
    img_size: int = IMG_SIZE
    val_fraction: float = VAL_FRACTION
    train_set: str = TRAIN_SET

    batch_size: int = 128
    epochs: int = 50
    lr: float = 1e-3
    weight_decay: float = 1e-4
    optimizer: str = "adamw"        # adamw | adam | sgd
    scheduler: str = "cosine"       # cosine | step | none
    label_smoothing: float = 0.1
    grad_clip: Optional[float] = 1.0
    early_stop_patience: int = 15   # epochs without validation macro-F1 improvement
    num_workers: int = 2
    amp: bool = True                # mixed precision; only used on CUDA

    # Geometric augmentation (src/augmentation.py), applied to every training batch on
    # the GPU: random rotation, scale, translation and shear. It simulates viewpoint and
    # framing changes, which the test set has as well; no flips (that would turn
    # "keep left" into "keep right"). Validation and test images are never augmented.
    geo_augment: bool = True
    geo_rotation: float = 15.0      # degrees, +-
    geo_scale: float = 0.10         # zoom factor in [1 - s, 1 + s]
    geo_translate: float = 0.10     # shift, as a share of the image size, +-
    geo_shear: float = 5.0          # degrees, +-

    # Robustness-aware training: a random share of every training batch gets one of
    # the benchmark corruptions (src/corruptions.py) at a random severity.
    augment: bool = False
    aug_prob: float = 0.5                           # share of each batch that is corrupted
    aug_corruptions: Optional[Tuple[str, ...]] = None   # None = all corruption types
    aug_max_severity: int = 5

    def to_dict(self):
        return asdict(self)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
