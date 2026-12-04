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
VAL_FRACTION = 0.20     # fraction of the official training set held out for validation


@dataclass
class TrainConfig:
    seed: int = SEED
    num_classes: int = NUM_CLASSES
    in_channels: int = 3
    img_size: int = IMG_SIZE
    val_fraction: float = VAL_FRACTION

    batch_size: int = 128
    epochs: int = 30
    lr: float = 1e-3
    weight_decay: float = 1e-4
    optimizer: str = "adamw"        # adamw | adam | sgd
    scheduler: str = "cosine"       # cosine | step | none
    label_smoothing: float = 0.0
    grad_clip: Optional[float] = 1.0
    early_stop_patience: int = 7    # epochs without validation macro-F1 improvement
    num_workers: int = 2
    amp: bool = True                # mixed precision; only used on CUDA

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
