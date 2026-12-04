"""GTSRB loading, preprocessing, and the train / validation / test splits.

Every model (deep models and HOG + SVM) uses the same splits:
  - test:             the official GTSRB test set (12,630 images)
  - train/validation: the official GTSRB training set, split ~90/10 by track.
                      TRAIN_SET in src/config.py picks which training set:
                        "full"   - the final training set, 39,209 images. This is
                                   the training set of the published GTSRB results.
                        "subset" - torchvision's GTSRB training set, 26,640 images:
                                   the IJCNN 2011 online-competition subset of the
                                   final set (used by pipeline v1).

GTSRB training images come in "tracks": ~30 consecutive frames of the same
physical sign. Frames in a track are near-duplicates, so the split is made per
track (stratified by class) - a track goes entirely to train or entirely to
validation. A plain random image split would put near-identical frames in both
sets and make validation scores unrealistically high.
"""

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from torchvision.datasets import GTSRB
from torchvision.datasets.utils import download_and_extract_archive

from src.config import DATA_DIR, IMG_SIZE, SEED, TRAIN_SET, VAL_FRACTION

# The final training set, from the same server torchvision downloads GTSRB from.
FULL_TRAIN_URL = ("https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/"
                  "GTSRB_Final_Training_Images.zip")
FULL_TRAIN_MD5 = "f33fd80ac59bff73c82d25ab499e03a3"
FULL_TRAIN_SIZE = 39209


def build_transform(img_size=IMG_SIZE):
    """Resize to img_size x img_size and convert to a float tensor in [0, 1]."""
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])


class GTSRBFullTrain(Dataset):
    """The final GTSRB training set (39,209 images in 43 class folders).

    Files are GTSRB/Final_Training/Images/<class>/<track>_<frame>.ppm. Like
    torchvision's GTSRB, samples are listed in `_samples` as (path, label), so
    split_train_val works the same way for both training sets.
    """

    def __init__(self, root, transform=None, download=True):
        self.transform = transform
        base = Path(root) / "gtsrb"
        images = base / "GTSRB" / "Final_Training" / "Images"
        if not images.is_dir():
            if not download:
                raise RuntimeError(f"Full GTSRB training set not found at {images}. Use download=True.")
            download_and_extract_archive(FULL_TRAIN_URL, download_root=str(base), md5=FULL_TRAIN_MD5)

        self._samples = [(str(path), int(folder.name))
                         for folder in sorted(p for p in images.iterdir() if p.is_dir())
                         for path in sorted(folder.glob("*.ppm"))]
        if len(self._samples) != FULL_TRAIN_SIZE:
            raise RuntimeError(f"Expected {FULL_TRAIN_SIZE:,} training images in {images}, "
                               f"found {len(self._samples):,}. Delete the folder to re-download.")

    def __len__(self):
        return len(self._samples)

    def __getitem__(self, index):
        path, label = self._samples[index]
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def load_gtsrb(img_size=IMG_SIZE, download=True, transform=None, train_set=TRAIN_SET):
    """Return the official GTSRB (train, test) datasets. `train_set`: "full" or "subset"."""
    transform = transform or build_transform(img_size)

    root = Path(DATA_DIR)
    root.mkdir(parents=True, exist_ok=True)

    if train_set == "full":
        train_full = GTSRBFullTrain(root, transform=transform, download=download)
    elif train_set == "subset":
        train_full = GTSRB(root=str(root), split="train", download=download, transform=transform)
    else:
        raise ValueError(f"train_set must be 'full' or 'subset', got {train_set!r}")
    test_dataset = GTSRB(root=str(root), split="test", download=download, transform=transform)

    return train_full, test_dataset


def split_train_val(train_full, val_fraction=VAL_FRACTION, seed=SEED):
    """Track-level, class-stratified split of the official training set.

    Training files are named <track>_<frame>.ppm inside one folder per class.
    For each class, a `val_fraction` share of its tracks (at least one) is
    held out for validation. Returns sorted (train_indices, val_indices).
    """
    tracks = defaultdict(lambda: defaultdict(list))     # class -> track -> sample indices
    for idx, (path, label) in enumerate(train_full._samples):
        track = Path(path).stem.split("_")[0]
        tracks[int(label)][track].append(idx)

    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []

    for label in sorted(tracks):
        track_ids = sorted(tracks[label])
        order = rng.permutation(len(track_ids))
        n_val = max(1, round(len(track_ids) * val_fraction))

        for rank, i in enumerate(order):
            target = val_idx if rank < n_val else train_idx
            target.extend(tracks[label][track_ids[i]])

    return sorted(train_idx), sorted(val_idx)


def get_dataloaders(
    batch_size=128,
    num_workers=2,
    img_size=IMG_SIZE,
    val_fraction=VAL_FRACTION,
    seed=SEED,
    download=True,
    train_set=TRAIN_SET,
):
    """Load GTSRB and create training, validation and test loaders.

    Batches are (images, labels): images float32 in [0, 1] with shape
    (B, 3, img_size, img_size), labels int64 in 0..42. Training augmentation is
    applied later, on the GPU (src/augmentation.py).
    """
    train_full, test_dataset = load_gtsrb(img_size=img_size, download=download, train_set=train_set)
    train_idx, val_idx = split_train_val(train_full, val_fraction=val_fraction, seed=seed)

    train_dataset = Subset(train_full, train_idx)
    val_dataset = Subset(train_full, val_idx)

    loader_kwargs = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        # Keep worker processes alive between epochs (re-spawning them is slow on Windows).
        persistent_workers=num_workers > 0,
    )

    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)

    return train_loader, val_loader, test_loader
