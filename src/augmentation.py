"""Training-time augmentation applied to whole batches on the GPU.

GeometricAugment  random affine warp of every image (rotation, scale, translation,
                  shear). It simulates the viewpoint and framing changes between
                  GTSRB crops; the published GTSRB results (Ciresan et al. 2012,
                  Sermanet & LeCun 2011) use the same kind of jitter.
build_augment     the augmentation of one run, from its TrainConfig: geometric
                  augmentation, then (robustness-aware training) corruption
                  augmentation.

Both run after the batch leaves the DataLoader, so validation and test images are
never augmented, and the clean / corrupted test sets of the benchmark are untouched.
"""

import math

import torch
import torch.nn.functional as F

from src.corruptions import CorruptionAugment


class GeometricAugment:
    """Random affine transform of every image in a float batch (B, C, H, W).

    rotation  max rotation in degrees (uniform in [-rotation, rotation])
    scale     max relative zoom (uniform in [1 - scale, 1 + scale])
    translate max shift as a share of the image size (per axis)
    shear     max horizontal shear in degrees

    Pixels that come from outside the image repeat the border, as in a real crop
    with slightly different framing. No flips: several GTSRB classes are mirror
    images of each other (keep left / keep right, curve left / curve right).
    """

    def __init__(self, rotation=15.0, scale=0.10, translate=0.10, shear=5.0):
        self.rotation, self.scale, self.translate, self.shear = rotation, scale, translate, shear

    @torch.no_grad()
    def __call__(self, x):
        b, dev = x.shape[0], x.device

        def uniform(limit):
            return (torch.rand(b, device=dev) * 2 - 1) * limit

        angle = uniform(math.radians(self.rotation))
        zoom = 1 + uniform(self.scale)
        shear = uniform(math.radians(self.shear))
        tx, ty = uniform(2 * self.translate), uniform(2 * self.translate)   # grid spans [-1, 1]

        # theta maps output coordinates to input coordinates; dividing by `zoom`
        # samples a smaller area, so zoom > 1 enlarges the sign.
        cos, sin, tan = torch.cos(angle), torch.sin(angle), torch.tan(shear)
        theta = torch.zeros(b, 2, 3, device=dev)
        theta[:, 0, 0] = cos / zoom
        theta[:, 0, 1] = (-sin + cos * tan) / zoom
        theta[:, 1, 0] = sin / zoom
        theta[:, 1, 1] = (cos + sin * tan) / zoom
        theta[:, 0, 2] = tx
        theta[:, 1, 2] = ty

        grid = F.affine_grid(theta, list(x.shape), align_corners=False)
        out = F.grid_sample(x.float(), grid, mode="bilinear", padding_mode="border", align_corners=False)
        return out.to(x.dtype).clamp_(0, 1)

    def __repr__(self):
        return (f"GeometricAugment(rotation={self.rotation}, scale={self.scale}, "
                f"translate={self.translate}, shear={self.shear})")


class Compose:
    """Apply several batch augmentations in order."""

    def __init__(self, *steps):
        self.steps = [s for s in steps if s is not None]

    def __call__(self, x):
        for step in self.steps:
            x = step(x)
        return x

    def __repr__(self):
        return " + ".join(map(repr, self.steps))


def build_augment(cfg):
    """The training augmentation described by a TrainConfig, or None for none."""
    geometric = (GeometricAugment(cfg.geo_rotation, cfg.geo_scale, cfg.geo_translate, cfg.geo_shear)
                 if cfg.geo_augment else None)
    corruption = (CorruptionAugment(cfg.aug_prob, cfg.aug_corruptions, cfg.aug_max_severity)
                  if cfg.augment else None)
    steps = Compose(geometric, corruption)
    return steps if steps.steps else None
