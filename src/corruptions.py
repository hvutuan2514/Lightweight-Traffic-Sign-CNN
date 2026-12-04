"""Synthetic corruptions for the robustness benchmark and robustness-aware training.

Six corruption types, each at severity 1 (mild) to 5 (severe). The approach
follows ImageNet-C (Hendrycks & Dietterich, ICLR 2019), but the corruptions are
implemented and calibrated for 48x48 traffic-sign crops:

    fog             patchy light-grey haze that washes out contrast
    rain            slanted semi-transparent streaks on a slightly darker scene
    motion_blur     blur along a random direction (camera or vehicle motion)
    gaussian_noise  additive sensor noise
    brightness      under- or over-exposure (each image is randomly darker or brighter)
    occlusion       a random solid-colour rectangle covering part of the image

Every function takes a float batch (B, C, H, W) in [0, 1] on any device and
returns a new batch in [0, 1].

Randomness
- Benchmark: pass a seeded CPU torch.Generator (see corrupt_images). Random
  numbers are drawn on the CPU and then moved to the device, so the corrupted
  test set is identical for every model and on every machine.
- Training: CorruptionAugment uses the global RNG (seeded by set_seed).
"""

import math
from collections import defaultdict

import torch
import torch.nn.functional as F

CORRUPTIONS = ("fog", "rain", "motion_blur", "gaussian_noise", "brightness", "occlusion")
SEVERITIES = (1, 2, 3, 4, 5)

# Severity parameters, index = severity - 1. Severity 1 is a mild, realistic
# disturbance; severity 5 is heavy but leaves the sign recognisable to a person.
FOG_DENSITY = (0.25, 0.40, 0.55, 0.68, 0.80)           # max share of airlight mixed in
RAIN_DROP_RATE = (0.008, 0.014, 0.020, 0.028, 0.036)   # streak starts per pixel
RAIN_LENGTH = (5, 7, 9, 11, 13)                        # streak length in pixels
RAIN_OPACITY = (0.40, 0.45, 0.50, 0.55, 0.60)
RAIN_DIMMING = (0.95, 0.90, 0.85, 0.80, 0.75)          # overcast scene brightness
MOTION_BLUR_LENGTH = (3, 5, 7, 9, 11)                  # blur kernel length in pixels
NOISE_STD = (0.04, 0.07, 0.10, 0.14, 0.18)
DARKEN_FACTOR = (0.70, 0.55, 0.42, 0.30, 0.20)         # pixel values are multiplied by this
BRIGHTEN_AMOUNT = (0.20, 0.35, 0.50, 0.62, 0.72)       # share of the way to white
OCCLUSION_AREA = (0.05, 0.10, 0.15, 0.20, 0.25)        # share of the image covered


# --------------------------------------------------------------------------- helpers

def _rand(shape, generator, device):
    if generator is None:
        return torch.rand(shape, device=device)
    return torch.rand(shape, generator=generator, device=generator.device).to(device)


def _randn(shape, generator, device):
    if generator is None:
        return torch.randn(shape, device=device)
    return torch.randn(shape, generator=generator, device=generator.device).to(device)


def _smooth_noise(b, h, w, generator, device, grids=(3, 6, 12), weights=(0.5, 0.3, 0.2)):
    """Smooth random field (B, 1, H, W) in [0, 1]: a few octaves of upsampled noise."""
    field = torch.zeros(b, 1, h, w, device=device)
    for size, weight in zip(grids, weights):
        coarse = _rand((b, 1, size, size), generator, device)
        field += weight * F.interpolate(coarse, size=(h, w), mode="bicubic", align_corners=False)
    lo = field.amin(dim=(2, 3), keepdim=True)
    hi = field.amax(dim=(2, 3), keepdim=True)
    return (field - lo) / (hi - lo + 1e-6)


def _line_kernels(length, angles):
    """(B, k, k) kernels, each an anti-aliased line `length` pixels long through the
    centre. `angles` (B,) are in radians from the horizontal (pi/2 = vertical)."""
    k = length if length % 2 else length + 1
    coords = torch.arange(k, dtype=torch.float32, device=angles.device) - k // 2
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    cos = torch.cos(angles).view(-1, 1, 1)
    sin = torch.sin(angles).view(-1, 1, 1)
    along = xx * cos + yy * sin                 # position along the line
    across = (yy * cos - xx * sin).abs()        # distance from the line
    inside = (along.abs() <= length / 2).float()
    return (1 - across).clamp(min=0) * inside


def _filter_each(x, kernels, pad_mode):
    """Filter every image in the batch (all of its channels) with its own 2-D kernel."""
    b, c, h, w = x.shape
    k = kernels.shape[-1]
    weight = kernels.to(x.dtype).repeat_interleave(c, dim=0).unsqueeze(1)    # (B*C, 1, k, k)
    p = k // 2
    padded = F.pad(x.reshape(1, b * c, h, w), (p, p, p, p), mode=pad_mode)
    return F.conv2d(padded, weight, groups=b * c).view(b, c, h, w)


# ----------------------------------------------------------------------- corruptions

def fog(x, severity, generator=None):
    """Atmospheric-scattering style haze: blend towards a light-grey airlight with a
    patchy (spatially smooth) density."""
    b, _, h, w = x.shape
    patches = _smooth_noise(b, h, w, generator, x.device)
    opacity = FOG_DENSITY[severity - 1] * (0.6 + 0.4 * patches)
    airlight = 0.75 + 0.15 * _rand((b, 1, 1, 1), generator, x.device)
    return x * (1 - opacity) + airlight * opacity


def rain(x, severity, generator=None):
    """Bright, semi-transparent streaks tilted up to 20 degrees from vertical (one
    wind direction per image), on a slightly darkened scene."""
    b, _, h, w = x.shape
    s = severity - 1
    drops = (_rand((b, 1, h, w), generator, x.device) < RAIN_DROP_RATE[s]).to(x.dtype)
    tilt = (_rand((b,), generator, x.device) * 2 - 1) * math.radians(20)
    kernels = _line_kernels(RAIN_LENGTH[s], math.pi / 2 + tilt)
    streaks = _filter_each(drops, kernels, pad_mode="constant").clamp(0, 1)
    alpha = RAIN_OPACITY[s] * streaks
    return x * RAIN_DIMMING[s] * (1 - alpha) + 0.85 * alpha


def motion_blur(x, severity, generator=None):
    """Linear motion blur in a random direction."""
    angles = _rand((x.shape[0],), generator, x.device) * math.pi
    kernels = _line_kernels(MOTION_BLUR_LENGTH[severity - 1], angles)
    kernels = kernels / kernels.sum(dim=(1, 2), keepdim=True)
    return _filter_each(x, kernels, pad_mode="replicate")


def gaussian_noise(x, severity, generator=None):
    """Additive zero-mean Gaussian noise (independent per pixel and channel)."""
    return x + NOISE_STD[severity - 1] * _randn(x.shape, generator, x.device)


def brightness(x, severity, generator=None):
    """Exposure change: half of the images (at random) are darkened, half brightened."""
    s = severity - 1
    darker = (_rand((x.shape[0], 1, 1, 1), generator, x.device) < 0.5).to(x.dtype)
    dark = x * DARKEN_FACTOR[s]
    bright = x + (1 - x) * BRIGHTEN_AMOUNT[s]
    return darker * dark + (1 - darker) * bright


def occlusion(x, severity, generator=None):
    """A solid rectangle of random colour, aspect ratio (1:2 to 2:1) and position."""
    b, c, h, w = x.shape
    dev = x.device
    area = OCCLUSION_AREA[severity - 1] * h * w
    aspect = torch.exp((_rand((b,), generator, dev) * 2 - 1) * math.log(2))    # height / width
    oh = (area * aspect).sqrt().round().clamp(1, h)
    ow = (area / aspect).sqrt().round().clamp(1, w)
    top = (_rand((b,), generator, dev) * (h - oh + 1)).floor()
    left = (_rand((b,), generator, dev) * (w - ow + 1)).floor()

    rows = torch.arange(h, device=dev).view(1, h, 1)
    cols = torch.arange(w, device=dev).view(1, 1, w)
    mask = ((rows >= top.view(-1, 1, 1)) & (rows < (top + oh).view(-1, 1, 1))
            & (cols >= left.view(-1, 1, 1)) & (cols < (left + ow).view(-1, 1, 1)))
    mask = mask.unsqueeze(1).to(x.dtype)
    colour = _rand((b, c, 1, 1), generator, dev)
    return x * (1 - mask) + colour * mask


_FUNCTIONS = {
    "fog": fog,
    "rain": rain,
    "motion_blur": motion_blur,
    "gaussian_noise": gaussian_noise,
    "brightness": brightness,
    "occlusion": occlusion,
}


def corrupt(x, name, severity, generator=None):
    """Apply corruption `name` at `severity` (0 = unchanged, 1-5) to a float batch in [0, 1]."""
    if name not in _FUNCTIONS:
        raise ValueError(f"Unknown corruption '{name}'. Choose from {CORRUPTIONS}.")
    if severity == 0:
        return x.clone()
    if severity not in SEVERITIES:
        raise ValueError(f"Severity must be 0-5, got {severity}.")
    return _FUNCTIONS[name](x, severity, generator).clamp(0, 1)


# ------------------------------------------------------------------------- benchmark

def corruption_seed(name, severity, seed):
    """Distinct, fixed seed for every (corruption, severity) pair."""
    return seed * 1000 + CORRUPTIONS.index(name) * 10 + severity


@torch.no_grad()
def corrupt_images(images, name, severity, seed, device=None, batch_size=1024):
    """Corrupted copy of a uint8 image tensor (N, C, H, W).

    The result depends only on (name, severity, seed, batch_size), so every model
    in the benchmark is evaluated on exactly the same corrupted images.
    """
    device = device or images.device
    generator = torch.Generator().manual_seed(corruption_seed(name, severity, seed))
    out = torch.empty_like(images)
    for i in range(0, len(images), batch_size):
        x = images[i:i + batch_size].to(device).float().div_(255)
        y = corrupt(x, name, severity, generator)
        out[i:i + batch_size] = y.mul_(255).round_().to(torch.uint8).cpu()
    return out


# -------------------------------------------------------------------------- training

class CorruptionAugment:
    """Robustness-aware training: corrupt a random share `p` of every batch.

    Each selected image gets one corruption type (uniform over `corruptions`) at a
    severity drawn uniformly from 1..max_severity; the rest of the batch stays
    clean, so the model still sees normal images. Runs on the batch's device (GPU),
    after the batch leaves the DataLoader.
    """

    def __init__(self, p=0.5, corruptions=None, max_severity=5):
        self.p = p
        self.corruptions = tuple(corruptions) if corruptions else CORRUPTIONS
        unknown = set(self.corruptions) - set(CORRUPTIONS)
        if unknown:
            raise ValueError(f"Unknown corruptions {sorted(unknown)}. Choose from {CORRUPTIONS}.")
        if max_severity not in SEVERITIES:
            raise ValueError(f"max_severity must be 1-5, got {max_severity}.")
        self.max_severity = max_severity

    @torch.no_grad()
    def __call__(self, x):
        chosen = (torch.rand(x.size(0), device=x.device) < self.p).nonzero(as_tuple=True)[0]
        if chosen.numel() == 0:
            return x
        kinds = torch.randint(len(self.corruptions), (chosen.numel(),)).tolist()
        severities = torch.randint(1, self.max_severity + 1, (chosen.numel(),)).tolist()

        groups = defaultdict(list)
        for i, kind, severity in zip(chosen.tolist(), kinds, severities):
            groups[(kind, severity)].append(i)

        out = x.clone()
        for (kind, severity), members in groups.items():
            idx = torch.tensor(members, device=x.device)
            out[idx] = corrupt(x[idx], self.corruptions[kind], severity)
        return out

    def __repr__(self):
        return (f"CorruptionAugment(p={self.p}, corruptions={list(self.corruptions)}, "
                f"max_severity={self.max_severity})")
