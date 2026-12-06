"""Model size and speed: parameter count, file size, FLOPs and inference time.

Every model is measured on the same hardware with the same 48x48 input and the
same protocol (warm-up, then the median of repeated timed runs):

    gpu_latency_ms        one image at a time on the GPU (batch 1)
    gpu_throughput        images per second on the GPU at batch 256
    cpu_latency_ms        one image at a time on ONE CPU thread - a rough proxy
                          for a low-power in-vehicle processor
    preprocessing_ms      decode + resize + to-tensor for one image (same for all models)

FLOPs come from torch.utils.flop_counter and cover convolutions, linear layers
and matrix multiplies (the bulk of the work). Element-wise operations, the STN's
grid sampling and ResNet-18's input resize are not counted.
"""

import copy
import io
import json
import os
import platform
import time

import numpy as np
import torch
from PIL import Image
from torch.utils.flop_counter import FlopCounterMode

from src.config import IMG_SIZE, RESULTS_DIR
from src.data import build_transform
from src.models import build_model, count_parameters

EFFICIENCY_PATH = RESULTS_DIR / "efficiency.json"


def model_size_mb(model):
    """Size of the saved float32 weights (state_dict) in MiB."""
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return buffer.getbuffer().nbytes / 2**20


@torch.no_grad()
def count_flops(model, img_size=IMG_SIZE, in_channels=3):
    """FLOPs for one image (1 multiply-add = 2 FLOPs)."""
    model = copy.deepcopy(model).cpu().eval()
    x = torch.zeros(1, in_channels, img_size, img_size)
    with FlopCounterMode(display=False) as counter:
        model(x)
    return int(counter.get_total_flops())


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def measure_latency(model, device, batch_size=1, img_size=IMG_SIZE, warmup=20, iters=100,
                    num_threads=None):
    """Median wall-clock time of a forward pass (inputs already on `device`)."""
    model = model.to(device).eval()
    x = torch.rand(batch_size, 3, img_size, img_size, device=device)
    old_threads = torch.get_num_threads()
    if num_threads is not None and device.type == "cpu":
        torch.set_num_threads(num_threads)
    try:
        for _ in range(warmup):
            model(x)
        _sync(device)
        times = []
        for _ in range(iters):
            start = time.perf_counter()
            model(x)
            _sync(device)
            times.append(time.perf_counter() - start)
    finally:
        torch.set_num_threads(old_threads)

    median = float(np.median(times))
    return {"batch_size": batch_size, "median_ms": median * 1e3,
            "p90_ms": float(np.percentile(times, 90)) * 1e3,
            "ms_per_image": median * 1e3 / batch_size, "images_per_sec": batch_size / median}


def profile_model(name, model=None, img_size=IMG_SIZE, gpu_batch=256, cpu_threads=1,
                  warmup=20, iters=100):
    """Size and speed of one architecture. Weights don't affect speed, so an
    untrained model is fine."""
    model = model if model is not None else build_model(name, img_size=img_size, pretrained=False)
    model = model.eval()
    row = {"model": name,
           "parameters": count_parameters(model),
           "size_mb": model_size_mb(model),
           "mflops": count_flops(model, img_size) / 1e6}

    if torch.cuda.is_available():
        gpu, gpu_model = torch.device("cuda"), copy.deepcopy(model)
        row["gpu_latency_ms"] = measure_latency(gpu_model, gpu, 1, img_size, warmup, iters)["median_ms"]
        row["gpu_throughput"] = measure_latency(gpu_model, gpu, gpu_batch, img_size, warmup,
                                                max(iters // 4, 1))["images_per_sec"]
        del gpu_model
        torch.cuda.empty_cache()
    else:
        row["gpu_latency_ms"] = row["gpu_throughput"] = None

    cpu_model = copy.deepcopy(model).cpu()
    row["cpu_latency_ms"] = measure_latency(cpu_model, torch.device("cpu"), 1, img_size, warmup,
                                            iters, num_threads=cpu_threads)["median_ms"]
    return row


def profile_hog_svm(pipeline, images, n=200, batch=256):
    """Same measurements for HOG + SVM (CPU only, one thread). `images` is a uint8
    tensor (N, 3, H, W); timings include HOG feature extraction."""
    from threadpoolctl import threadpool_limits

    from src.hog_svm import extract_hog, hog_features, hog_svm_parameters, hog_svm_size_mb

    torch_threads = torch.get_num_threads()
    torch.set_num_threads(1)          # the HOG features are computed with torch
    try:
        with threadpool_limits(limits=1):
            times = []
            for img in images[:n]:
                start = time.perf_counter()
                pipeline.predict(extract_hog(img.float().div(255))[None])
                times.append(time.perf_counter() - start)
            start = time.perf_counter()
            pipeline.predict(hog_features(images[:batch]))
            batch_time = time.perf_counter() - start
    finally:
        torch.set_num_threads(torch_threads)

    return {"model": "hog_svm",
            "parameters": hog_svm_parameters(pipeline),
            "size_mb": hog_svm_size_mb(pipeline),
            "mflops": None,
            "gpu_latency_ms": None,
            "gpu_throughput": None,
            "cpu_latency_ms": float(np.median(times)) * 1e3,
            "cpu_throughput_1thread": min(batch, len(images)) / batch_time}


def measure_preprocessing_ms(paths, img_size=IMG_SIZE, n=200):
    """Median time to load one image file, resize it and convert it to a tensor."""
    transform = build_transform(img_size)
    times = []
    for path in list(paths)[:n]:
        start = time.perf_counter()
        with Image.open(path) as image:
            transform(image.convert("RGB"))
        times.append(time.perf_counter() - start)
    return float(np.median(times)) * 1e3


def hardware_info():
    cpu = platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo") as f:
            cpu = next(line.split(":", 1)[1].strip() for line in f if line.startswith("model name"))
    except (OSError, StopIteration):
        pass
    return {"gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
            "cpu": cpu,
            "cpu_count": os.cpu_count(),
            "torch": torch.__version__,
            "python": platform.python_version()}


def save_efficiency(rows, extra=None, path=EFFICIENCY_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"hardware": hardware_info(), **(extra or {}), "models": rows}, indent=2))


def load_efficiency(path=EFFICIENCY_PATH):
    """model name -> efficiency row (empty if 02_efficiency.ipynb hasn't been run)."""
    if not path.exists():
        return {}
    return {row["model"]: row for row in json.loads(path.read_text())["models"]}
