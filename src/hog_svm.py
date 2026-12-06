"""HOG + linear SVM baseline for GTSRB (classical computer-vision reference).

Uses the same images (48x48), the same train/validation split, and the same
metrics as the deep models, so its results are directly comparable. The helpers
below let the trained SVM be evaluated on the same clean and corrupted image
tensors as the deep models.

Pipeline v2 settings: 6x6-pixel cells (1,764 features per image instead of 900
with 8x8 cells; close to the 1,568-dimensional HOG set provided with GTSRB).

Training: the model is sklearn's LinearSVC (L2 penalty, squared hinge loss, C=1,
balanced class weights, one-vs-rest), but its weights are found by
fit_linear_svm_torch, which minimises the same objective as liblinear's primal
solver for all 43 classes at once with L-BFGS on the GPU. liblinear solves the 43
problems one after another on a single CPU core, which on Colab took over 80
minutes at v2's data size and got the runtime disconnected; the GPU solver takes
seconds. The learned weights are written into a normal LinearSVC, so the saved
pipeline, prediction and everything downstream are plain sklearn.

HOG features are cached under OUTPUT_DIR/cache, so a disconnect does not cost the
feature extraction again.
"""

import io
import json
import time

import joblib
import numpy as np
import torch
from skimage.color import rgb2gray
from skimage.feature import hog
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_class_weight

from src.config import (CHECKPOINT_DIR, IMG_SIZE, NUM_CLASSES, OUTPUT_DIR, PIPELINE_VERSION, RESULTS_DIR,
                        SEED, TRAIN_SET, VAL_FRACTION, get_device)
from src.data import load_gtsrb, split_train_val
from src.metrics import compute_metrics, format_metrics, save_metrics

HOG_RUN = "hog_svm"
HOG_PATH = CHECKPOINT_DIR / f"{HOG_RUN}.joblib"
FEATURE_CACHE_DIR = OUTPUT_DIR / "cache"


def extract_hog(image_tensor):
    """Extract HOG features from an RGB image tensor (3, H, W) in [0, 1]."""

    image = image_tensor.permute(1, 2, 0).numpy()
    gray = rgb2gray(image)

    features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(6, 6),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True
    )

    return features


def extract_dataset_features(dataset, indices=None, progress_every=5000):
    """Extract HOG features (float32) and labels from a dataset."""

    if indices is None:
        indices = range(len(dataset))

    features = []
    labels = []

    for n, i in enumerate(indices, 1):
        image, label = dataset[i]

        features.append(extract_hog(image))
        labels.append(int(label))
        if progress_every and n % progress_every == 0:
            print(f"  {n:,} / {len(indices):,} images")

    return np.asarray(features, dtype=np.float32), np.asarray(labels)


def cached_features(name, dataset, indices=None):
    """extract_dataset_features, saved to / loaded from FEATURE_CACHE_DIR.

    Returns (X, y, seconds), where seconds is the time the extraction took when it
    actually ran, so the reported training time is the same with or without the cache.
    """
    indices = np.arange(len(dataset)) if indices is None else np.asarray(indices)
    path = FEATURE_CACHE_DIR / f"hog_{name}_v{PIPELINE_VERSION}.npz"
    if path.exists():
        cache = np.load(path)
        if np.array_equal(cache["indices"], indices):
            print(f"  loaded from cache ({path.name})")
            return cache["X"], cache["y"], float(cache["seconds"])
        print(f"  cache {path.name} is for a different split - extracting again")

    start = time.time()
    X, y = extract_dataset_features(dataset, indices)
    seconds = time.time() - start
    FEATURE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + "_tmp.npz")   # write then rename, so a disconnect can't leave half a file
    np.savez(tmp, X=X, y=y, indices=indices, seconds=seconds)
    tmp.replace(path)
    return X, y, seconds


def hog_features(images):
    """HOG features for a uint8 image tensor (N, 3, H, W), e.g. a corrupted test set.

    img / 255 is exactly what the dataset's ToTensor produces, so the features
    match extract_dataset_features on the same images.
    """
    return np.stack([extract_hog(img.float().div(255)) for img in images])


def build_hog_svm():
    """The (unfitted) model. build_hog_svm().fit(X, y) trains it with liblinear on the
    CPU; train_hog_svm uses fit_hog_svm instead, which gives the same model much faster."""
    return make_pipeline(
        StandardScaler(),
        LinearSVC(
            C=1.0,
            dual=False,
            class_weight="balanced",
            random_state=SEED,
            max_iter=10000
        )
    )


def fit_linear_svm_torch(X, y, C=1.0, class_weight="balanced", tol=1e-6, max_iter=3000,
                         device=None, verbose=True):
    """One-vs-rest linear SVM weights with the same objective as sklearn's
    LinearSVC(penalty="l2", loss="squared_hinge", dual=False, intercept_scaling=1),
    found with full-batch L-BFGS in float64 on `device` (the GPU if there is one).

    For each class k, with t_ik = +1 if y_i == k and -1 otherwise, liblinear minimises

        0.5 * (||w_k||^2 + b_k^2) + sum_i c_ik * max(0, 1 - t_ik * (w_k . x_i + b_k))^2

    The bias b_k is penalised like a weight because liblinear implements it as a
    weight on a constant feature of 1. c_ik = C * class_weight[k] for class k's own
    images and plain C for all other images, which is how liblinear applies class
    weights in one-vs-rest. The per-class problems are independent, so their sum is
    minimised in one go.

    Stops when the gradient norm is below tol times its starting value.
    Returns (coef (K, D), intercept (K,), classes, iterations).
    """
    device = device or get_device()
    if device.type == "mps":   # MPS has no float64
        device = torch.device("cpu")
    classes = np.unique(y)
    weights = (compute_class_weight(class_weight, classes=classes, y=y) if class_weight is not None
               else np.ones(len(classes)))

    f64 = dict(dtype=torch.float64, device=device)
    Xt = torch.as_tensor(X, **f64)
    own = torch.nn.functional.one_hot(torch.as_tensor(np.searchsorted(classes, y), device=device),
                                      len(classes)).bool()
    target = own.to(torch.float64) * 2 - 1
    cost = torch.where(own, torch.as_tensor(C * weights, **f64), torch.tensor(float(C), **f64))

    W = torch.zeros(len(classes), X.shape[1], **f64, requires_grad=True)
    b = torch.zeros(len(classes), **f64, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=50, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        hinge = (1 - target * (Xt @ W.T + b)).clamp_min(0)
        loss = 0.5 * (W.square().sum() + b.square().sum()) + (cost * hinge.square()).sum()
        loss.backward()
        return loss

    def grad_norm():
        return torch.cat([W.grad.flatten(), b.grad]).norm().item()

    loss = closure().item()
    g0 = grad_norm()
    iterations = 0
    while iterations < max_iter:
        opt.step(closure)
        iterations = opt.state[W]["n_iter"]
        previous, loss = loss, closure().item()   # re-evaluate so loss and gradient are at the current weights
        g = grad_norm()
        if verbose:
            print(f"  L-BFGS iteration {iterations:4d}: objective {loss:.6g}, gradient {g / g0:.1e} x start")
        if g <= tol * g0 or previous - loss <= 1e-12 * abs(previous):
            break

    return W.detach().cpu().numpy(), b.detach().cpu().numpy(), classes, iterations


def fit_hog_svm(X, y, device=None, verbose=True):
    """Fit build_hog_svm() with the weights from fit_linear_svm_torch.

    Returns a fitted sklearn Pipeline (StandardScaler + LinearSVC), equivalent to
    build_hog_svm().fit(X, y), so saving, predict and the efficiency/robustness
    code work unchanged.
    """
    pipeline = build_hog_svm()
    scaler, svm = pipeline[0], pipeline[-1]
    X_scaled = scaler.fit_transform(X)
    svm.coef_, svm.intercept_, svm.classes_, svm.n_iter_ = fit_linear_svm_torch(
        X_scaled, y, C=svm.C, class_weight=svm.class_weight, device=device, verbose=verbose)
    svm.n_features_in_ = X.shape[1]
    return pipeline


def hog_svm_parameters(pipeline):
    """Learned numbers: scaler mean/scale plus SVM weights and biases."""
    scaler, svm = pipeline[0], pipeline[-1]
    return int(scaler.mean_.size + scaler.scale_.size + svm.coef_.size + svm.intercept_.size)


def hog_svm_size_mb(pipeline):
    buffer = io.BytesIO()
    joblib.dump(pipeline, buffer)
    return buffer.getbuffer().nbytes / 2**20


def load_hog_svm(path=HOG_PATH):
    return joblib.load(path)


class HogSvmPredictor:
    """Callable wrapper: uint8 images -> predicted labels."""

    def __init__(self, pipeline):
        self.pipeline = pipeline

    def __call__(self, images):
        return self.pipeline.predict(hog_features(images))


def train_hog_svm(eval_test=True, force=False):
    """Train on the training split, evaluate on validation (and test), and save
    checkpoints/hog_svm.joblib plus results/hog_svm_<split>_metrics.json.

    Skips training if a finished model is already saved, unless force=True.
    """
    val_path = RESULTS_DIR / f"{HOG_RUN}_val_metrics.json"
    test_path = RESULTS_DIR / f"{HOG_RUN}_test_metrics.json"
    current = val_path.exists() and json.loads(val_path.read_text()).get("pipeline_version", 1) == PIPELINE_VERSION
    if val_path.exists() and not current:
        print(f"[{HOG_RUN}] saved result is from an older pipeline version - retraining")
    elif not force and HOG_PATH.exists() and val_path.exists() and (test_path.exists() or not eval_test):
        print(f"[{HOG_RUN}] already trained - skipping (force=True retrains)")
        return

    train_dataset, test_dataset = load_gtsrb(img_size=IMG_SIZE, train_set=TRAIN_SET)
    train_idx, val_idx = split_train_val(train_dataset, val_fraction=VAL_FRACTION, seed=SEED)

    # Training time = train + validation feature extraction + SVM fit, as in v1 (the
    # extraction time is stored in the cache, so it counts even when loaded from there).
    print("Extracting training HOG features...")
    X_train, y_train, train_extract_sec = cached_features("train", train_dataset, train_idx)

    print("Extracting validation HOG features...")
    X_val, y_val, val_extract_sec = cached_features("val", train_dataset, val_idx)

    device = get_device()
    print(f"Training HOG + SVM model ({len(y_train):,} images x {X_train.shape[1]:,} features, "
          f"L-BFGS on {device})...")
    start = time.time()
    model = fit_hog_svm(X_train, y_train, device=device)
    fit_sec = time.time() - start
    print(f"  SVM fit took {fit_sec:.0f} s")
    train_time = train_extract_sec + val_extract_sec + fit_sec

    info = dict(run=HOG_RUN, model=HOG_RUN, variant=HOG_RUN, augment=False, tag=None, seed=SEED,
                hog_features=int(X_train.shape[1]), parameters=hog_svm_parameters(model),
                train_time_sec=train_time, svm_fit_sec=fit_sec, solver=f"lbfgs_torch_{device.type}",
                pipeline_version=PIPELINE_VERSION)

    val_metrics = compute_metrics(y_val, model.predict(X_val), NUM_CLASSES)
    save_metrics(val_metrics, val_path, split="val", **info)
    print("\nValidation Results:")
    print(format_metrics(val_metrics))

    if eval_test:
        print("Extracting test HOG features...")
        X_test, y_test, _ = cached_features("test", test_dataset)
        test_metrics = compute_metrics(y_test, model.predict(X_test), NUM_CLASSES)
        save_metrics(test_metrics, test_path, split="test", **info)
        print("\nTest Results:")
        print(format_metrics(test_metrics))

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, HOG_PATH)
    print("\nHOG + SVM training and evaluation complete!")
