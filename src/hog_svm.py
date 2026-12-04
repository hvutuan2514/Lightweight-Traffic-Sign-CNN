"""HOG + linear SVM baseline for GTSRB (classical computer-vision reference).

Uses the same images (48x48), the same train/validation split, and the same
metrics as the deep models, so its results are directly comparable. The helpers
below let the trained SVM be evaluated on the same clean and corrupted image
tensors as the deep models.

Pipeline v2 settings: 6x6-pixel cells (1,764 features per image instead of 900
with 8x8 cells; close to the 1,568-dimensional HOG set provided with GTSRB), and
the primal LinearSVC solver (dual=False), which is much faster than the dual one
when there are more training images than features.
"""

import io
import json
import time

import joblib
import numpy as np
from skimage.color import rgb2gray
from skimage.feature import hog
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.config import (CHECKPOINT_DIR, IMG_SIZE, NUM_CLASSES, PIPELINE_VERSION, RESULTS_DIR, SEED,
                        TRAIN_SET, VAL_FRACTION)
from src.data import load_gtsrb, split_train_val
from src.metrics import compute_metrics, format_metrics, save_metrics

HOG_RUN = "hog_svm"
HOG_PATH = CHECKPOINT_DIR / f"{HOG_RUN}.joblib"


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


def extract_dataset_features(dataset, indices=None):
    """Extract HOG features and labels from a dataset."""

    if indices is None:
        indices = range(len(dataset))

    features = []
    labels = []

    for i in indices:
        image, label = dataset[i]

        features.append(extract_hog(image))
        labels.append(int(label))

    return np.asarray(features), np.asarray(labels)


def hog_features(images):
    """HOG features for a uint8 image tensor (N, 3, H, W), e.g. a corrupted test set.

    img / 255 is exactly what the dataset's ToTensor produces, so the features
    match extract_dataset_features on the same images.
    """
    return np.stack([extract_hog(img.float().div(255)) for img in images])


def build_hog_svm():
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

    start = time.time()
    train_dataset, test_dataset = load_gtsrb(img_size=IMG_SIZE, train_set=TRAIN_SET)
    train_idx, val_idx = split_train_val(train_dataset, val_fraction=VAL_FRACTION, seed=SEED)

    print("Extracting training HOG features...")
    X_train, y_train = extract_dataset_features(train_dataset, train_idx)

    print("Extracting validation HOG features...")
    X_val, y_val = extract_dataset_features(train_dataset, val_idx)

    print("Training HOG + SVM model...")
    model = build_hog_svm()
    model.fit(X_train, y_train)
    train_time = time.time() - start

    info = dict(run=HOG_RUN, model=HOG_RUN, variant=HOG_RUN, augment=False, tag=None, seed=SEED,
                hog_features=int(X_train.shape[1]), parameters=hog_svm_parameters(model),
                train_time_sec=train_time, pipeline_version=PIPELINE_VERSION)

    val_metrics = compute_metrics(y_val, model.predict(X_val), NUM_CLASSES)
    save_metrics(val_metrics, val_path, split="val", **info)
    print("\nValidation Results:")
    print(format_metrics(val_metrics))

    if eval_test:
        print("Extracting test HOG features...")
        X_test, y_test = extract_dataset_features(test_dataset)
        test_metrics = compute_metrics(y_test, model.predict(X_test), NUM_CLASSES)
        save_metrics(test_metrics, test_path, split="test", **info)
        print("\nTest Results:")
        print(format_metrics(test_metrics))

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, HOG_PATH)
    print("\nHOG + SVM training and evaluation complete!")
