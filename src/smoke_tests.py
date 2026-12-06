"""Fast checks that the models and every pipeline stage work (about a minute; no
trained models needed). Run them from 00_setup_and_checks.ipynb:

    from src.smoke_tests import run_all
    run_all()

Training checks use random data, so their numbers are meaningless. The
data-split check also runs if GTSRB has already been downloaded to data/.
"""

import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import DATA_DIR, IMG_SIZE, NUM_CLASSES, TrainConfig, get_device
from src.corruptions import CORRUPTIONS, SEVERITIES, CorruptionAugment, corrupt, corrupt_images
from src.evaluation import TorchPredictor, predict, predict_images
from src.metrics import compute_metrics
from src.models import MODEL_NAMES, STN, build_model, count_parameters
from src.training import fit, load_checkpoint, set_seed


def check_models():
    x = torch.rand(4, 3, IMG_SIZE, IMG_SIZE)
    for name in MODEL_NAMES:
        model = build_model(name, pretrained=False)
        out = model(x)
        assert out.shape == (4, NUM_CLASSES), (name, out.shape)
        nn.functional.cross_entropy(out, torch.zeros(4, dtype=torch.long)).backward()
        print(f"  {name:<18} output {tuple(out.shape)}  parameters {count_parameters(model):>10,}")


def check_stn():
    stn = STN(in_channels=3, img_size=IMG_SIZE)
    x = torch.rand(4, 3, IMG_SIZE, IMG_SIZE)
    y, theta = stn(x, return_theta=True)

    identity = torch.tensor([[1., 0., 0.], [0., 1., 0.]]).expand(4, 2, 3)
    assert torch.allclose(theta, identity), "theta should start as the identity transform"
    assert (y - x).abs().max() < 1e-5, "identity STN should return its input"

    y.square().mean().backward()
    assert stn.fc_loc[2].bias.grad is not None and stn.fc_loc[2].bias.grad.abs().sum() > 0
    print(f"  STN: identity at init, gradients reach the localization net "
          f"({count_parameters(stn):,} parameters)")


def check_resnet_freezing():
    model = build_model("resnet18", pretrained=False)
    model.freeze_backbone()
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all(n.startswith("backbone.fc") for n in trainable), trainable
    model.train()
    assert not model.backbone.bn1.training, "frozen backbone BatchNorm should stay in eval mode"
    model.unfreeze_all()
    model.train()
    assert model.backbone.bn1.training and all(p.requires_grad for p in model.parameters())
    print("  ResNet-18: head-only phase freezes the backbone (and its BatchNorm stats)")


def check_metrics():
    y = np.array([0, 1, 2, 2])
    m = compute_metrics(y, y, num_classes=NUM_CLASSES)
    assert m["accuracy"] == 1.0 and len(m["confusion_matrix"]) == NUM_CLASSES
    m = compute_metrics(y, np.array([0, 1, 2, 1]), num_classes=3)
    assert m["accuracy"] == 0.75 and m["confusion_matrix"][2] == [0, 1, 1]
    print("  metrics: accuracy / macro scores / confusion matrix")


def check_corruptions():
    x = torch.rand(32, 3, IMG_SIZE, IMG_SIZE, generator=torch.Generator().manual_seed(0))
    for name in CORRUPTIONS:
        changes = []
        for severity in SEVERITIES:
            a = corrupt(x, name, severity, torch.Generator().manual_seed(1))
            b = corrupt(x, name, severity, torch.Generator().manual_seed(1))
            assert a.shape == x.shape and a.dtype == x.dtype, name
            assert a.min() >= 0 and a.max() <= 1, f"{name} leaves [0, 1]"
            assert torch.equal(a, b), f"{name} is not deterministic with a seeded generator"
            changes.append((a - x).abs().mean().item())
        assert changes[-1] > changes[0] > 0, f"{name}: severity 5 should change more than severity 1"
        assert torch.equal(corrupt(x, name, 0), x)
    images = (x[:8] * 255).round().to(torch.uint8)
    c1 = corrupt_images(images, "fog", 3, seed=42)
    c2 = corrupt_images(images, "fog", 3, seed=42)
    assert c1.dtype == torch.uint8 and torch.equal(c1, c2), "corrupted test sets must be identical"
    print(f"  corruptions: {len(CORRUPTIONS)} types x {len(SEVERITIES)} severities, in range, "
          f"deterministic, stronger at higher severity")


def check_augmentation():
    x = torch.rand(64, 3, IMG_SIZE, IMG_SIZE)
    assert torch.equal(CorruptionAugment(p=0.0)(x), x)
    out = CorruptionAugment(p=1.0)(x)
    changed = (out - x).abs().flatten(1).amax(1) > 0
    assert out.shape == x.shape and changed.float().mean() > 0.9
    out = CorruptionAugment(p=1.0, corruptions=["occlusion"], max_severity=2)(x)
    assert out.min() >= 0 and out.max() <= 1
    print("  robustness-aware augmentation: p=0 keeps the batch, p=1 corrupts it")


def check_geometric_augmentation():
    from src.augmentation import GeometricAugment, build_augment

    x = torch.rand(64, 3, IMG_SIZE, IMG_SIZE)
    identity = GeometricAugment(rotation=0, scale=0, translate=0, shear=0)(x)
    assert (identity - x).abs().max() < 1e-4, "a zero-strength affine warp should return its input"
    out = GeometricAugment()(x)
    assert out.shape == x.shape and out.min() >= 0 and out.max() <= 1
    assert ((out - x).abs().flatten(1).amax(1) > 0.01).float().mean() > 0.9, "most images should change"

    cfg = TrainConfig()
    assert build_augment(replace(cfg, geo_augment=False)) is None
    both = build_augment(replace(cfg, augment=True))
    assert len(both.steps) == 2 and both(x).shape == x.shape
    print(f"  geometric augmentation: identity at zero strength, in range; robust runs add corruptions ({both})")


def check_training_pipeline():
    """Two epochs on random data (once with corruption augmentation): fit,
    checkpoint, reload. The numbers are meaningless."""
    set_seed(0)
    cfg = replace(TrainConfig(), epochs=2, batch_size=32, num_workers=0)
    g = torch.Generator().manual_seed(0)

    def loader(n, shuffle):
        x = torch.rand(n, 3, IMG_SIZE, IMG_SIZE, generator=g)
        y = torch.randint(0, NUM_CLASSES, (n,), generator=g)
        return DataLoader(TensorDataset(x, y), batch_size=cfg.batch_size, shuffle=shuffle)

    train_loader, val_loader = loader(96, True), loader(64, False)
    device = torch.device("cpu")

    with tempfile.TemporaryDirectory() as tmp:
        model = build_model("cnn_stn_attention")
        history = fit(model, train_loader, val_loader, cfg, run_name="smoke", model_name="cnn_stn_attention",
                      device=device, checkpoint_dir=tmp, results_dir=tmp)
        assert history["epochs_run"] == 2 and (Path(tmp) / "smoke_history.json").exists()

        reloaded, ckpt, reloaded_cfg = load_checkpoint("smoke", device, checkpoint_dir=tmp)
        assert reloaded_cfg == cfg and ckpt["epoch"] == history["best_epoch"]
        assert np.array_equal(predict(model, val_loader, device)[0],
                              predict(reloaded, val_loader, device)[0])

        from src.augmentation import build_augment

        aug_cfg = replace(cfg, augment=True, aug_prob=1.0, aug_corruptions=("fog", "occlusion"))
        aug_model = build_model("basic_cnn")
        fit(aug_model, train_loader, val_loader, aug_cfg, run_name="smoke_aug", model_name="basic_cnn",
            device=device, checkpoint_dir=tmp, results_dir=tmp, augment=build_augment(aug_cfg))
        _, _, aug_reloaded_cfg = load_checkpoint("smoke_aug", device, checkpoint_dir=tmp)
        assert aug_reloaded_cfg.augment and aug_reloaded_cfg.aug_corruptions == ("fog", "occlusion")
    print("  pipeline: fit -> checkpoint -> reload gives identical predictions "
          "(also with geometric + corruption augmentation)")


def check_benchmark():
    """Robustness benchmark on 64 random images with an untrained model: resume and summary."""
    from src.robustness import corruption_curves, run_benchmark, summarize

    device = get_device()
    g = torch.Generator().manual_seed(0)
    data = {"images": torch.randint(0, 256, (64, 3, IMG_SIZE, IMG_SIZE), dtype=torch.uint8, generator=g),
            "labels": torch.randint(0, NUM_CLASSES, (64,), generator=g)}
    model = build_model("basic_cnn").to(device).eval()
    preds = predict_images(model, data["images"], device, batch_size=16)
    assert preds.shape == (64,)

    predictors = {"basic_cnn": TorchPredictor(model, device), "other": TorchPredictor(model, device)}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "robustness.json"
        records = run_benchmark(predictors, data, corruptions=("fog", "rain"), severities=(1, 5),
                                path=path, device=device)
        assert len(records) == 2 * (1 + 2 * 2)
        again = run_benchmark(predictors, data, corruptions=("fog", "rain"), severities=(1, 5),
                              path=path, device=device)
        assert len(again) == len(records), "finished settings should be skipped on re-run"
        rows = summarize(records, corruptions=("fog", "rain"), severities=(1, 5))
        assert len(rows) == 2 and abs(rows[0]["mce"] - 1.0) < 1e-9, "reference model has mCE 1"
        curves = corruption_curves(records, "other", corruptions=("fog", "rain"), severities=(1, 5))
        assert len(curves["fog"]) == 3
    print("  robustness benchmark: identical inputs for all models, resumable, summary metrics")


def check_efficiency():
    from src.efficiency import count_flops, measure_latency, model_size_mb, profile_model

    model = build_model("basic_cnn")
    assert count_flops(model) > 0 and model_size_mb(model) > 0
    timing = measure_latency(model, torch.device("cpu"), batch_size=2, warmup=1, iters=2, num_threads=1)
    assert timing["ms_per_image"] > 0
    row = profile_model("cnn_stn_attention", warmup=1, iters=2)
    assert row["parameters"] > 0 and row["mflops"] > 0 and row["cpu_latency_ms"] > 0
    print(f"  efficiency: parameters, size, FLOPs, latency "
          f"(cnn_stn_attention {row['mflops']:.1f} MFLOPs)")


def check_hog_svm():
    from src.hog_svm import HOG_DESCRIPTOR, HOG_FEATURES, build_hog_svm, extract_hog, fit_hog_svm, hog_features

    images = torch.randint(0, 256, (3, 3, IMG_SIZE, IMG_SIZE), dtype=torch.uint8)
    features = hog_features(images)
    assert features.shape == (3, HOG_FEATURES) == (3, 1568), features.shape
    assert np.allclose(features[0], extract_hog(images[0].float() / 255), atol=1e-6)
    assert np.isfinite(features).all() and features.min() >= 0
    # Signed orientations (HOG_02): a dark-to-bright edge and a bright-to-dark edge land
    # in opposite bins, while unsigned HOG would give identical features.
    edge = torch.full((1, 3, IMG_SIZE, IMG_SIZE), 0.2)
    edge[..., IMG_SIZE // 2:] = 0.8
    assert not np.allclose(hog_features((edge * 255).byte()), hog_features(((1 - edge) * 255).byte()))
    print(f"  HOG features ({HOG_DESCRIPTOR}): {features.shape[1]} per image, signed orientations")

    # The L-BFGS solver must give the same model as sklearn's LinearSVC (liblinear).
    # Overlapping, imbalanced synthetic classes, so the hinge loss and class weights matter.
    rng = np.random.default_rng(0)
    counts = [300, 150, 80, 40]
    centers = rng.normal(0, 1.0, (len(counts), 20))
    X = np.concatenate([c + rng.normal(size=(n, 20)) for c, n in zip(centers, counts)]).astype(np.float32)
    y = np.repeat(np.arange(len(counts)), counts)
    ours = fit_hog_svm(X, y, device=torch.device("cpu"), verbose=False)
    reference = build_hog_svm().fit(X, y)
    agreement = (ours.predict(X) == reference.predict(X)).mean()
    coef_diff = (np.abs(ours[-1].coef_ - reference[-1].coef_).max()
                 / np.abs(reference[-1].coef_).max())
    assert agreement >= 0.99 and coef_diff < 0.01, (agreement, coef_diff)
    print(f"  HOG + SVM solver: L-BFGS matches sklearn LinearSVC "
          f"({agreement:.1%} same predictions, max weight difference {coef_diff:.1e})")


def check_data_split():
    from src.config import TRAIN_SET
    from src.data import FULL_TRAIN_SIZE, load_gtsrb, split_train_val

    train_dir = "Final_Training" if TRAIN_SET == "full" else "Training"
    if not (DATA_DIR / "gtsrb" / "GTSRB" / train_dir).is_dir():
        print("  data split: skipped (GTSRB not downloaded yet)")
        return

    train_full, _ = load_gtsrb(download=False)
    if TRAIN_SET == "full":
        assert len(train_full) == FULL_TRAIN_SIZE, len(train_full)
    train_idx, val_idx = split_train_val(train_full)

    def groups(indices):
        return {(train_full._samples[i][1], Path(train_full._samples[i][0]).stem.split("_")[0])
                for i in indices}

    assert not set(train_idx) & set(val_idx)
    assert len(train_idx) + len(val_idx) == len(train_full)
    assert not groups(train_idx) & groups(val_idx), "a track appears in both train and validation"
    assert {c for c, _ in groups(val_idx)} == set(range(NUM_CLASSES))
    assert split_train_val(train_full) == (train_idx, val_idx), "split must be reproducible"
    print(f"  data split ({TRAIN_SET} training set): train {len(train_idx)} / val {len(val_idx)}, "
          f"no shared tracks, all classes in validation, reproducible")


CHECKS = (check_models, check_stn, check_resnet_freezing, check_metrics, check_corruptions,
          check_augmentation, check_geometric_augmentation, check_training_pipeline,
          check_benchmark, check_efficiency,
          check_hog_svm, check_data_split)


def run_all():
    for check in CHECKS:
        print(check.__name__)
        check()
    print("\nAll smoke tests passed.")
