"""Training and loading runs from the notebooks.

train_model() replaces the old scripts/train.py: it trains one model with the
shared TrainConfig, saves the best checkpoint, the training history, the
validation (and test) metrics and the figures, and skips runs that are already
finished, so a notebook can simply be re-run after a Colab disconnect.

Outputs of a run <run> (see src/runs.py for the naming):
    checkpoints/<run>.pt              best weights (by validation macro-F1)
    results/<run>_history.json        per-epoch loss / accuracy / macro-F1
    results/<run>_val_metrics.json    validation metrics + run metadata
    results/<run>_test_metrics.json   test metrics (eval_test=True)
    figures/<run>_history.png         training curves
    figures/<run>_stn.png             inputs vs. STN outputs (STN models only)
"""

import json
from dataclasses import replace

from src.augmentation import build_augment
from src.config import (CHECKPOINT_DIR, FIGURES_DIR, PIPELINE_VERSION, RESULTS_DIR, SEED, TrainConfig,
                        get_device)
from src.data import get_dataloaders
from src.evaluation import TorchPredictor, evaluate
from src.hog_svm import HOG_PATH, HOG_RUN, HogSvmPredictor, load_hog_svm
from src.metrics import format_metrics, save_metrics, scalar_metrics
from src.models import build_model, count_parameters
from src.runs import make_run_name, run_label
from src.training import fit, load_checkpoint, set_seed
from src.visualization import plot_history, save_stn_examples

INFO_KEYS = ("run", "model", "variant", "augment", "aug_corruptions", "tag", "seed", "parameters",
             "best_epoch", "epochs_run", "train_time_sec", "pipeline_version", "cfg")


def is_current(metrics_path):
    """True if a saved result exists and comes from the current PIPELINE_VERSION."""
    if not metrics_path.exists():
        return False
    return json.loads(metrics_path.read_text()).get("pipeline_version", 1) == PIPELINE_VERSION


def _show(*figures):
    """Display figures inline when running in a notebook."""
    try:
        from IPython.display import display
    except ImportError:
        return
    for fig in figures:
        if fig is not None:
            display(fig)


def make_loaders(cfg=None):
    """Train / validation / test loaders shared by all runs.

    The data split always uses the project seed (src/config.py), so runs with
    other training seeds are still trained and validated on the same images.
    """
    cfg = cfg or TrainConfig()
    return get_dataloaders(batch_size=cfg.batch_size, num_workers=cfg.num_workers,
                           img_size=cfg.img_size, val_fraction=cfg.val_fraction, seed=SEED,
                           train_set=cfg.train_set)


def train_model(model_name, augment=False, seed=SEED, tag=None, aug_corruptions=None,
                loaders=None, eval_test=True, force=False, show=True,
                head_epochs=3, finetune_lr=1e-4, **cfg_overrides):
    """Train one run and save its checkpoint, metrics and figures.

    model_name       one of src.models.MODEL_NAMES
    augment          robustness-aware training (src/corruptions.py: CorruptionAugment)
    aug_corruptions  corruption types used for augmentation (default: all six)
    tag              extra name part, e.g. "holdout" -> cnn_stn_attention_aug_holdout
    loaders          (train, val, test) loaders from make_loaders(); built if None
    force            retrain even if the run is already finished
    head_epochs, finetune_lr   ResNet-18 only: head-only phase, then full fine-tuning
    cfg_overrides    any TrainConfig field, e.g. epochs=20

    Runs finished with an older PIPELINE_VERSION (src/config.py) are retrained.
    Returns the run's metadata plus its validation (and test) headline metrics.
    """
    run = make_run_name(model_name, augment, tag, seed)
    val_path = RESULTS_DIR / f"{run}_val_metrics.json"
    test_path = RESULTS_DIR / f"{run}_test_metrics.json"
    device = get_device()

    if val_path.exists() and not is_current(val_path):
        print(f"[{run}] saved result is from an older pipeline version - retraining", flush=True)
        force = True

    if not force and val_path.exists():
        if test_path.exists() or not eval_test:
            print(f"[{run}] already trained - skipping (force=True retrains)")
            return _summary(run)
        # Trained earlier without a test evaluation: evaluate the saved checkpoint.
        if loaders is None:
            loaders = make_loaders()
        model, _, cfg = load_checkpoint(run, device)
        info = {k: v for k, v in json.loads(val_path.read_text()).items() if k in INFO_KEYS}
        test_metrics = evaluate(model, loaders[2], device, cfg.num_classes)
        save_metrics(test_metrics, test_path, split="test", **info)
        print(f"[{run}] test: {format_metrics(test_metrics)}")
        return _summary(run)

    cfg = replace(TrainConfig(), seed=seed, augment=augment,
                  aug_corruptions=tuple(aug_corruptions) if aug_corruptions else None,
                  **cfg_overrides)
    set_seed(cfg.seed)
    if loaders is None:
        loaders = make_loaders(cfg)
    train_loader, val_loader, test_loader = loaders

    model = build_model(model_name, num_classes=cfg.num_classes, img_size=cfg.img_size)
    n_params = count_parameters(model)
    augmenter = build_augment(cfg)
    print(f"[{run}] device {device} | parameters {n_params:,} | "
          f"train images {len(train_loader.dataset):,} | "
          f"augmentation: {augmenter if augmenter else 'none'}", flush=True)

    if model_name == "resnet18":
        # Phase 1: train only the new head so the random head does not wreck pretrained features.
        model.freeze_backbone()
        head_cfg = replace(cfg, epochs=head_epochs, scheduler="none", early_stop_patience=head_epochs)
        fit(model, train_loader, val_loader, head_cfg, run_name=f"{run}_head",
            model_name=model_name, device=device, augment=augmenter)
        # Phase 2: fine-tune everything with a smaller learning rate.
        model.unfreeze_all()
        cfg = replace(cfg, lr=finetune_lr)

    history = fit(model, train_loader, val_loader, cfg, run_name=run, model_name=model_name,
                  device=device, augment=augmenter)

    meta = dict(run=run, model=model_name, augment=augment, tag=tag, seed=seed,
                aug_corruptions=list(cfg.aug_corruptions) if cfg.aug_corruptions else None)
    info = dict(meta, variant=make_run_name(model_name, augment, tag), parameters=n_params,
                best_epoch=history["best_epoch"], epochs_run=history["epochs_run"],
                train_time_sec=history["total_train_time"], pipeline_version=PIPELINE_VERSION,
                cfg=cfg.to_dict())

    val_metrics = evaluate(model, val_loader, device, cfg.num_classes)
    save_metrics(val_metrics, val_path, split="val", **info)
    print(f"[{run}] validation (best epoch {history['best_epoch']}): {format_metrics(val_metrics)}")

    if eval_test:
        test_metrics = evaluate(model, test_loader, device, cfg.num_classes)
        save_metrics(test_metrics, test_path, split="test", **info)
        print(f"[{run}] test: {format_metrics(test_metrics)}")

    figures = [plot_history(history, FIGURES_DIR / f"{run}_history.png", title=run_label(meta))]
    if hasattr(model, "stn"):
        figures.append(save_stn_examples(model, val_loader.dataset, device,
                                         FIGURES_DIR / f"{run}_stn.png"))
    if show:
        _show(*figures)
    return _summary(run)


def _summary(run):
    out = {}
    for split in ("val", "test"):
        path = RESULTS_DIR / f"{run}_{split}_metrics.json"
        if path.exists():
            metrics = json.loads(path.read_text())
            out.update({k: metrics[k] for k in INFO_KEYS if k in metrics and k != "cfg"})
            out.update({f"{split}_{k}": v for k, v in scalar_metrics(metrics).items()})
    return out


def load_predictors(runs, device=None, checkpoint_dir=CHECKPOINT_DIR):
    """Load finished runs for evaluation.

    Returns (predictors, models): predictors maps run -> callable(uint8 images)
    -> labels (deep models and HOG + SVM); models maps run -> torch model (deep
    models only, in eval mode on `device`).
    """
    device = device or get_device()
    predictors, models = {}, {}
    for meta in runs:
        run = meta["run"]
        if meta["model"] == HOG_RUN:
            if not HOG_PATH.exists():
                print(f"[{run}] no saved SVM at {HOG_PATH} - skipped")
                continue
            predictors[run] = HogSvmPredictor(load_hog_svm())
        else:
            model, _, _ = load_checkpoint(run, device, checkpoint_dir)
            models[run] = model
            predictors[run] = TorchPredictor(model, device)
    return predictors, models
