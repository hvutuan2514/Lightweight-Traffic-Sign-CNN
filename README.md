# Lightweight-Traffic-Sign-CNN

Traffic sign recognition with a lightweight CNN that adds a Spatial Transformer Network (STN) and channel attention, built for adverse conditions. Uses the GTSRB dataset (43 classes).

Florida Polytechnic University: Hannah Vutuan and Alexandra Hyatali

## Running the project (Jupyter notebooks on a Colab GPU)

Everything runs from the notebooks in `notebooks/`, in this order:

| Notebook | What it does |
|---|---|
| `00_setup_and_checks` | clones the repo on the runtime, downloads GTSRB, runs the smoke tests, previews the corruptions |
| `01_train_models` | trains all deep models (standard and robustness-aware), the held-out-corruption run, and HOG + SVM |
| `02_efficiency` | parameters, model size, FLOPs, GPU/CPU inference time |
| `03_robustness_benchmark` | every model on identical corrupted test sets (6 corruptions × 5 severities); naturally hard test images; synthetic-vs-real discussion |
| `04_ablation_and_error_analysis` | ablation tables (STN × attention × robust training), comparison with the baselines, error analysis, `results/report_tables.md` |
| `05_live_demo` | Gradio web demo: upload a sign, optionally corrupt it, see the top-5 prediction and the STN output |

**With the VS Code Colab extension:**
1. Commit and push your changes. The Colab runtime gets the code from GitHub: the first cell of each notebook clones the repo into `/content/Lightweight-Traffic-Sign-CNN`, or runs `git pull` if it is already there. Restart the kernel after a pull that brings new code.
2. Open a notebook in VS Code, choose **Select Kernel → Colab** and a GPU runtime, and run the cells.
3. Connect all notebooks to the **same Colab server**, because they share the checkpoints and results on it.
4. Outputs are written on the Colab VM and disappear when the runtime is recycled. The figures and tables are also displayed inside the notebooks. Set `USE_DRIVE = True` in the setup cell to save outputs to Google Drive instead (this may not work inside the VS Code extension).
5. Long steps are resumable: finished training runs and benchmark settings are skipped when a cell is re-run.

The notebooks also run on a local Jupyter kernel from inside the repository.

## Models

| Name | Model | Role |
|---|---|---|
| `basic_cnn` | Basic CNN | ablation: baseline |
| `cnn_stn` | STN → Basic CNN | ablation: + STN |
| `cnn_attention` | CNN with squeeze-and-excitation channel attention | ablation: + attention |
| `cnn_stn_attention` | STN → CNN with channel attention | **proposed model** |
| `resnet18` | ImageNet-pretrained ResNet-18, fine-tuned | reference baseline |
| `hog_svm` | HOG features + linear SVM | classical baseline; re-implements HOG_02, the official GTSRB HOG features (1,568 per image), with C chosen on validation |

The ablation variants differ only in the component being tested. `cnn_stn` is `basic_cnn` with the STN in front, and `cnn_stn_attention` is `cnn_attention` with the same STN in front. All deep models take 48×48 RGB images in [0, 1]. ResNet-18 resizes and normalises its input internally.

**Runs.** Each deep model is trained twice: with standard training, and with robustness-aware training (suffix `_aug`). `cnn_stn_attention_aug_holdout` is trained with augmentation that leaves out fog and rain, to test whether robustness carries over to corruptions the model never saw. Extra seeds (set `SEEDS` in `01`) get a `_seed<N>` suffix and are reported as mean ± std.

## Synthetic corruptions (`src/corruptions.py`)

Six corruptions at severities 1–5, calibrated for 48×48 crops: **fog** (patchy grey haze), **rain** (slanted streaks on a darker scene), **motion blur** (random direction), **Gaussian noise**, **brightness** (each image randomly under- or over-exposed) and **occlusion** (random solid rectangle, 5–25% of the image). Notebook `00` shows them at every severity and lists the parameters.

- **Benchmark:** each corrupted test set is generated once with a fixed seed, and every model (including HOG + SVM) is evaluated on exactly those images.
- **Robustness-aware training:** a random 50% of every training batch gets one corruption at a random severity (on the GPU); validation stays clean.

## Metrics

- **Accuracy and macro-F1** (primary), macro precision/recall, per-class scores, and the confusion matrix.
- **Robustness:** clean accuracy, mean corruption accuracy (mCA) over the 30 corrupted sets, relative robustness (mCA / clean), and mCE / relative mCE relative to the Basic CNN (Hendrycks & Dietterich, 2019).
- **Efficiency:** parameters, weight-file size, FLOPs, GPU latency (batch 1), GPU throughput (batch 256), single-thread CPU latency (batch 1), and preprocessing time.
- **Natural conditions:** accuracy on the darkest, brightest, lowest-contrast, blurriest and lowest-resolution 10% of the unmodified test images, compared with the synthetic results.

## Data splits

- **Test:** the official GTSRB test set (12,630 images).
- **Train / validation:** the full official GTSRB training set (39,209 images, downloaded from the same server as torchvision's copy), split about 90/10 **by track**: 35,219 train and 3,990 validation images. (Pipeline v1 used torchvision's 26,640-image competition subset; set `TRAIN_SET = "subset"` in `src/config.py` to reproduce it.)
  - GTSRB training images come in tracks of 30 consecutive frames of the same physical sign. A whole track goes to either train or validation, never both, so validation scores aren't inflated by near-duplicate frames.
  - The split is stratified by class (all 43 classes appear in both sets) and fixed by the seed in `src/config.py`. It stays the same when models are trained with other seeds.
  - HOG + SVM uses the same split.

## Shared training configuration

These settings come from `TrainConfig` in `src/config.py`:
- AdamW optimizer (lr 1e-3, weight decay 1e-4) with a cosine schedule
- batch size 128, up to 50 epochs
- early stopping after 15 epochs without improvement in validation macro-F1
- label smoothing 0.1
- geometric augmentation of every training image on the GPU (`src/augmentation.py`): rotation ±15°, scale ±10%, translation ±10%, shear ±5°, no flips
- gradient clipping at 1.0
- mixed precision on CUDA
- seed 42

ResNet-18 upsamples its input to 128×128 internally, trains only its new head for 3 epochs, then fine-tunes the whole network with lr 1e-4. All other settings are shared.

`PIPELINE_VERSION` in `src/config.py` is saved with every result. Results from an older version are retrained (`01`) and re-benchmarked (`03`) instead of being reused.

## Repository layout

```
notebooks/                 the runnable pipeline (see the table above)
src/
  config.py                paths + TrainConfig (same settings for every model)
  data/__init__.py         GTSRB download, preprocessing, train/val/test splits
  models/                  BasicCNN, CNNAttention, STN, CNN+STN, CNN+STN+attention, ResNet-18
  training.py              training loop, early stopping, checkpoints
  evaluation.py            predictions + metrics (data loaders and image tensors)
  metrics.py               accuracy, macro P/R/F1, per-class scores, confusion matrix
  experiments.py           train_model(): one run end to end; loading trained runs
  runs.py                  run names, labels and metadata
  hog_svm.py               HOG + SVM baseline
  corruptions.py           the six corruptions + robustness-aware augmentation
  augmentation.py          geometric (affine) training augmentation; combines it with the corruptions
  robustness.py            corruption benchmark and robustness metrics
  natural_conditions.py    naturally hard test images; synthetic vs. natural comparison
  efficiency.py            parameters, size, FLOPs, latency
  reporting.py             report tables, seed averaging, ablation effects, error analysis
  visualization.py         figures
  classes.py               class names and class groups
  smoke_tests.py           quick checks run by notebook 00
```

## Outputs

Written on the Colab runtime (`checkpoints/` and `data/` are not committed):

| File | Contents |
|---|---|
| `checkpoints/<run>.pt` | best weights by validation macro-F1, plus model name and config |
| `checkpoints/hog_svm.joblib` | trained HOG + SVM pipeline |
| `results/<run>_history.json` | per-epoch train/val loss, accuracy, val macro-F1, learning rate |
| `results/<run>_{val,test}_metrics.json` | accuracy, macro precision/recall/F1, per-class scores, confusion matrix, run metadata |
| `results/efficiency.json`, `efficiency_table.md` | size and speed of every architecture, plus the hardware used |
| `results/robustness.json` | accuracy / macro-F1 / per-class recall of every run on every corrupted test set |
| `results/robustness_table.md`, `robustness_by_severity.csv`, `natural_conditions.csv` | robustness tables |
| `results/report_tables.md` | all tables from notebook 04 |
| `figures/*.png` | training curves, STN examples, corruption previews, robustness and error-analysis figures |
