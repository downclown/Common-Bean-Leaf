# Bean Leaf Disease Classification — CNN + CBAM + Grad-CAM

A 5-class classifier (Angular Leaf Spot, Anthracnose, Fresh Leaf, Mosaic Virus, Rust) built on a
custom CNN with **CBAM** (channel + spatial attention), explained with **Grad-CAM**.
This repo is the cleaned-up, modular version of the original `redo-research.ipynb` Kaggle notebook.

## Project structure

```
bean-leaf-cbam/
├── configs/config.yaml          # ALL hyper-parameters, paths, split ratios (single source of truth)
├── notebooks/
│   ├── 01_eda.ipynb             # class balance, samples, image sizes   (thin: calls src/)
│   └── 02_train_evaluate_explain.ipynb   # run + show results, CBAM-vs-baseline ablation table
├── data/
│   ├── raw/                     # put the dataset here (one sub-folder per class)
│   └── processed/               # splits.csv (fixed train/val/test split), class_names.json
├── artifacts/<experiment>/      # best_model.keras, metrics.json, history.csv, figures/, predictions
│   (experiment = cnn_cbam | cnn_baseline)
├── src/
│   ├── components/
│   │   ├── data_ingestion.py       # scan folders, drop corrupt files, stratified split -> splits.csv
│   │   ├── data_transformation.py  # tf.data pipelines + augmentation
│   │   ├── attention.py            # ChannelAttention / SpatialAttention / CBAMBlock (serialisable layers)
│   │   ├── model_builder.py        # CNN (+CBAM) architecture
│   │   ├── model_trainer.py        # compile, callbacks, fit, reload best checkpoint
│   │   ├── model_evaluation.py     # metrics, classification report, confusion matrices
│   │   └── explainability.py       # Grad-CAM + overlay + sample grid
│   ├── configuration/config.py     # typed config loader (+ env / CLI overrides)
│   ├── constants/                  # paths, file names, Grad-CAM target layer name
│   ├── pipeline/
│   │   ├── train_pipeline.py       # ingest → transform → build → train → evaluate → explain
│   │   ├── evaluate_pipeline.py    # re-evaluate a saved model on the saved test split
│   │   └── predict_pipeline.py     # single-image inference (CLI + Flask)
│   ├── utils/                      # common.py (seed, GPU, json), image.py, plotting.py
│   ├── logger.py                   # console + logs/<timestamp>.log
│   └── exception.py                # CustomException with file/line info
├── tests/                          # pytest suite (runs on a tiny synthetic dataset, ~30 s on CPU)
├── templates/ static/ app.py       # Flask demo: upload a leaf → prediction + Grad-CAM
├── prediction_test_file/           # copies of images uploaded through the Flask app
├── main.py                         # CLI: prepare-data | train | evaluate | predict
├── Dockerfile  setup.py  requirements.txt  requirements-dev.txt
└── README.md
```

Not carried over from the generic template because they don't apply here: fitted encoders/transformers
(there is no tabular preprocessing; the only "transformer" is the image pipeline in `data_transformation.py`).

## Quick start

```bash
pip install -r requirements.txt          # Python ≥ 3.10; TensorFlow ≥ 2.16 (Keras 3)

# 1. put the dataset in data/raw/  (folder name must match configs/config.yaml → data.raw_dir)
#    data/raw/Bean Leaf Disease Original Image/{Angular Leaf Spot,Anthracnose,Fresh Leaf,Mosaic Virus,Rust}/*.jpg
#    …or point anywhere else:   export BEAN_DATA_DIR="/path/to/Bean Leaf Disease Original Image"

python main.py prepare-data              # creates data/processed/splits.csv (once; re-used afterwards)
python main.py train                     # CNN + CBAM  → artifacts/cnn_cbam/
python main.py train --no-cbam           # plain CNN   → artifacts/cnn_baseline/   (ablation)
python main.py evaluate                  # re-run test evaluation of the saved best model
python main.py predict leaf.jpg --save-gradcam cam.png
python main.py train --set train.epochs=5 --set data.batch_size=16     # any config value
```

**Flask demo** (after training): `python app.py` → http://127.0.0.1:5000
(`POST /api/predict` with a `file` field returns JSON). **Docker:** `docker build -t bean-cbam .` and
`docker run -p 5000:5000 -v $(pwd)/artifacts:/app/artifacts bean-cbam`.

**Tests:** `pip install -r requirements-dev.txt && pytest -q`

### Running on Kaggle
```python
!cp -r /kaggle/input/<this-project-dataset>/bean-leaf-cbam /kaggle/working/ && cd /kaggle/working/bean-leaf-cbam
!pip install -q -r requirements.txt
import os; os.environ["BEAN_DATA_DIR"] = "/kaggle/input/datasets/musfiquearyan/bean-leaf-disease/Bean Leaf Disease Original Image"
!python main.py train
```

## What was fixed relative to the original notebook

| # | Problem in the notebook | Why it matters | Fix |
|---|---|---|---|
| 1 | **Unstable split.** `image_dataset_from_directory(shuffle=True)` was split with `take()/skip()`. That stream re-shuffles on every iteration, so train/val/test membership changed between epochs and between `evaluate()` and the `predict` loop. The split was also per-batch and not stratified. | The "test" set was not a reliable held-out set, so the reported 98.04 % test accuracy cannot be trusted. (How much it was inflated is unknown.) | File-level **stratified** 70/15/15 split computed once with a seed, saved to `data/processed/splits.csv`, re-used by every run. Val/test pipelines are deterministic; an assertion checks their order matches the CSV. |
| 2 | **Grad-CAM explained the wrong layer.** "Last `Conv2D`" in this model is the 1-filter 7×7 *spatial-attention* conv, not a feature map. | Heatmaps came from an attention mask, not from the features that drive the class score. | Dedicated `gradcam_target` layer = last 256-channel feature map; works for both CBAM and baseline. Covered by a test. |
| 3 | **Augmentation frozen after epoch 1.** `.map(augment).cache()` cached the *augmented* images. | After the first epoch the model saw the same augmented images every time — no real augmentation. | Cache decoded uint8 images, then shuffle → batch → augment (fresh every epoch). Covered by a test. |
| 4 | **`Lambda` layers in spatial attention.** | A saved `.keras` model with Lambda layers can't be reloaded safely in a new process (Keras 3). | `ChannelAttention`, `SpatialAttention`, `CBAMBlock` are registered, serialisable layers; save → load round-trip tested. |
| 5 | **Inconsistent model selection.** Checkpoint monitored `val_accuracy`, early-stopping/LR monitored `val_loss`. | The "best" file on disk and the restored weights could be different epochs. | Everything monitors `val_loss`; the best checkpoint is explicitly reloaded after training. |
| 6 | **Preprocessing outside the model.** Normalisation/augmentation lived in notebook cells; augmentation produced values slightly > 1 (the imshow clipping warning). | Easy to get train/serve skew; inference code must remember to rescale. | `Rescaling` is inside the model; augmentation output is clipped; one shared `utils/image.py` decodes/resizes for training, evaluation, Grad-CAM and Flask. |
| 7 | **Hard-coded Kaggle path, no reproducibility story, everything in one notebook.** | Not runnable elsewhere; no way to re-use components. | Config file + `BEAN_DATA_DIR`, seeding, modular `src/`, CLI, logging, tests. |
| 8 | **Thin evaluation.** Only weighted P/R/F1 printed; nothing saved. | Weighted metrics hide per-class weakness; results weren't persisted. | Macro + weighted + per-class metrics, confusion matrices, per-image `test_predictions.csv` (for error analysis), `metrics.json`, all saved per experiment. |
| 9 | No baseline. | Can't claim CBAM helps without it. | `model.use_cbam=false` / `--no-cbam` trains the identical network without attention. |

The architecture itself (4 conv blocks 32→256, CBAM after blocks 3 and 4, GAP, 256-128 head, dropout
0.5/0.3, Adam 1e-3) and the hyper-parameters are unchanged.

## Caveats for the study
* **Re-run before quoting numbers.** Metrics from the old notebook came from an unreliable split; expect them to change.
* **Possible near-duplicate leakage.** The images are phone photos (`IMG_2025…`); consecutive shots of the same leaf
  in different splits can still inflate scores. If you know the capture sessions/plants, split by group instead.
* **One seed is one sample.** For a paper, repeat with several seeds (`--set seed=1`, `2`, …; use `train --resplit`)
  and report mean ± std for CBAM vs. baseline, or use stratified k-fold.
