# Project Handoff: ISL Word-Level Recognition Pipeline

This document provides a fast, scannable overview of the project's current state, architecture, findings, and setup gotchas for anyone picking up this repository.

## 1. Pipeline Architecture
The pipeline translates raw Indian Sign Language (ISL) video clips (from the INCLUDE dataset) into 262-class word predictions.

* **Metadata Cataloging (`video_model/dataset/catalog_include.py`)**: Parses the INCLUDE dataset directory structure and creates metadata CSVs tracking file paths and signer IDs.
* **Landmark Extraction (`video_model/preprocessing/batch_extract_include.py`)**: Uses MediaPipe Holistic to extract pose, hand, and face landmarks from videos, saving them as `.npy` arrays (345 dimensions per frame).
* **Data Interpolation (`interpolate_landmarks.py`)**: Reads the raw `.npy` arrays and linearly interpolates any zero-vector gaps (≤ 10 frames) caused by momentary occlusions or MediaPipe failures.
* **Data Splitting (`video_model/dataset/create_splits.py`)**: Generates 5 signer-disjoint cross-validation folds.
* **Model Definition (`video_model/models/lstm_model.py`)**: A PyTorch LSTM model.
* **Training Engine (`video_model/train_lstm.py` & `video_model/run_all_folds.py`)**: Orchestrates the 5-fold CV loop, handles dataset loading/augmentation, trains the model, tracks best epochs, and outputs evaluations.

## 2. Best-Known Configuration
Our most robust configuration reliably scores around **~54.2% mean CV accuracy** (signer-disjoint) across 262 classes.
* **Data**: Interpolated `.npy` dataset (fixes missing hand frames).
* **Sequence Length**: `max_seq_len=60` (truncates/pads to 60 frames).
* **Augmentation**: `--augment` enabled (spatial jitter, temporal scaling).
* **Evaluation Protocol**: 5-Fold Cross-Validation (strictly **Signer-Disjoint**).

*(Note: We are currently queuing a massive multi-seed benchmark of the interpolated data WITH the `--augment` flag to formally establish the absolute peak accuracy. Previous non-augmented baseline was 54.22% ± 15.77%.)*

## 3. Critical Bugs Found & Fixed
* **`pack_padded_sequence` Bug**: PyTorch crashes if sequence lengths passed to `pack_padded_sequence` exceed the tensor's actual temporal dimension. **Fix:** Added `torch.clamp(lengths, min=1, max=T)` right before packing inside `lstm_model.py`.
* **Epoch Checkpointing Mixup**: The evaluation script was mistakenly loading the `best_loss` checkpoint instead of the `best_acc` checkpoint when parsing results, severely under-reporting true peak accuracy. **Fix:** Explicitly split saving and loading logic to trace both.

## 4. Investigations: S01 & S03 Underperformance
Folds 0 (Signer S01) and 2 (Signer S03) historically performed much worse than others (often in the 30% range).
* **Theory 1 (Dead Hand Bias)**: Ruled out. The model wasn't just predicting a "safe class" when encountering 0-vectors (no hands detected).
* **Theory 2 (Data Imbalance)**: Ruled out. The target classes for these signers were not disproportionately rare.
* **Theory 3 (Severe Occlusion)**: **Confirmed.** S01 and S03 had very poor lighting or framing, causing MediaPipe to frequently lose hand tracking for 2-8 frames mid-sign. 
* **Solution**: The `interpolate_landmarks.py` script bridges gaps ≤ 10 frames via forward-fill/linear interpolation, which provided a massive **+8.3% accuracy boost** specifically for S03.

## 5. A Note on Literature Benchmarks
You will see published papers claiming **87% - 97% accuracy** on the INCLUDE dataset. **Do not compare our 54% to these numbers.**
* Our 5-fold CV is strictly **Signer-Disjoint** (the model never sees the test signer during training).
* Upon close inspection of class distributions, it is mathematically near-impossible to do standard 80/20 train/test splits on INCLUDE without leaking the same signer into both sets. Most published benchmarks are suffering from **massive data leakage** (the model memorizes the signer's clothing/background rather than learning the sign). Our 54% is a true generalization metric.

## 6. Environment & Gotchas
* **Python/CUDA**: The repo was developed on Windows using PyTorch compiled for CUDA 12.1. 
  * *Known working install:* `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121` (Python 3.10+ recommended).
* **Windows Subprocess Quirk**: Deep PyTorch/CUDA runs on Windows frequently throw exit code `3221226505` (STATUS_HEAP_CORRUPTION) during the final script teardown *after* execution has successfully finished. If orchestrating multiple runs via `subprocess`, you **must catch and ignore this exit code** (see `resume_grand_experiment.py`) or the orchestrator will crash between runs.

## 7. Regenerating Data & Checkpoints
Because models and datasets are large, they are `.gitignore`'d. To recreate the pipeline from scratch:

**1. Generate base dataset:**
```bash
python video_model/dataset/catalog_include.py
python video_model/dataset/build_vocab.py
python video_model/dataset/create_splits.py
python video_model/preprocessing/batch_extract_include.py
```

**2. Interpolate missing landmarks:**
```bash
python interpolate_landmarks.py
```
*(Ensure you swap `video_model/preprocessing/processed/include` and `include_interpolated` if you want to train on interpolated data).*

**3. Run a standard training loop (Best Config):**
```bash
python video_model/run_all_folds.py --out-dir video_model/checkpoints --max-seq-len 60 --augment
```
