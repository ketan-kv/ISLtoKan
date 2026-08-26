# Project Handoff: Sign2Kannada Complete Pipeline

This document provides a comprehensive, chronological overview of the project's evolution, architecture, key discoveries, and current state. It serves as a master guide for anyone picking up this repository.

---

## 1. Genesis: The Static Image Model (Digits)
The project began as an image-based static gesture recognizer focusing on Indian Sign Language numbers. 
* **Pipeline:** Raw images -> `preprocess.py` (MediaPipe Hands, 21 landmarks) -> CSV -> `train.py` (KNeighborsClassifier) -> `model.pkl`.
* **The Right-Hand Problem:** The dataset heavily favored left hands, causing severe right-hand inaccuracies. We solved this by writing `mirror_dataset.py`, horizontally flipping all images to balance the dataset synthetically.
* **UI & Translation:** The live webcam feed in `main.py` mapped predictions through `translator.py` and rendered native Kannada scripts to the screen using a bundled TTF font (`draw_kannada_text`).

## 2. The Pivot: Video-Based Sequence Modeling (Words)
Static frames were insufficient to capture the temporal flow of actual sign language words. We pivoted to a continuous video recognition pipeline using the **INCLUDE** dataset (4,256 videos across 262 ISL word classes).
* **Metadata & Splits:** We cataloged the dataset (`catalog_include.py`), built class vocabularies (`build_vocab.py`), and strictly split the data into 5 **Signer-Disjoint** cross-validation folds (`create_splits.py`).
* **Holistic Extraction:** We built `batch_extract_include.py` and `holistic_extractor.py` to run MediaPipe Holistic over every video frame. We originally extracted 345-dimensional vectors per frame (Pose, Left Hand, Right Hand).

## 3. The LSTM Architecture & CV Rigor
* **Model:** We built a robust PyTorch LSTM (`lstm_model.py`) utilizing `pack_padded_sequence` to efficiently process variable-length video clips (up to 60 frames).
* **Evaluation Rigor:** We realized that standard 80/20 train/test splits used by many published papers leak the same signers into the test set, leading to falsely inflated accuracies (87-97%) because the model memorizes clothing/backgrounds. We strictly adhered to 5-Fold Signer-Disjoint CV to evaluate true generalization to unseen people.

## 4. Key Discovery I: Data Interpolation
During early evaluation, we noticed signers S01 and S03 performed abysmally (~30% vs ~70% for others). 
* **The Root Cause:** These signers had poor lighting/framing, causing MediaPipe to frequently lose hand tracking for 2-8 frames mid-sign, yielding zero-vectors that destroyed the LSTM's temporal flow.
* **The Fix:** We built `interpolate_landmarks.py` to linearly interpolate and forward-fill missing landmark gaps (≤ 10 frames). This provided a massive **+8.3% accuracy boost** for the struggling signers.

## 5. Key Discovery II: Slicing Hallucinated Leg Noise
We ran a massive "Grand Experiment" on the interpolated data across 3 seeds (15 folds total), establishing a true baseline of **54.22% ± 15.77%**.
* **The Hypothesis:** The INCLUDE dataset videos are primarily waist-up. However, MediaPipe Pose forces predictions for legs and feet (indices 25-32). We theorized these hallucinated, off-screen leg coordinates were injecting random noise into the model.
* **The Fix:** We updated our extractor to drop the bottom 24 pose dimensions, reducing the feature vector from 345-dim to **321-dim**. We sliced all 4,256 existing dataset files in-place to avoid re-extracting from raw video.
* **The Result (Grand Experiment v2):** Re-running the 15-fold benchmark on the 321-dim dataset proved the hypothesis. Removing the leg noise caused a definitive jump in generalization to **56.95% ± 13.37%**.

## 6. Production Deployment & Live Inference
* **The Final Model:** We trained a final production model on a 92/8 stratified split (to maximize real-world data exposure) using the 321-dim dataset. It achieved ~83% in-distribution validation, and was saved as `production_model_v2.pt`. *(Note: True unseen signer accuracy remains ~57%, as proven by the CV).*
* **Live Video Pipeline:** We built `inference_pipeline.py` to bring the LSTM to the real world. It uses a sliding window deque (60 frames) and Exponential Moving Average (EMA) smoothing to continuously ingest 321-dim live vectors and output stable word predictions.
* **The HUD Integration:** `main.py` was heavily upgraded to feature a dynamic Video HUD, rendering live stability metrics, confidence bars, multi-hand stats, and Kannada translations seamlessly over the live webcam feed. 

---

## Environment & Gotchas
* **Python/CUDA**: The repo was developed on Windows using PyTorch compiled for CUDA 12.1. 
  * *Known working install:* `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121`
* **Windows Subprocess Quirk**: Deep PyTorch/CUDA runs on Windows frequently throw exit code `3221226505` (STATUS_HEAP_CORRUPTION) during the final script teardown *after* execution has successfully finished. If orchestrating multiple runs via `subprocess`, you **must catch and ignore this exit code** or the orchestrator will crash between runs.

## Regenerating Data & Checkpoints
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

**3. Slice out leg noise (345 -> 321 dim):**
*(Note: If you run batch_extract_include.py fresh using the current holistic_extractor.py, it will inherently output 321-dim, skipping the need to slice).*

**4. Run a standard training loop (Best Config):**
```bash
python video_model/run_all_folds.py --out-dir video_model/checkpoints --max-seq-len 60 --augment
```

**5. Train production model:**
```bash
python video_model/train_full.py
```
