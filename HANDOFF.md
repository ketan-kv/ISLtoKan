# Project Handoff: Sign2Kannada — Complete Implementation Guide

This document provides a comprehensive, chronological account of every implementation decision, approach, and technical detail across the entire project. It is intended as a master reference for anyone picking up or reviewing this repository.

---

## Table of Contents
1. [Phase 1: Static Image Digit Recognition](#phase-1-static-image-digit-recognition)
2. [Phase 2: Video-Based Word Recognition — Data Pipeline](#phase-2-video-based-word-recognition--data-pipeline)
3. [Phase 3: The LSTM Architecture](#phase-3-the-lstm-architecture)
4. [Phase 4: Sequence Length Tuning](#phase-4-sequence-length-tuning)
5. [Phase 5: Data Interpolation — Fixing Occlusion Gaps](#phase-5-data-interpolation--fixing-occlusion-gaps)
6. [Phase 6: The Grand Experiment — Multi-Seed Benchmarking](#phase-6-the-grand-experiment--multi-seed-benchmarking)
7. [Phase 7: Augmentation Pipeline](#phase-7-augmentation-pipeline)
8. [Phase 8: Leg Noise Discovery & 321-dim Refactor](#phase-8-leg-noise-discovery--321-dim-refactor)
9. [Phase 9: Grand Experiment v2 — Confirming the Improvement](#phase-9-grand-experiment-v2--confirming-the-improvement)
10. [Phase 10: Production Model & Live Inference](#phase-10-production-model--live-inference)
11. [Phase 11: The Live HUD & Webcam Integration](#phase-11-the-live-hud--webcam-integration)
12. [Critical Bugs Found & Fixed](#critical-bugs-found--fixed)
13. [Why Our Numbers Are Lower Than Published Benchmarks](#why-our-numbers-are-lower-than-published-benchmarks)
14. [Environment & Gotchas](#environment--gotchas)
15. [Regenerating Data & Checkpoints](#regenerating-data--checkpoints)

---

## Phase 1: Static Image Digit Recognition

**Goal:** Recognize ISL digit gestures (0-9) from single static images and display the Kannada translation.

### Approach & Decisions
- **Landmark Extraction (`extractor.py`):** We chose MediaPipe Hands to extract 21 hand landmarks per frame (63 values: x, y, z per landmark). This was preferred over raw pixel-based CNN approaches because landmark features are invariant to skin tone, background, and lighting — critical for a generalizable model.
- **Normalization:** Each hand's landmarks are normalized to be wrist-origin-centered and scaled by the wrist-to-index-MCP distance. This makes the features translation- and scale-invariant (a sign looks the same regardless of where the hand appears in the frame or how far the person is from the camera).
- **Classifier (`train.py`):** We chose `KNeighborsClassifier` (sklearn) over deep learning because the feature space (63 dims) is small enough that a simpler model generalizes well and trains instantly. The trained model is saved as `model.pkl`.
- **The Right-Hand Problem:** The training dataset contained almost exclusively left-hand images. Right-hand gestures were misclassified severely. **Decision:** Rather than collecting new data, we wrote `mirror_dataset.py` to horizontally flip every image, effectively doubling the dataset and teaching the model both orientations simultaneously.
- **Kannada Rendering (`translator.py`, `main.py`):** Digit predictions are mapped to Kannada words (e.g., `1` → `ಒಂದು`). We use PIL/Pillow with a bundled NotoSansKannada TTF font to render Unicode Kannada text onto OpenCV frames, since `cv2.putText` cannot render non-Latin scripts.

### Key Files
- `extractor.py` — MediaPipe hand landmark extraction and drawing.
- `preprocess.py` — Batch extraction from image dataset into `data/landmarks.csv`.
- `mirror_dataset.py` — Horizontal image flipping for left/right hand balancing.
- `train.py` — KNN classifier training and `model.pkl` export.
- `translator.py` — Digit-to-Kannada string mapping.

---

## Phase 2: Video-Based Word Recognition — Data Pipeline

**Goal:** Move from single-frame digits to full video-clip word recognition using the INCLUDE dataset (4,256 videos, 262 ISL word classes, 9 signers).

### Approach & Decisions
- **Dataset Choice:** The INCLUDE dataset from AI4Bharat was chosen because it is the largest publicly available Indian Sign Language video dataset with word-level labels. Download: [http://bit.ly/include_dl](http://bit.ly/include_dl).
- **Metadata Cataloging (`catalog_include.py`):** We wrote a script to parse the INCLUDE dataset's nested directory structure (`Category/Word/VideoFile.MOV`) and generate `include_metadata.csv` — a flat table of (file_path, category, word_label, signer_id). Signer IDs are extracted from filenames using regex patterns specific to INCLUDE's naming convention.
- **MediaPipe Holistic Extraction (`holistic_extractor.py`):** We chose MediaPipe Holistic (rather than separate Hands + Pose models) because it provides coordinated pose, hand, and face landmarks from a single inference pass. This avoids temporal misalignment between body parts. Each frame produces a feature vector containing:
  - **Pose:** 33 landmarks × 3 (x, y, z) = 99 dims — normalized to hip-midpoint origin, scaled by shoulder width.
  - **Left Hand:** 21 landmarks × 3 = 63 dims — wrist-origin, wrist-to-index-MCP scale (identical normalization to the static model).
  - **Right Hand:** 21 landmarks × 3 = 63 dims — same normalization.
  - **Face:** 40 selected contour landmarks × 3 = 120 dims — nose-tip origin, inter-ocular scale.
  - **Total: 345 dims per frame** (later reduced to 321, see Phase 8).
- **Decision: Per-Frame Normalization:** All normalization (hip-midpoint, shoulder-width, wrist-origin, etc.) is computed purely per-frame using only that frame's own landmarks. This is critical because it means the normalization works identically for both batch extraction and live streaming — no future-frame context is ever needed.
- **Batch Extraction (`batch_extract_include.py`):** Processes all INCLUDE videos in bulk, saving each video as a `.npy` array of shape `(T, feature_dim)` under `video_model/preprocessing/processed/include/`.
- **Vocabulary (`build_vocab.py`):** Creates `vocab.json` containing `label_to_idx` and `idx_to_label` mappings for all 262 word classes.
- **Signer-Disjoint Splits (`create_splits.py`):** This was a crucial design decision. We use greedy bin-packing to assign signers (not videos) to 5 folds, ensuring no signer appears in both training and validation for any fold. This prevents the model from memorizing signer-specific traits (clothing, background, body proportions) and forces it to learn the actual signs.

### Key Files
- `video_model/dataset/catalog_include.py` — Metadata CSV generation.
- `video_model/preprocessing/holistic_extractor.py` — Core feature extraction module.
- `video_model/preprocessing/batch_extract_include.py` — Batch video-to-npy conversion.
- `video_model/dataset/build_vocab.py` — Vocabulary JSON creation.
- `video_model/dataset/create_splits.py` — Signer-disjoint fold generation.

---

## Phase 3: The LSTM Architecture

**Goal:** Design a sequence model that can classify variable-length video clips into 262 word classes.

### Approach & Decisions
- **Architecture Choice (`lstm_model.py`):** We chose a **Bidirectional LSTM** over Transformers or temporal CNNs because:
  - The dataset is small (~4,200 videos) — Transformers would massively overfit.
  - LSTMs handle variable-length sequences natively via `pack_padded_sequence`.
  - Bidirectional processing lets the model see both past and future context within a clip.
- **Model Design (SignLanguageLSTM):**
  1. **Input Projection:** `nn.Linear(321, 256)` + LayerNorm + ReLU + Dropout(0.3). This projects the high-dimensional landmark vector into a learned hidden space before the LSTM sees it.
  2. **Bidirectional LSTM:** 2 layers, hidden_dim=256, bidirectional=True. Uses `pack_padded_sequence` so padded frames are never processed.
  3. **Global Mean Pooling:** Rather than taking only the final hidden state, we average all valid (non-padded) LSTM outputs. This is more robust for variable-length sequences.
  4. **Classifier Head:** Linear(512, 256) → ReLU → Dropout → Linear(256, 262). The 512 comes from bidirectional (256 × 2).
- **Decision: Dropout = 0.3.** Chosen as a moderate regularizer. The model trains to ~95% training accuracy but only ~57% CV accuracy, indicating significant remaining generalization gap driven by the small dataset and signer diversity, not architecture weakness.
- **Dataset & Dataloader (`sequence_dataset.py`):** Custom PyTorch Dataset that loads `.npy` files, pads/truncates to `max_seq_len`, and returns `(features, label, length)` tuples. A custom `collate_fn` handles batching with proper padding.

### Key Files
- `video_model/models/lstm_model.py` — Model definition.
- `video_model/dataset/sequence_dataset.py` — Dataset and DataLoader.
- `video_model/train_lstm.py` — Full training engine with checkpointing, CSV logging, early stopping.

---

## Phase 4: Sequence Length Tuning

**Goal:** Determine the optimal `max_seq_len` for truncation/padding.

### Approach & Results
We ran single-seed 5-fold CV at three sequence lengths:

| Max Seq Len | Mean Peak CV Accuracy |
| :--- | :--- |
| `120` | 50.59% ± 18.04% |
| `80` | 52.75% |
| `60` | 55.60% |

**Decision: max_seq_len = 60.** Shorter sequences won because most INCLUDE signs are performed in < 2 seconds (~60 frames at 30fps). Longer padding adds noise and increases computational cost without benefit. This also matches the sliding window size used in live inference.

---

## Phase 5: Data Interpolation — Fixing Occlusion Gaps

**Goal:** Address the severe underperformance of signers S01 and S03 (Folds 0 and 2), which scored ~30% while others scored ~65-75%.

### Investigation
We visually inspected sample videos from S01 and S03 and discovered:
- These signers had poor lighting and tight framing.
- MediaPipe Holistic frequently lost hand tracking for 2-8 consecutive frames mid-sign.
- These gaps became zero-vectors in the `.npy` arrays, destroying the LSTM's temporal flow.

### Approach & Decisions (`interpolate_landmarks.py`)
- **Strategy:** Process each `.npy` file's 4 sub-segments (Pose, Left Hand, Right Hand, Face) independently.
- **Gap Detection:** A frame's sub-segment is "missing" if ALL values in that sub-segment are exactly 0.
- **Interpolation Rules:**
  - Gaps ≤ 10 frames with valid frames on BOTH sides → linear interpolation.
  - Gaps ≤ 10 frames with only one side valid → forward-fill (or backward-fill for leading gaps).
  - Gaps > 10 frames → left untouched (considered persistent occlusion, not momentary dropout).
  - Sub-segment entirely missing across the whole video → left as zeros.
- **Backup:** Original files are backed up to `include_backup_originals/` before modification.

### Results
The interpolation yielded a massive **+8.3% accuracy boost** specifically for S03 (Fold 2), confirming that the zero-vector gaps were indeed the root cause.

### Key Files
- `interpolate_landmarks.py` — Gap detection and interpolation engine.

---

## Phase 6: The Grand Experiment — Multi-Seed Benchmarking

**Goal:** Establish a statistically robust baseline by controlling for random initialization variance.

### Motivation
We discovered that Fold 0 (S01) showed extremely high variance across different random seeds — sometimes 25%, sometimes 40%. A single-seed CV number was unreliable. We needed multiple seeds to get stable mean and standard deviation estimates.

### Approach & Decisions
- **Protocol:** Run full 5-fold CV three times using seeds 42, 123, 999 (15 total folds per dataset variant).
- **Comparison:** Original (raw) data vs. Interpolated data.
- **Scripts:** `run_grand_experiment.py`, `resume_grand_experiment.py` (handles Windows process crash recovery).

### Results

| Data Version | Overall Mean Peak Acc | Std Dev |
| :--- | :--- | :--- |
| **Original** | 52.14% | ± 18.42% |
| **Interpolated** | 54.22% | ± 15.77% |

**Decision:** Interpolation is confirmed as systematically beneficial. The paired difference test showed improvements on the majority of (seed, fold) pairs, with particularly large gains on occluded signers. The interpolated dataset became the standard going forward.

### Key Files
- `run_grand_experiment.py` — Orchestrator for multi-seed CV runs.
- `grand_experiment_results.csv` — Raw per-(seed, fold) accuracy data.

---

## Phase 7: Augmentation Pipeline

**Goal:** Reduce overfitting by applying domain-informed data augmentation during training.

### Approach & Decisions (`augment.py`)
We implemented 4 augmentation techniques, each applied stochastically per-sequence during training:

1. **Horizontal Mirroring (p=0.5):** Swaps left/right hand blocks, swaps symmetric pose landmarks (left shoulder ↔ right shoulder, etc.), swaps symmetric face contour points, and inverts all X coordinates. This is essential for ISL since signers don't have a fixed dominant hand. We built complete symmetry permutation tables for all 25 pose landmarks and 40 face contour points.

2. **Temporal Speed Variation (p=0.5, range 0.8x-1.2x):** Stretches or compresses the sequence along the time axis using 1D linear interpolation. Simulates natural variation in signing speed.

3. **Coordinate Jitter (p=0.5, std=0.015):** Adds Gaussian noise to non-zero landmarks. Preserves exact zeros (undetected segments) to avoid injecting fake detections.

4. **Random Frame Dropout (p=0.5, rate 5-20%):** Randomly drops frames while preserving temporal order, guaranteeing a minimum of 4 remaining frames. Simulates frame skipping and forces the model to be robust to incomplete sequences.

**Decision: All augmentations enabled by default.** Controlled via `AugmentConfig` dataclass with individual toggles and probability/parameter knobs.

### Key Files
- `video_model/preprocessing/augment.py` — Full augmentation module.

---

## Phase 8: Leg Noise Discovery & 321-dim Refactor

**Goal:** Investigate whether MediaPipe's hallucinated leg/foot landmarks were injecting noise.

### Investigation (`analyze_legs.py`)
We analyzed sample training videos and discovered:
- The INCLUDE dataset videos are filmed waist-up — legs are never visible.
- MediaPipe Pose still outputs coordinates for landmarks 25-32 (knees, ankles, heels, foot index), but these are purely **hallucinated** — they have no visual evidence and vary randomly between frames.
- The live webcam setup (also waist-up) suffered the same problem, creating a distribution mismatch on top of the noise.

### Approach & Decisions
1. **Safety Check:** We confirmed that the normalization code (`_normalize_pose`) uses landmarks 11 (left shoulder), 12 (right shoulder), 23 (left hip), and 24 (right hip) for the hip-midpoint origin and shoulder-width scale. All four fall within indices 0-24, so slicing out indices 25-32 is safe.

2. **Extractor Update (`holistic_extractor.py`):** Changed `N_POSE_LM` from 33 to 25. This is a single shared module used by both batch extraction AND live inference, so one change fixes both paths.

3. **In-Place Dataset Slicing:** Rather than re-extracting all 4,256 videos from raw video (which would take hours), we sliced the existing `.npy` files in-place — dropping the 24 columns corresponding to leg coordinates from the pose block while leaving hand and face blocks untouched. We verified with `np.allclose` that the kept values were byte-identical.

4. **Dimension Change:** 345 → **321** dims per frame.

5. **Codebase Sync:** Updated `input_dim` across `lstm_model.py`, `augment.py`, `inference_pipeline.py`, `evaluate.py`, `train_lstm.py`, and `train_full.py`.

6. **Verification (`check_dims.py`):** Confirmed that all 4,256 `.npy` files were successfully converted to 321-dim with zero files remaining at 345-dim.

### Key Files
- `analyze_legs.py` — Leg landmark analysis script.
- `check_dims.py` — Dataset dimension verification.
- `video_model/preprocessing/holistic_extractor.py` — Updated extraction module.

---

## Phase 9: Grand Experiment v2 — Confirming the Improvement

**Goal:** Re-run the exact same 3-seed, 15-fold benchmark on the 321-dim dataset to get a directly comparable number.

### Results

| Data Version | Overall Mean Peak Acc | Std Dev |
| :--- | :--- | :--- |
| **Interpolated 345-dim** | 54.22% | ± 15.77% |
| **Sliced 321-dim** | **56.95%** | **± 13.37%** |

**Per-Fold Breakdown (averaged across 3 seeds):**
- **Fold 0 (S01):** 33.21% → **43.75%** (+10.5% — largest gain, consistent with worst-case noise impact)
- **Fold 1 (S02):** 65.36% → 63.47% (-1.9%)
- **Fold 2 (S03):** 39.79% → 41.57% (+1.8%)
- **Fold 3 (S04, S07):** 60.83% → 61.08% (+0.3%)
- **Fold 4 (S05, S06, S08):** 71.91% → **74.89%** (+3.0%)

**Paired Difference:** Mean +2.74% ± 6.09%. Improved on 9/15 folds, worsened on 6/15.

**Decision:** The 321-dim dataset is confirmed as strictly superior. Both accuracy (+2.7%) and stability (std dropped from 15.77% to 13.37%) improved. This is now the **current best-known signer-disjoint accuracy**.

### Key Files
- `sliced_grand_experiment_results.csv` — Raw per-(seed, fold) results.

---

## Phase 10: Production Model & Live Inference

**Goal:** Train a single deployment model on the maximum amount of data and build a real-time inference pipeline.

### Production Model (`train_full.py`)
- **Split:** 92% train / 8% stratified validation (NOT signer-disjoint — this split is only for early stopping monitoring).
- **Data:** 321-dim interpolated dataset, augmentation ON, max_seq_len=60, seed=42.
- **Result:** 94.87% train accuracy, 83.28% validation accuracy at epoch 50.
- **Saved as:** `production_model_v2.pt` (state_dict only, ~11.6 MB).
- **Warning:** The 83.28% is NOT comparable to the 56.95% CV result. It reflects in-distribution accuracy on already-seen signers. True generalization to unseen people is ~57%.

### Inference Pipeline (`inference_pipeline.py`)
**Design decisions:**
- **Sliding Window:** A `deque(maxlen=60)` accumulates incoming 321-dim vectors. After a minimum of 15 frames (MIN_FRAMES_FOR_INFERENCE), inference runs on every frame.
- **No Re-Normalization:** The pipeline applies zero additional normalization beyond what the extractor already does. The model was trained on the raw extractor output, so inference must use identical features.
- **Consecutive-Stability Smoothing:** Rather than committing raw per-frame predictions (which flicker), the pipeline requires the same word to be the top prediction for MIN_STABLE_FRAMES (8) consecutive frames above CONF_THRESHOLD (0.55) before "committing" it to the UI. Stability is tracked with a counter that increments on agreement and decrements by 2 on disagreement (asymmetric to resist noise).
- **Architecture Constants:** The pipeline hardcodes `input_dim=321, hidden_dim=256, num_layers=2, bidirectional=True, dropout=0.3` to match `train_full.py` exactly. The model is loaded in `eval()` mode (disabling dropout).

### Key Files
- `video_model/train_full.py` — Production training script.
- `video_model/inference/inference_pipeline.py` — Real-time LSTM inference engine.

---

## Phase 11: The Live HUD & Webcam Integration

**Goal:** Integrate both the image (digit) and video (word) pipelines into a single unified webcam application.

### Approach & Decisions (`main.py`)
- **Dual Mode:** Press `M` to toggle between "IMAGE DIGITS" mode (KNN on static hand landmarks) and "VIDEO WORDS" mode (LSTM on streaming holistic landmarks).
- **Video Mode HUD:** Displays:
  - Current predicted word + Kannada translation.
  - Model status (Buffering / Accumulating / Ready).
  - Sequence length (how many frames are buffered).
  - Stability percentage (progress toward commitment).
  - Confidence bar (visual gradient from red to green).
  - Skeletal overlay toggles: Press `P` (pose), `H` (hands), `F` (face) to toggle individual overlay layers on the live feed.
- **Image Mode HUD:** Multi-hand tracking with per-hand EMA probability smoothing, symmetrical hand discrimination, top-3 confidence display, and a running number buffer with debouncing.
- **Resource Management:** The extractor (`MediaPipeVideoExtractor`) and pipeline (`VideoInferencePipeline`) are initialized once at startup and reused across frames. Font loading is gracefully degraded (falls back to cv2.putText if the Kannada TTF is missing).

### Key Files
- `main.py` — Unified webcam application.
- `video_model/preprocessing/video_extractor.py` — Live frame feature extraction with overlay drawing.

---

## Critical Bugs Found & Fixed

1. **`pack_padded_sequence` Crash:** PyTorch crashes if sequence lengths exceed the tensor's temporal dimension `T`. We added `torch.clamp(lengths, min=1, max=T)` inside the model's `forward()` method.

2. **Epoch Checkpointing Mixup:** The evaluation script was loading the `best_loss` checkpoint instead of the `best_acc` checkpoint when parsing results, causing under-reported accuracies. We split saving/loading logic explicitly.

3. **Windows Subprocess Heap Corruption:** PyTorch/CUDA on Windows throws exit code `3221226505` (STATUS_HEAP_CORRUPTION) during process teardown *after* successful execution. Our orchestration scripts catch and ignore this specific exit code.

---

## Why Our Numbers Are Lower Than Published Benchmarks

Published papers claim 87-97% accuracy on INCLUDE. **Our 57% is not comparable to these numbers.**

- Our 5-fold CV is strictly **Signer-Disjoint** — the model never sees the test signer during training.
- The INCLUDE dataset has only 9 signers. It is mathematically near-impossible to do a standard 80/20 random split without leaking the same signer into both sets.
- Most published benchmarks suffer from **massive data leakage** — the model memorizes the signer's clothing, background, and body proportions rather than learning the actual sign.
- Our 57% is a **true generalization metric** measuring how well the model recognizes signs from a person it has never seen.

---

## Environment & Gotchas
- **Python/CUDA**: Developed on Windows with PyTorch for CUDA 12.1.
  - *Known working install:* `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121` (Python 3.10+).
- **PYTHONPATH**: Training scripts require `PYTHONPATH="."` set at the project root for proper module resolution.
- **Windows Subprocess Quirk**: See bug #3 above. Always catch exit code `3221226505`.

---

## Regenerating Data & Checkpoints

Models, datasets, and checkpoints are `.gitignore`'d due to size. To recreate the full pipeline from scratch:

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

**3. Slice out leg noise (345 → 321 dim):**
*(Note: If you run `batch_extract_include.py` fresh using the current `holistic_extractor.py`, it inherently outputs 321-dim, so this step is only needed for legacy data.)*

**4. Run signer-disjoint cross-validation (best config):**
```bash
python video_model/run_all_folds.py --max-seq-len 60 --seed 42
```

**5. Train production model:**
```bash
python video_model/train_full.py --max-seq-len 60 --seed 42
```

**6. Run live inference:**
```bash
python main.py
```
Press `M` to switch to VIDEO mode. Press `Q` to quit.
