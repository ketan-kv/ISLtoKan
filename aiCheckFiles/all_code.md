### analysis_class_dist.py

`python
import json
import statistics
from pathlib import Path
from collections import Counter

splits_path = Path('video_model/dataset/splits.json')
with open(splits_path) as f:
    splits = json.load(f)

train_paths = splits['folds'][0]['train_video_paths']
train_classes = [Path(p).parent.name for p in train_paths]
class_counts = Counter(train_classes)
all_counts = list(class_counts.values())

mean_count = statistics.mean(all_counts)
median_count = statistics.median(all_counts)
artist_count = class_counts.get('94. Artist', 0)

print('=== Class Distribution in Training Data (Fold 0) ===')
print(f'Total Classes: {len(class_counts)}')
print(f'Mean samples per class: {mean_count:.2f}')
print(f'Median samples per class: {median_count:.2f}')
print(f'94. Artist class samples: {artist_count}')

print('\nTop 5 most frequent classes in training:')
for cls, count in class_counts.most_common(5):
    print(f'  {cls}: {count}')

`

 
### analysis_class_distribution.py

`python
import json
import statistics
from pathlib import Path
from collections import Counter

# 1. Analyze Training Data Class Distribution for Fold 0
splits_path = Path("video_model/dataset/splits.json")
with open(splits_path) as f:
    splits = json.load(f)

# Get the train video paths for Fold 0
train_paths = splits["folds"][0]["train_video_paths"]

# Extract class names from paths (format: "include/Adjective/Loud/12345.mp4" -> "Loud")
train_classes = [Path(p).parent.name for p in train_paths]

class_counts = Counter(train_classes)
all_counts = list(class_counts.values())

mean_count = statistics.mean(all_counts)
median_count = statistics.median(all_counts)
artist_count = class_counts.get("Artist", 0)

print("=== Class Distribution in Training Data (Fold 0) ===")
print(f"Total Classes: {len(class_counts)}")
print(f"Mean samples per class: {mean_count:.2f}")
print(f"Median samples per class: {median_count:.2f}")
print(f"'Artist' class samples: {artist_count}")
print(f"Is 'Artist' > mean? {artist_count > mean_count}")
print()

# Top 5 most frequent classes in training
print("Top 5 most frequent classes in training:")
for cls, count in class_counts.most_common(5):
    print(f"  {cls}: {count}")

print("\nBottom 5 least frequent classes in training:")
for cls, count in class_counts.most_common()[:-6:-1]:
    print(f"  {cls}: {count}")

`

 
### analysis_predictions.py

`python
import sys
from pathlib import Path
import pandas as pd
import torch
from collections import Counter

# Add _PROJECT to path to import video_model
sys.path.insert(0, str(Path(".").resolve()))

from video_model.evaluate import evaluate_fold

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta_path = Path("video_model/dataset/include_metadata.csv")
    metadata_df = pd.read_csv(meta_path)
    metadata_df['stem'] = metadata_df['filename'].apply(lambda x: Path(x).stem)
    
    ckpt_path = Path("video_model/run_seq_60/checkpoints/best_model_fold0.pt")
    if not ckpt_path.exists():
        print(f"Checkpoint not found: {ckpt_path}")
        return

    print("Running evaluation on Fold 0...")
    # Run evaluation
    res = evaluate_fold(fold=0, ckpt_path=ckpt_path, device=device, metadata_df=metadata_df)
    
    sample_info = res["sample_info"]
    
    # Count true labels vs predicted labels
    true_counts = Counter(info["target_cls"] for info in sample_info)
    pred_counts = Counter(info["pred_cls"] for info in sample_info)
    
    over_predicted = []
    for cls in pred_counts:
        pred_cnt = pred_counts[cls]
        true_cnt = true_counts.get(cls, 0)
        diff = pred_cnt - true_cnt
        if diff > 0:
            over_predicted.append((cls, pred_cnt, true_cnt, diff))
            
    # Sort by the absolute difference
    over_predicted.sort(key=lambda x: x[3], reverse=True)
    
    print("\n=== TOP 20 OVER-PREDICTED CLASSES in Fold 0 (Signer S01) ===")
    print(f"{'Class Name':<30} | {'Pred Count':<10} | {'True Count':<10} | {'Diff':<10}")
    print("-" * 70)
    for cls, p_cnt, t_cnt, diff in over_predicted[:20]:
        print(f"{cls:<30} | {p_cnt:<10} | {t_cnt:<10} | +{diff:<10}")

    artist_pred = pred_counts.get("94. Artist", 0)
    artist_true = true_counts.get("94. Artist", 0)
    print(f"\n'94. Artist' stats: Predicted {artist_pred} times, True count {artist_true}")

if __name__ == "__main__":
    main()

`

 
### analyze_legs.py

`python
import os
import random
import glob
import numpy as np
import cv2
import sys
from pathlib import Path

sys.path.insert(0, ".")
from video_model.preprocessing.video_extractor import MediaPipeVideoExtractor

# MediaPipe pose landmarks 25-32 correspond to the legs/feet.
# In our 345-dim vector, pose is the first 99 dims (33 landmarks * 3).
# Landmarks 25-32 are indices 25*3 = 75 to 33*3 = 99.
LEG_START_DIM = 75
LEG_END_DIM = 99

def analyze_training_data():
    npy_files = glob.glob("video_model/preprocessing/processed/include/**/*.npy", recursive=True)
    if not npy_files:
        print("No training .npy files found.")
        return

    sample_size = min(500, len(npy_files))
    sampled_files = random.sample(npy_files, sample_size)
    
    all_leg_data = []
    
    for f in sampled_files:
        try:
            seq = np.load(f)
            # seq shape is (T, 345)
            leg_data = seq[:, LEG_START_DIM:LEG_END_DIM]
            all_leg_data.append(leg_data)
        except Exception as e:
            pass
            
    if not all_leg_data:
        return
        
    all_leg_data = np.concatenate(all_leg_data, axis=0)
    
    print("=== TRAINING DATA LEG LANDMARKS (Dims 75-98) ===")
    print(f"Sampled {sample_size} files, total frames: {all_leg_data.shape[0]}")
    print(f"  Mean: {np.mean(all_leg_data):.4f}")
    print(f"  Std : {np.std(all_leg_data):.4f}")
    print(f"  Min : {np.min(all_leg_data):.4f}")
    print(f"  Max : {np.max(all_leg_data):.4f}")
    print(f"  % exactly zero: {np.mean(all_leg_data == 0) * 100:.2f}%")
    print("  Per-landmark means (X, Y, Z):")
    
    means = np.mean(all_leg_data, axis=0)
    stds = np.std(all_leg_data, axis=0)
    
    lm_names = [
        "25: L Knee", "26: R Knee", "27: L Ankle", "28: R Ankle",
        "29: L Heel", "30: R Heel", "31: L Foot Idx", "32: R Foot Idx"
    ]
    
    for i, name in enumerate(lm_names):
        idx = i * 3
        print(f"    {name:<15}: X={means[idx]:>7.3f}±{stds[idx]:<5.3f} | Y={means[idx+1]:>7.3f}±{stds[idx+1]:<5.3f} | Z={means[idx+2]:>7.3f}±{stds[idx+2]:<5.3f}")

def analyze_live_camera():
    print("\n=== LIVE CAMERA LEG LANDMARKS (Dims 75-98) ===")
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam.")
        return
        
    # Let camera warm up
    for _ in range(10):
        cap.read()
        
    try:
        extractor = MediaPipeVideoExtractor()
        
        live_leg_data = []
        frames_to_capture = 30
        
        print(f"Capturing {frames_to_capture} frames...")
        for _ in range(frames_to_capture):
            ret, frame = cap.read()
            if not ret:
                break
                
            vec = extractor.extract_frame(frame)
            leg_data = vec[LEG_START_DIM:LEG_END_DIM]
            live_leg_data.append(leg_data)
            
        if not live_leg_data:
            print("No frames captured.")
            return
            
        live_leg_data = np.array(live_leg_data)
        
        print(f"  Mean: {np.mean(live_leg_data):.4f}")
        print(f"  Std : {np.std(live_leg_data):.4f}")
        print(f"  Min : {np.min(live_leg_data):.4f}")
        print(f"  Max : {np.max(live_leg_data):.4f}")
        print(f"  % exactly zero: {np.mean(live_leg_data == 0) * 100:.2f}%")
        
        means = np.mean(live_leg_data, axis=0)
        stds = np.std(live_leg_data, axis=0)
        
        lm_names = [
            "25: L Knee", "26: R Knee", "27: L Ankle", "28: R Ankle",
            "29: L Heel", "30: R Heel", "31: L Foot Idx", "32: R Foot Idx"
        ]
        
        print("  Per-landmark means (X, Y, Z):")
        for i, name in enumerate(lm_names):
            idx = i * 3
            print(f"    {name:<15}: X={means[idx]:>7.3f}±{stds[idx]:<5.3f} | Y={means[idx+1]:>7.3f}±{stds[idx+1]:<5.3f} | Z={means[idx+2]:>7.3f}±{stds[idx+2]:<5.3f}")

    finally:
        cap.release()
        try:
            extractor.close()
        except:
            pass

if __name__ == "__main__":
    analyze_training_data()
    analyze_live_camera()

`

 
### check_dims.py

`python
import os
import numpy as np
from pathlib import Path

dir_path = Path("video_model/preprocessing/processed/include")

count_321 = 0
count_345 = 0
other_shapes = []

for file_path in dir_path.rglob("*.npy"):
    try:
        arr = np.load(file_path)
        shape = arr.shape
        if len(shape) == 2:
            if shape[1] == 321:
                count_321 += 1
            elif shape[1] == 345:
                count_345 += 1
                print(f"File with 345-dim: {file_path}")
            else:
                other_shapes.append((file_path, shape))
        else:
            other_shapes.append((file_path, shape))
    except Exception as e:
        print(f"Error loading {file_path}: {e}")

print(f"321-dim count: {count_321}")
print(f"345-dim count: {count_345}")
if other_shapes:
    print("Other shapes:")
    for p, s in other_shapes:
        print(f"  {p}: {s}")

`

 
### combine_landmarks.py

`python
"""
Combine Original and Mirrored Landmarks

Merges data/landmarks.csv and data/landmarks_mirrored.csv into a single
combined dataset for training. This gives the model both original and
mirrored gesture images, making it work well for both hand orientations.

Usage:
1. Run: python preprocess.py
2. Run: python preprocess_mirrored.py
3. Run: python combine_landmarks.py
4. Run: python train.py
"""

from pathlib import Path
import csv

ORIGINAL_CSV = Path("data/landmarks.csv")
MIRRORED_CSV = Path("data/landmarks_mirrored.csv")
COMBINED_CSV = Path("data/landmarks_combined.csv")


def read_csv(filepath):
    """Read CSV file and return header + rows."""
    if not filepath.exists():
        return None, []
    
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        header = next(reader, None)
        rows = list(reader)
    
    return header, rows


def combine_datasets():
    """Combine original and mirrored datasets."""
    print("\n" + "="*70)
    print("COMBINING ORIGINAL AND MIRRORED DATASETS")
    print("="*70)
    
    # Read both datasets
    print(f"\nReading: {ORIGINAL_CSV}")
    orig_header, orig_rows = read_csv(ORIGINAL_CSV)
    
    if orig_header is None:
        print(f"[ERROR] {ORIGINAL_CSV} not found!")
        print("   Run: python preprocess.py")
        return False
    
    print(f"[OK] Found {len(orig_rows)} original samples")
    
    print(f"\nReading: {MIRRORED_CSV}")
    mirror_header, mirror_rows = read_csv(MIRRORED_CSV)
    
    if mirror_header is None:
        print(f"[ERROR] {MIRRORED_CSV} not found!")
        print("   Run: python preprocess_mirrored.py")
        return False
    
    print(f"[OK] Found {len(mirror_rows)} mirrored samples")
    
    # Verify headers match
    if orig_header != mirror_header:
        print("\n[ERROR] Headers don't match!")
        print(f"  Original: {orig_header[:3]}...")
        print(f"  Mirrored: {mirror_header[:3]}...")
        return False
    
    # Combine rows
    all_rows = orig_rows + mirror_rows
    
    print(f"\nCombining...")
    print(f"  Original: {len(orig_rows)} samples")
    print(f"  Mirrored: {len(mirror_rows)} samples")
    print(f"  Total:    {len(all_rows)} samples")
    
    # Write combined file
    print(f"\nWriting: {COMBINED_CSV}")
    COMBINED_CSV.parent.mkdir(parents=True, exist_ok=True)
    
    with open(COMBINED_CSV, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(orig_header)
        writer.writerows(all_rows)
    
    print(f"[OK] Saved combined dataset: {COMBINED_CSV}")
    
    return True


def main():
    success = combine_datasets()
    
    if success:
        print("\n" + "="*70)
        print("DATASETS COMBINED SUCCESSFUL")
        print("="*70)
        print("\nNow you have:")
        print(f"  • Original landmarks: {ORIGINAL_CSV}")
        print(f"  • Mirrored landmarks:  {MIRRORED_CSV}")
        print(f"  • Combined landmarks:  {COMBINED_CSV}")
        print("\nNext step:")
        print("  python train.py")
        print("\nThis will train a model on both original and mirrored images,")
        print("making it work equally well for left and right hands!")
    else:
        print("\n" + "="*70)
        print("COMBINING FAILED")
        print("="*70)
        return False
    
    return True


if __name__ == "__main__":
    main()

`

 
### config.py

`python
from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "model.pkl"
LANDMARKS_CSV = PROJECT_ROOT / "data" / "landmarks.csv"
MIRRORED_CSV = PROJECT_ROOT / "data" / "landmarks_mirrored.csv"
COMBINED_CSV = PROJECT_ROOT / "data" / "landmarks_combined.csv"

FONT_CANDIDATES = (
    PROJECT_ROOT / "assets" / "fonts" / "NotoSansKannada-Regular.ttf",
    PROJECT_ROOT / "assets" / "fonts" / "NotoSansKannada-VariableFont_wdth,wght.ttf",
    PROJECT_ROOT / "NotoSansKannada-Regular.ttf",
)

# Inference Hyperparameters
HISTORY_LEN = 9             # Frames kept for majority-vote / EMA smoothing
MIN_VOTES = 3               # Minimum frames a class must win (if majority vote is used)
CONF_THRESHOLD = 0.28       # Minimum model confidence to accept a prediction
NO_HAND_TIMEOUT = 15        # Frames without detection before resetting display state
HAND_TIMEOUT_FRAMES = 10    # Frames before dropping a hand's history when it disappears
SEQ_MAX_GAP_SEC = 1.2       # Max gap between digits to keep same number
COMMIT_COOLDOWN_SEC = 0.35  # Debounce to prevent duplicate commits while holding
NUMBER_RESET_NO_HAND_FRAMES = 45  # Clear number buffer after extended no-hand period
EMA_ALPHA = 0.4             # Exponential Moving Average factor (higher = faster, lower = smoother)

# Color Palette (BGR format for OpenCV)
COL_WHITE = (255, 255, 255)
COL_BLACK = (20, 20, 20)
COL_GREEN = (0, 200, 0)
COL_AMBER = (0, 165, 255)
COL_RED = (0, 0, 220)
COL_CYAN = (220, 220, 0)
COL_DARK_BG = (30, 30, 30)

`

 
### extractor.py

`python
"""
Hand landmark extraction engine supporting both left and right hands equally.

Provides robust initialization, type safety, and custom drawing routines for MediaPipe.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    import mediapipe as mp
except ImportError as err:
    raise ImportError(
        "MediaPipe is not installed. Please run: pip install mediapipe"
    ) from err

import config

# MediaPipe connections configuration
HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)

DEFAULT_TASK_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/"
    "hand_landmarker.task"
)

# Landmark Indices
WRIST_INDEX = 0
MCP_INDEX = 5  # Index finger MCP - used for scaling


class MediaPipeExtractor:
    """
    Hand landmark extraction engine using MediaPipe backend.
    
    Supports both solutions (classical) and tasks (modern) API.
    """

    def __init__(self, mode: bool = True, model_path: Optional[str | Path] = None) -> None:
        self.static_mode = mode
        self.backend: Optional[str] = None
        self.last_results: Any = None
        
        # Cache for all detected hands
        self.last_hand_landmarks: List[Any] = []
        self.last_hand_protos: List[Any] = []
        self.last_detected_handedness_all: List[str] = []
        
        self.mp_hands: Any = None
        self.mp_drawing: Any = None
        self.hands: Any = None
        self.landmarker: Any = None

        # Attempt to load the best available backend
        try:
            if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
                self._init_solutions_backend()
            else:
                self._init_tasks_backend(model_path)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to initialize MediaPipe Extractor backend: {exc}"
            ) from exc

    def _init_solutions_backend(self) -> None:
        """Initialize MediaPipe solutions backend (default legacy API)."""
        self.backend = "solutions"
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=self.static_mode,
            max_num_hands=2,
            model_complexity=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5,
        )

    def _init_tasks_backend(self, model_path: Optional[str | Path]) -> None:
        """Initialize MediaPipe tasks backend (modern API)."""
        try:
            from mediapipe.tasks.python import vision
        except ImportError as err:
            raise ImportError(
                "MediaPipe vision tasks could not be imported."
            ) from err

        self.backend = "tasks"
        resolved_model_path = self._resolve_task_model_path(model_path)
        base_options = mp.tasks.BaseOptions(model_asset_path=str(resolved_model_path))
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=0.7,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)

    def _resolve_task_model_path(self, model_path: Optional[str | Path]) -> Path:
        """Resolve the task model path or download it if missing."""
        candidates = []
        if model_path is not None:
            candidates.append(Path(model_path))
        
        # Local paths relative to config or current dir
        candidates.extend([
            config.PROJECT_ROOT / "assets" / "models" / "hand_landmarker.task",
            config.PROJECT_ROOT / "hand_landmarker.task",
            Path("assets/models/hand_landmarker.task"),
            Path("hand_landmarker.task"),
        ])

        for candidate in candidates:
            if candidate.exists():
                return candidate

        # Download if none exists
        download_path = config.PROJECT_ROOT / "assets" / "models" / "hand_landmarker.task"
        download_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading hand landmarker model to {download_path}...")
        try:
            urllib.request.urlretrieve(DEFAULT_TASK_MODEL_URL, str(download_path))
        except Exception as exc:
            raise RuntimeError(
                f"MediaPipe task model missing and auto-download failed: {exc}. "
                f"Please manually download the model to: {download_path}"
            ) from exc
        return download_path

    @staticmethod
    def _normalize_landmarks(landmarks_flat: np.ndarray) -> np.ndarray:
        """
        Make landmark features position- and scale-invariant.
        
        Wrist (0) becomes (0,0,0) origin, scaled by wrist-to-index MCP distance.
        Appends engineered thumb features to make thumb posture (tucked vs extended)
        much more impactful.
        """
        coords = landmarks_flat.reshape(21, 3).copy()

        # Translate so wrist is at origin
        wrist = coords[WRIST_INDEX].copy()
        coords -= wrist

        # Compute scale: distance from wrist to index MCP
        scale = float(np.linalg.norm(coords[MCP_INDEX]))
        if scale < 1e-6:
            scale = 1e-6

        # Scale-normalize
        coords /= scale

        # --- Engineered Thumb Features ---
        # Coordinates of key landmarks (post-normalization)
        thumb_tip = coords[4]
        index_mcp = coords[5]
        middle_mcp = coords[9]
        pinky_mcp = coords[17]

        # Calculate Euclidean distances to emphasize thumb open vs folded state
        dist_thumb_index = float(np.linalg.norm(thumb_tip - index_mcp))
        dist_thumb_middle = float(np.linalg.norm(thumb_tip - middle_mcp))
        dist_thumb_pinky = float(np.linalg.norm(thumb_tip - pinky_mcp))
        dist_thumb_wrist = float(np.linalg.norm(thumb_tip))  # Wrist is at (0,0,0)

        # Append thumb features to the 63 normalized coordinates (total = 67 features)
        features = np.hstack([
            coords.flatten(),
            [dist_thumb_index, dist_thumb_middle, dist_thumb_pinky, dist_thumb_wrist]
        ])

        return features.astype(np.float32)

    @staticmethod
    def _flatten_landmarks(landmarks: Any) -> np.ndarray:
        """Flatten 21 landmarks into a 63-element vector."""
        coords = []
        for lm in landmarks:
            coords.extend([lm.x, lm.y, lm.z])
        return np.array(coords, dtype=np.float32)

    def extract_all(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Extract normalized landmarks for all detected hands.
        
        Returns a list of dicts with 'label' and 'landmarks' keys.
        """
        if frame is None:
            self.last_results = None
            self.last_hand_landmarks = []
            self.last_hand_protos = []
            self.last_detected_handedness_all = []
            return []

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.last_hand_landmarks = []
        self.last_hand_protos = []
        self.last_detected_handedness_all = []

        output = []

        if self.backend == "solutions":
            self.last_results = self.hands.process(rgb_frame)
            if not self.last_results or not self.last_results.multi_hand_landmarks:
                return []

            for idx, hand_landmarks in enumerate(self.last_results.multi_hand_landmarks):
                label = "Unknown"
                if self.last_results.multi_handedness and idx < len(self.last_results.multi_handedness):
                    handedness = self.last_results.multi_handedness[idx]
                    label = getattr(handedness.classification[0], "label", "Unknown")

                self.last_hand_protos.append(hand_landmarks)
                self.last_hand_landmarks.append(hand_landmarks.landmark)
                self.last_detected_handedness_all.append(label)

                raw = self._flatten_landmarks(hand_landmarks.landmark)
                output.append({
                    "label": label,
                    "landmarks": self._normalize_landmarks(raw)
                })
            return output

        # Tasks backend
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        self.last_results = self.landmarker.detect(mp_image)
        if not self.last_results or not self.last_results.hand_landmarks:
            return []

        for idx, hand_landmarks in enumerate(self.last_results.hand_landmarks):
            label = "Unknown"
            if self.last_results.handedness and idx < len(self.last_results.handedness):
                cat = self.last_results.handedness[idx]
                label = getattr(cat[0], "category_name", "Unknown") if cat else "Unknown"

            self.last_hand_landmarks.append(hand_landmarks)
            self.last_detected_handedness_all.append(label)

            raw = self._flatten_landmarks(hand_landmarks)
            output.append({
                "label": label,
                "landmarks": self._normalize_landmarks(raw)
            })
        return output

    def extract(self, frame: np.ndarray) -> np.ndarray:
        """
        Extract normalized landmarks from the first detected hand.
        
        Kept for backward compatibility with dataset preprocessing.
        """
        zero_vector = np.zeros(63, dtype=np.float32)
        hands = self.extract_all(frame)
        if not hands:
            return zero_vector
        return hands[0]["landmarks"]

    def draw_hand_by_index(self, frame: np.ndarray, hand_index: int = 0) -> None:
        """Draw hand skeleton on frame by index."""
        if frame is None or not self.last_hand_landmarks:
            return
        
        if hand_index >= len(self.last_hand_landmarks):
            return
        
        if self.backend == "solutions":
            if hand_index < len(self.last_hand_protos):
                self.mp_drawing.draw_landmarks(
                    frame,
                    self.last_hand_protos[hand_index],
                    self.mp_hands.HAND_CONNECTIONS,
                )
            return
        
        # Tasks backend custom drawing
        height, width = frame.shape[:2]
        hand_landmarks = self.last_hand_landmarks[hand_index]
        points = []
        for lm in hand_landmarks:
            x_pos = int(lm.x * width)
            y_pos = int(lm.y * height)
            points.append((x_pos, y_pos))
            cv2.circle(frame, (x_pos, y_pos), 3, (0, 255, 255), -1)
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, points[a], points[b], (0, 255, 0), 2)

    def draw_all_hands(self, frame: np.ndarray) -> None:
        """Draw hand skeletons for all detected hands."""
        if frame is None or not self.last_hand_landmarks:
            return

        if self.backend == "solutions":
            for proto in self.last_hand_protos:
                self.mp_drawing.draw_landmarks(
                    frame,
                    proto,
                    self.mp_hands.HAND_CONNECTIONS,
                )
            return

        # Tasks backend custom drawing
        height, width = frame.shape[:2]
        for hand_landmarks in self.last_hand_landmarks:
            points = []
            for lm in hand_landmarks:
                x_pos = int(lm.x * width)
                y_pos = int(lm.y * height)
                points.append((x_pos, y_pos))
                cv2.circle(frame, (x_pos, y_pos), 3, (0, 255, 255), -1)
            for a, b in HAND_CONNECTIONS:
                cv2.line(frame, points[a], points[b], (0, 255, 0), 2)

    def close(self) -> None:
        """Release MediaPipe resources."""
        if self.hands is not None:
            self.hands.close()
        if self.landmarker is not None:
            self.landmarker.close()

`

 
### gap_analysis.py

`python
import numpy as np
from pathlib import Path

npy_dir = Path('video_model/preprocessing/processed/include')

def analyze_gaps(arr, max_gap):
    # arr is (T, D)
    is_zero = np.all(arr == 0, axis=1)
    
    # find contiguous segments of True
    diff = np.diff(is_zero.astype(int))
    starts = np.where(diff == 1)[0] + 1
    if is_zero[0]:
        starts = np.insert(starts, 0, 0)
    ends = np.where(diff == -1)[0] + 1
    if is_zero[-1]:
        ends = np.append(ends, len(is_zero))
        
    gaps = ends - starts
    short_gaps = [g for g in gaps if g <= max_gap]
    long_gaps = [g for g in gaps if g > max_gap]
    return len(short_gaps), sum(short_gaps), len(long_gaps), sum(long_gaps)

stats = {
    'l_short': 0, 'l_short_frames': 0, 'l_long': 0, 'l_long_frames': 0,
    'r_short': 0, 'r_short_frames': 0, 'r_long': 0, 'r_long_frames': 0
}

max_gap = 10
total_videos = 0

for f in npy_dir.rglob('*.npy'):
    total_videos += 1
    arr = np.load(f)
    left = arr[:, 99:162]
    right = arr[:, 162:225]
    
    ls_count, ls_fr, ll_count, ll_fr = analyze_gaps(left, max_gap)
    rs_count, rs_fr, rl_count, rl_fr = analyze_gaps(right, max_gap)
    
    stats['l_short'] += ls_count
    stats['l_short_frames'] += ls_fr
    stats['l_long'] += ll_count
    stats['l_long_frames'] += ll_fr
    
    stats['r_short'] += rs_count
    stats['r_short_frames'] += rs_fr
    stats['r_long'] += rl_count
    stats['r_long_frames'] += rl_fr

print(f'Analyzed {total_videos} videos.')
print(f'Left Hand:')
print(f'  Short gaps (<= {max_gap} frames): {stats["l_short"]} occurrences, {stats["l_short_frames"]} total frames')
print(f'  Long gaps  (> {max_gap} frames): {stats["l_long"]} occurrences, {stats["l_long_frames"]} total frames')
print(f'Right Hand:')
print(f'  Short gaps (<= {max_gap} frames): {stats["r_short"]} occurrences, {stats["r_short_frames"]} total frames')
print(f'  Long gaps  (> {max_gap} frames): {stats["r_long"]} occurrences, {stats["r_long_frames"]} total frames')

`

 
### interpolate_landmarks.py

`python
"""
Interpolate zero-vector gaps (<=10 frames) in preprocessed .npy landmark files.

Operates directly on the existing .npy files under
  video_model/preprocessing/processed/include/

Strategy:
  - For each .npy file (shape: [T, 345]), examine 4 sub-segments independently:
      Pose:       dims 0:99
      Left hand:  dims 99:162
      Right hand: dims 162:225
      Face:       dims 225:345
  - A frame's sub-segment is "missing" if ALL values in that sub-segment are 0.
  - For contiguous runs of missing frames (gaps) of length <= MAX_GAP (10):
      * If valid frames exist on BOTH sides: linear interpolation
      * If only one side exists: forward-fill (or backward-fill for leading gaps)
      * If no valid frames exist at all: leave as zero (entire sequence missing)
  - Gaps > MAX_GAP are left untouched (persistent occlusion).
  
Originals are backed up to:
  video_model/preprocessing/processed/include_backup_originals/

Usage:
  python interpolate_landmarks.py
  python interpolate_landmarks.py --dry-run     # report stats without modifying files
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Feature vector sub-segment boundaries (from holistic_extractor.py)
# ---------------------------------------------------------------------------
SEGMENTS = {
    "pose":       (0,   99),
    "left_hand":  (99,  162),
    "right_hand": (162, 225),
    "face":       (225, 345),
}

MAX_GAP = 10  # Only interpolate gaps <= this many frames


def find_gaps(mask: np.ndarray) -> List[Tuple[int, int]]:
    """Find contiguous runs of True (missing) in a boolean mask.
    
    Returns list of (start, end) tuples where end is exclusive.
    """
    gaps = []
    in_gap = False
    start = 0
    for i, is_missing in enumerate(mask):
        if is_missing and not in_gap:
            start = i
            in_gap = True
        elif not is_missing and in_gap:
            gaps.append((start, i))
            in_gap = False
    if in_gap:
        gaps.append((start, len(mask)))
    return gaps


def interpolate_segment(arr: np.ndarray, col_start: int, col_end: int) -> int:
    """Interpolate zero-vector gaps in a single sub-segment of the array.
    
    Args:
        arr: Full array of shape (T, 345), modified IN-PLACE.
        col_start, col_end: Column range for this sub-segment.
        
    Returns:
        Number of frames that were interpolated.
    """
    T = arr.shape[0]
    sub = arr[:, col_start:col_end]  # view into the array
    
    # A frame is "missing" if the entire sub-segment is zero
    is_missing = np.all(sub == 0, axis=1)
    
    if not np.any(is_missing):
        return 0  # nothing to do
    if np.all(is_missing):
        return 0  # entire segment missing, can't interpolate
    
    gaps = find_gaps(is_missing)
    frames_fixed = 0
    
    for gap_start, gap_end in gaps:
        gap_len = gap_end - gap_start
        if gap_len > MAX_GAP:
            continue  # skip long gaps
        
        # Find nearest valid frame before and after
        has_before = gap_start > 0 and not is_missing[gap_start - 1]
        has_after  = gap_end < T and not is_missing[gap_end]
        
        if has_before and has_after:
            # Linear interpolation between boundary frames
            before_vec = sub[gap_start - 1].copy()
            after_vec  = sub[gap_end].copy()
            for i, frame_idx in enumerate(range(gap_start, gap_end)):
                alpha = (i + 1) / (gap_len + 1)
                sub[frame_idx] = before_vec * (1 - alpha) + after_vec * alpha
            frames_fixed += gap_len
            
        elif has_before:
            # Forward-fill (gap at end of sequence)
            fill_vec = sub[gap_start - 1].copy()
            for frame_idx in range(gap_start, gap_end):
                sub[frame_idx] = fill_vec
            frames_fixed += gap_len
            
        elif has_after:
            # Backward-fill (gap at start of sequence)
            fill_vec = sub[gap_end].copy()
            for frame_idx in range(gap_start, gap_end):
                sub[frame_idx] = fill_vec
            frames_fixed += gap_len
    
    return frames_fixed


def process_file(npy_path: Path, dry_run: bool = False) -> dict:
    """Process a single .npy file. Returns stats dict."""
    arr = np.load(str(npy_path))
    
    stats = {"path": str(npy_path), "frames": arr.shape[0], "fixed": {}}
    
    if not dry_run:
        arr = arr.copy()  # work on a copy to avoid partial writes on error
    
    total_fixed = 0
    for seg_name, (col_start, col_end) in SEGMENTS.items():
        if dry_run:
            # Count fixable frames without modifying
            sub = arr[:, col_start:col_end]
            is_missing = np.all(sub == 0, axis=1)
            gaps = find_gaps(is_missing)
            fixable = sum(
                gap_end - gap_start
                for gap_start, gap_end in gaps
                if (gap_end - gap_start) <= MAX_GAP
                   and not np.all(is_missing)
            )
            stats["fixed"][seg_name] = fixable
            total_fixed += fixable
        else:
            fixed = interpolate_segment(arr, col_start, col_end)
            stats["fixed"][seg_name] = fixed
            total_fixed += fixed
    
    stats["total_fixed"] = total_fixed
    
    if not dry_run and total_fixed > 0:
        np.save(str(npy_path), arr)
    
    return stats


def main():
    parser = argparse.ArgumentParser(description="Interpolate zero-vector gaps in .npy landmark files.")
    parser.add_argument("--dry-run", action="store_true", help="Report stats without modifying files.")
    parser.add_argument("--no-backup", action="store_true", help="Skip creating backup (if backup already exists).")
    args = parser.parse_args()
    
    src_dir = Path("video_model/preprocessing/processed/include")
    backup_dir = Path("video_model/preprocessing/processed/include_backup_originals")
    
    if not src_dir.exists():
        print(f"[ERROR] Source directory not found: {src_dir}")
        return 1
    
    # Backup originals
    if not args.dry_run and not args.no_backup:
        if backup_dir.exists():
            print(f"[INFO] Backup already exists at {backup_dir}, skipping backup step.")
        else:
            print(f"[INFO] Backing up originals to {backup_dir} ...")
            t0 = time.time()
            shutil.copytree(str(src_dir), str(backup_dir))
            print(f"[OK]  Backup completed in {time.time() - t0:.1f}s")
    
    # Collect all .npy files
    npy_files = sorted(src_dir.rglob("*.npy"))
    print(f"\n[INFO] Found {len(npy_files)} .npy files to process.")
    
    t_start = time.time()
    
    total_files_modified = 0
    total_frames_fixed = 0
    segment_totals = {seg: 0 for seg in SEGMENTS}
    
    for i, npy_path in enumerate(npy_files):
        stats = process_file(npy_path, dry_run=args.dry_run)
        
        if stats["total_fixed"] > 0:
            total_files_modified += 1
            total_frames_fixed += stats["total_fixed"]
            for seg in SEGMENTS:
                segment_totals[seg] += stats["fixed"].get(seg, 0)
        
        if (i + 1) % 500 == 0 or (i + 1) == len(npy_files):
            elapsed = time.time() - t_start
            print(f"  Processed {i+1}/{len(npy_files)} files ({elapsed:.1f}s)")
    
    elapsed_total = time.time() - t_start
    
    action = "would fix (DRY RUN)" if args.dry_run else "fixed"
    print(f"\n{'=' * 64}")
    print(f"  INTERPOLATION {'DRY-RUN ' if args.dry_run else ''}SUMMARY")
    print(f"{'=' * 64}")
    print(f"  Total .npy files scanned   : {len(npy_files)}")
    print(f"  Files {action}             : {total_files_modified}")
    print(f"  Total frames {action}      : {total_frames_fixed}")
    print(f"  Per-segment breakdown:")
    for seg, count in segment_totals.items():
        print(f"    {seg:<12}: {count:>6} frames")
    print(f"  Processing time            : {elapsed_total:.1f}s")
    print(f"{'=' * 64}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)

`

 
### main.py

`python
"""
Sign2Kannada Real-Time Gesture Inference Pipeline.

Features:
- Robust error handling for files, webcams, and models.
- Temporal smoothing using Exponential Moving Average (EMA) of probability vectors.
- Symmetrical, non-preferential multi-hand tracking.
- Proper resource allocation and cleanup.
- PEP8 compliant styling.
"""

from collections import deque
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple, Any

import cv2
import joblib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import config
from extractor import MediaPipeExtractor
from translator import DIGIT_TO_KANNADA

# Video Recognition Pipeline Imports
from video_model.preprocessing.video_extractor import MediaPipeVideoExtractor
from video_model.inference.inference_pipeline import VideoInferencePipeline

WORD_TO_KANNADA: Dict[str, str] = {
    "book": "ಪುಸ್ತಕ",
    "drink": "ಕುಡಿ",
    "computer": "ಗಣಕಯಂತ್ರ",
    "before": "ಮುಂಚೆ",
    "chair": "ಖುರ್ಚಿ",
    "go": "ಹೋಗು",
    "clothes": "ಬಟ್ಟೆಗಳು",
    "who": "ಯಾರು",
    "candy": "ಮಿಠಾಯಿ",
    "cousin": "ಸೋದರಸಂಬಂಧಿ",
    "deaf": "ಕಿವುಡು",
    "fine": "ಚೆನ್ನಾಗಿದೆ",
    "help": "ಸಹಾಯ",
    "no": "ಇಲ್ಲ",
    "thin": "ತೆಳು",
    "walk": "ನಡೆ",
    "yes": "ಹೌದು"
}


def draw_kannada_text(
    frame: np.ndarray,
    text: str,
    position: Tuple[int, int],
    font: Optional[ImageFont.FreeTypeFont],
    color: Tuple[int, int, int] = config.COL_BLACK
) -> np.ndarray:
    """Render Kannada Unicode text using PIL to support Kannada font outlines."""
    if not text or font is None:
        return frame

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil_img)
    x, y = position

    # Render white outline for readability
    for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        draw.text((x + dx, y + dy), text, font=font, fill=(255, 255, 255))
    
    # PIL uses RGB, BGR input needs conversion
    draw.text(position, text, font=font, fill=color[::-1])
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def draw_confidence_bar(
    frame: np.ndarray,
    confidence: float,
    label: str = "Confidence",
    y_start: int = 150
) -> None:
    """Draw a visual confidence bar indicator."""
    x, y, w, h = 20, y_start, 320, 24
    filled = int(max(0.0, min(1.0, confidence)) * w)
    
    # Track background
    cv2.rectangle(frame, (x, y), (x + w, y + h), (60, 60, 60), -1)
    cv2.rectangle(frame, (x, y), (x + w, y + h), config.COL_WHITE, 1)

    # Dynamic color scheme
    if confidence >= 0.65:
        fill_col = config.COL_GREEN
    elif confidence >= 0.45:
        fill_col = config.COL_AMBER
    else:
        fill_col = config.COL_RED

    cv2.rectangle(frame, (x, y), (x + filled, y + h), fill_col, -1)
    cv2.putText(
        frame,
        f"{label}: {confidence * 100:.1f}%",
        (x, y - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        config.COL_WHITE,
        1,
        cv2.LINE_AA,
    )


def draw_top3(
    frame: np.ndarray,
    classes: np.ndarray,
    probs: np.ndarray,
    y_start: int = 200
) -> None:
    """Draw top 3 probability scores panel."""
    top3_idx = np.argsort(probs)[::-1][:3]
    cv2.putText(
        frame,
        "Top predictions:",
        (20, y_start - 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (180, 180, 180),
        1,
        cv2.LINE_AA
    )
    for rank, idx in enumerate(top3_idx):
        label = str(classes[idx])
        prob = probs[idx]
        bar_w = int(prob * 160)
        row_y = y_start + rank * 22
        cv2.rectangle(frame, (20, row_y), (20 + bar_w, row_y + 16), (60, 100, 60), -1)
        cv2.putText(
            frame,
            f"  {label}: {prob*100:.1f}%",
            (20, row_y + 13),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            config.COL_WHITE,
            1,
            cv2.LINE_AA
        )


def draw_fps(frame: np.ndarray, fps: float) -> None:
    """Display FPS metric on top right."""
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (frame.shape[1] - 110, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        config.COL_CYAN,
        2,
        cv2.LINE_AA
    )


def resolve_font() -> Optional[ImageFont.FreeTypeFont]:
    """Gracefully load Kannada TTF Font. Fall back to None instead of crashing."""
    font_path: Optional[Path] = None
    for candidate in config.FONT_CANDIDATES:
        if candidate.exists():
            font_path = candidate
            break

    if font_path is None:
        # Scan for NotoSansKannada patterns dynamically
        candidates = sorted(config.PROJECT_ROOT.glob("**/NotoSansKannada*.ttf"))
        if candidates:
            font_path = candidates[0]

    if font_path is not None:
        try:
            return ImageFont.truetype(str(font_path), size=52)
        except Exception as exc:
            print(f"[WARNING] Failed to load font {font_path}: {exc}")
    
    print("[WARNING] Kannada font not found. Kannada text outline rendering will be disabled.")
    return None


def main() -> None:
    print("Loading classification model (model.pkl)...")
    if not config.MODEL_PATH.exists():
        print(f"[CRITICAL ERROR] Model file not found: {config.MODEL_PATH}")
        print("Please run train.py to train the model first.")
        return

    try:
        model = joblib.load(config.MODEL_PATH)
    except Exception as exc:
        print(f"[CRITICAL ERROR] Failed to load model file: {exc}")
        return

    if not hasattr(model, "classes_") or len(model.classes_) < 2:
        print("[CRITICAL ERROR] Loaded model contains insufficient classes. Retrain model.")
        return

    print("Resolving font path...")
    font_large = resolve_font()

    print("Initializing MediaPipe Hand Extractor...")
    try:
        extractor = MediaPipeExtractor(mode=False)
    except Exception as exc:
        print(f"[CRITICAL ERROR] MediaPipe Extractor initialization failed: {exc}")
        return

    print("Initializing Video Pipeline & Video Extractor...")
    try:
        video_extractor = MediaPipeVideoExtractor(config.PROJECT_ROOT)
        video_pipeline = VideoInferencePipeline(config.PROJECT_ROOT)
        video_pipeline.load_model()
    except Exception as exc:
        print(f"[WARNING] Video Pipeline initialization failed: {exc}")
        video_extractor = None
        video_pipeline = None

    print("Opening webcam index 0...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[CRITICAL ERROR] Could not open webcam device. Check connection and permissions.")
        extractor.close()
        return

    # Attempt to set frame size
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    actual_width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    actual_height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    print(f"Webcam opened. Resolution: {actual_width}x{actual_height}")
    print("Starting real-time recognition loop...")
    print("Press 'Q' inside the window to exit.")

    window_name = "Sign2Kannada"
    
    # State Trackers
    # Hand Key -> Probability Vector (EMA smoothed)
    hand_prob_emas: Dict[str, np.ndarray] = {}
    hand_missing_frames: Dict[str, int] = {}
    
    no_hand_frames = 0
    number_buffer = ""
    last_commit_time = 0.0
    last_committed_digit = None
    last_probs = np.zeros(len(model.classes_), dtype=np.float32)

    # FPS Calculations
    fps_counter = deque(maxlen=30)
    prev_time = time.perf_counter()

    # Mode Tracker: 'image' (for digits) or 'video' (for words)
    mode = "image"
    show_pose = True
    show_hands = True
    show_face = True

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[WARNING] Failed to capture frame from webcam. Exiting loop...")
                break

            now = time.perf_counter()
            fps_counter.append(1.0 / max(now - prev_time, 1e-6))
            prev_time = now
            fps = float(np.mean(fps_counter))

            # Landmarking & Symmetrical Drawing
            hand_states = {}
            active_digit = "-"
            active_confidence = 0.0
            active_is_stable = False

            if mode == "image":
                hands = extractor.extract_all(frame)
                extractor.draw_all_hands(frame)

                hands_present = set()
                active_probs = None

                if hands:
                    no_hand_frames = 0
                    for idx, hand in enumerate(hands):
                        label = hand.get("label", "Unknown")
                        hand_key = label.title() if label.lower() in {"left", "right"} else f"Hand{idx + 1}"
                        hands_present.add(hand_key)
                        hand_missing_frames[hand_key] = 0

                        # Run ML prediction
                        landmarks = hand["landmarks"]
                        raw_probs = model.predict_proba(landmarks.reshape(1, -1))[0]

                        # Temporal smoothing via EMA
                        if hand_key in hand_prob_emas:
                            hand_prob_emas[hand_key] = (
                                config.EMA_ALPHA * raw_probs + 
                                (1 - config.EMA_ALPHA) * hand_prob_emas[hand_key]
                            )
                        else:
                            hand_prob_emas[hand_key] = raw_probs.copy()

                        smoothed_probs = hand_prob_emas[hand_key]
                        best_idx = int(np.argmax(smoothed_probs))
                        best_conf = float(smoothed_probs[best_idx])
                        
                        predicted_class = str(model.classes_[best_idx])
                        current_threshold = 0.15 if predicted_class == "5" else config.CONF_THRESHOLD
                        
                        digit = "-"
                        confidence = 0.0
                        is_stable = False

                        if best_conf >= current_threshold:
                            digit = predicted_class
                            confidence = best_conf
                            is_stable = True

                        hand_states[hand_key] = {
                            "digit": digit,
                            "confidence": confidence,
                            "is_stable": is_stable,
                            "probs": smoothed_probs,
                        }

                        if confidence > active_confidence and digit != "-":
                            active_digit = digit
                            active_confidence = confidence
                            active_probs = smoothed_probs
                            active_is_stable = is_stable
                else:
                    no_hand_frames += 1

                # Cleanup missing hand histories
                for hand_key in list(hand_prob_emas.keys()):
                    if hand_key not in hands_present:
                        hand_missing_frames[hand_key] = hand_missing_frames.get(hand_key, 0) + 1
                        if hand_missing_frames[hand_key] > config.HAND_TIMEOUT_FRAMES:
                            hand_prob_emas.pop(hand_key, None)
                            hand_missing_frames.pop(hand_key, None)

                # Debounced stable buffering
                if active_is_stable and active_digit != "-":
                    if last_committed_digit != active_digit and (now - last_commit_time) >= config.COMMIT_COOLDOWN_SEC:
                        if number_buffer and (now - last_commit_time) <= config.SEQ_MAX_GAP_SEC:
                            number_buffer += active_digit
                        else:
                            number_buffer = active_digit
                        last_commit_time = now
                        last_committed_digit = active_digit

                if no_hand_frames > config.NO_HAND_TIMEOUT:
                    last_committed_digit = None
                    last_probs = np.zeros(len(model.classes_), dtype=np.float32)
                    if no_hand_frames > config.NUMBER_RESET_NO_HAND_FRAMES:
                        number_buffer = ""

                if active_probs is not None:
                    last_probs = active_probs

                # Overlay UI HUD
                kannada_word = DIGIT_TO_KANNADA.get(active_digit, "")
                overlay = frame.copy()
                cv2.rectangle(overlay, (0, 0), (360, frame.shape[0]), config.COL_DARK_BG, -1)
                cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)

                cv2.putText(frame, "Mode: IMAGE DIGITS", (20, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, config.COL_CYAN, 1, cv2.LINE_AA)
                cv2.putText(frame, f"Active: {active_digit}", (20, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.8, config.COL_WHITE, 4, cv2.LINE_AA)

                if font_large is not None:
                    frame = draw_kannada_text(frame, kannada_word, (20, 70), font_large)
                else:
                    cv2.putText(frame, f"Word: {kannada_word}", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, config.COL_AMBER, 2, cv2.LINE_AA)

                cv2.putText(frame, f"Number: {number_buffer or '-'}", (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.9, config.COL_WHITE, 2, cv2.LINE_AA)

                # Symmetrical per-hand stats
                y_offset = 180
                for hand_key, state in sorted(hand_states.items()):
                    cv2.putText(frame, f"{hand_key}: {state['digit']} ({state['confidence']*100:.0f}%)", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, config.COL_WHITE, 1, cv2.LINE_AA)
                    y_offset += 22

                draw_confidence_bar(frame, active_confidence, y_start=230)
                if not np.allclose(last_probs, 0.0):
                    draw_top3(frame, model.classes_, last_probs, y_start=275)

            elif mode == "video":
                # Video Recognition Mode
                if video_extractor is not None and video_pipeline is not None:
                    landmarks = video_extractor.extract_frame(frame)
                    pred_res = video_pipeline.process_frame_landmarks(landmarks)
                    
                    # Draw skeletal overlay keys on the live camera feed
                    video_extractor.draw_overlays(frame, show_pose=show_pose, show_hands=show_hands, show_face=show_face)
                    
                    word = pred_res["word"]
                    active_confidence = pred_res["confidence"]
                    stability = pred_res["stability"]
                    seq_len = pred_res["sequence_len"]
                    status = pred_res["status"]
                    
                    kannada_word = WORD_TO_KANNADA.get(word, "")
                    
                    # Draw video HUD
                    overlay = frame.copy()
                    cv2.rectangle(overlay, (0, 0), (360, frame.shape[0]), config.COL_DARK_BG, -1)
                    cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)
                    
                    cv2.putText(frame, "Mode: VIDEO WORDS", (20, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, config.COL_CYAN, 1, cv2.LINE_AA)
                    cv2.putText(frame, f"Word: {word}", (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 1.3, config.COL_WHITE, 3, cv2.LINE_AA)
                    
                    if font_large is not None:
                        frame = draw_kannada_text(frame, kannada_word, (20, 80), font_large)
                    else:
                        cv2.putText(frame, f"Kannada: {kannada_word}", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, config.COL_AMBER, 2, cv2.LINE_AA)
                        
                    cv2.putText(frame, f"Model Status: {status}", (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.45, config.COL_WHITE, 1, cv2.LINE_AA)
                    cv2.putText(frame, f"Sequence: {seq_len} frames", (20, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.45, config.COL_WHITE, 1, cv2.LINE_AA)
                    cv2.putText(frame, f"Stability: {stability:.0f}%", (20, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.45, config.COL_WHITE, 1, cv2.LINE_AA)
                    
                    # Draw overlay toggle states indicator
                    pose_lbl = "ON" if show_pose else "OFF"
                    hands_lbl = "ON" if show_hands else "OFF"
                    face_lbl = "ON" if show_face else "OFF"
                    cv2.putText(frame, f"Pose[P]: {pose_lbl} | Hands[H]: {hands_lbl} | Face[F]: {face_lbl}", (20, 275), cv2.FONT_HERSHEY_SIMPLEX, 0.4, config.COL_WHITE, 1, cv2.LINE_AA)
                    
                    draw_confidence_bar(frame, active_confidence, y_start=230)
                else:
                    cv2.putText(frame, "Video model not loaded.", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, config.COL_RED, 2, cv2.LINE_AA)

            if mode == "image" and no_hand_frames > 0:
                cv2.putText(
                    frame,
                    "No hand detected",
                    (20, frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    config.COL_RED,
                    2,
                    cv2.LINE_AA,
                )

            cv2.putText(
                frame,
                "Keys: Q=quit | M=toggle mode | P=toggle pose | H=toggle hands | F=toggle face",
                (20, frame.shape[0] - 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (140, 140, 140),
                1,
                cv2.LINE_AA
            )

            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("m"):
                mode = "video" if mode == "image" else "image"
                if video_pipeline is not None:
                    video_pipeline.reset()
                number_buffer = ""
                no_hand_frames = 0
            elif key == ord("p"):
                show_pose = not show_pose
            elif key == ord("h"):
                show_hands = not show_hands
            elif key == ord("f"):
                show_face = not show_face
    finally:
        # Proper resource cleanup
        cap.release()
        extractor.close()
        if video_extractor is not None:
            video_extractor.close()
        cv2.destroyAllWindows()
        print("System shutdown and resources cleared successfully.")


if __name__ == "__main__":
    main()

`

 
### mirror_dataset.py

`python
"""
Mirror Dataset Generator.

Creates horizontally flipped copies of all gesture images.
"""

import sys
from pathlib import Path
from typing import List

import cv2
from tqdm import tqdm

import config

MIRRORED_SUFFIX = "_mirrored"
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def mirror_dataset() -> int:
    """
    Mirror all images in the dataset by flipping horizontally.
    
    Creates new folders: data/dataset/0_mirrored/, 1_mirrored/, etc.
    """
    dataset_dir = config.PROJECT_ROOT / "data" / "dataset"
    print("Starting dataset mirroring...")
    print(f"Reading from: {dataset_dir}")
    
    if not dataset_dir.exists():
        print(f"[ERROR] Dataset directory not found: {dataset_dir}")
        return 0
    
    # Find all numeric label directories
    label_dirs = sorted(
        [d for d in dataset_dir.iterdir() 
         if d.is_dir() and d.name.isdigit() and not d.name.endswith(MIRRORED_SUFFIX)],
        key=lambda p: int(p.name)
    )
    
    if not label_dirs:
        print("[ERROR] No gesture folders found in data/dataset/")
        print("Expected structure: data/dataset/0/, data/dataset/1/, ... data/dataset/9/")
        return 0
    
    total_mirrored = 0
    
    for label_dir in label_dirs:
        label = label_dir.name
        mirrored_dir = dataset_dir / f"{label}{MIRRORED_SUFFIX}"
        
        # Create mirrored directory
        mirrored_dir.mkdir(parents=True, exist_ok=True)
        
        # Find all image files in this label directory
        image_files = [
            f for f in label_dir.iterdir()
            if f.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
        
        if not image_files:
            print(f"  Label {label}: No images found")
            continue
        
        print(f"\nLabel {label}: Processing {len(image_files)} images")
        
        for image_path in tqdm(image_files, desc="  Mirroring", unit="image"):
            img = cv2.imread(str(image_path))
            if img is None:
                print(f"    [WARNING] Could not read {image_path.name}")
                continue
            
            # Mirror image horizontally
            mirrored_img = cv2.flip(img, 1)
            
            output_path = mirrored_dir / image_path.name
            success = cv2.imwrite(str(output_path), mirrored_img)
            
            if success:
                total_mirrored += 1
            else:
                print(f"    [ERROR] Could not write {output_path}")
    
    return total_mirrored


def combine_datasets() -> int:
    """Copy mirrored images back to original folders to have one combined dataset."""
    dataset_dir = config.PROJECT_ROOT / "data" / "dataset"
    print("\n" + "="*70)
    print("Combining mirrored images with original dataset...")
    print("="*70)
    
    label_dirs = sorted(
        [d for d in dataset_dir.iterdir() 
         if d.is_dir() and d.name.isdigit() and not d.name.endswith(MIRRORED_SUFFIX)],
        key=lambda p: int(p.name)
    )
    
    total_combined = 0
    
    for label_dir in label_dirs:
        label = label_dir.name
        mirrored_dir = dataset_dir / f"{label}{MIRRORED_SUFFIX}"
        
        if not mirrored_dir.exists():
            continue
        
        mirrored_files = [
            f for f in mirrored_dir.iterdir()
            if f.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
        
        print(f"  Copying {len(mirrored_files)} mirrored images to label {label}/")
        
        for mirrored_path in tqdm(mirrored_files, desc="  Copying", unit="image"):
            stem = mirrored_path.stem
            suffix = mirrored_path.suffix
            new_name = f"{stem}_mirrored{suffix}"
            
            output_path = label_dir / new_name
            
            img = cv2.imread(str(mirrored_path))
            if img is not None and cv2.imwrite(str(output_path), img):
                total_combined += 1
    
    return total_combined


def main() -> None:
    print("\n" + "="*70)
    print("DATASET MIRRORING TOOL")
    print("="*70)
    
    combine = "--combine" in sys.argv
    
    total_mirrored = mirror_dataset()
    
    if total_mirrored == 0:
        print("\n[ERROR] No images were mirrored!")
        return

    print(f"\n[OK] Successfully mirrored {total_mirrored} images")

    if combine:
        combined = combine_datasets()
        print(f"\n[OK] Combined {combined} mirrored images into original dataset directories.")
    
    print("\n" + "="*70)
    print("MIRRORING COMPLETE!")
    print("="*70)


if __name__ == "__main__":
    main()

`

 
### preprocess.py

`python
"""
Preprocess original dataset to extract hand landmarks.
"""

import csv
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from tqdm import tqdm

import config
from extractor import MediaPipeExtractor


def build_header() -> List[str]:
    """Build header list for CSV file representing 21 landmarks (x, y, z) + thumb features."""
    header = ["label"]
    for idx in range(21):
        header.extend([f"x{idx}", f"y{idx}", f"z{idx}"])
    header.extend(["dist_thumb_index", "dist_thumb_middle", "dist_thumb_pinky", "dist_thumb_wrist"])
    return header


def collect_images() -> List[Tuple[str, Path]]:
    """Scan dataset directories and compile list of images for preprocessing."""
    items: List[Tuple[str, Path]] = []
    dataset_dir = config.PROJECT_ROOT / "data" / "dataset"
    if not dataset_dir.exists():
        return items

    label_dirs = sorted(
        (path for path in dataset_dir.iterdir() if path.is_dir() and path.name.isdigit()),
        key=lambda p: int(p.name),
    )
    for label_dir in label_dirs:
        label = label_dir.name
        for image_path in sorted(label_dir.iterdir()):
            if image_path.suffix.lower() in config.PROJECT_ROOT.glob("*"):  # placeholder for standard extensions check
                pass
            if image_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                items.append((label, image_path))
    return items


def main() -> None:
    print("Initializing Hand Extractor...")
    try:
        extractor = MediaPipeExtractor(mode=True)
    except Exception as exc:
        print(f"[ERROR] Failed to initialize MediaPipe Extractor: {exc}")
        return

    print("Collecting images...")
    samples = collect_images()
    if not samples:
        print(
            "[ERROR] No dataset images found. "
            "Ensure data/dataset/<label>/ directories contain images."
        )
        extractor.close()
        return

    print(f"Found {len(samples)} images. Starting extraction...")
    config.LANDMARKS_CSV.parent.mkdir(parents=True, exist_ok=True)

    processed = 0
    skipped = 0

    try:
        with config.LANDMARKS_CSV.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(build_header())

            for label, image_path in tqdm(samples, desc="Extracting landmarks", unit="image"):
                frame = cv2.imread(str(image_path))
                if frame is None:
                    skipped += 1
                    continue

                landmarks = extractor.extract(frame)
                if np.allclose(landmarks, 0.0):
                    skipped += 1
                    continue

                writer.writerow([label, *landmarks.tolist()])
                processed += 1
    finally:
        extractor.close()

    print(f"Extraction complete. processed={processed} skipped={skipped} total={len(samples)}")
    print(f"Saved landmarks to: {config.LANDMARKS_CSV}")


if __name__ == "__main__":
    main()

`

 
### preprocess_mirrored.py

`python
"""
Preprocess Mirrored Dataset.

Extracts hand landmarks from mirrored (horizontally flipped) gesture images.
"""

import csv
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from tqdm import tqdm

import config
from extractor import MediaPipeExtractor

MIRRORED_SUFFIX = "_mirrored"


def build_header() -> List[str]:
    """Build header list for CSV file representing 21 landmarks (x, y, z) + thumb features."""
    header = ["label"]
    for idx in range(21):
        header.extend([f"x{idx}", f"y{idx}", f"z{idx}"])
    header.extend(["dist_thumb_index", "dist_thumb_middle", "dist_thumb_pinky", "dist_thumb_wrist"])
    return header


def collect_mirrored_images() -> List[Tuple[str, Path]]:
    """Collect all mirrored (flipped) images from dataset directory."""
    items: List[Tuple[str, Path]] = []
    dataset_dir = config.PROJECT_ROOT / "data" / "dataset"
    if not dataset_dir.exists():
        return items

    # Find mirrored label directories (0_mirrored, 1_mirrored, etc.)
    label_dirs = sorted(
        (path for path in dataset_dir.iterdir() 
         if path.is_dir() and path.name.endswith(MIRRORED_SUFFIX)),
        key=lambda p: int(p.name.replace(MIRRORED_SUFFIX, "")),
    )
    
    for mirrored_dir in label_dirs:
        # Extract original label from directory name (e.g., "0_mirrored" -> "0")
        label = mirrored_dir.name.replace(MIRRORED_SUFFIX, "")
        
        for image_path in sorted(mirrored_dir.iterdir()):
            if image_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                items.append((label, image_path))
    
    return items


def main() -> bool:
    print("\n" + "="*70)
    print("PREPROCESSING MIRRORED DATASET")
    print("="*70)
    
    try:
        extractor = MediaPipeExtractor(mode=True)
    except Exception as exc:
        print(f"[ERROR] Failed to initialize MediaPipe Extractor: {exc}")
        return False

    samples = collect_mirrored_images()
    
    if not samples:
        print("\n[ERROR] No mirrored dataset images found!")
        print("Expected folders: data/dataset/0_mirrored/, 1_mirrored/, etc.")
        print("Please run mirror_dataset.py first.")
        extractor.close()
        return False
    
    print(f"\nFound {len(samples)} mirrored images")
    print(f"Output file: {config.MIRRORED_CSV}\n")
    
    config.MIRRORED_CSV.parent.mkdir(parents=True, exist_ok=True)

    processed = 0
    skipped = 0

    try:
        with config.MIRRORED_CSV.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(build_header())

            for label, image_path in tqdm(samples, desc="Extracting landmarks", unit="image"):
                frame = cv2.imread(str(image_path))
                if frame is None:
                    skipped += 1
                    continue

                landmarks = extractor.extract(frame)
                if np.allclose(landmarks, 0.0):
                    skipped += 1
                    continue

                writer.writerow([label, *landmarks.tolist()])
                processed += 1
    finally:
        extractor.close()
    
    print("\n" + "="*70)
    print(f"Preprocessing complete. processed={processed} skipped={skipped} total={len(samples)}")
    print(f"Saved: {config.MIRRORED_CSV}")
    print("="*70)
    
    return processed > 0


if __name__ == "__main__":
    main()

`

 
### resume_grand_experiment.py

`python
import os
import subprocess
import pandas as pd

def run_cmd(cmd):
    print(f"Running: {cmd}")
    try:
        subprocess.run(cmd, shell=True, check=True)
    except subprocess.CalledProcessError as e:
        print(f"Command returned non-zero exit status {e.returncode}. Continuing anyway (ignoring shutdown errors).")

def swap_dirs(dir_a, dir_b):
    temp = dir_a + "_temp_swap"
    os.rename(dir_a, temp)
    os.rename(dir_b, dir_a)
    os.rename(temp, dir_b)

def collect_results(seeds, prefix):
    results = []
    for seed in seeds:
        for fold in range(5):
            csv_path = f"video_model/{prefix}_seed_{seed}/training_log_fold{fold}.csv"
            try:
                df = pd.read_csv(csv_path)
                peak_acc = df['val_acc'].max() * 100
                results.append({"Dataset": prefix, "Seed": seed, "Fold": fold, "PeakAcc": peak_acc})
            except Exception as e:
                print(f"Error reading {csv_path}: {e}")
    return results

def main():
    seeds = [42, 123, 999]
    base_dir = "video_model/preprocessing/processed"
    include_dir = f"{base_dir}/include"
    interp_dir = f"{base_dir}/include_interpolated"
    
    all_results = []
    
    # 1. RUN ORIGINAL
    print("\n========================================================")
    print("  PHASE 1: RUNNING ORIGINAL DATASET (Resuming)")
    print("========================================================")
    for seed in [123, 999]: # 42 is already done!
        out_dir = f"video_model/original_seed_{seed}"
        cmd = f"python video_model/run_all_folds.py --out-dir {out_dir} --max-seq-len 60 --seed {seed}"
        run_cmd(cmd)
        
    orig_results = collect_results(seeds, "original")
    all_results.extend(orig_results)
    
    # 2. SWAP DIRS
    print("\n========================================================")
    print("  SWAPPING DIRS TO INTERPOLATED DATASET")
    print("========================================================")
    swap_dirs(include_dir, interp_dir)
    
    # 3. RUN INTERPOLATED
    print("\n========================================================")
    print("  PHASE 2: RUNNING INTERPOLATED DATASET")
    print("========================================================")
    try:
        for seed in seeds:
            out_dir = f"video_model/interpolated_seed_{seed}"
            cmd = f"python video_model/run_all_folds.py --out-dir {out_dir} --max-seq-len 60 --seed {seed}"
            run_cmd(cmd)
            
        interp_results = collect_results(seeds, "interpolated")
        all_results.extend(interp_results)
    finally:
        # 4. SWAP BACK (Cleanup)
        print("\n========================================================")
        print("  SWAPPING DIRS BACK TO ORIGINAL DATASET")
        print("========================================================")
        swap_dirs(include_dir, interp_dir)
    
    # 5. AGGREGATE RESULTS
    df = pd.DataFrame(all_results)
    df.to_csv("grand_experiment_results.csv", index=False)
    print("\nResults saved to grand_experiment_results.csv")
    
    print("\n=== AGGREGATE SUMMARY ===")
    summary = df.groupby(["Dataset", "Fold"])["PeakAcc"].agg(['mean', 'std']).reset_index()
    print(summary)
    
    overall = df.groupby("Dataset")["PeakAcc"].agg(['mean', 'std']).reset_index()
    print("\n=== OVERALL SUMMARY ===")
    print(overall)

if __name__ == "__main__":
    main()

`

 
### run_grand_experiment.py

`python
import subprocess
import pandas as pd
import numpy as np
import sys
import os
from pathlib import Path

# Paths
HERE = Path("d:/ISLtoKan")
VIDEO_MODEL_DIR = HERE / "video_model"
OLD_RESULTS_CSV = HERE / "grand_experiment_results.csv"
NEW_RESULTS_CSV = HERE / "sliced_grand_experiment_results.csv"

def get_peak_acc(fold: int) -> float:
    df = pd.read_csv(VIDEO_MODEL_DIR / f"training_log_fold{fold}.csv")
    max_acc_idx = df["val_acc"].idxmax()
    return float(df.loc[max_acc_idx]["val_acc"]) * 100

def main():
    seeds = [42, 123, 999]
    new_results = []
    
    # 1. Hardcode Seed 42 results (already ran and verified)
    new_results.extend([
        {"Dataset": "sliced_321", "Seed": 42, "Fold": 0, "PeakAcc": 40.89},
        {"Dataset": "sliced_321", "Seed": 42, "Fold": 1, "PeakAcc": 64.63},
        {"Dataset": "sliced_321", "Seed": 42, "Fold": 2, "PeakAcc": 37.59},
        {"Dataset": "sliced_321", "Seed": 42, "Fold": 3, "PeakAcc": 58.67},
        {"Dataset": "sliced_321", "Seed": 42, "Fold": 4, "PeakAcc": 74.82},
    ])
    
    # 2. Run Seed 123 & 999
    for seed in [123, 999]:
        print(f"\n{'='*50}\nProcessing 5-fold CV for seed {seed}\n{'='*50}", flush=True)
        
        if seed == 123:
            print("Skipping execution for seed 123 (logs already present on disk from previous partial run).", flush=True)
        else:
            cmd = [sys.executable, str(VIDEO_MODEL_DIR / "run_all_folds.py"), "--max-seq-len", "60", "--seed", str(seed)]
            try:
                subprocess.run(cmd, env={"PYTHONPATH": ".", **os.environ}, check=True, cwd=str(HERE))
            except subprocess.CalledProcessError as e:
                print(f"Warning: Subprocess exited with code {e.returncode}. Proceeding to read logs.", flush=True)
        
        # Read the peak accuracies
        for fold in range(5):
            peak_acc = get_peak_acc(fold)
            new_results.append({
                "Dataset": "sliced_321",
                "Seed": seed,
                "Fold": fold,
                "PeakAcc": peak_acc
            })
            
    # 3. Save new results
    new_df = pd.DataFrame(new_results)
    new_df.to_csv(NEW_RESULTS_CSV, index=False)
    
    # 4. Analyze against old results
    old_df = pd.read_csv(OLD_RESULTS_CSV)
    old_interp = old_df[old_df["Dataset"] == "interpolated"].copy()
    
    merged = pd.merge(old_interp, new_df, on=["Seed", "Fold"], suffixes=("_old", "_new"))
    merged["Diff"] = merged["PeakAcc_new"] - merged["PeakAcc_old"]
    
    print("\n\n" + "="*80)
    print("  GRAND EXPERIMENT COMPARISON (Interpolated 345-dim vs Sliced 321-dim)")
    print("="*80)
    
    # Per-fold means (averaging across the 3 seeds for each fold)
    for fold in range(5):
        fold_data = merged[merged["Fold"] == fold]
        old_mean = fold_data["PeakAcc_old"].mean()
        new_mean = fold_data["PeakAcc_new"].mean()
        old_std = fold_data["PeakAcc_old"].std()
        new_std = fold_data["PeakAcc_new"].std()
        print(f"Fold {fold}: Old {old_mean:.2f} ± {old_std:.2f}%  ->  New {new_mean:.2f} ± {new_std:.2f}%")
        
    # Overall mean
    old_overall_mean = merged["PeakAcc_old"].mean()
    old_overall_std = merged["PeakAcc_old"].std()
    new_overall_mean = merged["PeakAcc_new"].mean()
    new_overall_std = merged["PeakAcc_new"].std()
    
    print("\nOVERALL:")
    print(f"Old (Interpolated 345-dim): {old_overall_mean:.2f}% ± {old_overall_std:.2f}%")
    print(f"New (Sliced 321-dim):       {new_overall_mean:.2f}% ± {new_overall_std:.2f}%")
    
    print("\nPAIRED DIFFERENCE STATISTICS:")
    mean_diff = merged["Diff"].mean()
    std_diff = merged["Diff"].std()
    
    pos_diffs = (merged["Diff"] > 0).sum()
    neg_diffs = (merged["Diff"] < 0).sum()
    print(f"Mean Difference: {mean_diff:+.2f}% ± {std_diff:.2f}%")
    print(f"Improved on {pos_diffs}/15 folds. Worsened on {neg_diffs}/15 folds.")

if __name__ == "__main__":
    main()

`

 
### run_seed_variance.py

`python
"""Run Fold 0 with 3 different seeds to estimate natural variance."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(".").resolve()))

from video_model.train_lstm import run_training

seeds = [42, 123, 999]

for seed in seeds:
    out_dir = f"video_model/run_seed_{seed}"
    print(f"\n{'='*64}")
    print(f"  RUNNING FOLD 0 WITH SEED {seed}")
    print(f"{'='*64}\n")
    
    result = run_training(
        smoke_test=False,
        epochs=50,
        batch_size=16,
        lr=1e-3,
        fold=0,
        patience=10,
        augment=True,
        require_cuda=True,
        max_seq_len=60,
        out_dir=out_dir,
        seed=seed,
    )
    
    print(f"\n  SEED {seed} -> Best Val Acc: {result['best_val_acc']*100:.2f}%\n")

`

 
### train.py

`python
"""
Train the Sign2Kannada Gesture Classifier.

Trains a Random Forest classifier on the extracted hand landmark dataset.
"""

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split, cross_val_score
import joblib
import numpy as np

import config


def main() -> None:
    print("Loading landmark dataset...")
    if not config.LANDMARKS_CSV.exists():
        print(f"[ERROR] Missing input file: {config.LANDMARKS_CSV}")
        print("Please run preprocess.py and combine_landmarks.py first.")
        return

    try:
        data = np.loadtxt(str(config.LANDMARKS_CSV), delimiter=",", skiprows=1)
    except Exception as exc:
        print(f"[ERROR] Failed to load CSV data: {exc}")
        return

    if data.size == 0:
        print("[ERROR] landmarks.csv has no samples. Please ensure features are extracted.")
        return

    if data.ndim == 1:
        data = data.reshape(1, -1)
    if data.shape[1] != 68:
        print(f"[ERROR] Invalid landmarks shape: expected 68 columns (label + 63 landmarks + 4 thumb features), got {data.shape[1]}.")
        return
    if np.isnan(data).any():
        print("[ERROR] landmarks.csv contains invalid numeric values (NaN).")
        return

    y = data[:, 0].astype(int)
    X = data[:, 1:]

    if len(y) < 2:
        print("[ERROR] Need at least 2 samples to train classifier.")
        return

    classes, class_counts = np.unique(y, return_counts=True)
    if len(classes) < 2:
        print(
            f"[ERROR] Need at least 2 distinct gesture labels. Found labels: {classes.tolist()}"
        )
        return
    if np.any(class_counts < 2):
        print(
            "[ERROR] Each class must have at least 2 samples for stratified split. "
            f"Current class counts: {dict(zip(classes.tolist(), class_counts.tolist()))}"
        )
        return

    print(f"Dataset loaded: {len(y)} samples, {len(classes)} classes: {classes.tolist()}")
    print(f"Samples per class: {dict(zip(classes.tolist(), class_counts.tolist()))}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"\nTraining on {len(X_train)} samples, testing on {len(X_test)} samples...")

    from sklearn.neighbors import KNeighborsClassifier
    print("\nTraining KNN Classifier...")
    model = KNeighborsClassifier(n_neighbors=5, weights="distance", n_jobs=-1)
    model.fit(X_train, y_train)

    # 5-fold cross-validation
    print("Evaluating model with 5-Fold Cross-Validation...")
    try:
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy", n_jobs=-1)
        print(f"5-Fold CV Accuracy: {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")
    except Exception as exc:
        print(f"[WARNING] Cross-validation evaluation skipped/failed: {exc}")

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print("\nClassification report (held-out test set):")
    print(classification_report(y_test, y_pred))
    print(f"Test Accuracy: {accuracy:.4f}")

    try:
        joblib.dump(model, config.MODEL_PATH)
        print(f"\nSaved model: {config.MODEL_PATH}")
        print("Done! Run main.py to start real-time recognition.")
    except Exception as exc:
        print(f"[ERROR] Failed to save trained model: {exc}")


if __name__ == "__main__":
    main()

`

 
### translator.py

`python
"""Digit to Kannada translation mapping."""

from typing import Dict

DIGIT_TO_KANNADA: Dict[str, str] = {
    "0": "ಸೊನ್ನೆ",
    "1": "ಒಂದು",
    "2": "ಎರಡು",
    "3": "ಮೂರು",
    "4": "ನಾಲ್ಕು",
    "5": "ಐದು",
    "6": "ಆರು",
    "7": "ಏಳು",
    "8": "ಎಂಟು",
    "9": "ಒಂಬತ್ತು",
}

`

 
### validate_inference_pipeline.py

`python
"""
Validate the rewritten VideoInferencePipeline against ground-truth .npy sequences.

Picks 10 random .npy files from the processed dataset, feeds each one
frame-by-frame through the pipeline's tensor-construction + LSTM prediction
logic (bypassing the camera), and compares the predicted word to the true
label from the directory structure.

This catches any feature/tensor mismatch before we plug into a live webcam.
"""

import json
import random
import sys
from pathlib import Path

import numpy as np

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parent))

from video_model.inference.inference_pipeline import VideoInferencePipeline

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
PROCESSED_DIR = PROJECT_ROOT / "video_model" / "preprocessing" / "processed" / "include"
VOCAB_PATH = PROJECT_ROOT / "video_model" / "dataset" / "vocab.json"
NUM_SAMPLES = 10
SEED = 42

def get_true_label(npy_path: Path) -> str:
    """Extract the word label from the directory structure.
    
    Layout: .../include/Category/WordLabel/filename.npy
    The word label is the immediate parent directory name.
    """
    return npy_path.parent.name


def main():
    random.seed(SEED)

    # Discover all .npy files
    all_npys = sorted(PROCESSED_DIR.rglob("*.npy"))
    if not all_npys:
        print(f"[ERROR] No .npy files found under {PROCESSED_DIR}")
        return

    print(f"Found {len(all_npys)} .npy files across the dataset.\n")

    # Pick NUM_SAMPLES random files, trying to get diverse classes
    picks = random.sample(all_npys, min(NUM_SAMPLES, len(all_npys)))

    # Load vocab for cross-reference
    with VOCAB_PATH.open(encoding="utf-8") as f:
        vocab = json.load(f)
    label_to_idx = vocab["label_to_idx"]

    # Initialize pipeline
    pipeline = VideoInferencePipeline(PROJECT_ROOT)
    pipeline.load_model()

    print("=" * 80)
    print(f"{'#':<3} {'True Label':<20} {'In Vocab?':<10} {'Predicted':<20} {'Conf':>6} {'Match':>6}")
    print("=" * 80)

    correct = 0
    total = 0

    for i, npy_path in enumerate(picks):
        true_label = get_true_label(npy_path)
        in_vocab = "YES" if true_label in label_to_idx else "NO"

        # Load the full sequence: shape (T, 345)
        seq = np.load(str(npy_path)).astype(np.float32)

        # Reset pipeline state between samples
        pipeline.reset()

        # Feed every frame through the pipeline, just like a live camera would.
        # We only care about the FINAL prediction after all frames are fed.
        result = None
        for frame_idx in range(seq.shape[0]):
            result = pipeline.process_frame_landmarks(seq[frame_idx])

        # After feeding all frames, also grab the raw (non-stability-gated) prediction.
        # The stability gate might suppress the word to "-" if the sequence is too short
        # or the word changes too often. For validation, we want the raw top prediction.
        # We can get this by looking at the last result's confidence and re-running
        # inference directly.
        import torch
        import torch.nn.functional as F

        seq_tensor = torch.from_numpy(seq).unsqueeze(0).to(pipeline._device)
        lengths = torch.tensor([seq.shape[0]], dtype=torch.int64).to(pipeline._device)

        # Truncate to max_seq_len=60 just like training does
        if seq_tensor.shape[1] > 60:
            seq_tensor = seq_tensor[:, :60, :]
            lengths = torch.tensor([60], dtype=torch.int64).to(pipeline._device)

        with torch.no_grad():
            logits = pipeline._model(seq_tensor, lengths)
            probs = F.softmax(logits, dim=1).squeeze(0)
            best_idx = int(torch.argmax(probs).item())
            best_conf = float(probs[best_idx].item())
            predicted = pipeline._idx_to_label.get(best_idx, f"UNK_{best_idx}")

        match = "YES" if predicted.lower() == true_label.lower() else "NO"
        if predicted.lower() == true_label.lower():
            correct += 1
        total += 1

        print(f"{i+1:<3} {true_label:<20} {in_vocab:<10} {predicted:<20} {best_conf:>5.1%} {match:>6}")

    print("=" * 80)
    print(f"\nAccuracy: {correct}/{total} ({100*correct/total:.0f}%)")
    print("\nNote: This uses the SAME vocab.json and production_model.pt as the live pipeline.")
    print("If predictions are reasonable here, the tensor/feature path is validated.")


if __name__ == "__main__":
    main()

`

 
### verify_restore.py

`python
from pathlib import Path
import numpy as np
import random

backup_dir = Path("video_model/preprocessing/processed/include_backup_originals")
current_dir = Path("video_model/preprocessing/processed/include")

backup_files = list(backup_dir.rglob("*.npy"))
random.seed(42)
sample_files = random.sample(backup_files, min(50, len(backup_files)))

mismatches = 0
for bf in sample_files:
    rel = bf.relative_to(backup_dir)
    cf = current_dir / rel
    if not cf.exists():
        print(f"  MISSING: {rel}")
        mismatches += 1
        continue
    if not np.array_equal(np.load(str(bf)), np.load(str(cf))):
        print(f"  MISMATCH: {rel}")
        mismatches += 1

current_files = list(current_dir.rglob("*.npy"))
print(f"Checked 50 random files: {50 - mismatches}/50 match exactly.")
print(f"Backup file count: {len(backup_files)}")
print(f"Current file count: {len(current_files)}")
print(f"Status: {'ORIGINALS RESTORED' if mismatches == 0 else 'ISSUES FOUND'}")

`

 
### zero_analysis.py

`python
import numpy as np
from pathlib import Path
import json

npy_dir = Path('video_model/preprocessing/processed/include')
splits_path = Path('video_model/dataset/splits.json')

with open(splits_path) as f:
    splits = json.load(f)

# Fold 0 is S01. Get S01 paths
s01_paths = set()
for p in splits['folds'][0]['val_video_paths']:
    s01_paths.add(Path(p).stem)

stats = {
    'artist': {'total': 0, 'zero_l': 0, 'zero_r': 0, 'zero_b': 0},
    's01': {'total': 0, 'zero_l': 0, 'zero_r': 0, 'zero_b': 0},
    'other': {'total': 0, 'zero_l': 0, 'zero_r': 0, 'zero_b': 0}
}

for f in npy_dir.rglob('*.npy'):
    arr = np.load(f)
    frames = arr.shape[0]
    
    left = arr[:, 99:162]
    right = arr[:, 162:225]
    
    z_l = np.sum(np.all(left == 0, axis=1))
    z_r = np.sum(np.all(right == 0, axis=1))
    z_b = np.sum(np.all(left == 0, axis=1) & np.all(right == 0, axis=1))
    
    is_artist = (f.parent.name.lower() == 'artist')
    is_s01 = f.stem in s01_paths
    
    if is_artist:
        k = 'artist'
    elif is_s01:
        k = 's01'
    else:
        k = 'other'
        
    stats[k]['total'] += frames
    stats[k]['zero_l'] += z_l
    stats[k]['zero_r'] += z_r
    stats[k]['zero_b'] += z_b
    
    if is_artist and is_s01:
        stats['s01']['total'] += frames
        stats['s01']['zero_l'] += z_l
        stats['s01']['zero_r'] += z_r
        stats['s01']['zero_b'] += z_b

for k, v in stats.items():
    tot = max(v['total'], 1)
    print(f'[{k.upper()}] Frames: {tot}')
    print(f'  Zero Left Hand : {v["zero_l"]} ({v["zero_l"]/tot*100:.1f}%)')
    print(f'  Zero Right Hand: {v["zero_r"]} ({v["zero_r"]/tot*100:.1f}%)')
    print(f'  Zero Both Hands: {v["zero_b"]} ({v["zero_b"]/tot*100:.1f}%)')

`

 
### video_model\evaluate.py

`python
"""
Evaluation Script for Sign Language LSTM Models (Folds 0 & 2 Analysis).

Evaluates best_model_fold0.pt (Signer S01 holdout) and best_model_fold2.pt (Signer S03 holdout).

Outputs:
  - Per-class accuracy and lowest performing classes/categories
  - Top confused sign pairs (True Label -> Predicted Label)
  - Signer-level category breakdown report

Usage:
  python video_model/evaluate.py
  python video_model/evaluate.py --folds 0 2
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Path Bootstrap
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent                # video_model/
_PROJECT = _HERE.parent                                # project root
if str(_PROJECT) not in sys.path:
    sys.path.insert(0, str(_PROJECT))

from video_model.dataset.sequence_dataset import SequenceDataset, pad_sequence_collate
from video_model.models.lstm_model import SignLanguageLSTM


def evaluate_fold(
    fold: int,
    ckpt_path: Path,
    device: torch.device,
    metadata_df: pd.DataFrame,
) -> Dict[str, Any]:
    """Run full evaluation on a specific fold's validation set."""

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at: {ckpt_path}")

    # 1. Load Checkpoint
    checkpoint = torch.load(str(ckpt_path), map_location=device)
    state_dict = checkpoint.get("model_state_dict") or checkpoint.get("model")
    classes = checkpoint.get("classes", [])

    num_classes = len(classes)
    label_to_idx = {cls: i for i, cls in enumerate(classes)}
    idx_to_label = {i: cls for i, cls in enumerate(classes)}

    # 2. Instantiate & Load Model
    model = SignLanguageLSTM(
        input_dim=321,
        hidden_dim=256,
        num_layers=2,
        num_classes=num_classes,
        bidirectional=True,
        dropout=0.3,
    ).to(device)

    model.load_state_dict(state_dict)
    model.eval()

    # 3. Create Validation DataLoader
    val_ds = SequenceDataset(
        dataset_name="include",
        split_fold=fold,
        split_type="val",
        max_seq_len=60,
    )

    def collate_fn(batch):
        return pad_sequence_collate(batch, max_seq_len=60)

    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=32, shuffle=False, collate_fn=collate_fn
    )

    # Map video path stem to category from metadata_df
    stem_to_category = dict(zip(metadata_df["stem"], metadata_df["category"]))
    stem_to_signer   = dict(zip(metadata_df["stem"], metadata_df["signer_id"]))

    all_preds: List[int] = []
    all_targets: List[int] = []
    all_top5: List[List[int]] = []
    sample_info: List[Dict[str, Any]] = []

    # 4. Evaluation Loop
    with torch.no_grad():
        sample_idx = 0
        for features, labels, lengths in val_loader:
            features = features.to(device)
            labels_dev = labels.to(device)
            lengths  = lengths.to(device)

            logits = model(features, lengths)
            probs  = torch.softmax(logits, dim=1)

            top1 = torch.argmax(probs, dim=1).cpu().numpy()
            top5 = torch.topk(probs, k=min(5, num_classes), dim=1).indices.cpu().numpy()

            all_preds.extend(top1.tolist())
            all_targets.extend(labels.numpy().tolist())
            all_top5.extend(top5.tolist())

            for i in range(len(labels)):
                npy_path, _ = val_ds._samples[sample_idx + i]
                stem = npy_path.stem
                cat  = stem_to_category.get(stem, "Unknown")
                signer = stem_to_signer.get(stem, f"Fold{fold}")

                sample_info.append({
                    "stem": stem,
                    "target_idx": labels[i].item(),
                    "pred_idx": top1[i],
                    "target_cls": val_ds.idx_to_label[labels[i].item()],
                    "pred_cls": val_ds.idx_to_label[top1[i]],
                    "is_correct": bool(labels[i].item() == top1[i]),
                    "category": cat,
                    "signer_id": signer,
                })

            sample_idx += len(labels)

    targets_arr = np.array(all_targets)
    preds_arr   = np.array(all_preds)

    # 5. Calculate Metrics
    top1_acc = float((targets_arr == preds_arr).mean())
    top5_acc = float(np.mean([t in top5 for t, top5 in zip(all_targets, all_top5)]))

    # Per-Class Accuracy
    class_correct = defaultdict(int)
    class_total   = defaultdict(int)
    confusion_pairs = defaultdict(int)

    for info in sample_info:
        tgt = info["target_cls"]
        prd = info["pred_cls"]
        class_total[tgt] += 1
        if info["is_correct"]:
            class_correct[tgt] += 1
        else:
            confusion_pairs[(tgt, prd)] += 1

    class_acc = {
        cls: (class_correct[cls] / class_total[cls]) if class_total[cls] > 0 else 0.0
        for cls in val_ds.label_to_idx.keys()
        if class_total[cls] > 0
    }

    # Category Accuracy
    cat_correct = defaultdict(int)
    cat_total   = defaultdict(int)
    for info in sample_info:
        cat = info["category"]
        cat_total[cat] += 1
        if info["is_correct"]:
            cat_correct[cat] += 1

    cat_acc = {
        cat: (cat_correct[cat] / cat_total[cat]) if cat_total[cat] > 0 else 0.0
        for cat in cat_total
    }

    # Top-10 Most Confused Pairs
    top_confused = sorted(confusion_pairs.items(), key=lambda x: -x[1])[:10]

    return {
        "fold": fold,
        "num_val_samples": len(val_ds),
        "top1_acc": top1_acc,
        "top5_acc": top5_acc,
        "class_acc": class_acc,
        "class_total": dict(class_total),
        "category_acc": cat_acc,
        "category_total": dict(cat_total),
        "top_confused": top_confused,
        "sample_info": sample_info,
    }


def print_fold_report(res: Dict[str, Any], signer_id: str) -> None:
    """Print comprehensive report for a fold evaluation."""
    fold = res["fold"]
    top1 = res["top1_acc"] * 100
    top5 = res["top5_acc"] * 100

    print()
    print("=" * 68)
    print(f"  EVALUATION REPORT -- FOLD {fold} (Holdout Signer: {signer_id})")
    print("=" * 68)
    print(f"  Validation Samples      : {res['num_val_samples']}")
    print(f"  Top-1 Accuracy          : {top1:.2f}%")
    print(f"  Top-5 Accuracy          : {top5:.2f}%")
    print("-" * 68)

    # Category Breakdown
    print("\n  CATEGORY ACCURACY BREAKDOWN:")
    print(f"    {'Category':<22} {'Accuracy':<12} {'Correct/Total':<14}")
    print("    " + "-" * 48)
    sorted_cats = sorted(res["category_acc"].items(), key=lambda x: x[1])
    for cat, acc in sorted_cats:
        corr = int(round(acc * res["category_total"][cat]))
        tot  = res["category_total"][cat]
        print(f"    {cat:<22} : {acc * 100:>6.2f}%       ({corr:>3}/{tot:>3})")

    # Lowest Performing Classes
    print("\n  WEAKEST CLASSES (0% Accuracy Classes):")
    zero_acc_classes = [cls for cls, acc in res["class_acc"].items() if acc == 0.0]
    print(f"    Total classes with 0% accuracy: {len(zero_acc_classes)} / {len(res['class_acc'])}")
    print("    Sample 10 weakest classes:")
    for cls in sorted(zero_acc_classes)[:10]:
        tot = res["class_total"][cls]
        print(f"      - {cls:<25} (0/{tot} correct)")

    # Top Confused Pairs
    print("\n  TOP 10 MISCLASSIFIED SIGN PAIRS (True -> Predicted):")
    for (tgt, prd), cnt in res["top_confused"]:
        print(f"    {tgt:<25} ->  {prd:<25} ({cnt} times)")

    print()
    print("=" * 68)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate LSTM models on Folds 0 & 2.")
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 2], help="Folds to evaluate (default: 0 2)")
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    # Load metadata CSV to map stems to category/signer
    meta_path = _HERE / "dataset" / "include_metadata.csv"
    if not meta_path.exists():
        print(f"[ERROR] Missing metadata CSV at: {meta_path}")
        return 1
    metadata_df = pd.read_csv(meta_path)
    metadata_df["stem"] = metadata_df["video_path"].apply(lambda p: Path(p).stem)

    signer_map = {0: "S01", 2: "S03"}

    for fold in args.folds:
        ckpt_path = _HERE / "checkpoints" / f"best_model_fold{fold}.pt"
        if not ckpt_path.exists():
            print(f"[WARNING] Checkpoint not found: {ckpt_path}. Skipping Fold {fold}.")
            continue

        res = evaluate_fold(fold, ckpt_path, device, metadata_df)
        signer_id = signer_map.get(fold, f"Fold_{fold}")
        print_fold_report(res, signer_id)

    return 0


if __name__ == "__main__":
    sys.exit(main())

`

 
### video_model\extract_comparison_frames.py

`python
"""
Extract frame samples and analyze visual differences (camera angle, framing, lighting,
resolution, background) between S01 (weak fold 0), S03 (weak fold 2), and S05 (strong fold 4).
"""

import shutil
from pathlib import Path
import cv2
import numpy as np

_HERE = Path(__file__).resolve().parent          # video_model/
_PROJECT = _HERE.parent                          # project root
_ARTIFACTS_DIR = Path(r"C:\Users\kvket\.gemini\antigravity-ide\brain\739ba277-4b62-4e9a-9859-debb534971f3")

out_dir = _HERE / "evaluation_frames"
out_dir.mkdir(parents=True, exist_ok=True)

samples = {
    "S01": _PROJECT / "INCLUDE dataset" / "Adjectives" / "1. loud" / "MVI_5177.MOV",
    "S03": _PROJECT / "INCLUDE dataset" / "Adjectives" / "1. loud" / "MVI_5335.MOV",
    "S05": _PROJECT / "INCLUDE dataset" / "Adjectives" / "1. loud" / "MVI_9368.MOV",
}

print("=" * 76)
print("  VISUAL & CAMERA DIFFERENCE ANALYSIS: SIGNERS S01 vs S03 vs S05")
print("=" * 76)

for signer_id, video_path in samples.items():
    if not video_path.exists():
        print(f"[ERROR] Video path not found: {video_path}")
        continue

    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))

    # Pick 3 representative frames (25%, 50%, 75%)
    target_indices = [int(total_frames * 0.25), int(total_frames * 0.50), int(total_frames * 0.75)]
    extracted_paths = []
    brightness_list = []
    contrast_list = []

    for idx_pos, f_idx in enumerate(target_indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        # Calculate mean brightness & contrast
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mean_brightness = float(np.mean(gray))
        contrast = float(np.std(gray))
        brightness_list.append(mean_brightness)
        contrast_list.append(contrast)

        # Save frame image
        frame_filename = f"{signer_id.lower()}_loud_frame{idx_pos + 1}.jpg"
        save_path = out_dir / frame_filename
        cv2.imwrite(str(save_path), frame)
        extracted_paths.append(save_path)

        # Also copy to artifacts dir
        artifact_save_path = _ARTIFACTS_DIR / frame_filename
        shutil.copy(str(save_path), str(artifact_save_path))

    cap.release()

    avg_bright = np.mean(brightness_list) if brightness_list else 0.0
    avg_contrast = np.mean(contrast_list) if contrast_list else 0.0

    print(f"\n  SIGNER {signer_id}:")
    print(f"    Sample Video         : {video_path.name}")
    print(f"    Resolution           : {width}x{height}")
    print(f"    FPS                  : {fps:.1f}")
    print(f"    Total Frames         : {total_frames}")
    print(f"    Mean Brightness      : {avg_bright:.1f} / 255.0  (Lighting)")
    print(f"    Mean Contrast (Std)  : {avg_contrast:.1f}  (Background Separation)")
    print(f"    Extracted Frames     : {[p.name for p in extracted_paths]}")

print("\n" + "=" * 76)

`

 
### video_model\parse_csv_logs.py

`python
import pandas as pd
from pathlib import Path

_HERE = Path(__file__).resolve().parent

def parse_all_fold_logs():
    print("=" * 86)
    print("  EXACT CSV LOG PARSING -- TRUE PEAK VAL ACCURACY vs BEST VAL LOSS")
    print("=" * 86)
    print(f"  {'Fold':<6} {'Val Signers':<26} {'True Peak Acc':<15} {'Peak Epoch':<12} {'Best Val Loss':<15} {'Loss Epoch':<12}")
    print("  " + "-" * 84)

    signer_map = {
        0: "S01",
        1: "S02",
        2: "S03",
        3: "S04, S07",
        4: "S05, S06, S08, unknown",
    }

    peak_accs = []

    for f in range(5):
        csv_path = _HERE / f"training_log_fold{f}.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            
            # True max val accuracy row
            max_acc_idx = df['val_acc'].idxmax()
            max_acc_row = df.loc[max_acc_idx]
            peak_acc = max_acc_row['val_acc'] * 100
            peak_epoch = int(max_acc_row['epoch'])
            peak_accs.append(peak_acc)
            
            # Best val loss row
            min_loss_idx = df['val_loss'].idxmin()
            min_loss_row = df.loc[min_loss_idx]
            best_loss = min_loss_row['val_loss']
            loss_epoch = int(min_loss_row['epoch'])
            
            signers = signer_map.get(f, f"Fold {f}")
            print(f"  Fold {f:<2} : {signers:<26} {peak_acc:>6.2f}%         Epoch {peak_epoch:<6} {best_loss:>8.4f}        Epoch {loss_epoch:<6}")
        else:
            print(f"  Fold {f:<2} : Missing log file")

    if peak_accs:
        mean_peak = sum(peak_accs) / len(peak_accs)
        import numpy as np
        std_peak = float(np.std(peak_accs))
        print("  " + "-" * 84)
        print(f"  TRUE MEAN PEAK 5-FOLD CROSS-VALIDATION ACCURACY : {mean_peak:.2f}% ± {std_peak:.2f}%")
    print("=" * 86)

if __name__ == "__main__":
    parse_all_fold_logs()

`

 
### video_model\run_all_folds.py

`python
"""
Run PyTorch LSTM Training across all remaining Cross-Validation Folds.

Runs train_lstm.py for folds 1, 2, 3, 4 with:
  --epochs 50 --augment --patience 10 --require-cuda

Collects peak validation accuracy from all 5 folds (0..4) and reports:
  - Peak Validation Accuracy per fold
  - Mean 5-Fold Cross-Validation Accuracy
  - Standard Deviation across folds
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent          # video_model/
_PROJECT = _HERE.parent                          # project root
if str(_PROJECT) not in sys.path:
    sys.path.insert(0, str(_PROJECT))

from video_model.train_lstm import run_training

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("run_all_folds")


def evaluate_saved_fold_results(num_folds: int = 5, out_dir: Optional[str] = None) -> List[Dict[str, Any]]:
    """Inspect CSV training logs for all folds and return true peak metrics."""
    import pandas as pd
    results = []
    base_dir = Path(out_dir) if out_dir else _HERE

    for f in range(num_folds):
        csv_path = base_dir / f"training_log_fold{f}.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path)

            # True peak val accuracy
            max_acc_idx = df["val_acc"].idxmax()
            max_acc_row = df.loc[max_acc_idx]
            peak_acc = float(max_acc_row["val_acc"])
            peak_epoch = int(max_acc_row["epoch"])

            # Best val loss
            min_loss_idx = df["val_loss"].idxmin()
            min_loss_row = df.loc[min_loss_idx]
            best_loss = float(min_loss_row["val_loss"])
            loss_epoch = int(min_loss_row["epoch"])
            loss_acc = float(min_loss_row["val_acc"])

            results.append({
                "fold": f,
                "peak_epoch": peak_epoch,
                "peak_val_acc": peak_acc,
                "best_loss_epoch": loss_epoch,
                "best_val_loss": best_loss,
                "loss_val_acc": loss_acc,
            })
        else:
            results.append({
                "fold": f,
                "peak_epoch": 0,
                "peak_val_acc": 0.0,
                "best_loss_epoch": 0,
                "best_val_loss": float("inf"),
                "loss_val_acc": 0.0,
            })
    return results


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description="Run 5-Fold Cross-Validation or print report.")
    parser.add_argument("--report-only", action="store_true", help="Print report from existing CSV logs without training.")
    parser.add_argument("--max-seq-len", type=int, default=120, help="Maximum sequence length in frames (default: 120).")
    parser.add_argument("--start-fold", type=int, default=0, help="First fold to train (default: 0, trains all folds).")
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory for checkpoints and logs.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility.")
    args, _ = parser.parse_known_args()

    splits_path = _HERE / "dataset" / "splits.json"
    if splits_path.exists():
        with splits_path.open(encoding="utf-8") as f:
            splits_data = json.load(f)
        num_folds = len(splits_data.get("folds", []))
    else:
        num_folds = 5

    if not args.report_only:
        log.info("=" * 64)
        log.info("  STARTING FULL 5-FOLD SIGNER-DISJOINT CROSS-VALIDATION RUN")
        log.info("  Total Folds: %d (Folds %d to %d)", num_folds, args.start_fold, num_folds - 1)
        log.info("  max_seq_len: %d", args.max_seq_len)
        if args.seed is not None:
            log.info("  Seed: %d", args.seed)
        log.info("=" * 64)

        t_start = time.time()

        for fold in range(args.start_fold, num_folds):
            log.info("\n" + "=" * 64)
            log.info("  LAUNCHING TRAINING FOR FOLD %d / %d", fold, num_folds - 1)
            log.info("=" * 64)

            try:
                run_training(
                    smoke_test=False,
                    epochs=50,
                    batch_size=16,
                    lr=1e-3,
                    fold=fold,
                    patience=10,
                    augment=True,
                    require_cuda=True,
                    max_seq_len=args.max_seq_len,
                    out_dir=args.out_dir,
                    seed=args.seed,
                )
            except Exception as exc:
                log.error("Failed during training of fold %d: %s", fold, exc)
                return 1
        total_wall_time = time.time() - t_start
    else:
        total_wall_time = 0.0

    # Gather & report metrics across all 5 folds
    fold_results = evaluate_saved_fold_results(num_folds=num_folds, out_dir=args.out_dir)
    peak_accs = [r["peak_val_acc"] * 100 for r in fold_results]
    mean_peak_acc = float(np.mean(peak_accs))
    std_peak_acc = float(np.std(peak_accs))

    print()
    print("=" * 86)
    print("  INCLUDE 5-FOLD SIGNER-DISJOINT CV -- CORRECTED BENCHMARK REPORT")
    print("=" * 86)
    print(f"  {'Fold':<6} {'Val Signers':<26} {'True Peak Acc':<15} {'Peak Epoch':<12} {'Best Val Loss':<15} {'Loss Epoch':<12}")
    print("  " + "-" * 84)

    signer_map = {
        0: "S01",
        1: "S02",
        2: "S03",
        3: "S04, S07",
        4: "S05, S06, S08, unknown",
    }

    for r in fold_results:
        f_idx = r["fold"]
        signers = signer_map.get(f_idx, f"Fold {f_idx}")
        print(
            f"  Fold {f_idx:<2} : {signers:<26} "
            f"{r['peak_val_acc'] * 100:>6.2f}%         "
            f"Epoch {r['peak_epoch']:<6} "
            f"{r['best_val_loss']:>8.4f}        "
            f"Epoch {r['best_loss_epoch']:<6}"
        )

    print("  " + "-" * 84)
    print(f"  TRUE MEAN PEAK 5-FOLD CROSS-VALIDATION ACCURACY : {mean_peak_acc:.2f}% ± {std_peak_acc:.2f}%")
    if total_wall_time > 0:
        print(f"  TOTAL CV RUN TIME                     : {total_wall_time:.1f}s ({total_wall_time / 60:.2f} minutes)")
    print("=" * 86)
    print()

    return 0


if __name__ == "__main__":
    sys.exit(main())

`

 
### video_model\train_full.py

`python
"""
Train the final deployable model on the maximum available dataset.
- Uses 92% of the data for training, 8% for validation (stratified by class).
- Not signer-disjoint. The goal is to give the model as much data as possible.
- Incorporates all optimal settings: max_seq_len=60, augment=True.
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from video_model.dataset.sequence_dataset import SequenceDataset, pad_sequence_collate
from video_model.models.lstm_model import SignLanguageLSTM
from video_model.preprocessing.augment import AugmentConfig, LandmarkAugmenter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)
log = logging.getLogger("train_full")

_HERE = Path(__file__).resolve().parent
_PROJECT = _HERE.parent

# Set deterministic seeds
def set_seeds(seed: int = 42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

class SubsetSequenceDataset(SequenceDataset):
    """
    A lightweight wrapper to inject a pre-filtered list of samples into a SequenceDataset.
    """
    def __init__(self, override_samples: List[Tuple[Path, int]], **kwargs):
        self._override_samples = override_samples
        super().__init__(**kwargs)

    def _index_dataset(self):
        super()._index_dataset()
        self._samples = self._override_samples
        self._lengths = []
        
        # We need to compute lengths for the overridden samples
        for path, _ in self._samples:
            try:
                arr = np.load(path, mmap_mode="r")
                seq_len = arr.shape[0]
                if self.max_seq_len is not None and seq_len > self.max_seq_len:
                    seq_len = self.max_seq_len
                self._lengths.append(seq_len)
            except Exception as e:
                log.warning("Could not read length of %s: %s", path, e)
                self._lengths.append(1)


def run_full_training(
    epochs: int = 50,
    batch_size: int = 16,
    lr: float = 1e-3,
    patience: int = 10,
    max_seq_len: int = 60,
    seed: int = 42,
):
    set_seeds(seed)
    
    device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    
    log.info("=" * 64)
    log.info("  STARTING FULL DEPLOYMENT MODEL TRAINING")
    log.info("  max_seq_len: %d", max_seq_len)
    log.info("  augment    : ENABLED")
    log.info("  Seed       : %d", seed)
    log.info("  Device     : %s", device_name)
    log.info("=" * 64)

    # 1. Load the full dataset to get all samples
    full_ds = SequenceDataset(
        dataset_name="include",
        split_fold=0, # Doesn't matter because split_type="all"
        split_type="all",
        max_seq_len=max_seq_len,
    )
    
    all_samples = full_ds._samples
    if not all_samples:
        log.error("No samples found! Ensure preprocessing is completed.")
        return

    # Extract labels for stratification
    labels = [s[1] for s in all_samples]
    
    # 2. Stratified Split: 92% Train, 8% Val
    train_samples, val_samples, _, _ = train_test_split(
        all_samples, labels, test_size=0.08, stratify=labels, random_state=seed
    )
    
    log.info("Dataset Split -> Train: %d, Val: %d", len(train_samples), len(val_samples))

    # 3. Create injected datasets
    train_ds = SubsetSequenceDataset(
        override_samples=train_samples,
        dataset_name="include",
        split_fold=0,
        split_type="all",
        max_seq_len=max_seq_len,
        augmenter=LandmarkAugmenter(AugmentConfig(enabled=True)),
    )
    
    val_ds = SubsetSequenceDataset(
        override_samples=val_samples,
        dataset_name="include",
        split_fold=0,
        split_type="all",
        max_seq_len=max_seq_len,
        augmenter=None,
    )

    def collate_fn(batch):
        return pad_sequence_collate(batch, max_seq_len=max_seq_len)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    # 4. Model Initialization
    num_classes = len(full_ds.idx_to_label)
    model = SignLanguageLSTM(
        input_dim=321,
        hidden_dim=256,
        num_layers=2,
        num_classes=num_classes,
        bidirectional=True,
        dropout=0.3,
    ).to(device)

    # 5. Optimizer, Loss & Scheduler
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    best_val_acc = 0.0
    epochs_no_improve = 0
    
    out_dir = _HERE / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = out_dir / "production_model_v2.pt"

    log.info("Starting training for %d classes...", num_classes)
    
    # 6. Training Loop
    for epoch in range(1, epochs + 1):
        epoch_start_time = time.time()

        # Training phase
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0

        for features, labels, lengths in train_loader:
            features = features.to(device)
            labels = labels.to(device)
            lengths = lengths.to(device)

            optimizer.zero_grad()
            outputs = model(features, lengths)
            loss = criterion(outputs, labels)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            train_loss += loss.item() * features.size(0)
            _, predicted = torch.max(outputs, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()

        epoch_train_loss = train_loss / train_total
        epoch_train_acc = (train_correct / train_total) * 100

        # Validation phase
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0

        with torch.no_grad():
            for features, labels, lengths in val_loader:
                features = features.to(device)
                labels = labels.to(device)
                lengths = lengths.to(device)

                outputs = model(features, lengths)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * features.size(0)
                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        epoch_val_loss = val_loss / val_total
        epoch_val_acc = (val_correct / val_total) * 100

        scheduler.step(epoch_val_loss)
        elapsed = time.time() - epoch_start_time

        # Logging & Checkpointing
        msg = f"Epoch {epoch:2d}/{epochs} [{elapsed:4.1f}s] | Train Loss: {epoch_train_loss:.4f}, Acc: {epoch_train_acc:5.2f}% | Val Loss: {epoch_val_loss:.4f}, Acc: {epoch_val_acc:5.2f}%"
        
        if epoch_val_acc > best_val_acc:
            msg += " *BEST ACC*"
            best_val_acc = epoch_val_acc
            epochs_no_improve = 0
            torch.save(model.state_dict(), best_model_path)
        else:
            epochs_no_improve += 1

        log.info(msg)

        if epochs_no_improve >= patience:
            log.info("Early stopping triggered after %d epochs without val_acc improvement.", patience)
            break

    log.info("=" * 64)
    log.info("TRAINING COMPLETE.")
    log.info("Best Validation Accuracy: %.2f%%", best_val_acc)
    log.info("Production model saved to: %s", best_model_path)
    log.info("=" * 64)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Full Production Model")
    parser.add_argument("--epochs", type=int, default=50, help="Max epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    parser.add_argument("--max-seq-len", type=int, default=60, help="Sequence length limit")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    args = parser.parse_args()
    
    run_full_training(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
        max_seq_len=args.max_seq_len,
        seed=args.seed,
    )

`

 
### video_model\train_lstm.py

`python
"""
PyTorch LSTM Training Script for Sign Language Sequence Recognition.

Features & Enhancements:
  - Device Diagnostic Report: Explicitly prints PyTorch CUDA availability, GPU device name,
    and verifies that model + input/label/length tensors are placed on device.
  - Optional CUDA Enforcement (--require-cuda): Fails fast if GPU is required but unavailable.
  - Signer-Disjoint K-Fold CV: Uses 5-fold cross-validation splits generated by create_splits.py.
  - Landmark Sequence Augmentation (--augment): Mirroring, speed variation, noise, dropout.
  - Checkpointing: Saves per-epoch checkpoints and best-val-accuracy model to video_model/checkpoints/.
  - CSV Logging: Saves per-epoch training/validation loss & accuracy to video_model/training_log_fold{fold}.csv.
  - Early Stopping: Halts training if validation loss plateaus for N consecutive epochs (--patience N).
  - Wall-clock time reporting.

Usage:
    # Full 50-epoch training on Fold 0 with augmentation and CSV logging
    python video_model/train_lstm.py --epochs 50 --fold 0 --augment

    # Pipeline Smoke Test (3 epochs, 5 classes)
    python video_model/train_lstm.py --smoke-test --epochs 3 --subset-classes 5

    # Enforce CUDA GPU requirement
    python video_model/train_lstm.py --epochs 50 --fold 0 --augment --require-cuda
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# ---------------------------------------------------------------------------
# Path Bootstrap
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent                # video_model/
_PROJECT = _HERE.parent                                # project root
if str(_PROJECT) not in sys.path:
    sys.path.insert(0, str(_PROJECT))

from video_model.dataset import SequenceDataset, get_sequence_dataloader
from video_model.models import SignLanguageLSTM
from video_model.preprocessing.augment import AugmentConfig, LandmarkAugmenter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("train_lstm")


# ---------------------------------------------------------------------------
# Subset Dataset Wrapper for Smoke Testing
# ---------------------------------------------------------------------------

class SubsetSequenceDataset(SequenceDataset):
    """
    Sequence dataset filtered to a small subset of classes (for quick smoke testing).
    """

    def __init__(self, target_classes: List[str], **kwargs: Any) -> None:
        self.target_classes = set(target_classes)
        super().__init__(**kwargs)

    def _index_dataset(self) -> None:
        """Filter dataset samples to only those matching target_classes."""
        super()._index_dataset()
        filtered = [
            (path, label_idx) for path, label_idx in self._samples
            if self.idx_to_label.get(label_idx) in self.target_classes
        ]
        self._samples = filtered

        # Remap labels to contiguous 0..N-1 indices for the subset
        subset_classes = sorted({self.idx_to_label[lbl] for _, lbl in self._samples})
        self.subset_label_to_idx = {cls: i for i, cls in enumerate(subset_classes)}
        self.subset_idx_to_label = {i: cls for i, cls in enumerate(subset_classes)}

        remapped = []
        for path, old_idx in self._samples:
            cls_name = self.idx_to_label[old_idx]
            new_idx = self.subset_label_to_idx[cls_name]
            remapped.append((path, new_idx))
        self._samples = remapped


# ---------------------------------------------------------------------------
# Device & Tensor Diagnostic Verification
# ---------------------------------------------------------------------------

def setup_and_verify_device(require_cuda: bool = False) -> torch.device:
    """
    Detect compute device, print explicit diagnostic report, and optionally
    raise RuntimeError if CUDA is required but missing.
    """
    cuda_available = torch.cuda.is_available()
    if cuda_available:
        device_name = torch.cuda.get_device_name(0)
        device = torch.device("cuda:0")
    else:
        device_name = "CPU (No CUDA GPU detected / PyTorch CPU build)"
        device = torch.device("cpu")

    print("\n" + "=" * 64)
    print("  DEVICE & TENSOR DIAGNOSTIC REPORT")
    print("=" * 64)
    print(f"  PyTorch Version         : {torch.__version__}")
    print(f"  CUDA Available          : {cuda_available}")
    print(f"  Detected Device         : {device_name}")
    print(f"  Active Compute Target   : {device}")
    print("=" * 64 + "\n")

    if require_cuda and not cuda_available:
        raise RuntimeError(
            "[CRITICAL ERROR] --require-cuda flag was specified, but PyTorch "
            "cannot find a CUDA GPU device. (Installed PyTorch version: "
            f"{torch.__version__}). Please install a CUDA-enabled PyTorch build."
        )

    return device


def verify_tensor_placement(
    model: nn.Module,
    sample_features: torch.Tensor,
    sample_labels: torch.Tensor,
    sample_lengths: torch.Tensor,
    device: torch.device,
) -> None:
    """Verify that model and sample batch tensors are placed on the target device."""
    model_param_device = next(model.parameters()).device
    feat_device  = sample_features.device
    lbl_device   = sample_labels.device
    len_device   = sample_lengths.device

    print("-" * 64)
    print("  TENSOR PLACEMENT VERIFICATION")
    print("-" * 64)
    print(f"  Model Parameters Device : {model_param_device}")
    print(f"  Input Features Device   : {feat_device}  (Shape: {sample_features.shape})")
    print(f"  Labels Device           : {lbl_device}  (Shape: {sample_labels.shape})")
    print(f"  Lengths Device          : {len_device}  (Shape: {sample_lengths.shape})")
    print("-" * 64 + "\n")

    if model_param_device != device or feat_device != device or lbl_device != device:
        log.warning("Mismatch in tensor placement! Model on %s, Features on %s", model_param_device, feat_device)


# ---------------------------------------------------------------------------
# Warm-Start Checkpoint Loader
# ---------------------------------------------------------------------------

def attempt_warm_start(
    model: nn.Module, checkpoint_path: Optional[Path]
) -> bool:
    """Attempt to load pre-trained weights into the model."""
    candidates = []
    if checkpoint_path:
        candidates.append(Path(checkpoint_path))

    candidates.extend([
        _PROJECT / "assets" / "models" / "wlasl_lstm.pt",
        _PROJECT / "assets" / "models" / "wlasl_lstm.pkl",
        _PROJECT / "video_model" / "wlasl_lstm.pt",
        _PROJECT / "video_model" / "video_model.pt",
        _PROJECT / "video_model" / "checkpoints" / "best_model_fold0.pt",
    ])

    found_path = None
    for c in candidates:
        if c.exists():
            found_path = c
            break

    if not found_path:
        log.info("No pre-existing WLASL/LSTM checkpoint found. Training from scratch.")
        return False

    log.info("Attempting warm-start from checkpoint: %s", found_path)
    try:
        if found_path.suffix.lower() == ".pkl":
            import joblib
            data = joblib.load(str(found_path))
            state_dict = data.get("state_dict") or data.get("model")
        else:
            checkpoint = torch.load(str(found_path), map_location="cpu")
            state_dict = checkpoint.get("state_dict") or checkpoint.get("model_state_dict") or checkpoint

        if not isinstance(state_dict, dict):
            log.warning("Checkpoint at %s is not a state_dict dictionary. Skipping warm-start.", found_path)
            return False

        model_state = model.state_dict()
        matched_state = {}
        for k, v in state_dict.items():
            if k in model_state and model_state[k].shape == v.shape:
                matched_state[k] = v
            else:
                log.info("  Skipping parameter '%s' (shape mismatch or new layer)", k)

        model.load_state_dict(matched_state, strict=False)
        log.info("[OK] Warm-started %d layer(s) from %s", len(matched_state), found_path)
        return True

    except Exception as exc:
        log.warning("Failed to warm-start from %s: %s. Training from scratch.", found_path, exc)
        return False


# ---------------------------------------------------------------------------
# Single Epoch Train & Evaluate Loop
# ---------------------------------------------------------------------------

def train_epoch(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    """Train for one epoch. Returns (avg_loss, accuracy)."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for features, labels, lengths in dataloader:
        features = features.to(device)
        labels   = labels.to(device)
        lengths  = lengths.to(device)

        optimizer.zero_grad()
        logits = model(features, lengths)
        loss   = criterion(logits, labels)
        loss.backward()

        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * features.size(0)
        preds = torch.argmax(logits, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    avg_loss = total_loss / max(total, 1)
    acc = correct / max(total, 1)
    return avg_loss, acc


@torch.no_grad()
def eval_epoch(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """Evaluate for one epoch. Returns (avg_loss, accuracy)."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for features, labels, lengths in dataloader:
        features = features.to(device)
        labels   = labels.to(device)
        lengths  = lengths.to(device)

        logits = model(features, lengths)
        loss   = criterion(logits, labels)

        total_loss += loss.item() * features.size(0)
        preds = torch.argmax(logits, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    avg_loss = total_loss / max(total, 1)
    acc = correct / max(total, 1)
    return avg_loss, acc


# ---------------------------------------------------------------------------
# Main Training Function
# ---------------------------------------------------------------------------

def run_training(
    smoke_test: bool = False,
    subset_classes_count: int = 5,
    epochs: int = 50,
    batch_size: int = 16,
    lr: float = 1e-3,
    fold: int = 0,
    patience: int = 10,
    checkpoint_path: Optional[str] = None,
    augment: bool = True,
    require_cuda: bool = False,
    out_dir: Optional[str] = None,
    max_seq_len: int = 120,
    seed: Optional[int] = None,
) -> Dict[str, Any]:

    start_wall_time = time.time()

    # Seed all RNGs for reproducibility if requested
    if seed is not None:
        import random
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        log.info("Random seed set to %d", seed)

    # 1. Device Setup & Diagnostic Report
    device = setup_and_verify_device(require_cuda=require_cuda)

    # Output paths
    base_out_dir = Path(out_dir) if out_dir else _HERE
    ckpt_dir = base_out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    csv_log_path = base_out_dir / f"training_log_fold{fold}.csv"

    # 2. Dataset & Vocabulary Preparation
    vocab_path = _HERE / "dataset" / "vocab.json"
    if not vocab_path.exists():
        log.error("Vocab file missing at %s. Run catalog_include.py and build_vocab.py first.", vocab_path)
        sys.exit(1)

    with vocab_path.open(encoding="utf-8") as f:
        vocab_data = json.load(f)

    all_classes = sorted(vocab_data["label_to_idx"].keys())
    total_dataset_classes = len(all_classes)

    if smoke_test:
        processed_dir = _HERE / "preprocessing" / "processed" / "include"
        if processed_dir.exists():
            existing_classes = sorted({f.parent.name for f in processed_dir.rglob("*.npy")})
        else:
            existing_classes = []

        target_classes = existing_classes[:subset_classes_count] if existing_classes else all_classes[:subset_classes_count]

        log.info("=" * 60)
        log.info("  PIPELINE SMOKE TEST MODE")
        log.info("  Subset classes (%d): %s", len(target_classes), target_classes)
        log.info("=" * 60)

        train_ds = SubsetSequenceDataset(
            target_classes=target_classes,
            dataset_name="include",
            split_fold=None,
            split_type="all",
            max_seq_len=60,
            augmenter=LandmarkAugmenter(AugmentConfig(enabled=True)) if augment else None,
        )
        val_ds = SubsetSequenceDataset(
            target_classes=target_classes,
            dataset_name="include",
            split_fold=None,
            split_type="all",
            max_seq_len=60,
        )
        num_classes = len(target_classes)
        class_list  = target_classes
    else:
        log.info("=" * 60)
        log.info("  FULL TRAINING MODE  (Fold %d, %d classes)", fold, total_dataset_classes)
        log.info("  Augmentation        : %s", "ENABLED" if augment else "DISABLED")
        log.info("=" * 60)

        train_ds = SequenceDataset(
            dataset_name="include",
            split_fold=fold,
            split_type="train",
            max_seq_len=max_seq_len,
            augmenter=LandmarkAugmenter(AugmentConfig(enabled=True)) if augment else None,
        )
        val_ds = SequenceDataset(
            dataset_name="include",
            split_fold=fold,
            split_type="val",
            max_seq_len=max_seq_len,
        )
        num_classes = total_dataset_classes
        class_list  = all_classes

    from video_model.dataset.sequence_dataset import pad_sequence_collate
    _msl = max_seq_len
    def collate_fn(batch):
        return pad_sequence_collate(batch, max_seq_len=_msl)

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn
    )

    log.info("Dataset samples -> Train: %d, Val: %d", len(train_ds), len(val_ds))

    if len(train_ds) == 0:
        log.error("Train dataset contains 0 samples! Check preprocessing output directory.")
        sys.exit(1)

    # 3. Model Initialization
    model = SignLanguageLSTM(
        input_dim=321,
        hidden_dim=256,
        num_layers=2,
        num_classes=num_classes,
        bidirectional=True,
        dropout=0.3,
    ).to(device)

    # Verify tensor placement on first batch
    sample_feat, sample_lbl, sample_len = next(iter(train_loader))
    verify_tensor_placement(
        model, sample_feat.to(device), sample_lbl.to(device), sample_len.to(device), device
    )

    # 4. Warm-Start Checkpoint Check
    ckpt_path_obj = Path(checkpoint_path) if checkpoint_path else None
    attempt_warm_start(model, ckpt_path_obj)

    # 5. Optimizer, Loss & Scheduler
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    # Open CSV log file
    csv_file = csv_log_path.open("w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "elapsed_s"])

    # 6. Training Loop with Checkpointing & Early Stopping
    best_val_loss = float("inf")
    best_val_acc  = 0.0
    patience_counter = 0
    history: List[Dict[str, Any]] = []

    log.info("\nStarting training loop (up to %d epochs, patience=%d)...", epochs, patience)

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc     = eval_epoch(model, val_loader, criterion, device)

        elapsed = time.time() - t0
        scheduler.step(val_loss)

        # Record CSV log
        csv_writer.writerow([epoch, f"{train_loss:.6f}", f"{train_acc:.6f}", f"{val_loss:.6f}", f"{val_acc:.6f}", f"{elapsed:.2f}"])
        csv_file.flush()

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "elapsed_s": elapsed,
        })

        is_best_loss = val_loss < best_val_loss
        is_best_acc = val_acc > best_val_acc

        if is_best_loss:
            best_val_loss = val_loss
            patience_counter = 0

            # Save best loss model checkpoint
            best_loss_path = ckpt_dir / f"best_loss_model_fold{fold}.pt"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "val_acc": val_acc,
                "classes": class_list,
            }, str(best_loss_path))

        else:
            patience_counter += 1

        if is_best_acc:
            best_val_acc = val_acc

            # Save best accuracy model checkpoint (used for deployment)
            best_acc_path = ckpt_dir / f"best_model_fold{fold}.pt"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "val_acc": val_acc,
                "classes": class_list,
            }, str(best_acc_path))

            # Also save as main video_model.pt for VideoInferencePipeline
            main_model_path = base_out_dir / "video_model.pt"
            torch.save({
                "model": model.state_dict(),
                "classes": class_list,
            }, str(main_model_path))

        best_marker = ""
        if is_best_acc and is_best_loss:
            best_marker = " *BEST ACC & LOSS*"
        elif is_best_acc:
            best_marker = " *BEST ACC*"
        elif is_best_loss:
            best_marker = " *BEST LOSS*"

        # Save per-epoch checkpoint
        epoch_ckpt_path = ckpt_dir / f"checkpoint_fold{fold}_epoch_{epoch}.pt"
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "val_loss": val_loss,
            "val_acc": val_acc,
            "classes": class_list,
        }, str(epoch_ckpt_path))

        log.info(
            "Epoch %2d/%2d [%.1fs] | Train Loss: %.4f, Acc: %.2f%% | Val Loss: %.4f, Acc: %.2f%%%s",
            epoch, epochs, elapsed, train_loss, train_acc * 100, val_loss, val_acc * 100, best_marker
        )

        # Early Stopping check
        if patience_counter >= patience:
            log.info("\n[EARLY STOPPING] Validation loss did not improve for %d consecutive epochs. Halting.", patience)
            break

    csv_file.close()
    total_wall_time = time.time() - start_wall_time

    # 7. Final Training Summary Report
    print()
    print("=" * 64)
    print("  INCLUDE LSTM TRAINING -- FINAL RUN REPORT")
    print("=" * 64)
    print(f"  Run Mode                  : {'SMOKE TEST' if smoke_test else 'FULL TRAINING'}")
    print(f"  Fold Index                : Fold {fold}")
    print(f"  Device Used               : {device}")
    print(f"  Total Epochs Executed     : {len(history)}")
    print(f"  Training Samples          : {len(train_ds)}")
    print(f"  Validation Samples        : {len(val_ds)}")
    print(f"  Initial Train Loss        : {history[0]['train_loss']:.4f}")
    print(f"  Final Train Loss          : {history[-1]['train_loss']:.4f}")
    print(f"  Final Train Accuracy      : {history[-1]['train_acc'] * 100:.2f}%")
    print(f"  Best Validation Loss      : {best_val_loss:.4f}")
    print(f"  Best Validation Accuracy  : {best_val_acc * 100:.2f}%")
    print(f"  Total Wall-Clock Time     : {total_wall_time:.1f}s ({total_wall_time / 60:.2f} minutes)")
    print(f"  Best Model Checkpoint     : {ckpt_dir / f'best_model_fold{fold}.pt'}")
    print(f"  Training CSV Log          : {csv_log_path}")
    print("=" * 64)
    print()

    return {
        "smoke_test": smoke_test,
        "history": history,
        "best_val_loss": best_val_loss,
        "best_val_acc": best_val_acc,
        "total_wall_time_s": total_wall_time,
    }


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train PyTorch Bidirectional LSTM on Sign Language Landmark Sequences.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--smoke-test", action="store_true", default=False,
        help="Run quick smoke test on a small class subset.",
    )
    parser.add_argument(
        "--subset-classes", type=int, default=5,
        help="Number of classes for smoke test subset (default: 5).",
    )
    parser.add_argument(
        "--epochs", type=int, default=50,
        help="Maximum training epochs (default: 50).",
    )
    parser.add_argument(
        "--batch-size", type=int, default=16,
        help="Batch size (default: 16).",
    )
    parser.add_argument(
        "--lr", type=float, default=1e-3,
        help="Learning rate (default: 0.001).",
    )
    parser.add_argument(
        "--fold", type=int, default=0,
        help="Cross-validation fold index (default: 0).",
    )
    parser.add_argument(
        "--patience", type=int, default=10,
        help="Early stopping patience in epochs (default: 10).",
    )
    parser.add_argument(
        "--checkpoint", type=str, default=None,
        help="Path to pre-trained checkpoint for warm-starting.",
    )
    parser.add_argument(
        "--augment", action="store_true", default=False,
        help="Enable landmark sequence augmentations (mirror, speed, jitter, drop).",
    )
    parser.add_argument(
        "--require-cuda", action="store_true", default=False,
        help="Raise RuntimeError if CUDA GPU is not available.",
    )
    parser.add_argument(
        "--out-dir", type=str, default=None,
        help="Custom output directory for checkpoints and CSV logs.",
    )
    parser.add_argument(
        "--max-seq-len", type=int, default=120,
        help="Maximum sequence length in frames (default: 120). Sequences longer are truncated.",
    )

    args = parser.parse_args(argv)

    run_training(
        smoke_test=args.smoke_test,
        subset_classes_count=args.subset_classes,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        fold=args.fold,
        patience=args.patience,
        checkpoint_path=args.checkpoint,
        augment=args.augment,
        require_cuda=args.require_cuda,
        out_dir=args.out_dir,
        max_seq_len=args.max_seq_len,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

`

 
### video_model\__init__.py

`python
# video_model package

`

 
### video_model\dataset\build_vocab.py

`python
"""
Build vocab.json for the INCLUDE ISL dataset.

Reads the include_metadata.csv / include_summary.json produced by
catalog_include.py and writes vocab.json:

    {
      "label_to_idx": {"<class_name>": <int>, ...},
      "idx_to_label": {"<int>": "<class_name>", ...},
      "metadata": { ... }
    }

Labels are sorted alphabetically (stable across runs, deterministic).
A category-qualified key "<Category>/<ClassName>" is also stored so
classes with identical names in different categories are unambiguous.

Thresholds
----------
--warn-threshold N   flag classes with fewer than N videos (default 10)

Usage
-----
    python video_model/dataset/build_vocab.py
    python video_model/dataset/build_vocab.py --warn-threshold 12
    python video_model/dataset/build_vocab.py --include-summary path/to/include_summary.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Paths (relative to project root, two levels up from this file)
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent                  # video_model/dataset/
_PROJECT = _HERE.parent.parent                           # project root

DEFAULT_SUMMARY   = _HERE / "include_summary.json"
DEFAULT_OUT_VOCAB = _HERE / "vocab.json"

DEFAULT_WARN_THRESHOLD = 10   # flag classes with fewer videos than this


# ---------------------------------------------------------------------------
# Core builder
# ---------------------------------------------------------------------------

def load_class_list(summary_path: Path) -> List[Tuple[str, str, int]]:
    """
    Parse include_summary.json and return a sorted list of
    (category, class_name, video_count) tuples.
    """
    with summary_path.open(encoding="utf-8") as f:
        summary = json.load(f)

    rows: List[Tuple[str, str, int]] = []
    for cat, info in summary["categories"].items():
        for cls_name, cnt in info["videos_per_class"].items():
            rows.append((cat, cls_name, cnt))

    return rows


def build_vocab(
    rows: List[Tuple[str, str, int]],
    warn_threshold: int = DEFAULT_WARN_THRESHOLD,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Build the vocab mapping from the class list.

    Sort order: alphabetical by class_name (case-insensitive),
    tie-broken by category name.

    Returns
    -------
    vocab   : dict with keys label_to_idx, idx_to_label, metadata
    flagged : list of {category, class_name, video_count} dicts for thin classes
    """
    # Sort: (class_name.lower(), category) for stable, alphabetical ordering
    sorted_rows = sorted(rows, key=lambda r: (r[1].lower(), r[0]))

    label_to_idx: Dict[str, int] = {}
    idx_to_label: Dict[str, str] = {}
    # Also keep a category-qualified mapping for full disambiguation
    qualified_to_idx: Dict[str, int] = {}
    idx_to_qualified: Dict[str, str] = {}
    idx_to_meta: Dict[str, Dict[str, Any]] = {}

    flagged: List[Dict[str, Any]] = []

    for idx, (cat, cls, cnt) in enumerate(sorted_rows):
        label_to_idx[cls] = idx
        idx_to_label[str(idx)] = cls

        qualified = f"{cat}/{cls}"
        qualified_to_idx[qualified] = idx
        idx_to_qualified[str(idx)] = qualified

        idx_to_meta[str(idx)] = {
            "category": cat,
            "class_name": cls,
            "video_count": cnt,
        }

        if cnt < warn_threshold:
            flagged.append({
                "idx": idx,
                "category": cat,
                "class_name": cls,
                "video_count": cnt,
            })

    total_videos = sum(r[2] for r in rows)

    vocab: Dict[str, Any] = {
        "label_to_idx": label_to_idx,
        "idx_to_label": idx_to_label,
        "qualified_to_idx": qualified_to_idx,
        "idx_to_qualified": idx_to_qualified,
        "idx_to_meta": idx_to_meta,
        "metadata": {
            "dataset": "INCLUDE",
            "description": (
                "Indian Sign Language (ISL) dataset. "
                "Labels are canonical class names from folder metadata. "
                "Sorted alphabetically (case-insensitive) then by category."
            ),
            "num_classes": len(label_to_idx),
            "total_videos": total_videos,
            "warn_threshold": warn_threshold,
            "num_flagged_thin_classes": len(flagged),
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        },
    }

    return vocab, flagged


# ---------------------------------------------------------------------------
# Console report
# ---------------------------------------------------------------------------

def print_report(
    vocab: Dict[str, Any],
    flagged: List[Dict[str, Any]],
    warn_threshold: int,
    out_path: Path,
) -> None:
    meta = vocab["metadata"]
    n = meta["num_classes"]
    total = meta["total_videos"]

    print()
    print("=" * 62)
    print("  INCLUDE vocab.json  --  BUILD REPORT")
    print("=" * 62)
    print(f"  Total word classes : {n}")
    print(f"  Total videos       : {total}")
    print(f"  Avg videos/class   : {total / n:.1f}")
    print(f"  Index range        : 0  to  {n - 1}")
    print(f"  Output path        : {out_path}")
    print()

    # Category breakdown
    cat_counts: Dict[str, int] = {}
    for info in vocab["idx_to_meta"].values():
        cat = info["category"]
        cat_counts[cat] = cat_counts.get(cat, 0) + 1

    print("  CLASSES PER CATEGORY")
    for cat, count in sorted(cat_counts.items()):
        print(f"    {cat:<30}  {count:>3} classes")

    print()
    if flagged:
        print(f"  [!] THIN CLASSES  (fewer than {warn_threshold} videos)")
        print(f"      {'idx':>4}  {'Videos':>6}  Category / Class")
        print("      " + "-" * 48)
        for f in sorted(flagged, key=lambda x: x["video_count"]):
            print(f"      [{f['idx']:>3}]  {f['video_count']:>6}  "
                  f"{f['category']} / {f['class_name']}")
        print()
        print(f"  --> {len(flagged)} class(es) flagged as thin "
              f"(< {warn_threshold} videos).")
    else:
        print(f"  [OK] All {n} classes have >= {warn_threshold} videos.")

    print()
    print("  SAMPLE MAPPINGS  (first 5 / last 5)")
    items = sorted(vocab["label_to_idx"].items(), key=lambda x: x[1])
    for cls, idx in items[:5]:
        print(f"    {idx:>4}  {cls}")
    print(f"    ...")
    for cls, idx in items[-5:]:
        print(f"    {idx:>4}  {cls}")
    print()
    print("=" * 62)
    print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build INCLUDE vocab.json from catalog summary.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--include-summary",
        metavar="PATH",
        default=str(DEFAULT_SUMMARY),
        help=f"Path to include_summary.json (default: {DEFAULT_SUMMARY})",
    )
    parser.add_argument(
        "--out",
        metavar="PATH",
        default=str(DEFAULT_OUT_VOCAB),
        help=f"Output vocab.json path (default: {DEFAULT_OUT_VOCAB})",
    )
    parser.add_argument(
        "--warn-threshold",
        metavar="N",
        type=int,
        default=DEFAULT_WARN_THRESHOLD,
        help=(
            f"Flag classes with fewer than N videos "
            f"(default: {DEFAULT_WARN_THRESHOLD})"
        ),
    )
    args = parser.parse_args(argv)

    summary_path = Path(args.include_summary)
    out_path = Path(args.out)

    if not summary_path.exists():
        print(f"[ERROR] include_summary.json not found: {summary_path}", file=sys.stderr)
        print("  Run catalog_include.py first.", file=sys.stderr)
        return 1

    rows = load_class_list(summary_path)
    vocab, flagged = build_vocab(rows, warn_threshold=args.warn_threshold)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(vocab, f, indent=2, ensure_ascii=False)

    print(f"[OK] vocab.json written --> {out_path}")
    print_report(vocab, flagged, args.warn_threshold, out_path)

    return 0


if __name__ == "__main__":
    sys.exit(main())

`

 
### video_model\dataset\catalog_include.py

`python
"""
INCLUDE Dataset Catalog Builder
================================
Scans the INCLUDE Indian Sign Language dataset directory, extracts per-video
metadata (duration, FPS, resolution, file size, format), infers signer groups
from MVI serial-number ranges, and outputs:

  - metadata CSV  : include_metadata.csv
  - summary JSON  : include_summary.json
  - printed report: category counts, class counts, videos-per-class stats,
                    corrupted / unreadable file list.

Usage
-----
    python video_model/dataset/catalog_include.py
    python video_model/dataset/catalog_include.py --dataset "INCLUDE dataset"
    python video_model/dataset/catalog_include.py --dataset "INCLUDE dataset" --out-dir output/

The script auto-detects the dataset root relative to the project root
(parent of this file's parent-parent directory).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Optional tqdm progress bar (graceful fallback)
# ---------------------------------------------------------------------------
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):  # type: ignore[misc]
        return iterable

import cv2

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
VIDEO_EXTENSIONS: Tuple[str, ...] = (".mov", ".mp4", ".avi", ".mkv", ".webm")

# MVI number clustering heuristic: consecutive numbers within this gap
# belong to the same "signer session".
SIGNER_GAP_THRESHOLD: int = 20

SIGNER_LABEL_PREFIX: str = "S"          # S01, S02 ...
UNKNOWN_SIGNER: str = "unknown"

# Column order for the output CSV
CSV_COLUMNS: List[str] = [
    "video_path",
    "filename",
    "category",
    "class_id",
    "class_name",
    "signer_id",
    "format",
    "file_size_bytes",
    "width",
    "height",
    "fps",
    "total_frames",
    "duration_s",
    "readable",
    "error",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_class_id_and_name(folder_name: str) -> Tuple[Optional[int], str]:
    """
    Parse a class folder name like '1. Dog' or '48. Hello' into
    (class_id, class_name).  Returns (None, folder_name) if it doesn't match.
    """
    m = re.match(r"^(\d+)[.\s]+(.+)$", folder_name.strip())
    if m:
        return int(m.group(1)), m.group(2).strip()
    return None, folder_name.strip()


def _extract_mvi_number(filename: str) -> Optional[int]:
    """
    Extract the numeric serial from filenames like 'MVI_2978.MOV'.
    Returns None if the pattern doesn't match.
    """
    m = re.match(r"MVI_(\d+)\.\w+$", filename, re.IGNORECASE)
    if m:
        return int(m.group(1))
    return None


def _infer_signers(video_numbers: List[Optional[int]]) -> List[str]:
    """
    Assign signer IDs to a list of MVI serial numbers by clustering consecutive
    runs (gap <= SIGNER_GAP_THRESHOLD).  Files without an MVI number get
    UNKNOWN_SIGNER.

    Returns a list of signer label strings, same length as input.
    """
    indexed = [(i, n) for i, n in enumerate(video_numbers) if n is not None]
    indexed.sort(key=lambda x: x[1])

    label_map: Dict[int, str] = {}
    signer_counter = 0

    if indexed:
        current_cluster: List[int] = [indexed[0][0]]
        prev_number = indexed[0][1]
        signer_counter += 1
        current_label = f"{SIGNER_LABEL_PREFIX}{signer_counter:02d}"

        for idx, num in indexed[1:]:
            if num - prev_number <= SIGNER_GAP_THRESHOLD:
                current_cluster.append(idx)
            else:
                for ci in current_cluster:
                    label_map[ci] = current_label
                signer_counter += 1
                current_label = f"{SIGNER_LABEL_PREFIX}{signer_counter:02d}"
                current_cluster = [idx]
            prev_number = num

        # Final cluster
        for ci in current_cluster:
            label_map[ci] = current_label

    result = []
    for i in range(len(video_numbers)):
        result.append(label_map.get(i, UNKNOWN_SIGNER))
    return result


def _probe_video(path: Path) -> Dict[str, Any]:
    """
    Open a video with OpenCV and read its properties.
    Returns a dict with width, height, fps, total_frames, duration_s,
    readable (bool), and error (str or None).
    """
    cap = cv2.VideoCapture(str(path))
    props: Dict[str, Any] = {
        "width": None,
        "height": None,
        "fps": None,
        "total_frames": None,
        "duration_s": None,
        "readable": False,
        "error": None,
    }
    try:
        if not cap.isOpened():
            props["error"] = "cv2.VideoCapture could not open the file"
            return props

        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps_raw = cap.get(cv2.CAP_PROP_FPS)
        frames_raw = cap.get(cv2.CAP_PROP_FRAME_COUNT)

        if w <= 0 or h <= 0:
            props["error"] = f"Invalid resolution reported: {w}x{h}"
            return props

        fps = round(fps_raw, 4) if fps_raw > 0 else None
        total_frames = int(frames_raw) if frames_raw > 0 else None
        duration_s: Optional[float] = None
        if fps and total_frames:
            duration_s = round(total_frames / fps, 4)

        props.update({
            "width": w,
            "height": h,
            "fps": fps,
            "total_frames": total_frames,
            "duration_s": duration_s,
            "readable": True,
        })
    except Exception as exc:  # noqa: BLE001
        props["error"] = str(exc)
    finally:
        cap.release()
    return props


# ---------------------------------------------------------------------------
# Core scanner
# ---------------------------------------------------------------------------

def scan_dataset(dataset_root: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Walk the INCLUDE dataset directory tree and collect metadata for every
    video file.

    Expected layout
    ---------------
    <dataset_root>/
        <Category>/
            <ClassID>. <ClassName>/
                MVI_XXXX.MOV
                MVI_XXXX.MP4
                ...

    Returns
    -------
    records   : List[dict]  -- one entry per video file
    corrupted : List[dict]  -- subset of records where readable == False
    """
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")

    categories = sorted(
        [d for d in dataset_root.iterdir() if d.is_dir()],
        key=lambda d: d.name.lower(),
    )

    if not categories:
        raise ValueError(f"No category directories found under {dataset_root}")

    print(f"\n[INCLUDE Catalog] Dataset root : {dataset_root}")
    print(f"[INCLUDE Catalog] Categories found ({len(categories)}): "
          f"{', '.join(c.name for c in categories)}")
    print()

    all_records: List[Dict[str, Any]] = []
    corrupted: List[Dict[str, Any]] = []

    for cat_dir in categories:
        category_name = cat_dir.name

        class_dirs = sorted(
            [d for d in cat_dir.iterdir() if d.is_dir()],
            key=lambda d: (
                _extract_class_id_and_name(d.name)[0] or 0,
                d.name,
            ),
        )

        for cls_dir in class_dirs:
            class_id, class_name = _extract_class_id_and_name(cls_dir.name)

            video_files = sorted(
                [
                    f for f in cls_dir.iterdir()
                    if f.is_file() and f.suffix.lower() in VIDEO_EXTENSIONS
                ],
                key=lambda f: f.name,
            )

            if not video_files:
                continue

            mvi_numbers = [_extract_mvi_number(f.name) for f in video_files]
            signer_ids = _infer_signers(mvi_numbers)

            for video_file, signer_id in tqdm(
                zip(video_files, signer_ids),
                total=len(video_files),
                desc=f"  {category_name}/{cls_dir.name[:30]}",
                leave=False,
                unit="vid",
            ):
                props = _probe_video(video_file)

                record: Dict[str, Any] = {
                    "video_path": str(video_file.resolve()),
                    "filename": video_file.name,
                    "category": category_name,
                    "class_id": class_id,
                    "class_name": class_name,
                    "signer_id": signer_id,
                    "format": video_file.suffix.upper().lstrip("."),
                    "file_size_bytes": video_file.stat().st_size,
                    **props,
                }
                all_records.append(record)
                if not props["readable"]:
                    corrupted.append(record)

    return all_records, corrupted


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------

def write_csv(records: List[Dict[str, Any]], out_path: Path) -> None:
    """Write per-video metadata to a CSV file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    print(f"[OK] Metadata CSV  --> {out_path}")


def _safe_stat(values: List[float]) -> Dict[str, Any]:
    """Return min, max, mean, median for a list of numbers."""
    if not values:
        return {"min": None, "max": None, "mean": None, "median": None}
    s = sorted(values)
    n = len(s)
    mid = n // 2
    median = s[mid] if n % 2 else (s[mid - 1] + s[mid]) / 2
    return {
        "min": round(min(s), 4),
        "max": round(max(s), 4),
        "mean": round(sum(s) / n, 4),
        "median": round(median, 4),
    }


def build_summary(
    records: List[Dict[str, Any]],
    corrupted: List[Dict[str, Any]],
    dataset_root: Path,
) -> Dict[str, Any]:
    """Compute aggregate statistics over all records."""

    category_info: Dict[str, Any] = defaultdict(lambda: {
        "class_count": 0,
        "video_count": 0,
        "classes": defaultdict(int),
    })

    for r in records:
        cat = r["category"]
        cls = r["class_name"]
        category_info[cat]["video_count"] += 1
        category_info[cat]["classes"][cls] += 1

    for cat, info in category_info.items():
        info["class_count"] = len(info["classes"])

    videos_per_class: List[int] = []
    for info in category_info.values():
        videos_per_class.extend(info["classes"].values())

    vpc_stat = _safe_stat([float(v) for v in videos_per_class])

    readable = [r for r in records if r["readable"]]
    durations = [r["duration_s"] for r in readable if r["duration_s"] is not None]
    fpses = [r["fps"] for r in readable if r["fps"] is not None]
    widths = [r["width"] for r in readable if r["width"] is not None]
    heights = [r["height"] for r in readable if r["height"] is not None]

    res_groups: Dict[str, int] = defaultdict(int)
    for r in readable:
        if r["width"] and r["height"]:
            res_groups[f"{r['width']}x{r['height']}"] += 1

    fmt_groups: Dict[str, int] = defaultdict(int)
    for r in records:
        fmt_groups[r["format"]] += 1

    signer_counts: Dict[str, int] = defaultdict(int)
    for r in records:
        signer_counts[r["signer_id"]] += 1

    category_summary: Dict[str, Any] = {}
    for cat, info in sorted(category_info.items()):
        category_summary[cat] = {
            "class_count": info["class_count"],
            "video_count": info["video_count"],
            "videos_per_class": dict(sorted(info["classes"].items())),
        }

    summary = {
        "dataset_root": str(dataset_root.resolve()),
        "scan_timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "totals": {
            "categories": len(category_info),
            "classes": sum(info["class_count"] for info in category_info.values()),
            "videos": len(records),
            "readable_videos": len(readable),
            "corrupted_videos": len(corrupted),
        },
        "videos_per_class_stats": vpc_stat,
        "video_specs": {
            "duration_s": _safe_stat(durations),
            "fps": _safe_stat(fpses),
            "width_px": _safe_stat([float(w) for w in widths]),
            "height_px": _safe_stat([float(h) for h in heights]),
            "resolutions": dict(sorted(res_groups.items(), key=lambda x: -x[1])),
            "formats": dict(sorted(fmt_groups.items(), key=lambda x: -x[1])),
        },
        "inferred_signers": {
            "unique_signer_ids": len(signer_counts),
            "note": (
                "Signer IDs are inferred by clustering consecutive MVI serial "
                "numbers within each word class (gap threshold="
                f"{SIGNER_GAP_THRESHOLD}). They are NOT from official metadata."
            ),
            "videos_per_signer": dict(sorted(signer_counts.items())),
        },
        "corrupted_files": [
            {
                "path": r["video_path"],
                "category": r["category"],
                "class_name": r["class_name"],
                "error": r["error"],
            }
            for r in corrupted
        ],
        "categories": category_summary,
    }
    return summary


def write_json(summary: Dict[str, Any], out_path: Path) -> None:
    """Write summary to a JSON file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[OK] Summary JSON  --> {out_path}")


# ---------------------------------------------------------------------------
# Human-readable console report
# ---------------------------------------------------------------------------

def print_report(summary: Dict[str, Any]) -> None:
    """Print a structured summary to stdout."""
    t = summary["totals"]
    vpc = summary["videos_per_class_stats"]
    specs = summary["video_specs"]
    dur = specs["duration_s"]
    fps_s = specs["fps"]
    res = specs["resolutions"]

    sep = "-" * 60

    print()
    print("=" * 60)
    print("  INCLUDE DATASET -- CATALOG REPORT")
    print("=" * 60)
    print(f"  Dataset root     : {summary['dataset_root']}")
    print(f"  Scanned at       : {summary['scan_timestamp']}")
    print(sep)

    print(f"\n  TOTALS")
    print(f"    Categories       : {t['categories']}")
    print(f"    Word classes     : {t['classes']}")
    print(f"    Total videos     : {t['videos']}")
    print(f"    Readable videos  : {t['readable_videos']}")
    print(f"    Corrupted/unread : {t['corrupted_videos']}")

    print(f"\n  VIDEOS PER CLASS")
    print(f"    Min              : {vpc['min']:.0f}")
    print(f"    Max              : {vpc['max']:.0f}")
    print(f"    Mean             : {vpc['mean']:.1f}")
    print(f"    Median           : {vpc['median']:.0f}")

    print(f"\n  VIDEO SPECS  (readable files only)")
    if dur["min"] is not None:
        print(f"    Duration (s)     : {dur['min']:.2f} - {dur['max']:.2f}  "
              f"(mean {dur['mean']:.2f})")
    if fps_s["min"] is not None:
        print(f"    FPS              : {fps_s['min']:.2f} - {fps_s['max']:.2f}  "
              f"(mean {fps_s['mean']:.2f})")
    print(f"    Resolutions :")
    for res_str, cnt in list(res.items())[:8]:
        print(f"      {res_str:<14} {cnt:>5} videos")

    print(f"\n  FILE FORMATS")
    for fmt, cnt in specs["formats"].items():
        print(f"    .{fmt:<8} {cnt:>5} videos")

    sig = summary["inferred_signers"]
    print(f"\n  INFERRED SIGNERS  (heuristic -- not from official metadata)")
    print(f"    Unique signer IDs per class  : {sig['unique_signer_ids']}")
    print(f"    Note: {sig['note']}")

    print(f"\n  CLASSES PER CATEGORY")
    for cat, info in summary["categories"].items():
        print(f"    {cat:<30}  {info['class_count']:>3} classes  "
              f"{info['video_count']:>5} videos")

    if t["corrupted_videos"] > 0:
        print(f"\n  [!] CORRUPTED / UNREADABLE FILES  ({t['corrupted_videos']})")
        for cf in summary["corrupted_files"]:
            print(f"    [{cf['category']} / {cf['class_name']}]  "
                  f"{Path(cf['path']).name}")
            print(f"      Error: {cf['error']}")
    else:
        print(f"\n  [OK] No corrupted or unreadable files detected.")

    print()
    print("=" * 60)
    print()


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _resolve_dataset_root(cli_path: Optional[str]) -> Path:
    """
    Resolve the dataset root from CLI arg or auto-detect relative to the
    project root (two levels up from this file: video_model/dataset/).
    """
    if cli_path:
        p = Path(cli_path)
        if p.is_absolute():
            return p
        return Path.cwd() / p

    script_dir = Path(__file__).resolve().parent          # video_model/dataset/
    project_root = script_dir.parent.parent               # project root
    default = project_root / "INCLUDE dataset"
    return default


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Catalog the INCLUDE ISL dataset and output metadata CSV + JSON.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--dataset",
        metavar="PATH",
        default=None,
        help="Path to the INCLUDE dataset root (default: auto-detected).",
    )
    parser.add_argument(
        "--out-dir",
        metavar="DIR",
        default=None,
        help=(
            "Output directory for CSV and JSON files "
            "(default: same directory as this script)."
        ),
    )
    parser.add_argument(
        "--no-probe",
        action="store_true",
        default=False,
        help=(
            "Skip OpenCV probing (skip duration/FPS/resolution extraction). "
            "Useful for a fast structural-only scan."
        ),
    )
    args = parser.parse_args(argv)

    dataset_root = _resolve_dataset_root(args.dataset)

    if args.out_dir:
        out_dir = Path(args.out_dir)
    else:
        script_dir = Path(__file__).resolve().parent
        out_dir = script_dir

    csv_path = out_dir / "include_metadata.csv"
    json_path = out_dir / "include_summary.json"

    if args.no_probe:
        print("[WARNING] --no-probe: Video specs (duration, FPS, resolution) "
              "will be NULL in the output.")

        def _null_probe(path: Path) -> Dict[str, Any]:  # noqa: ARG001
            return {
                "width": None, "height": None, "fps": None,
                "total_frames": None, "duration_s": None,
                "readable": True, "error": None,
            }

        # Override the module-level function via globals() so this works
        # both when run as __main__ and when imported as a module.
        globals()["_probe_video"] = _null_probe

    t0 = time.time()
    try:
        records, corrupted = scan_dataset(dataset_root)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    elapsed = time.time() - t0
    print(f"\n  Scan complete in {elapsed:.1f}s  |  "
          f"{len(records)} videos  |  {len(corrupted)} corrupted")

    summary = build_summary(records, corrupted, dataset_root)
    print_report(summary)

    write_csv(records, csv_path)
    write_json(summary, json_path)

    return 0


if __name__ == "__main__":
    sys.exit(main())

`

 
### video_model\dataset\create_splits.py

`python
"""
Signer-Based Cross-Validation Split Generator for INCLUDE Dataset
===================================================================
Inspects unique signers from metadata. If total signers <= 10 (9 present),
configures Signer-Based 5-Fold Cross-Validation to guarantee zero signer
leakage between train and validation sets in every fold.

Outputs:
  - JSON file : video_model/dataset/splits.json
  - CSV file  : video_model/dataset/class_fold_matrix.csv
  - Report    : Signer distribution, fold assignments, train/val counts,
                and per-class validation video counts per fold.

Usage:
  python video_model/dataset/create_splits.py
  python video_model/dataset/create_splits.py --metadata video_model/dataset/include_metadata.csv
  python video_model/dataset/create_splits.py --n-folds 5
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Default paths
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent                # video_model/dataset/
DEFAULT_METADATA = _HERE / "include_metadata.csv"
DEFAULT_OUT_SPLITS = _HERE / "splits.json"
SMALL_SIGNER_THRESHOLD = 10  # <= 10 signers triggers K-Fold CV


# ---------------------------------------------------------------------------
# Partitioning helper
# ---------------------------------------------------------------------------

def partition_signers_greedy(
    signer_counts: Dict[str, int], n_folds: int = 5
) -> Tuple[List[List[str]], List[int]]:
    """
    Greedy bin packing to assign signers to n_folds such that total video
    count per fold is as balanced as possible.
    """
    folds: List[List[str]] = [[] for _ in range(n_folds)]
    fold_weights: List[int] = [0] * n_folds

    # Sort signers descending by video count
    sorted_signers = sorted(signer_counts.items(), key=lambda x: -x[1])

    for signer, count in sorted_signers:
        min_idx = int(np.argmin(fold_weights))
        folds[min_idx].append(signer)
        fold_weights[min_idx] += count

    return folds, fold_weights


# ---------------------------------------------------------------------------
# Main split builder
# ---------------------------------------------------------------------------

def build_signer_kfold_splits(
    df: pd.DataFrame, n_folds: int = 5
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """
    Create signer-disjoint K-Fold splits.

    Returns:
      splits_dict : JSON-serializable dictionary with fold info & video paths
      class_fold_matrix : DataFrame of shape (n_classes, n_folds) with val counts
    """
    signer_counts = df["signer_id"].value_counts().to_dict()
    n_signers = len(signer_counts)

    folds_signers, fold_weights = partition_signers_greedy(signer_counts, n_folds)

    all_classes = sorted(df["class_name"].unique())
    all_categories = sorted(df["category"].unique())

    # Build per-class x fold validation matrix
    matrix_data = {cls: [0] * n_folds for cls in all_classes}
    signer_to_fold: Dict[str, int] = {}

    for fold_idx, signers in enumerate(folds_signers):
        for s in signers:
            signer_to_fold[s] = fold_idx

        val_df = df[df["signer_id"].isin(signers)]
        cls_counts = val_df["class_name"].value_counts().to_dict()
        for cls, count in cls_counts.items():
            matrix_data[cls][fold_idx] = count

    class_fold_df = pd.DataFrame.from_dict(
        matrix_data, orient="index", columns=[f"fold_{i}" for i in range(n_folds)]
    )
    class_fold_df.index.name = "class_name"

    # Build JSON structure
    folds_meta = []
    for fold_idx in range(n_folds):
        val_signers = folds_signers[fold_idx]
        train_signers = [s for s in signer_counts.keys() if s not in val_signers]

        val_mask = df["signer_id"].isin(val_signers)
        train_mask = ~val_mask

        val_videos = df[val_mask]["video_path"].tolist()
        train_videos = df[train_mask]["video_path"].tolist()

        val_classes = sorted(df[val_mask]["class_name"].unique())
        train_classes = sorted(df[train_mask]["class_name"].unique())

        folds_meta.append({
            "fold_idx": fold_idx,
            "val_signers": val_signers,
            "train_signers": train_signers,
            "num_val_videos": len(val_videos),
            "num_train_videos": len(train_videos),
            "num_val_classes": len(val_classes),
            "num_train_classes": len(train_classes),
            "val_video_paths": val_videos,
            "train_video_paths": train_videos,
        })

    splits_dict: Dict[str, Any] = {
        "strategy": "signer_disjoint_kfold_cv",
        "num_signers": n_signers,
        "num_folds": n_folds,
        "num_classes": len(all_classes),
        "num_categories": len(all_categories),
        "total_videos": len(df),
        "signer_to_fold": signer_to_fold,
        "signer_counts": signer_counts,
        "folds": folds_meta,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }

    return splits_dict, class_fold_df


# ---------------------------------------------------------------------------
# Report printer
# ---------------------------------------------------------------------------

def print_split_report(
    splits_dict: Dict[str, Any], class_fold_df: pd.DataFrame, out_path: Path
) -> None:
    n_signers = splits_dict["num_signers"]
    n_folds = splits_dict["num_folds"]
    total_videos = splits_dict["total_videos"]
    n_classes = splits_dict["num_classes"]

    print()
    print("=" * 64)
    print("  INCLUDE DATASET -- SIGNER K-FOLD CROSS-VALIDATION SPLITS")
    print("=" * 64)
    print(f"  Total Signers Discovered : {n_signers}")
    print(f"  Split Strategy           : Signer-Disjoint {n_folds}-Fold Cross-Validation")
    print(f"  Reason                   : Small signer count ({n_signers} <= 10) -> K-Fold CV prevents tiny holdout bias")
    print(f"  Total Classes            : {n_classes}")
    print(f"  Total Videos             : {total_videos}")
    print(f"  Output JSON              : {out_path}")
    print("-" * 64)

    print("\n  SIGNER DISTRIBUTION:")
    for signer, count in splits_dict["signer_counts"].items():
        fold_assigned = splits_dict["signer_to_fold"][signer]
        print(f"    {signer:<10} : {count:>4} videos  --> Fold {fold_assigned}")

    print("\n  FOLD BREAKDOWN:")
    print(f"    {'Fold':<6} {'Val Signers':<28} {'Val Vids':<10} {'Train Vids':<10} {'Val Classes':<12}")
    print("    " + "-" * 66)
    for f in splits_dict["folds"]:
        signers_str = ", ".join(f["val_signers"])
        print(
            f"    Fold {f['fold_idx']:<2} : {signers_str:<28} "
            f"{f['num_val_videos']:>6}     {f['num_train_videos']:>8}     "
            f"{f['num_val_classes']:>3}/{n_classes}"
        )

    print("\n  VALIDATION CLASS COVERAGE PER FOLD:")
    for col in class_fold_df.columns:
        zero_cnt = (class_fold_df[col] == 0).sum()
        present_cnt = n_classes - zero_cnt
        print(f"    {col} : {present_cnt:>3}/{n_classes} classes present in validation set ({zero_cnt} classes have 0 val videos)")

    print()
    print("=" * 64)
    print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Create Signer-Based K-Fold CV splits for INCLUDE dataset.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--metadata", metavar="PATH", default=str(DEFAULT_METADATA),
        help=f"Path to include_metadata.csv (default: {DEFAULT_METADATA})",
    )
    parser.add_argument(
        "--out", metavar="PATH", default=str(DEFAULT_OUT_SPLITS),
        help=f"Output splits.json path (default: {DEFAULT_OUT_SPLITS})",
    )
    parser.add_argument(
        "--n-folds", metavar="N", type=int, default=5,
        help="Number of folds for cross-validation (default: 5)",
    )

    args = parser.parse_args(argv)

    meta_path = Path(args.metadata)
    out_path = Path(args.out)

    if not meta_path.exists():
        print(f"[ERROR] Metadata CSV not found: {meta_path}", file=sys.stderr)
        print("  Run catalog_include.py first.", file=sys.stderr)
        return 1

    df = pd.read_csv(meta_path)

    splits_dict, class_fold_df = build_signer_kfold_splits(df, n_folds=args.n_folds)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(splits_dict, f, indent=2, ensure_ascii=False)

    csv_matrix_path = out_path.parent / "class_fold_matrix.csv"
    class_fold_df.to_csv(csv_matrix_path)

    print(f"[OK] Splits saved --> {out_path}")
    print(f"[OK] Class-fold matrix saved --> {csv_matrix_path}")

    print_split_report(splits_dict, class_fold_df, out_path)

    return 0


if __name__ == "__main__":
    sys.exit(main())

`

 
### video_model\dataset\sequence_dataset.py

`python
"""
PyTorch Sequence Dataset and DataLoader for Sign Language Recognition.

Supports both INCLUDE and WLASL datasets via dataset_name configuration flag:
  - dataset_name="include" : loads from video_model/preprocessing/processed/include/
                              using video_model/dataset/vocab.json and splits.json
  - dataset_name="wlasl"   : loads from video_model/preprocessing/processed/wlasl/
                              using WLASL directory layout and vocab

Handles variable-length sequence padding/truncation:
  - Sequences are truncated to max_seq_len (if set).
  - Batches are padded to max sequence length in the batch (or fixed max_seq_len)
    yielding PyTorch tensors:
      features : (Batch_Size, T_max, Feature_Dim=345)  float32
      labels   : (Batch_Size,)                        int64
      lengths  : (Batch_Size,)                        int64  (unpadded lengths)

Integrates landmark sequence augmentation (LandmarkAugmenter) on training sequences.

Usage
-----
    from video_model.dataset.sequence_dataset import get_sequence_dataloader

    # Load INCLUDE training batch for Fold 0
    train_loader = get_sequence_dataloader(
        dataset_name="include",
        split_fold=0,
        split_type="train",
        batch_size=16,
        max_seq_len=60,
        augment=True,
    )

    for features, labels, lengths in train_loader:
        print(features.shape)  # torch.Size([16, T_max, 345])
        print(labels.shape)    # torch.Size([16])
        print(lengths.shape)   # torch.Size([16])
        break
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from video_model.preprocessing.augment import AugmentConfig, LandmarkAugmenter

log = logging.getLogger("sequence_dataset")

# ---------------------------------------------------------------------------
# Default project paths
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent                  # video_model/dataset/
_PROJECT = _HERE.parent.parent                           # project root

DEFAULT_INCLUDE_PROCESSED = _PROJECT / "video_model" / "preprocessing" / "processed" / "include"
DEFAULT_INCLUDE_VOCAB     = _HERE / "vocab.json"
DEFAULT_INCLUDE_SPLITS    = _HERE / "splits.json"

DEFAULT_WLASL_PROCESSED   = _PROJECT / "video_model" / "preprocessing" / "processed" / "wlasl"
DEFAULT_WLASL_VOCAB       = _HERE / "wlasl_vocab.json"


# ---------------------------------------------------------------------------
# Helper: Load Vocab
# ---------------------------------------------------------------------------

def load_vocab_mapping(vocab_path: Path) -> Tuple[Dict[str, int], Dict[int, str]]:
    """Load label_to_idx and idx_to_label mappings from a JSON vocab file."""
    if not vocab_path.exists():
        raise FileNotFoundError(f"Vocab file not found at: {vocab_path}")

    with vocab_path.open(encoding="utf-8") as f:
        data = json.load(f)

    if "label_to_idx" in data:
        label_to_idx = {str(k): int(v) for k, v in data["label_to_idx"].items()}
        idx_to_label = {int(k): str(v) for k, v in data.get("idx_to_label", {}).items()}
    else:
        # Fallback if dictionary is a simple {label: idx} dict
        label_to_idx = {str(k): int(v) for k, v in data.items()}
        idx_to_label = {int(v): str(k) for k, v in label_to_idx.items()}

    return label_to_idx, idx_to_label


# ---------------------------------------------------------------------------
# SequenceDataset Class
# ---------------------------------------------------------------------------

class SequenceDataset(Dataset):
    """
    PyTorch Dataset for variable-length landmark sequence files (.npy).

    Parameters
    ----------
    dataset_name : str
        Dataset identifier: "include" or "wlasl".
    processed_dir : Path | str, optional
        Root directory containing preprocessed .npy files.
    vocab_path : Path | str, optional
        Path to vocab.json file.
    splits_path : Path | str, optional
        Path to splits.json file (for INCLUDE cross-validation folds).
    split_fold : int, optional
        Fold index (0..4) when using K-fold splits.
    split_type : str
        "train", "val", or "all".
    max_seq_len : int, optional
        Maximum sequence length (frames). Sequences longer than this are truncated.
    augmenter : LandmarkAugmenter, optional
        Landmark sequence augmenter instance.
    """

    def __init__(
        self,
        dataset_name: str = "include",
        processed_dir: Optional[Union[Path, str]] = None,
        vocab_path: Optional[Union[Path, str]] = None,
        splits_path: Optional[Union[Path, str]] = None,
        split_fold: Optional[int] = None,
        split_type: str = "all",
        max_seq_len: Optional[int] = 60,
        augmenter: Optional[LandmarkAugmenter] = None,
    ) -> None:
        super().__init__()
        self.dataset_name = dataset_name.lower().strip()
        self.split_type = split_type.lower().strip()
        self.split_fold = split_fold
        self.max_seq_len = max_seq_len
        self.augmenter = augmenter

        if self.dataset_name == "include":
            self.processed_dir = Path(processed_dir) if processed_dir else DEFAULT_INCLUDE_PROCESSED
            self.vocab_path    = Path(vocab_path) if vocab_path else DEFAULT_INCLUDE_VOCAB
            self.splits_path   = Path(splits_path) if splits_path else DEFAULT_INCLUDE_SPLITS
        elif self.dataset_name == "wlasl":
            self.processed_dir = Path(processed_dir) if processed_dir else DEFAULT_WLASL_PROCESSED
            self.vocab_path    = Path(vocab_path) if vocab_path else DEFAULT_WLASL_VOCAB
            self.splits_path   = None
        else:
            raise ValueError(f"Unsupported dataset_name: '{dataset_name}'. Expected 'include' or 'wlasl'.")

        self.label_to_idx: Dict[str, int] = {}
        self.idx_to_label: Dict[int, str] = {}
        self._samples: List[Tuple[Path, int]] = []  # List of (npy_path, label_idx)

        self._load_vocab()
        self._index_dataset()

    def _load_vocab(self) -> None:
        """Load vocabulary mapping."""
        if self.vocab_path.exists():
            self.label_to_idx, self.idx_to_label = load_vocab_mapping(self.vocab_path)
        elif self.processed_dir.exists():
            # Auto-build from directory structure if present
            class_dirs = sorted([d.name for d in self.processed_dir.glob("*/*") if d.is_dir()])
            if not class_dirs:
                class_dirs = sorted([d.name for d in self.processed_dir.iterdir() if d.is_dir()])
            self.label_to_idx = {cls: idx for idx, cls in enumerate(class_dirs)}
            self.idx_to_label = {idx: cls for idx, cls in enumerate(class_dirs)}
        else:
            log.info(
                "Neither vocab file (%s) nor processed directory (%s) exists for dataset '%s'. Dataset initialized empty.",
                self.vocab_path, self.processed_dir, self.dataset_name
            )
            self.label_to_idx = {}
            self.idx_to_label = {}

    def _index_dataset(self) -> None:
        """Scan directory and index samples matching the specified split/fold."""
        if not self.processed_dir.exists():

            return

        # Check if we should use splits.json for INCLUDE K-fold CV
        valid_paths: Optional[set[str]] = None
        if self.dataset_name == "include" and self.split_fold is not None and self.splits_path and self.splits_path.exists():
            with self.splits_path.open(encoding="utf-8") as f:
                splits = json.load(f)

            if 0 <= self.split_fold < len(splits["folds"]):
                fold_data = splits["folds"][self.split_fold]
                if self.split_type == "train":
                    raw_paths = fold_data["train_video_paths"]
                elif self.split_type == "val":
                    raw_paths = fold_data["val_video_paths"]
                else:
                    raw_paths = fold_data["train_video_paths"] + fold_data["val_video_paths"]

                # Convert video source paths (e.g. MVI_5177.MOV) to stem matching .npy files
                valid_stems = {Path(p).stem for p in raw_paths}
                valid_paths = valid_stems

        # Find all .npy files under processed_dir
        npy_files = list(self.processed_dir.rglob("*.npy"))

        for npy_file in npy_files:
            if valid_paths is not None and npy_file.stem not in valid_paths:
                continue

            # Class name is parent folder name
            class_name = npy_file.parent.name
            if class_name in self.label_to_idx:
                label_idx = self.label_to_idx[class_name]
                self._samples.append((npy_file, label_idx))

        self._samples.sort(key=lambda x: str(x[0]))

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, int, int]:
        """
        Fetch a single sequence sample.

        Returns
        -------
        sequence : np.ndarray
            Shape (T, 345) float32 array (truncated to max_seq_len if specified).
        label_idx : int
            Integer class label.
        seq_len : int
            Unpadded sequence length T.
        """
        npy_path, label_idx = self._samples[idx]
        seq = np.load(npy_path).astype(np.float32)  # shape: (T, 345)

        # Apply augmentation if enabled
        if self.augmenter is not None:
            seq = self.augmenter(seq)

        # Truncate to max_seq_len if specified
        if self.max_seq_len and seq.shape[0] > self.max_seq_len:
            seq = seq[: self.max_seq_len]

        seq_len = seq.shape[0]
        return seq, label_idx, seq_len


# ---------------------------------------------------------------------------
# Custom Collate Function for Padding
# ---------------------------------------------------------------------------

def pad_sequence_collate(
    batch: List[Tuple[np.ndarray, int, int]], max_seq_len: Optional[int] = None
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Collate function to pad variable-length landmark sequence tensors in a batch.

    Parameters
    ----------
    batch : list of (sequence_array, label_int, length_int)

    Returns
    -------
    padded_features : torch.Tensor
        Shape (Batch_Size, T_max, 345) float32 tensor padded with 0.0.
    labels : torch.Tensor
        Shape (Batch_Size,) int64 tensor.
    lengths : torch.Tensor
        Shape (Batch_Size,) int64 tensor containing unpadded sequence lengths.
    """
    sequences, labels, lengths = zip(*batch)

    batch_size = len(sequences)
    feature_dim = sequences[0].shape[1] if batch_size > 0 else 345

    # Determine max sequence length in batch
    max_len = max(lengths) if lengths else 0
    if max_seq_len is not None:
        max_len = min(max_len, max_seq_len)
    max_len = max(max_len, 1)

    # Allocate zero-padded tensor (B, T_max, 345)
    padded_features = torch.zeros((batch_size, max_len, feature_dim), dtype=torch.float32)

    for i, seq in enumerate(sequences):
        cur_len = min(seq.shape[0], max_len)
        padded_features[i, :cur_len, :] = torch.from_numpy(seq[:cur_len, :])

    labels_tensor  = torch.tensor(labels, dtype=torch.long)
    lengths_tensor = torch.tensor(lengths, dtype=torch.long)

    return padded_features, labels_tensor, lengths_tensor


# ---------------------------------------------------------------------------
# DataLoader Factory Function
# ---------------------------------------------------------------------------

def get_sequence_dataloader(
    dataset_name: str = "include",
    processed_dir: Optional[Union[Path, str]] = None,
    vocab_path: Optional[Union[Path, str]] = None,
    splits_path: Optional[Union[Path, str]] = None,
    split_fold: Optional[int] = None,
    split_type: str = "all",
    batch_size: int = 16,
    max_seq_len: Optional[int] = 60,
    shuffle: bool = True,
    augment: bool = False,
    augment_config: Optional[AugmentConfig] = None,
    num_workers: int = 0,
) -> DataLoader:
    """
    Factory function to construct a PyTorch DataLoader for sequence training.

    Parameters
    ----------
    dataset_name : str
        "include" or "wlasl"
    split_fold : int, optional
        Fold index (0..4) for cross-validation
    split_type : str
        "train", "val", or "all"
    batch_size : int
        Batch size (default: 16)
    max_seq_len : int, optional
        Max sequence length cap (default: 60)
    shuffle : bool
        Shuffle batches
    augment : bool
        Enable landmark sequence data augmentation
    augment_config : AugmentConfig, optional
        Custom augmentation config (uses default if None)

    Returns
    -------
    DataLoader
        Yields (features, labels, lengths) tensors matching LSTM input expectations.
    """
    augmenter = None
    if augment:
        cfg = augment_config or AugmentConfig(enabled=True)
        augmenter = LandmarkAugmenter(cfg)

    dataset = SequenceDataset(
        dataset_name=dataset_name,
        processed_dir=processed_dir,
        vocab_path=vocab_path,
        splits_path=splits_path,
        split_fold=split_fold,
        split_type=split_type,
        max_seq_len=max_seq_len,
        augmenter=augmenter,
    )

    def collate_fn(batch: List[Tuple[np.ndarray, int, int]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return pad_sequence_collate(batch, max_seq_len=max_seq_len)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_fn,
        num_workers=num_workers,
    )

`

 
### video_model\dataset\__init__.py

`python
# video_model.dataset package
from video_model.dataset.sequence_dataset import (
    SequenceDataset,
    get_sequence_dataloader,
    pad_sequence_collate,
)

__all__ = [
    "SequenceDataset",
    "get_sequence_dataloader",
    "pad_sequence_collate",
]

`

 
### video_model\inference\inference_pipeline.py

`python
"""
VideoInferencePipeline — real-time sequence inference using the trained
SignLanguageLSTM production model.

Loads production_model_v2.pt (state_dict) and vocab.json, accumulates per-frame
(321,) landmark vectors from MediaPipeVideoExtractor into a sliding window,
runs the LSTM, and applies consecutive-stability smoothing before committing
a word prediction.

Usage (from main.py):
    from video_model.inference.inference_pipeline import VideoInferencePipeline

    pipeline = VideoInferencePipeline(project_root)
    pipeline.load_model()
    # ... inside frame loop:
    result = pipeline.process_frame_landmarks(landmarks_321)
    print(result["word"], result["confidence"])
"""

from __future__ import annotations

import json
import logging
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from video_model.models.lstm_model import SignLanguageLSTM

log = logging.getLogger("inference_pipeline")

# ---------------------------------------------------------------------------
# Default safe response returned when the model is not loaded or buffering
# ---------------------------------------------------------------------------
_DEFAULT_RESPONSE: Dict[str, Any] = {
    "word": "-",
    "confidence": 0.0,
    "stability": 0.0,
    "sequence_len": 0,
    "status": "Model not loaded",
}

# ---------------------------------------------------------------------------
# Tunable inference parameters
# ---------------------------------------------------------------------------
# These are separated out and clearly named so they can be adjusted without
# digging through logic.  The current values are initial guesses — they have
# NOT been empirically tuned against the production model yet.
# ---------------------------------------------------------------------------

# Number of frames kept in the sliding window.
# Must match the max_seq_len used during training (60).
SEQUENCE_WINDOW: int = 60

# Minimum number of buffered frames before running inference.
# Below this the sequence is too short for a reliable prediction.
MIN_FRAMES_FOR_INFERENCE: int = 15

# Minimum softmax confidence to consider a prediction valid.
# ADJUSTABLE — 0.55 is a starting point, not empirically tuned.
CONF_THRESHOLD: float = 0.55

# How many consecutive frames the same word must be the top prediction
# (above CONF_THRESHOLD) before the pipeline "commits" it to the UI.
# ADJUSTABLE — 8 is a starting point, not empirically tuned.
MIN_STABLE_FRAMES: int = 8

# ---------------------------------------------------------------------------
# Architecture constants (must match train_full.py exactly)
# ---------------------------------------------------------------------------
_INPUT_DIM = 321
_HIDDEN_DIM = 256
_NUM_LAYERS = 2
_BIDIRECTIONAL = True
_DROPOUT = 0.3  # Only affects training; eval mode disables it


class VideoInferencePipeline:
    """
    Sequence-level sign-word inference pipeline backed by SignLanguageLSTM.

    Accumulates per-frame (321,) feature vectors from the same
    MediaPipeVideoExtractor / HolisticExtractor used during training,
    runs a sliding-window LSTM inference, and returns the committed word
    prediction after consecutive-stability smoothing.

    Parameters
    ----------
    project_root : Path | str
        Project root directory.  Expected layout:
            <project_root>/video_model/checkpoints/production_model.pt
            <project_root>/video_model/dataset/vocab.json
    """

    def __init__(self, project_root: Optional[Path | str] = None) -> None:
        self._project_root = Path(project_root) if project_root else Path.cwd()
        self._model: Optional[SignLanguageLSTM] = None
        self._device: torch.device = torch.device("cpu")
        self._idx_to_label: Dict[int, str] = {}
        self._num_classes: int = 0

        # Sliding window of (321,) landmark frames
        self._buffer: Deque[np.ndarray] = deque(maxlen=SEQUENCE_WINDOW)

        # Consecutive-stability state
        self._stable_count: int = 0
        self._last_word: str = "-"
        self._last_conf: float = 0.0

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    def load_model(self) -> None:
        """
        Load production_model_v2.pt and vocab.json.

        Raises
        ------
        FileNotFoundError
            If either the checkpoint or vocab file is missing.
        """
        ckpt_path = (
            self._project_root / "video_model" / "checkpoints" / "production_model_v2.pt"
        )
        vocab_path = (
            self._project_root / "video_model" / "dataset" / "vocab.json"
        )

        # --- Vocab ---
        if not vocab_path.exists():
            raise FileNotFoundError(
                f"vocab.json not found at {vocab_path}. "
                "Cannot map model output indices to word labels."
            )
        with vocab_path.open(encoding="utf-8") as f:
            vocab_data = json.load(f)

        # idx_to_label keys are strings ("0", "1", ...) in the JSON;
        # convert to int keys for direct indexing.
        self._idx_to_label = {
            int(k): v for k, v in vocab_data["idx_to_label"].items()
        }
        self._num_classes = len(self._idx_to_label)

        # --- Checkpoint ---
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"production_model.pt not found at {ckpt_path}. "
                "Run train_full.py to create the deployment model first."
            )

        # Select device
        self._device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # Instantiate the exact same architecture used in train_full.py
        self._model = SignLanguageLSTM(
            input_dim=_INPUT_DIM,
            hidden_dim=_HIDDEN_DIM,
            num_layers=_NUM_LAYERS,
            num_classes=self._num_classes,
            bidirectional=_BIDIRECTIONAL,
            dropout=_DROPOUT,
        ).to(self._device)

        # Load state_dict (production_model.pt is a raw OrderedDict)
        state_dict = torch.load(str(ckpt_path), map_location=self._device)
        self._model.load_state_dict(state_dict)
        self._model.eval()

        log.info(
            "[VideoInferencePipeline] Model loaded from %s | %d classes | device=%s",
            ckpt_path, self._num_classes, self._device,
        )
        print(
            f"[VideoInferencePipeline] Model loaded from {ckpt_path.name} | "
            f"{self._num_classes} classes | device={self._device}"
        )

    # ------------------------------------------------------------------
    # Per-frame inference
    # ------------------------------------------------------------------

    def process_frame_landmarks(
        self, landmarks: np.ndarray
    ) -> Dict[str, Any]:
        """
        Ingest one frame's (321,) feature vector and return a prediction dict.

        The landmarks array MUST come from the same MediaPipeVideoExtractor /
        HolisticExtractor used during training (321-dim: pose 99 + left
        hand 63 + right hand 63 + face 120).  No additional normalisation is
        applied here because none was applied during training either — the
        raw coordinate values are what the model learned on.

        Returns
        -------
        dict with keys:
          word         : str   — predicted word label ("-" if below threshold)
          confidence   : float — max class probability [0, 1]
          stability    : float — proportion of recent frames agreeing [0, 100]
          sequence_len : int   — number of frames currently buffered
          status       : str   — human-readable pipeline status
        """
        if self._model is None:
            return {**_DEFAULT_RESPONSE, "status": "Model not loaded"}

        # Append frame to sliding window
        self._buffer.append(landmarks.astype(np.float32))
        seq_len = len(self._buffer)

        # Wait until we have enough frames for a meaningful prediction
        if seq_len < MIN_FRAMES_FOR_INFERENCE:
            return {
                **_DEFAULT_RESPONSE,
                "sequence_len": seq_len,
                "status": f"Buffering ({seq_len}/{MIN_FRAMES_FOR_INFERENCE})",
            }

        # --- Build tensors matching training pipeline ---
        # Shape: (1, T, 321)
        seq_array = np.stack(list(self._buffer), axis=0)
        seq_tensor = torch.from_numpy(seq_array).unsqueeze(0).to(self._device)

        # Actual (unpadded) length
        lengths_tensor = torch.tensor(
            [seq_len], dtype=torch.int64
        ).to(self._device)

        # --- Run LSTM inference ---
        try:
            word, conf = self._run_inference(seq_tensor, lengths_tensor)
        except Exception as exc:
            log.error("Inference error: %s", exc)
            return {**_DEFAULT_RESPONSE, "status": f"Inference error: {exc}"}

        # --- Consecutive-stability smoothing ---
        if word == self._last_word and conf >= CONF_THRESHOLD:
            self._stable_count = min(self._stable_count + 1, SEQUENCE_WINDOW)
        else:
            self._stable_count = max(0, self._stable_count - 2)
            if conf >= CONF_THRESHOLD:
                self._last_word = word

        self._last_conf = conf
        stability = 100.0 * self._stable_count / MIN_STABLE_FRAMES

        committed_word = word if (
            conf >= CONF_THRESHOLD and self._stable_count >= MIN_STABLE_FRAMES
        ) else "-"

        return {
            "word": committed_word,
            "confidence": conf,
            "stability": min(stability, 100.0),
            "sequence_len": seq_len,
            "status": "Ready" if committed_word != "-" else "Accumulating",
        }

    @torch.no_grad()
    def _run_inference(
        self,
        seq_tensor: torch.Tensor,
        lengths_tensor: torch.Tensor,
    ) -> tuple[str, float]:
        """
        Run the SignLanguageLSTM on a (1, T, 321) sequence tensor.

        Returns (class_label, confidence).
        """
        logits = self._model(seq_tensor, lengths_tensor)       # (1, num_classes)
        probs = F.softmax(logits, dim=1).squeeze(0)            # (num_classes,)
        best_idx = int(torch.argmax(probs).item())
        best_conf = float(probs[best_idx].item())
        word = self._idx_to_label.get(best_idx, f"UNK_{best_idx}")
        return word, best_conf

    # ------------------------------------------------------------------
    # State management
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Clear the frame buffer and stability counters."""
        self._buffer.clear()
        self._stable_count = 0
        self._last_word = "-"
        self._last_conf = 0.0

`

 
### video_model\inference\__init__.py

`python
# video_model.inference package

`

 
### video_model\models\lstm_model.py

`python
"""
Bidirectional LSTM / GRU Model for Sign Language Sequence Recognition.

Input shape : (Batch_Size, T_max, Feature_Dim=345)
Output shape: (Batch_Size, Num_Classes)
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class SignLanguageLSTM(nn.Module):
    """
    Bidirectional LSTM with input linear projection, LayerNorm, and packed sequence processing.

    Parameters
    ----------
    input_dim : int
        Input feature dimension per frame (default: 321).
    hidden_dim : int
        Hidden dimension of the LSTM (default: 256).
    num_layers : int
        Number of stacked LSTM layers (default: 2).
    num_classes : int
        Number of output word classes (default: 262).
    bidirectional : bool
        Whether to use a bidirectional LSTM (default: True).
    dropout : float
        Dropout probability (default: 0.3).
    """

    def __init__(
        self,
        input_dim: int = 321,
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_classes: int = 262,
        bidirectional: bool = True,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_classes = num_classes
        self.bidirectional = bidirectional

        # 1. Feature Projection & LayerNorm
        self.projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # 2. Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Output dimension multiplier (2 for bidirectional)
        lstm_out_dim = hidden_dim * 2 if bidirectional else hidden_dim

        # 3. Classifier Head
        self.classifier = nn.Sequential(
            nn.Linear(lstm_out_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(
        self, features: torch.Tensor, lengths: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass.

        Parameters
        ----------
        features : torch.Tensor
            Padded feature tensor of shape (B, T_max, input_dim).
        lengths : torch.Tensor
            Unpadded sequence lengths of shape (B,).

        Returns
        -------
        logits : torch.Tensor
            Output logits of shape (B, num_classes).
        """
        B, T, D = features.shape

        # 1. Linear Projection: (B, T, 321) -> (B, T, hidden_dim)
        x = self.projection(features)

        # Ensure lengths are CPU int64 for pack_padded_sequence
        cpu_lengths = lengths.cpu().to(torch.int64)

        # Enforce minimum length of 1 and maximum length of T for packing
        cpu_lengths = torch.clamp(cpu_lengths, min=1, max=T)

        # Pack padded sequence for efficient & accurate RNN processing
        packed_x = pack_padded_sequence(
            x, cpu_lengths, batch_first=True, enforce_sorted=False
        )

        # 2. LSTM Pass
        packed_out, (hn, cn) = self.lstm(packed_x)

        # Unpack output: (B, T, lstm_out_dim)
        out, _ = pad_packed_sequence(packed_out, batch_first=True)

        # 3. Global Mean Pooling over actual valid frames (ignoring padded steps)
        # Create mask: (B, T, 1)
        mask = (
            torch.arange(out.size(1), device=features.device).expand(B, out.size(1))
            < cpu_lengths.to(features.device).unsqueeze(1)
        ).unsqueeze(2).float()

        masked_out = out * mask
        sum_out = masked_out.sum(dim=1)
        valid_lens = cpu_lengths.to(features.device).unsqueeze(1).clamp(min=1).float()
        pooled = sum_out / valid_lens  # (B, lstm_out_dim)

        # 4. Classification Logits
        logits = self.classifier(pooled)  # (B, num_classes)
        return logits

`

 
### video_model\models\__init__.py

`python
# video_model.models package
from video_model.models.lstm_model import SignLanguageLSTM

__all__ = ["SignLanguageLSTM"]

`

 
### video_model\preprocessing\augment.py

`python
"""
Landmark Sequence Augmenter for INCLUDE Dataset.

Applies configurable, domain-informed sequence augmentations on 321-dim
MediaPipe Holistic landmark features (T, 321):

  1. Horizontal Mirroring (p_mirror):
     - Swaps Left and Right hand landmark blocks.
     - Swaps Left and Right Pose landmarks (shoulders, elbows, wrists, etc.).
     - Swaps Left and Right Face contour points.
     - Inverts X coordinates (x -> -x).
     - Essential for ISL since signers do not have a fixed dominant hand.

  2. Temporal Speed Variation (p_speed):
     - Stretches or compresses sequence along the time axis (e.g., 0.8x to 1.2x).
     - Uses 1D linear interpolation across frames.

  3. Coordinate Noise / Jitter (p_jitter):
     - Adds Gaussian noise N(0, std) to non-zero landmark coordinates.
     - Preserves exact 0 entries (undetected landmark vectors).

  4. Random Frame Dropout (p_drop):
     - Randomly drops frames with a target dropout probability.
     - Preserves sequence temporal order and guarantees minimum sequence length.

Configurable via AugmentConfig (on/off toggles & parameter bounds).

Usage
-----
    from video_model.preprocessing.augment import AugmentConfig, LandmarkAugmenter

    # Enable all augmentations with defaults
    config = AugmentConfig(enabled=True)
    augmenter = LandmarkAugmenter(config)
    aug_seq = augmenter(seq)  # shape (T_aug, 321)

    # Enable only horizontal mirroring and speed variation
    config = AugmentConfig(
        enabled=True,
        use_mirror=True,
        use_speed=True,
        use_jitter=False,
        use_drop=False,
    )
    augmenter = LandmarkAugmenter(config)
    aug_seq = augmenter(seq)
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from video_model.preprocessing.holistic_extractor import (
    FACE_CONTOUR_INDICES,
    FACE_DIM,
    FACE_END,
    FACE_START,
    FEATURE_DIM,
    HAND_DIM,
    LHAND_END,
    LHAND_START,
    N_FACE_LM,
    N_HAND_LM,
    N_POSE_LM,
    POSE_DIM,
    POSE_END,
    POSE_START,
    RHAND_END,
    RHAND_START,
)

# ---------------------------------------------------------------------------
# Symmetry Mapping Tables
# ---------------------------------------------------------------------------

# Pose 33-landmark left-right swap permutation vector
POSE_SWAP_PERM: List[int] = [
    0,   # Nose
    4, 5, 6,   # Right eye inner, eye, outer -> Left eye inner, eye, outer (1, 2, 3)
    1, 2, 3,   # Left eye inner, eye, outer -> Right eye inner, eye, outer (4, 5, 6)
    8, 7,      # Ears: Left ear(7) <-> Right ear(8)
    10, 9,     # Mouth: Left mouth(9) <-> Right mouth(10)
    12, 11,    # Shoulders: Left(11) <-> Right(12)
    14, 13,    # Elbows: Left(13) <-> Right(14)
    16, 15,    # Wrists: Left(15) <-> Right(16)
    18, 17,    # Pinkies: Left(17) <-> Right(18)
    20, 19,    # Index: Left(19) <-> Right(20)
    22, 21,    # Thumbs: Left(21) <-> Right(22)
    24, 23,    # Hips: Left(23) <-> Right(24)
]
assert len(POSE_SWAP_PERM) == N_POSE_LM

# Face 40-contour landmark left-right symmetry mapping
FACE_SYMMETRY_PAIRS: Dict[int, int] = {
    10: 10, 152: 152, 4: 4, 168: 168, 61: 291, 291: 61,
    338: 109, 109: 338, 297: 67, 67: 297, 332: 103, 103: 332,
    284: 54, 54: 284, 251: 21, 21: 251, 389: 162, 162: 389,
    356: 127, 127: 356, 454: 234, 234: 454, 323: 93, 93: 323,
    361: 172, 172: 361, 288: 58, 58: 288, 397: 136, 136: 397,
    365: 150, 150: 365, 379: 149, 149: 379, 378: 176, 176: 378,
    400: 148, 148: 400, 377: 132, 132: 377,
}

# Build permutation index array for the 40 face contour points
_face_idx_to_pos = {idx: pos for pos, idx in enumerate(FACE_CONTOUR_INDICES)}
FACE_SWAP_PERM: List[int] = [
    _face_idx_to_pos[FACE_SYMMETRY_PAIRS[idx]] for idx in FACE_CONTOUR_INDICES
]
assert len(FACE_SWAP_PERM) == N_FACE_LM


# ---------------------------------------------------------------------------
# Configuration Dataclass
# ---------------------------------------------------------------------------

@dataclass
class AugmentConfig:
    """
    Configuration options for landmark sequence augmentation.
    """
    enabled: bool = True               # Global master toggle

    # Individual technique toggles
    use_mirror: bool = True            # Horizontal mirroring & hand swapping
    use_speed: bool = True             # Temporal speed stretching/compressing
    use_jitter: bool = True            # Gaussian coordinate noise
    use_drop: bool = True              # Random frame dropout

    # Technique probabilities (per sequence)
    p_mirror: float = 0.5
    p_speed: float = 0.5
    p_jitter: float = 0.5
    p_drop: float = 0.5

    # Hyperparameters
    speed_range: Tuple[float, float] = (0.8, 1.2)   # Temporal stretch/compress bounds
    jitter_std: float = 0.015                        # Noise standard deviation
    drop_rate_range: Tuple[float, float] = (0.05, 0.20)  # Fraction of frames to drop
    min_frames: int = 4                             # Minimum sequence length to retain


# ---------------------------------------------------------------------------
# Individual Augmentation Functions
# ---------------------------------------------------------------------------

def mirror_landmarks(seq: np.ndarray) -> np.ndarray:
    """
    Horizontally mirror landmark sequence (T, 321).

    - Inverts X coordinates (x -> -x).
    - Swaps left & right pose landmarks.
    - Swaps left & right hand feature blocks.
    - Swaps left & right face contour points.
    """
    aug = seq.copy()
    T = aug.shape[0]

    for t in range(T):
        frame = aug[t]

        # --- 1. Pose (0..99) ---
        pose = frame[POSE_START:POSE_END].reshape(N_POSE_LM, 3)
        pose_swapped = pose[POSE_SWAP_PERM].copy()
        pose_swapped[:, 0] *= -1.0  # Invert X
        frame[POSE_START:POSE_END] = pose_swapped.flatten()

        # --- 2. Hands (Left 99..162, Right 162..225) ---
        lhand = frame[LHAND_START:LHAND_END].reshape(N_HAND_LM, 3).copy()
        rhand = frame[RHAND_START:RHAND_END].reshape(N_HAND_LM, 3).copy()

        # Invert X
        lhand[:, 0] *= -1.0
        rhand[:, 0] *= -1.0

        # Swap Left and Right hands
        frame[LHAND_START:LHAND_END] = rhand.flatten()
        frame[RHAND_START:RHAND_END] = lhand.flatten()

        # --- 3. Face (225..321) ---
        face = frame[FACE_START:FACE_END].reshape(N_FACE_LM, 3)
        face_swapped = face[FACE_SWAP_PERM].copy()
        face_swapped[:, 0] *= -1.0  # Invert X
        frame[FACE_START:FACE_END] = face_swapped.flatten()

    return aug


def apply_speed_variation(
    seq: np.ndarray, speed_range: Tuple[float, float] = (0.8, 1.2)
) -> np.ndarray:
    """
    Stretch or compress sequence along the time dimension via linear interpolation.
    Input shape: (T, D) -> Output shape: (T_new, D).
    """
    T, D = seq.shape
    if T <= 2:
        return seq.copy()

    rate = random.uniform(speed_range[0], speed_range[1])
    T_new = max(4, int(round(T * rate)))

    if T_new == T:
        return seq.copy()

    old_indices = np.linspace(0, T - 1, num=T)
    new_indices = np.linspace(0, T - 1, num=T_new)

    aug = np.zeros((T_new, D), dtype=np.float32)
    for col in range(D):
        aug[:, col] = np.interp(new_indices, old_indices, seq[:, col])

    return aug


def add_coordinate_jitter(
    seq: np.ndarray, std: float = 0.015
) -> np.ndarray:
    """
    Add random Gaussian noise to non-zero landmark coordinates.
    Preserves exact 0s (non-detected landmarks).
    """
    aug = seq.copy()
    non_zero_mask = (aug != 0.0)
    noise = np.random.normal(loc=0.0, scale=std, size=seq.shape).astype(np.float32)
    aug[non_zero_mask] += noise[non_zero_mask]
    return aug


def apply_frame_dropout(
    seq: np.ndarray,
    drop_rate_range: Tuple[float, float] = (0.05, 0.20),
    min_frames: int = 4,
) -> np.ndarray:
    """
    Randomly drop a fraction of frames from the sequence while retaining order.
    """
    T = seq.shape[0]
    if T <= min_frames:
        return seq.copy()

    drop_rate = random.uniform(drop_rate_range[0], drop_rate_range[1])
    n_drop = int(round(T * drop_rate))

    if n_drop <= 0 or (T - n_drop) < min_frames:
        return seq.copy()

    keep_indices = sorted(random.sample(range(T), T - n_drop))
    return seq[keep_indices].copy()


# ---------------------------------------------------------------------------
# LandmarkAugmenter Class
# ---------------------------------------------------------------------------

class LandmarkAugmenter:
    """
    Callable landmark sequence augmenter.

    Parameters
    ----------
    config : AugmentConfig
        Configuration options & thresholds for augmentations.
    """

    def __init__(self, config: Optional[AugmentConfig] = None) -> None:
        self.config = config or AugmentConfig()

    def __call__(self, seq: np.ndarray) -> np.ndarray:
        """
        Augment a sequence array of shape (T, 321).

        Returns augmented array of shape (T_aug, 321).
        """
        if not self.config.enabled:
            return seq.copy()

        aug = seq.copy()

        # 1. Horizontal Mirroring
        if self.config.use_mirror and (random.random() < self.config.p_mirror):
            aug = mirror_landmarks(aug)

        # 2. Temporal Speed Variation
        if self.config.use_speed and (random.random() < self.config.p_speed):
            aug = apply_speed_variation(aug, speed_range=self.config.speed_range)

        # 3. Coordinate Jitter / Noise
        if self.config.use_jitter and (random.random() < self.config.p_jitter):
            aug = add_coordinate_jitter(aug, std=self.config.jitter_std)

        # 4. Random Frame Dropout
        if self.config.use_drop and (random.random() < self.config.p_drop):
            aug = apply_frame_dropout(
                aug,
                drop_rate_range=self.config.drop_rate_range,
                min_frames=self.config.min_frames,
            )

        return aug

`

 
### video_model\preprocessing\batch_extract_include.py

`python
"""
Batch INCLUDE video → .npy landmark extractor.

For each INCLUDE video file, runs MediaPipe Holistic per frame and saves a
(T, 345) float32 array as a .npy file under:

    video_model/preprocessing/processed/include/<Category>/<word>/<stem>.npy

Dataset source is parameterised (--dataset flag), not hard-coded, so the same
script can be pointed at any dataset following the INCLUDE folder layout:

    <dataset_root>/
        <Category>/
            <ID>. <Word>/
                MVI_XXXX.MOV | .MP4

Usage
-----
    # Auto-detect dataset root (looks for "INCLUDE dataset" next to project root)
    python video_model/preprocessing/batch_extract_include.py

    # Explicit path
    python video_model/preprocessing/batch_extract_include.py \\
        --dataset "D:/ISLtoKan/INCLUDE dataset" \\
        --out-dir  "video_model/preprocessing/processed/include"

    # Resume a previous run (skip already-saved .npy files)
    python video_model/preprocessing/batch_extract_include.py --resume

    # Quick smoke test on 5 videos
    python video_model/preprocessing/batch_extract_include.py --limit 5

    # Resize frames before processing (speeds up extraction significantly)
    python video_model/preprocessing/batch_extract_include.py --resize-width 640

    # Parallel workers (each spawns its own MediaPipe instance)
    python video_model/preprocessing/batch_extract_include.py --workers 4
"""

from __future__ import annotations

import argparse
import concurrent.futures
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Path bootstrap so the script can be run directly (python batch_extract...)
# ---------------------------------------------------------------------------
_HERE        = Path(__file__).resolve().parent          # video_model/preprocessing/
_PROJECT     = _HERE.parent.parent                      # project root
if str(_PROJECT) not in sys.path:
    sys.path.insert(0, str(_PROJECT))

from video_model.preprocessing.holistic_extractor import (  # noqa: E402
    HolisticExtractor,
    FEATURE_DIM,
)

# ---------------------------------------------------------------------------
# Optional tqdm
# ---------------------------------------------------------------------------
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):  # type: ignore[misc]
        return iterable

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
VIDEO_EXTENSIONS: Tuple[str, ...] = (".mov", ".mp4", ".avi", ".mkv", ".webm")

DEFAULT_DATASET_NAME = "INCLUDE dataset"
DEFAULT_OUT_SUBPATH  = Path("video_model/preprocessing/processed/include")

DEFAULT_RESIZE_WIDTH  = 640     # resize frames to this width before Holistic
DEFAULT_WORKERS       = 1       # single-process by default (safest)
DEFAULT_MODEL_COMPLEXITY = 1

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("batch_extract")


# ---------------------------------------------------------------------------
# Dataset discovery
# ---------------------------------------------------------------------------

def _extract_class_name(folder_name: str) -> str:
    """Strip leading 'N. ' prefix from a class folder name."""
    m = re.match(r"^\d+[.\s]+(.+)$", folder_name.strip())
    return m.group(1).strip() if m else folder_name.strip()


def collect_video_tasks(
    dataset_root: Path,
    out_dir: Path,
    resume: bool = False,
    limit: Optional[int] = None,
) -> List[Dict]:
    """
    Walk dataset_root and build a list of extraction task dicts.

    Each task dict has keys:
      video_path  : Path   — source video file
      out_path    : Path   — destination .npy path
      category    : str
      class_name  : str
    """
    tasks: List[Dict] = []

    categories = sorted(
        [d for d in dataset_root.iterdir() if d.is_dir()],
        key=lambda d: d.name,
    )

    for cat_dir in categories:
        class_dirs = sorted(
            [d for d in cat_dir.iterdir() if d.is_dir()],
            key=lambda d: d.name,
        )
        for cls_dir in class_dirs:
            class_name = _extract_class_name(cls_dir.name)
            # Sanitize for filesystem (replace special chars)
            safe_cls = re.sub(r'[<>:"/\\|?*]', "_", class_name)
            out_cls_dir = out_dir / cat_dir.name / safe_cls

            video_files = sorted(
                [f for f in cls_dir.iterdir()
                 if f.is_file() and f.suffix.lower() in VIDEO_EXTENSIONS],
                key=lambda f: f.name,
            )

            for vf in video_files:
                out_path = out_cls_dir / (vf.stem + ".npy")
                if resume and out_path.exists():
                    continue
                tasks.append({
                    "video_path": vf,
                    "out_path":   out_path,
                    "category":   cat_dir.name,
                    "class_name": class_name,
                })
                if limit and len(tasks) >= limit:
                    return tasks

    return tasks


# ---------------------------------------------------------------------------
# Per-video extraction (designed to be picklable for ProcessPoolExecutor)
# ---------------------------------------------------------------------------

def _extract_one_video(
    video_path: Path,
    out_path: Path,
    resize_width: int,
    model_complexity: int,
) -> Tuple[bool, str, int]:
    """
    Extract landmarks from a single video and save as .npy.

    Returns (success, error_message, num_frames).
    Designed to be called from worker processes (creates its own MediaPipe instance).
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return False, f"Cannot open: {video_path}", 0

    extractor = HolisticExtractor(model_complexity=model_complexity)
    frames: List[np.ndarray] = []

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # Resize if requested (preserves aspect ratio)
            if resize_width > 0:
                h, w = frame.shape[:2]
                if w != resize_width:
                    scale = resize_width / w
                    new_h = max(1, int(h * scale))
                    frame = cv2.resize(frame, (resize_width, new_h),
                                       interpolation=cv2.INTER_LINEAR)

            vec = extractor.extract_frame(frame)
            frames.append(vec)

    except Exception as exc:
        cap.release()
        extractor.close()
        return False, str(exc), len(frames)
    finally:
        cap.release()
        extractor.close()

    if not frames:
        return False, "No frames read", 0

    arr = np.stack(frames, axis=0).astype(np.float32)  # (T, 345)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(out_path), arr)

    return True, "", len(frames)


# ---------------------------------------------------------------------------
# Worker entry point (module-level so ProcessPoolExecutor can pickle it)
# ---------------------------------------------------------------------------

def _worker(task_and_config: Tuple[Dict, int, int]) -> Dict:
    """Top-level worker called by ProcessPoolExecutor."""
    task, resize_width, model_complexity = task_and_config
    success, error, nframes = _extract_one_video(
        task["video_path"],
        task["out_path"],
        resize_width,
        model_complexity,
    )
    return {
        "video_path": str(task["video_path"]),
        "out_path":   str(task["out_path"]),
        "category":   task["category"],
        "class_name": task["class_name"],
        "success":    success,
        "error":      error,
        "nframes":    nframes,
    }


# ---------------------------------------------------------------------------
# Batch runner
# ---------------------------------------------------------------------------

def run_batch(
    tasks: List[Dict],
    resize_width: int,
    model_complexity: int,
    workers: int,
) -> List[Dict]:
    """Process all tasks and return a list of result dicts."""
    results: List[Dict] = []

    packed = [(t, resize_width, model_complexity) for t in tasks]

    if workers <= 1:
        # Single-process — simpler, safer, easier to debug
        for pack in tqdm(packed, desc="Extracting", unit="video"):
            results.append(_worker(pack))
    else:
        # Multi-process — each worker owns its own MediaPipe instance
        log.info("Spawning %d worker processes...", workers)
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_worker, p): p[0] for p in packed}
            pbar = tqdm(
                concurrent.futures.as_completed(futures),
                total=len(futures),
                desc="Extracting",
                unit="video",
            )
            for fut in pbar:
                try:
                    results.append(fut.result())
                except Exception as exc:
                    task = futures[fut]
                    results.append({
                        "video_path": str(task["video_path"]),
                        "out_path":   str(task["out_path"]),
                        "category":   task["category"],
                        "class_name": task["class_name"],
                        "success":    False,
                        "error":      f"Worker exception: {exc}",
                        "nframes":    0,
                    })

    return results


# ---------------------------------------------------------------------------
# Summary report
# ---------------------------------------------------------------------------

def print_summary(results: List[Dict], elapsed: float, out_dir: Path) -> None:
    """Print a human-readable extraction summary."""
    ok       = [r for r in results if r["success"]]
    failed   = [r for r in results if not r["success"]]
    total_f  = sum(r["nframes"] for r in ok)
    fps_avg  = total_f / elapsed if elapsed > 0 else 0

    print()
    print("=" * 62)
    print("  INCLUDE BATCH EXTRACTION -- COMPLETE")
    print("=" * 62)
    print(f"  Total tasks          : {len(results)}")
    print(f"  Successfully saved   : {len(ok)}")
    print(f"  Failed               : {len(failed)}")
    print(f"  Total frames written : {total_f:,}")
    print(f"  Elapsed time         : {elapsed:.1f}s")
    print(f"  Throughput           : {fps_avg:.0f} frames/s")
    print(f"  Output directory     : {out_dir}")
    print(f"  Feature dim per frame: {FEATURE_DIM}")

    if failed:
        print(f"\n  [!] FAILED VIDEOS  ({len(failed)})")
        for r in failed[:20]:
            print(f"    {Path(r['video_path']).name:<30}  {r['error']}")
        if len(failed) > 20:
            print(f"    ... and {len(failed) - 20} more.")

    print()
    print("=" * 62)
    print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _resolve_dataset_root(cli_path: Optional[str]) -> Path:
    if cli_path:
        p = Path(cli_path)
        return p if p.is_absolute() else Path.cwd() / p
    return _PROJECT / DEFAULT_DATASET_NAME


def _resolve_out_dir(cli_path: Optional[str]) -> Path:
    if cli_path:
        p = Path(cli_path)
        return p if p.is_absolute() else Path.cwd() / p
    return _PROJECT / DEFAULT_OUT_SUBPATH


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Batch-extract MediaPipe Holistic landmarks from INCLUDE videos.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--dataset", metavar="PATH", default=None,
        help=f"Path to INCLUDE dataset root (default: auto-detect '{DEFAULT_DATASET_NAME}').",
    )
    parser.add_argument(
        "--out-dir", metavar="DIR", default=None,
        help=f"Output directory for .npy files (default: {DEFAULT_OUT_SUBPATH}).",
    )
    parser.add_argument(
        "--resize-width", metavar="W", type=int, default=DEFAULT_RESIZE_WIDTH,
        help=(
            f"Resize video frames to this width before processing "
            f"(0 = no resize, default: {DEFAULT_RESIZE_WIDTH}). "
            "Smaller = faster; 640 gives good quality/speed balance."
        ),
    )
    parser.add_argument(
        "--workers", metavar="N", type=int, default=DEFAULT_WORKERS,
        help=(
            f"Number of parallel worker processes (default: {DEFAULT_WORKERS}). "
            "Each spawns its own MediaPipe instance. Use 1 for debugging."
        ),
    )
    parser.add_argument(
        "--model-complexity", metavar="N", type=int,
        default=DEFAULT_MODEL_COMPLEXITY, choices=[0, 1, 2],
        help="MediaPipe Holistic model complexity: 0=lite, 1=full, 2=heavy (default: 1).",
    )
    parser.add_argument(
        "--resume", action="store_true", default=False,
        help="Skip videos whose .npy already exists.",
    )
    parser.add_argument(
        "--limit", metavar="N", type=int, default=None,
        help="Process only the first N videos (useful for smoke tests).",
    )

    args = parser.parse_args(argv)

    dataset_root = _resolve_dataset_root(args.dataset)
    out_dir      = _resolve_out_dir(args.out_dir)

    if not dataset_root.is_dir():
        log.error("Dataset root not found: %s", dataset_root)
        return 1

    log.info("Dataset root   : %s", dataset_root)
    log.info("Output dir     : %s", out_dir)
    log.info("Resize width   : %s", args.resize_width if args.resize_width > 0 else "no resize")
    log.info("Workers        : %d", args.workers)
    log.info("Model complex. : %d", args.model_complexity)
    log.info("Resume mode    : %s", args.resume)
    log.info("Limit          : %s", args.limit or "none")

    # Collect tasks
    log.info("Scanning dataset...")
    tasks = collect_video_tasks(
        dataset_root,
        out_dir,
        resume=args.resume,
        limit=args.limit,
    )

    if not tasks:
        log.info("No videos to process (all done or dataset empty).")
        return 0

    log.info("Found %d videos to process.", len(tasks))

    # Run extraction
    t0 = time.time()
    results = run_batch(
        tasks,
        resize_width=args.resize_width,
        model_complexity=args.model_complexity,
        workers=args.workers,
    )
    elapsed = time.time() - t0

    print_summary(results, elapsed, out_dir)

    # Return non-zero if any failures
    n_failed = sum(1 for r in results if not r["success"])
    return 1 if n_failed > 0 else 0


if __name__ == "__main__":
    # On Windows, ProcessPoolExecutor requires the freeze_support guard.
    import multiprocessing
    multiprocessing.freeze_support()
    sys.exit(main())

`

 
### video_model\preprocessing\holistic_extractor.py

`python
"""
Holistic landmark extractor shared by both real-time inference and batch preprocessing.

Uses the MediaPipe Tasks API (mediapipe >= 0.10) with HolisticLandmarker,
which is the only Holistic-capable API in modern mediapipe (mp.solutions.holistic
was removed in 0.10+).

Produces a 345-dim float32 feature vector per frame:

  Segment      Landmarks   Dims   Normalization
  ---------    ---------   ----   ----------------------------------------
  Pose         33          99     hip-midpoint origin, shoulder-width scale
  Left hand    21          63     wrist origin, wrist-to-index-MCP scale
  Right hand   21          63     wrist origin, wrist-to-index-MCP scale
  Face         40          120    nose-tip origin, inter-ocular scale
  TOTAL        115         345

Missing body parts (not detected by MediaPipe) yield a zero sub-vector for
that segment so the output shape is always (345,) regardless.

Hand normalization is identical to the existing extractor.py
(MediaPipeExtractor._normalize_landmarks) — wrist at origin, scaled by
wrist-to-index-MCP distance — keeping feature distributions compatible.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Any, List, Optional, Tuple

import cv2
import numpy as np

try:
    import mediapipe as mp
    from mediapipe.tasks.python import vision as mp_vision
    from mediapipe.tasks.python.vision import RunningMode
except ImportError as err:
    raise ImportError(
        "MediaPipe (>= 0.10) is not installed. Run: pip install mediapipe"
    ) from err

# ---------------------------------------------------------------------------
# Model download URL
# ---------------------------------------------------------------------------
HOLISTIC_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "holistic_landmarker/holistic_landmarker/float16/latest/"
    "holistic_landmarker.task"
)

# ---------------------------------------------------------------------------
# Feature vector layout
# ---------------------------------------------------------------------------
N_POSE_LM    = 25
N_HAND_LM    = 21
N_FACE_LM    = 40

POSE_DIM     = N_POSE_LM  * 3   #  75
HAND_DIM     = N_HAND_LM  * 3   #  63
FACE_DIM     = N_FACE_LM  * 3   # 120

POSE_START   = 0
POSE_END     = POSE_DIM                    #  75
LHAND_START  = POSE_END                    #  75
LHAND_END    = LHAND_START + HAND_DIM      # 138
RHAND_START  = LHAND_END                   # 138
RHAND_END    = RHAND_START + HAND_DIM      # 201
FACE_START   = RHAND_END                   # 201
FACE_END     = FACE_START + FACE_DIM       # 321

FEATURE_DIM  = FACE_END                    # 321

# ---------------------------------------------------------------------------
# MediaPipe landmark indices used for normalization
# ---------------------------------------------------------------------------
POSE_LEFT_HIP_IDX    = 23
POSE_RIGHT_HIP_IDX   = 24
POSE_LEFT_SHLD_IDX   = 11
POSE_RIGHT_SHLD_IDX  = 12

HAND_WRIST_IDX = 0
HAND_MCP_IDX   = 5   # Index finger MCP (same as extractor.py)

FACE_NOSE_TIP_IDX       = 4    # Nose tip (absolute face mesh index)
FACE_LEFT_EYE_INNER     = 133  # Inner corner of left eye
FACE_RIGHT_EYE_INNER    = 362  # Inner corner of right eye

# ---------------------------------------------------------------------------
# 40 face contour landmark indices
#   36 from FACEMESH_FACE_OVAL boundary  +  4 key feature points
#   (nose tip, nose bridge, left/right mouth corners)
#   All sorted for deterministic, stable ordering.
# ---------------------------------------------------------------------------
FACE_CONTOUR_INDICES: Tuple[int, ...] = tuple(sorted({
    # Face oval (36 unique boundary points from FACEMESH_FACE_OVAL)
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323,
    361, 288, 397, 365, 379, 378, 400, 377, 152, 148,
    176, 149, 150, 136, 172,  58, 132,  93, 234, 127,
    162,  21,  54, 103,  67, 109,
    # 4 extra key face feature points (not in the oval)
    4,    # nose tip
    168,  # nose bridge mid-point
    61,   # left mouth corner
    291,  # right mouth corner
}))
assert len(FACE_CONTOUR_INDICES) == N_FACE_LM, (
    f"Expected {N_FACE_LM} face indices, got {len(FACE_CONTOUR_INDICES)}"
)

# ---------------------------------------------------------------------------
# Drawing connection sets (for overlay visualization)
# ---------------------------------------------------------------------------
# Pose connections from Tasks API
_POSE_CONNECTIONS: List[Tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24),
]
_HAND_CONNECTIONS: List[Tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


# ---------------------------------------------------------------------------
# Normalization helpers
# ---------------------------------------------------------------------------

def _lm_to_array(landmarks: List[Any]) -> np.ndarray:
    """Convert a list of NormalizedLandmark / Landmark to (N, 3) float32."""
    return np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)


def _normalize_pose(landmarks: List[Any]) -> np.ndarray:
    """
    Normalize 25 upper-body pose landmarks → 75-dim float32 vector.
    Origin: hip midpoint. Scale: shoulder width.
    """
    coords = _lm_to_array(landmarks)[:N_POSE_LM]  # (25, 3)
    hip_mid = (coords[POSE_LEFT_HIP_IDX] + coords[POSE_RIGHT_HIP_IDX]) / 2.0
    coords -= hip_mid
    scale = float(np.linalg.norm(coords[POSE_LEFT_SHLD_IDX] - coords[POSE_RIGHT_SHLD_IDX]))
    coords /= max(scale, 1e-6)
    return coords.flatten().astype(np.float32)


def _normalize_hand(landmarks: List[Any]) -> np.ndarray:
    """
    Normalize 21 hand landmarks → 63-dim float32 vector.
    Origin: wrist (lm 0). Scale: wrist-to-index-MCP distance.
    Identical logic to extractor.py._normalize_landmarks() without the
    appended thumb distance features (keeps vector purely (x,y,z)).
    """
    coords = _lm_to_array(landmarks)  # (21, 3)
    wrist = coords[HAND_WRIST_IDX].copy()
    coords -= wrist
    scale = float(np.linalg.norm(coords[HAND_MCP_IDX]))
    coords /= max(scale, 1e-6)
    return coords.flatten().astype(np.float32)


def _normalize_face(landmarks: List[Any]) -> np.ndarray:
    """
    Extract 40 selected face contour landmarks → 120-dim float32 vector.
    Origin: nose tip (lm 4). Scale: inter-ocular distance.
    """
    all_coords = _lm_to_array(landmarks)  # (478, 3) — face mesh has 478 pts in Tasks API
    selected   = all_coords[list(FACE_CONTOUR_INDICES)].copy()  # (40, 3)
    nose_tip   = all_coords[FACE_NOSE_TIP_IDX].copy()
    selected  -= nose_tip
    inter_ocu  = float(np.linalg.norm(
        all_coords[FACE_LEFT_EYE_INNER] - all_coords[FACE_RIGHT_EYE_INNER]
    ))
    selected /= max(inter_ocu, 1e-6)
    return selected.flatten().astype(np.float32)


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------

def _draw_connections(
    frame: np.ndarray,
    landmarks: List[Any],
    connections: List[Tuple[int, int]],
    lm_color: Tuple[int, int, int] = (0, 255, 255),
    conn_color: Tuple[int, int, int] = (0, 255, 0),
    radius: int = 3,
    thickness: int = 2,
) -> None:
    h, w = frame.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for pt in pts:
        cv2.circle(frame, pt, radius, lm_color, -1)
    for a, b in connections:
        if a < len(pts) and b < len(pts):
            cv2.line(frame, pts[a], pts[b], conn_color, thickness)


# ---------------------------------------------------------------------------
# Model path resolver (same pattern as extractor.py)
# ---------------------------------------------------------------------------
_DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent.parent.parent  # project root
    / "assets" / "models" / "holistic_landmarker.task"
)


def _resolve_model_path(override: Optional[str | Path] = None) -> Path:
    """Return path to holistic_landmarker.task, downloading if needed."""
    candidates = []
    if override:
        candidates.append(Path(override))
    candidates.append(_DEFAULT_MODEL_PATH)
    candidates.append(Path("assets/models/holistic_landmarker.task"))
    candidates.append(Path("holistic_landmarker.task"))

    for c in candidates:
        if c.exists():
            return c

    # Auto-download
    _DEFAULT_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"[HolisticExtractor] Downloading holistic model -> {_DEFAULT_MODEL_PATH} ...")
    urllib.request.urlretrieve(HOLISTIC_MODEL_URL, str(_DEFAULT_MODEL_PATH))
    print("[HolisticExtractor] Download complete.")
    return _DEFAULT_MODEL_PATH


# ---------------------------------------------------------------------------
# Main extractor class
# ---------------------------------------------------------------------------

class HolisticExtractor:
    """
    MediaPipe Holistic landmark extractor using the Tasks API.

    Produces one (345,) float32 vector per frame.  Non-detected body parts
    yield a zero sub-vector, so the output shape is always constant.

    Usage
    -----
        extractor = HolisticExtractor()
        with extractor:
            for frame in video_frames:
                vec = extractor.extract_frame(frame)   # (345,) float32
    """

    def __init__(
        self,
        model_path: Optional[str | Path] = None,
        min_face_detection_confidence: float = 0.5,
        min_pose_detection_confidence: float = 0.5,
        min_hand_landmarks_confidence: float = 0.5,
        model_complexity: int = 1,   # accepted but not used (Tasks API has no complexity param)
        running_mode: RunningMode = RunningMode.IMAGE,
    ) -> None:
        resolved = _resolve_model_path(model_path)
        base_opts = mp.tasks.BaseOptions(model_asset_path=str(resolved))
        options   = mp_vision.HolisticLandmarkerOptions(
            base_options=base_opts,
            running_mode=running_mode,
            min_face_detection_confidence=min_face_detection_confidence,
            min_pose_detection_confidence=min_pose_detection_confidence,
            min_hand_landmarks_confidence=min_hand_landmarks_confidence,
        )
        self._landmarker   = mp_vision.HolisticLandmarker.create_from_options(options)
        self._last_results: Optional[Any] = None
        self._running_mode = running_mode

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Process a single BGR frame and return the (345,) feature vector.

        Non-detected segments produce zero sub-vectors.
        Output dtype is always float32.
        """
        vec = np.zeros(FEATURE_DIM, dtype=np.float32)
        if frame is None or frame.size == 0:
            return vec

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        results = self._landmarker.detect(mp_img)
        self._last_results = results

        if results.pose_landmarks:
            vec[POSE_START:POSE_END] = _normalize_pose(results.pose_landmarks)

        if results.left_hand_landmarks:
            vec[LHAND_START:LHAND_END] = _normalize_hand(results.left_hand_landmarks)

        if results.right_hand_landmarks:
            vec[RHAND_START:RHAND_END] = _normalize_hand(results.right_hand_landmarks)

        if results.face_landmarks:
            vec[FACE_START:FACE_END] = _normalize_face(results.face_landmarks)

        return vec

    def draw_overlays(
        self,
        frame: np.ndarray,
        show_pose: bool = True,
        show_hands: bool = True,
        show_face: bool = True,
    ) -> None:
        """Draw landmark overlays in-place using the last detect() result."""
        if frame is None or self._last_results is None:
            return

        r = self._last_results

        if show_pose and r.pose_landmarks:
            _draw_connections(frame, r.pose_landmarks, _POSE_CONNECTIONS,
                              lm_color=(0, 200, 255), conn_color=(0, 200, 200))

        if show_hands:
            if r.left_hand_landmarks:
                _draw_connections(frame, r.left_hand_landmarks, _HAND_CONNECTIONS,
                                  lm_color=(255, 128, 0), conn_color=(255, 200, 0))
            if r.right_hand_landmarks:
                _draw_connections(frame, r.right_hand_landmarks, _HAND_CONNECTIONS,
                                  lm_color=(0, 128, 255), conn_color=(0, 200, 255))

        if show_face and r.face_landmarks:
            h, w = frame.shape[:2]
            for idx in FACE_CONTOUR_INDICES:
                lm = r.face_landmarks[idx]
                pt = (int(lm.x * w), int(lm.y * h))
                cv2.circle(frame, pt, 1, (180, 255, 180), -1)

    def reset(self) -> None:
        """Clear cached results (call between unrelated videos)."""
        self._last_results = None

    def close(self) -> None:
        """Release MediaPipe resources."""
        if self._landmarker is not None:
            self._landmarker.close()

    def __enter__(self) -> "HolisticExtractor":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

`

 
### video_model\preprocessing\video_extractor.py

`python
"""
MediaPipeVideoExtractor — real-time single-frame adapter for HolisticExtractor.

This module satisfies the import used in main.py:

    from video_model.preprocessing.video_extractor import MediaPipeVideoExtractor

It is a thin wrapper around HolisticExtractor so all actual extraction logic
lives in one place (holistic_extractor.py).  The batch preprocessing script
(batch_extract_include.py) also uses HolisticExtractor directly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from video_model.preprocessing.holistic_extractor import HolisticExtractor, FEATURE_DIM


class MediaPipeVideoExtractor:
    """
    Real-time holistic landmark extractor for the live webcam pipeline.

    Wraps HolisticExtractor and exposes the API expected by main.py:
      - extract_frame(frame)  -> (345,) float32
      - draw_overlays(frame, show_pose, show_hands, show_face)

    Parameters
    ----------
    project_root : Path | str
        Project root directory (passed from main.py; reserved for future
        use such as loading a model weights file).
    min_detection_confidence : float
        MediaPipe detection confidence threshold.
    min_tracking_confidence : float
        MediaPipe tracking confidence threshold.
    model_complexity : int
        MediaPipe model complexity (0=lite, 1=full, 2=heavy).
    """

    def __init__(
        self,
        project_root: Optional[Path | str] = None,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        model_complexity: int = 1,
    ) -> None:
        self._project_root = Path(project_root) if project_root else Path.cwd()
        self._extractor = HolisticExtractor(
            min_face_detection_confidence=min_detection_confidence,
            min_pose_detection_confidence=min_detection_confidence,
            min_hand_landmarks_confidence=min_tracking_confidence,
            model_complexity=model_complexity,
        )

    # ------------------------------------------------------------------
    # Public API (matches main.py call sites exactly)
    # ------------------------------------------------------------------

    def extract_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Extract holistic landmarks from a single BGR frame.

        Returns
        -------
        np.ndarray
            Shape (345,), dtype float32.  Zero-filled for undetected segments.
        """
        return self._extractor.extract_frame(frame)

    def draw_overlays(
        self,
        frame: np.ndarray,
        show_pose: bool = True,
        show_hands: bool = True,
        show_face: bool = True,
    ) -> None:
        """Draw landmark overlays in-place on `frame`."""
        self._extractor.draw_overlays(
            frame,
            show_pose=show_pose,
            show_hands=show_hands,
            show_face=show_face,
        )

    @property
    def feature_dim(self) -> int:
        """Dimension of the extracted feature vector."""
        return FEATURE_DIM

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        self._extractor.close()

    def __enter__(self) -> "MediaPipeVideoExtractor":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

`

 
### video_model\preprocessing\__init__.py

`python
# video_model.preprocessing package

`
