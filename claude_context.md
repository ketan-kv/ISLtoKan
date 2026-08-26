# Claude Codebase Context
Generated: 2026-05-24T14:56:56
Repository root: D:\Projects\Live translation system(ISL to Kan)\ISLtoKan

## Tree
ISLtoKan/
|-- assets/
|   |-- fonts/
|   |   `-- NotoSansKannada-Regular.ttf
|   `-- models/
|       `-- hand_landmarker.task
|-- data/
|   |-- dataset/
|   |   |-- 0/
|   |   |-- 1/
|   |   |-- 2/
|   |   |-- 3/
|   |   |-- 4/
|   |   |-- 5/
|   |   |-- 6/
|   |   |-- 7/
|   |   |-- 8/
|   |   `-- 9/
|   `-- landmarks.csv
|-- tools/
|   `-- build_claude_context.py
|-- .gitignore
|-- claude_context.md
|-- extractor.py
|-- graphs.ipynb
|-- main.py
|-- model.pkl
|-- preprocess.py
|-- PROJECT_EXPLANATION.md
|-- requirements.txt
|-- train.py
`-- translator.py

## Overview
This repository is an ISL-to-Kannada hand-sign recognition app. The pipeline is: extract hand landmarks from images/webcam frames, build a landmark CSV, train a classifier, and run real-time inference in OpenCV.

## Runtime Flow
1. preprocess.py reads data/dataset/<label>/* images and writes data/landmarks.csv.
2. train.py loads data/landmarks.csv, trains a RandomForestClassifier, and saves model.pkl.
3. main.py loads model.pkl, opens webcam 0, predicts a digit, and renders Kannada text.

## Key Notes
- extractor.py supports MediaPipe Solutions first, then MediaPipe Tasks as a fallback.
- main.py expects a Kannada font under assets/fonts or in the project root.
- translator.py maps digits 0-9 to Kannada words.
- The project uses normalized 63-value landmark vectors: 21 landmarks x (x, y, z).

## Summary
Dataset summary:
- labels: 10
- images: 11005
- per label: {'0': 205, '1': 1200, '2': 1200, '3': 1200, '4': 1200, '5': 1200, '6': 1200, '7': 1200, '8': 1200, '9': 1200}
Artifacts:
- model.pkl: 1.36 MB
- data/landmarks.csv: 12.76 MB
CSV summary for data\landmarks.csv:
- columns: 64
- rows: 10930
- header: label, x0, y0, z0, x1, y1, z1, x2 ...
- preview:
  - 0, 0.0, 0.0, 0.0, -0.31885790824890137, -0.05863960459828377, -0.2610354423522949, -0.5765214562416077, ...
  - 0, 0.0, 0.0, 0.0, 0.23066864907741547, -0.3872612714767456, 0.1804380565881729, 0.2732149660587311, ...
  - 0, 0.0, 0.0, 0.0, 0.17809176445007324, -0.3519435226917267, 0.146945983171463, 0.14875628054141998, ...
Potential documentation drift:
- PROJECT_EXPLANATION.md still describes KNN, but train.py now trains a RandomForestClassifier.

## Source Files
### main.py

```text
from pathlib import Path
from collections import deque, Counter
import time

import cv2
import joblib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from extractor import MediaPipeExtractor
from translator import DIGIT_TO_KANNADA


MODEL_PATH = Path("model.pkl")
FONT_CANDIDATES = (
    Path("assets/fonts/NotoSansKannada-Regular.ttf"),
    Path("assets/fonts/NotoSansKannada-VariableFont_wdth,wght.ttf"),
    Path("NotoSansKannada-Regular.ttf"),
)

# ── Inference hyper-parameters ────────────────────────────────────────────────
HISTORY_LEN      = 9     # Frames kept for majority-vote smoothing
MIN_VOTES        = 3     # Minimum frames a class must win to be displayed
CONF_THRESHOLD   = 0.28  # Minimum model confidence to accept a prediction
                         # (kept low because domain gap between dataset & webcam
                         #  lowers raw probabilities; majority voting provides
                         #  the real stability guarantee)
NO_HAND_TIMEOUT  = 15    # Frames without detection before resetting display
HAND_TIMEOUT_FRAMES = 10 # Frames before dropping a hand's history when it disappears
SEQ_MAX_GAP_SEC   = 1.2  # Max gap between digits to keep same number
COMMIT_COOLDOWN_SEC = 0.35  # Debounce to prevent duplicate commits while holding
NUMBER_RESET_NO_HAND_FRAMES = 45  # Clear number after extended no-hand period
# ─────────────────────────────────────────────────────────────────────────────

# Colour palette
COL_WHITE   = (255, 255, 255)
COL_BLACK   = (20,  20,  20)
COL_GREEN   = (0,   200, 0)
COL_AMBER   = (0,   165, 255)   # BGR
COL_RED     = (0,   0,   220)
COL_CYAN    = (220, 220, 0)
COL_DARK_BG = (30,  30,  30)


def draw_kannada_text(frame, text, position, font, color=COL_BLACK):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil_img)
    x, y = position
    outline = COL_WHITE[::-1]  # PIL uses RGB
    for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        draw.text((x + dx, y + dy), text, font=font, fill=(255, 255, 255))
    draw.text(position, text, font=font, fill=color[::-1])  # BGR → RGB for PIL
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def draw_confidence_bar(frame, confidence, label="Confidence", y_start=150):
    x, y, w, h = 20, y_start, 320, 24
    filled = int(max(0.0, min(1.0, confidence)) * w)
    # Background track
    cv2.rectangle(frame, (x, y), (x + w, y + h), (60, 60, 60), -1)
    cv2.rectangle(frame, (x, y), (x + w, y + h), COL_WHITE, 1)
    # Fill colour: green ≥65%, amber 45-65%, red <45%
    if confidence >= 0.65:
        fill_col = COL_GREEN
    elif confidence >= 0.45:
        fill_col = COL_AMBER
    else:
        fill_col = COL_RED
    cv2.rectangle(frame, (x, y), (x + filled, y + h), fill_col, -1)
    cv2.putText(
        frame,
        f"{label}: {confidence * 100:.1f}%",
        (x, y - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        COL_WHITE,
        1,
        cv2.LINE_AA,
    )


def draw_top3(frame, model, probs, y_start=200):
    """Draw a compact top-3 predictions panel for debugging."""
    top3_idx = np.argsort(probs)[::-1][:3]
    cv2.putText(frame, "Top predictions:", (20, y_start - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1, cv2.LINE_AA)
    for rank, idx in enumerate(top3_idx):
        label = str(model.classes_[idx])
        prob  = probs[idx]
        bar_w = int(prob * 160)
        row_y = y_start + rank * 22
        cv2.rectangle(frame, (20, row_y), (20 + bar_w, row_y + 16), (60, 100, 60), -1)
        cv2.putText(frame, f"  {label}: {prob*100:.1f}%", (20, row_y + 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, COL_WHITE, 1, cv2.LINE_AA)


def draw_fps(frame, fps):
    cv2.putText(frame, f"FPS: {fps:.1f}", (frame.shape[1] - 110, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, COL_CYAN, 2, cv2.LINE_AA)


def resolve_font_path() -> Path:
    for candidate in FONT_CANDIDATES:
        if candidate.exists():
            return candidate
    dynamic_candidates = sorted(Path("assets/fonts").glob("NotoSansKannada*.ttf"))
    if dynamic_candidates:
        return dynamic_candidates[0]
    raise FileNotFoundError(
        "Kannada font file not found. "
        "Expected one of: "
        + ", ".join(str(p) for p in FONT_CANDIDATES)
    )


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

    model = joblib.load(MODEL_PATH)
    if not hasattr(model, "classes_") or len(model.classes_) < 2:
        raise ValueError(
            "model.pkl has fewer than 2 classes. Retrain using multiple gesture labels."
        )

    font_path = resolve_font_path()
    font_large = ImageFont.truetype(str(font_path), size=52)
    extractor  = MediaPipeExtractor(mode=False)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")
    # Request a higher resolution for better hand detection
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    window_name = "Sign2Kannada"

    last_probs        = np.zeros(len(model.classes_), dtype=np.float32)
    no_hand_frames    = 0
    hand_histories: dict[str, deque[str]] = {}
    hand_missing: dict[str, int] = {}
    number_buffer     = ""
    last_commit_time  = 0.0
    last_committed_digit = None

    # FPS tracking
    fps_counter = deque(maxlen=30)
    prev_time   = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # ── FPS calculation ──────────────────────────────────────────────
            now = time.perf_counter()
            fps_counter.append(1.0 / max(now - prev_time, 1e-6))
            prev_time = now
            fps = np.mean(fps_counter)

            # ── Hand extraction + prediction ─────────────────────────────────
            hands = extractor.extract_all(frame)
            extractor.draw_all_hands(frame)

            hand_states = {}
            hands_present = set()
            active_digit = "-"
            active_confidence = 0.0
            active_probs = None
            active_is_stable = False
            active_history_len = 0

            if hands:
                no_hand_frames = 0
                for idx, hand in enumerate(hands):
                    label = hand.get("label", "Unknown")
                    if label.lower() in {"left", "right"}:
                        hand_key = label.title()
                    else:
                        hand_key = f"Hand{idx + 1}"

                    hands_present.add(hand_key)
                    hand_missing[hand_key] = 0
                    history = hand_histories.setdefault(hand_key, deque(maxlen=HISTORY_LEN))

                    landmarks = hand["landmarks"]
                    probs = model.predict_proba(landmarks.reshape(1, -1))[0]
                    best_idx = int(np.argmax(probs))
                    best_conf = float(probs[best_idx])

                    if best_conf >= CONF_THRESHOLD:
                        history.append(str(model.classes_[best_idx]))

                    if len(history) >= MIN_VOTES:
                        vote_counter = Counter(history)
                        winner, votes = vote_counter.most_common(1)[0]
                        if votes >= MIN_VOTES:
                            digit = winner
                            win_idx = int(np.where(model.classes_ == int(digit))[0][0])
                            confidence = float(probs[win_idx])
                            is_stable = True
                        else:
                            digit = str(model.classes_[best_idx])
                            confidence = best_conf
                            is_stable = False
                    elif len(history) > 0:
                        digit = str(model.classes_[best_idx])
                        confidence = best_conf
                        is_stable = False
                    else:
                        digit = "-"
                        confidence = 0.0
                        is_stable = False

                    hand_states[hand_key] = {
                        "digit": digit,
                        "confidence": confidence,
                        "is_stable": is_stable,
                        "probs": probs,
                        "history_len": len(history),
                    }

                    if confidence > active_confidence and digit != "-":
                        active_digit = digit
                        active_confidence = confidence
                        active_probs = probs
                        active_is_stable = is_stable
                        active_history_len = len(history)
            else:
                no_hand_frames += 1

            for hand_key in list(hand_missing.keys()):
                if hand_key not in hands_present:
                    hand_missing[hand_key] += 1
                    if hand_missing[hand_key] > HAND_TIMEOUT_FRAMES:
                        hand_missing.pop(hand_key, None)
                        hand_histories.pop(hand_key, None)

            if active_is_stable and active_digit != "-":
                now = time.perf_counter()
                if last_committed_digit != active_digit and (now - last_commit_time) >= COMMIT_COOLDOWN_SEC:
                    if number_buffer and (now - last_commit_time) <= SEQ_MAX_GAP_SEC:
                        number_buffer += active_digit
                    else:
                        number_buffer = active_digit
                    last_commit_time = now
                    last_committed_digit = active_digit

            if no_hand_frames > NO_HAND_TIMEOUT:
                last_committed_digit = None
                last_probs = np.zeros(len(model.classes_), dtype=np.float32)
                if no_hand_frames > NUMBER_RESET_NO_HAND_FRAMES:
                    number_buffer = ""

            if active_probs is not None:
                last_probs = active_probs

            # ── Overlay rendering ────────────────────────────────────────────
            kannada_word = DIGIT_TO_KANNADA.get(active_digit, "")

            # Dark semi-transparent HUD strip on the left
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (360, frame.shape[0]), COL_DARK_BG, -1)
            cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)

            # Active digit label
            cv2.putText(
                frame,
                f"Active: {active_digit}",
                (20, 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.8,
                COL_WHITE,
                4,
                cv2.LINE_AA,
            )

            # Kannada word (rendered with PIL for Unicode support)
            frame = draw_kannada_text(frame, kannada_word, (20, 70), font_large)

            # Number buffer (two digits in quick succession)
            cv2.putText(
                frame,
                f"Number: {number_buffer or '-'}",
                (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                COL_WHITE,
                2,
                cv2.LINE_AA,
            )

            # Per-hand status lines
            def hand_sort_key(name: str):
                lname = name.lower()
                if lname == "left":
                    return (0, name)
                if lname == "right":
                    return (1, name)
                return (2, name)

            y = 160
            for hand_key in sorted(hand_states.keys(), key=hand_sort_key):
                state = hand_states[hand_key]
                cv2.putText(
                    frame,
                    f"{hand_key}: {state['digit']} ({state['confidence']*100:.0f}%)",
                    (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    COL_WHITE,
                    1,
                    cv2.LINE_AA,
                )
                y += 22

            # Confidence bar (active hand)
            draw_confidence_bar(frame, active_confidence, y_start=215)

            # Top-3 prediction breakdown
            if not np.allclose(last_probs, 0.0):
                draw_top3(frame, model, last_probs, y_start=255)

            # FPS counter (top-right)
            draw_fps(frame, fps)

            # Hand not detected warning
            if no_hand_frames > 0:
                cv2.putText(
                    frame,
                    "No hand detected",
                    (20, frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    COL_RED,
                    2,
                    cv2.LINE_AA,
                )

            # Stability indicator (shows how filled the vote buffer is)
            stability = active_history_len / HISTORY_LEN
            draw_confidence_bar(frame, stability, label="Stability", y_start=330)

            # Key hint
            cv2.putText(frame, "Press Q to quit", (20, frame.shape[0] - 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (140, 140, 140), 1, cv2.LINE_AA)

            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
    finally:
        cap.release()
        extractor.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

```

### extractor.py

```text
from __future__ import annotations

import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


HAND_CONNECTIONS = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (17, 18),
    (18, 19),
    (19, 20),
    (0, 17),
)

DEFAULT_TASK_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/"
    "hand_landmarker.task"
)

# MediaPipe landmark indices
_WRIST = 0
_MCP_INDEX = 5   # Index finger MCP — used for scale reference


class MediaPipeExtractor:
    def __init__(self, mode: bool = True, model_path: str | Path | None = None) -> None:
        self.static_mode = mode
        self.backend = None
        self.last_results = None
        self.last_right_hand_landmarks = None
        self.last_right_hand_proto = None
        self.last_detected_handedness = None
        self.last_hand_landmarks = []
        self.last_hand_protos = []
        self.last_detected_handedness_all = []
        self.mp_hands = None
        self.mp_drawing = None
        self.hands = None
        self.landmarker = None

        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            self._init_solutions_backend()
        else:
            self._init_tasks_backend(model_path)

    def _init_solutions_backend(self) -> None:
        self.backend = "solutions"
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=self.static_mode,
            max_num_hands=2,
            model_complexity=1,
            min_detection_confidence=0.7,   # Raised from 0.5 for cleaner detections
            min_tracking_confidence=0.5,
        )

    def _init_tasks_backend(self, model_path: str | Path | None) -> None:
        from mediapipe.tasks.python import vision

        self.backend = "tasks"
        resolved_model_path = self._resolve_task_model_path(model_path)
        base_options = mp.tasks.BaseOptions(model_asset_path=str(resolved_model_path))
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=0.7,   # Raised from 0.5
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)

    def _resolve_task_model_path(self, model_path: str | Path | None) -> Path:
        candidates = []
        if model_path is not None:
            candidates.append(Path(model_path))
        candidates.extend(
            [
                Path("assets/models/hand_landmarker.task"),
                Path("hand_landmarker.task"),
            ]
        )

        for candidate in candidates:
            if candidate.exists():
                return candidate

        download_path = Path("assets/models/hand_landmarker.task")
        download_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            urllib.request.urlretrieve(DEFAULT_TASK_MODEL_URL, str(download_path))
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "MediaPipe tasks backend requires hand_landmarker.task. "
                f"Auto-download failed: {exc}. "
                "Download the model manually and place it at assets/models/hand_landmarker.task."
            ) from exc
        return download_path

    @staticmethod
    def _normalize_landmarks(landmarks_flat: np.ndarray) -> np.ndarray:
        """
        Make landmark features position- and scale-invariant.

        Steps:
          1. Reshape to (21, 3) — x, y, z per landmark.
          2. Subtract wrist (landmark 0) so the wrist is the origin.
          3. Compute scale = Euclidean distance from wrist to index-finger MCP (landmark 5).
          4. Divide all coords by scale (or 1e-6 if scale is near zero to avoid div-by-zero).
          5. Flatten back to (63,).

        This makes the same gesture invariant to where on screen the hand is
        and how far from the camera it is.
        """
        coords = landmarks_flat.reshape(21, 3).copy()

        # 1. Translate so wrist is at origin
        wrist = coords[_WRIST].copy()
        coords -= wrist

        # 2. Compute scale: distance from wrist (now at 0) to index MCP
        scale = float(np.linalg.norm(coords[_MCP_INDEX]))
        if scale < 1e-6:
            scale = 1e-6

        # 3. Scale-normalise
        coords /= scale

        return coords.flatten().astype(np.float32)

    @staticmethod
    def _flatten_landmarks(landmarks) -> np.ndarray:
        coords = []
        for lm in landmarks:
            coords.extend([lm.x, lm.y, lm.z])
        return np.array(coords, dtype=np.float32)

    def _pick_best_hand_solutions(self):
        """
        Pick the best hand from the solutions backend result.
        Accepts ANY detected hand — prefer the one with higher wrist confidence
        (MediaPipe Solutions doesn't expose per-hand confidence directly, so we
        just take the first detected hand which is usually the most confident).
        Returns (hand_landmarks, handedness_label) or (None, None).
        """
        results = self.last_results
        if not results.multi_hand_landmarks or not results.multi_handedness:
            return None, None

        # Take the first detected hand (MediaPipe returns highest-confidence first)
        hand_landmarks = results.multi_hand_landmarks[0]
        handedness = results.multi_handedness[0]
        label = getattr(handedness.classification[0], "label", "Unknown")
        return hand_landmarks, label

    @staticmethod
    def _select_primary_index(labels: list[str]) -> int:
        for idx, label in enumerate(labels):
            if label.lower() == "right":
                return idx
        return 0

    def extract_all(self, frame: np.ndarray) -> list[dict]:
        """Return normalized landmarks for all detected hands.

        Each entry has keys: label, landmarks.
        """
        if frame is None:
            self.last_results = None
            self.last_right_hand_landmarks = None
            self.last_right_hand_proto = None
            self.last_detected_handedness = None
            self.last_hand_landmarks = []
            self.last_hand_protos = []
            self.last_detected_handedness_all = []
            return []

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.last_right_hand_landmarks = None
        self.last_right_hand_proto = None
        self.last_detected_handedness = None
        self.last_hand_landmarks = []
        self.last_hand_protos = []
        self.last_detected_handedness_all = []

        output = []

        if self.backend == "solutions":
            self.last_results = self.hands.process(rgb_frame)
            if not self.last_results.multi_hand_landmarks:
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
                output.append({"label": label, "landmarks": self._normalize_landmarks(raw)})

            primary_idx = self._select_primary_index(self.last_detected_handedness_all)
            if self.last_hand_landmarks:
                self.last_right_hand_landmarks = self.last_hand_landmarks[primary_idx]
                self.last_right_hand_proto = self.last_hand_protos[primary_idx]
                self.last_detected_handedness = self.last_detected_handedness_all[primary_idx]
            return output

        # Tasks backend
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        self.last_results = self.landmarker.detect(mp_image)
        if not self.last_results.hand_landmarks:
            return []

        for idx, hand_landmarks in enumerate(self.last_results.hand_landmarks):
            label = "Unknown"
            if self.last_results.handedness and idx < len(self.last_results.handedness):
                cat = self.last_results.handedness[idx]
                label = getattr(cat[0], "category_name", "Unknown") if cat else "Unknown"

            self.last_hand_landmarks.append(hand_landmarks)
            self.last_detected_handedness_all.append(label)

            raw = self._flatten_landmarks(hand_landmarks)
            output.append({"label": label, "landmarks": self._normalize_landmarks(raw)})

        primary_idx = self._select_primary_index(self.last_detected_handedness_all)
        if self.last_hand_landmarks:
            self.last_right_hand_landmarks = self.last_hand_landmarks[primary_idx]
            self.last_detected_handedness = self.last_detected_handedness_all[primary_idx]
        return output

    def extract(self, frame: np.ndarray) -> np.ndarray:
        zero_vector = np.zeros(63, dtype=np.float32)
        hands = self.extract_all(frame)
        if not hands:
            return zero_vector

        primary_idx = self._select_primary_index(self.last_detected_handedness_all)
        if primary_idx >= len(hands):
            return hands[0]["landmarks"]
        return hands[primary_idx]["landmarks"]

    def draw_right_hand(self, frame: np.ndarray) -> None:
        if frame is None or self.last_right_hand_landmarks is None:
            return

        if self.backend == "solutions":
            self.mp_drawing.draw_landmarks(
                frame,
                self.last_right_hand_proto,
                self.mp_hands.HAND_CONNECTIONS,
            )
            return

        h, w = frame.shape[:2]
        points = []
        for lm in self.last_right_hand_landmarks:
            x = int(lm.x * w)
            y = int(lm.y * h)
            points.append((x, y))
            cv2.circle(frame, (x, y), 3, (0, 255, 255), -1)
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, points[a], points[b], (0, 255, 0), 2)

    def draw_all_hands(self, frame: np.ndarray) -> None:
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

        h, w = frame.shape[:2]
        for hand_landmarks in self.last_hand_landmarks:
            points = []
            for lm in hand_landmarks:
                x = int(lm.x * w)
                y = int(lm.y * h)
                points.append((x, y))
                cv2.circle(frame, (x, y), 3, (0, 255, 255), -1)
            for a, b in HAND_CONNECTIONS:
                cv2.line(frame, points[a], points[b], (0, 255, 0), 2)

    def get_right_hand_landmarks(self):
        return self.last_right_hand_landmarks

    def close(self) -> None:
        if self.hands is not None:
            self.hands.close()
        if self.landmarker is not None:
            self.landmarker.close()

```

### preprocess.py

```text
import csv
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from extractor import MediaPipeExtractor


DATASET_ROOT = Path("data/dataset")
OUTPUT_CSV = Path("data/landmarks.csv")
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def build_header():
    header = ["label"]
    for idx in range(21):
        header.extend([f"x{idx}", f"y{idx}", f"z{idx}"])
    return header


def collect_images():
    items = []
    if not DATASET_ROOT.exists():
        return items

    label_dirs = sorted(
        (path for path in DATASET_ROOT.iterdir() if path.is_dir() and path.name.isdigit()),
        key=lambda p: int(p.name),
    )
    for label_dir in label_dirs:
        label = label_dir.name
        for image_path in sorted(label_dir.iterdir()):
            if image_path.suffix.lower() in SUPPORTED_EXTENSIONS:
                items.append((label, image_path))
    return items


def main():
    extractor = MediaPipeExtractor(mode=True)
    samples = collect_images()
    if not samples:
        raise FileNotFoundError(
            "No dataset images found under data/dataset/<label> folders. "
            "Expected numeric label directories containing image files."
        )
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    processed = 0
    skipped = 0

    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as csv_file:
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

    extractor.close()
    print(f"Done. processed={processed} skipped={skipped} total={len(samples)}")
    print(f"Saved: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()

```

### train.py

```text
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split, cross_val_score


LANDMARKS_CSV = Path("data/landmarks.csv")
MODEL_PATH = Path("model.pkl")


def main():
    if not LANDMARKS_CSV.exists():
        raise FileNotFoundError(f"Missing input file: {LANDMARKS_CSV}")

    data = np.loadtxt(str(LANDMARKS_CSV), delimiter=",", skiprows=1)
    if data.size == 0:
        raise ValueError(
            "data/landmarks.csv has no samples. Run preprocess.py and ensure some hands are detected."
        )
    if data.ndim == 1:
        data = data.reshape(1, -1)
    if data.shape[1] != 64:
        raise ValueError(
            f"Invalid landmarks shape: expected 64 columns (label + 63 landmarks), got {data.shape[1]}."
        )
    if np.isnan(data).any():
        raise ValueError("data/landmarks.csv contains invalid numeric values (NaN).")

    y = data[:, 0].astype(int)
    X = data[:, 1:]

    if len(y) < 2:
        raise ValueError("Need at least 2 samples in data/landmarks.csv to train classifier.")
    classes, class_counts = np.unique(y, return_counts=True)
    if len(classes) < 2:
        raise ValueError(
            "Need at least 2 distinct gesture labels in data/landmarks.csv. "
            f"Found labels: {classes.tolist()}"
        )
    if np.any(class_counts < 2):
        raise ValueError(
            "Each class must have at least 2 samples for stratified 80/20 split. "
            f"Current class counts: {dict(zip(classes.tolist(), class_counts.tolist()))}"
        )

    print(f"Dataset: {len(y)} samples, {len(classes)} classes: {classes.tolist()}")
    print(f"Samples per class: {dict(zip(classes.tolist(), class_counts.tolist()))}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"\nTraining on {len(X_train)} samples, testing on {len(X_test)} samples...")

    # Random Forest — much more powerful than KNN for this task:
    #   • Scale-invariant: no distance metric sensitivity
    #   • Fast inference: O(depth) per tree, not O(n) like KNN
    #   • Robust to slight hand orientation variance
    #   • Returns well-calibrated probabilities for confidence thresholding
    model = RandomForestClassifier(
        n_estimators=200,    # 200 trees for strong ensemble
        max_depth=None,      # Grow fully — data is clean
        min_samples_split=4,
        min_samples_leaf=2,
        max_features="sqrt", # Standard for classification
        class_weight="balanced",  # Handles any slight class imbalance
        random_state=42,
        n_jobs=-1,           # Use all CPU cores
    )
    model.fit(X_train, y_train)

    # 5-fold cross-validation on full training data for a reliable accuracy estimate
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy", n_jobs=-1)
    print(f"\n5-Fold CV Accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print("\nClassification report (held-out test set):")
    print(classification_report(y_test, y_pred))
    print(f"Test Accuracy: {accuracy:.4f}")

    joblib.dump(model, MODEL_PATH)
    print(f"\nSaved model: {MODEL_PATH}")
    print("Done! Run main.py to start real-time recognition.")


if __name__ == "__main__":
    main()

```

### translator.py

```text
DIGIT_TO_KANNADA = {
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

```

### requirements.txt

```text
mediapipe
opencv-python
scikit-learn
numpy
tqdm
Pillow
joblib

```

### PROJECT_EXPLANATION.md

```text
# Sign2Kannada - Program Design and Working

## 1. Purpose
Sign2Kannada is a hand-sign recognition pipeline that:
- extracts hand landmarks from images/webcam frames,
- trains a digit classifier,
- translates predicted digits into Kannada words,
- displays live prediction + confidence in a webcam window.

---

## 2. Project Files and Responsibilities

## `requirements.txt`
Declares required libraries:
- `mediapipe`, `opencv-python`, `numpy`, `scikit-learn`, `tqdm`, `Pillow`, `joblib`.

## `extractor.py`
Contains `MediaPipeExtractor`, the feature extraction core.

### What it does
1. Accepts `mode`:
   - `True`: static/offline image usage (`preprocess.py`)
   - `False`: webcam/live usage (`main.py`)
2. Uses MediaPipe hand detection backend:
   - tries classic `mp.solutions` if available,
   - otherwise uses MediaPipe Tasks backend and a `.task` model.
3. For each frame, returns a **63-length vector**:
   - 21 landmarks × (x, y, z).
4. Hand selection strategy:
   - prefers right hand,
   - falls back to first detected hand when right is unavailable.
5. Returns all-zero vector if no hand is detected.
6. Provides drawing support for hand skeleton overlay.

---

## `preprocess.py`
Builds training data (`data/landmarks.csv`) from dataset images.

### Expected input
Image folders under:
`data/dataset/<label>/...` where `<label>` is numeric.

### Flow
1. Scans numeric label folders dynamically.
2. Reads each image with OpenCV.
3. Extracts 63 features using `MediaPipeExtractor(mode=True)`.
4. Skips samples with zero-vector features (no hand detected).
5. Writes CSV with columns:
   - `label, x0,y0,z0, ... , x20,y20,z20`
6. Shows tqdm progress and final summary (`processed`, `skipped`, `total`).

---

## `train.py`
Trains and evaluates the classifier.

### Flow
1. Loads `data/landmarks.csv`.
2. Validates:
   - file exists,
   - has valid numeric shape (64 columns),
   - no NaN values,
   - enough samples,
   - at least 2 distinct labels,
   - enough per-class samples for stratified split.
3. Splits data 80/20 (`train_test_split(..., stratify=y)`).
4. Trains `KNeighborsClassifier(n_neighbors=5)`.
5. Prints classification report + accuracy.
6. Saves trained model to `model.pkl` using `joblib`.

---

## `translator.py`
Stores the Kannada mapping dictionary:
- `"0"` -> `"ಸೊನ್ನೆ"`, `"1"` -> `"ಒಂದು"`, ..., `"9"` -> `"ಒಂಬತ್ತು"`.

---

## `main.py`
Runs real-time webcam inference.

### Runtime behavior
1. Loads:
   - trained `model.pkl`
   - Kannada font via PIL (`Noto Sans Kannada` path resolution)
2. Opens webcam (`cv2.VideoCapture(0)`).
3. For each frame:
   - extracts landmarks via `MediaPipeExtractor(mode=False)`,
   - draws hand skeleton,
   - predicts class probabilities with the trained KNN,
   - updates stable digit/confidence,
   - converts digit to Kannada word via `translator.py`,
   - overlays:
     - digit (OpenCV text),
     - Kannada word (PIL text, dark with outline),
     - confidence bar.
4. If no hand is detected for a while, display state resets.
5. Press `q` to quit.

---

## 3. End-to-End Working Sequence

1. **Preprocess**
   - `python preprocess.py`
   - Output: `data/landmarks.csv`
2. **Train**
   - `python train.py`
   - Output: `model.pkl`
3. **Run Demo**
   - `python main.py`
   - Output: live webcam prediction UI.

---

## 4. Intended Design Decisions

- Landmark-based approach (63 numeric features) keeps model lightweight.
- KNN chosen for simple baseline classification.
- Training guards fail early with clear errors for bad/incomplete data.
- PIL rendering ensures Kannada text support where OpenCV fonts fail.
- Backend fallback in extractor improves compatibility across MediaPipe versions.

---

## 5. Important Practical Note

If training data contains only one label (example: only `9`), model predictions will appear "stuck" to that label.  
For true real-time gesture change behavior, dataset must include multiple gesture classes with enough samples per class, then re-run preprocessing and training.

```

## Notebook Summary
Notebook summary for graphs.ipynb:
- total cells: 6
- code cells: 3
- markdown cells: 3
- cell 1 first line: # Graphs for Sign2Kannada
- cell 2 first line: from pathlib import Path
- cell 3 first line: ## Confusion Matrix