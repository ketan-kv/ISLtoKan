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
N_POSE_LM    = 33
N_HAND_LM    = 21
N_FACE_LM    = 40

POSE_DIM     = N_POSE_LM  * 3   #  99
HAND_DIM     = N_HAND_LM  * 3   #  63
FACE_DIM     = N_FACE_LM  * 3   # 120

POSE_START   = 0
POSE_END     = POSE_DIM                    #  99
LHAND_START  = POSE_END                    #  99
LHAND_END    = LHAND_START + HAND_DIM      # 162
RHAND_START  = LHAND_END                   # 162
RHAND_END    = RHAND_START + HAND_DIM      # 225
FACE_START   = RHAND_END                   # 225
FACE_END     = FACE_START + FACE_DIM       # 345

FEATURE_DIM  = FACE_END                    # 345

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
    (23, 25), (24, 26), (25, 27), (26, 28),
    (27, 29), (28, 30), (29, 31), (30, 32), (27, 31), (28, 32),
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
    Normalize 33 pose landmarks → 99-dim float32 vector.
    Origin: hip midpoint. Scale: shoulder width.
    """
    coords = _lm_to_array(landmarks)  # (33, 3)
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
