"""
Landmark Sequence Augmenter for INCLUDE Dataset.

Applies configurable, domain-informed sequence augmentations on 345-dim
MediaPipe Holistic landmark features (T, 345):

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
    aug_seq = augmenter(seq)  # shape (T_aug, 345)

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
    26, 25,    # Knees: Left(25) <-> Right(26)
    28, 27,    # Ankles: Left(27) <-> Right(28)
    30, 29,    # Heels: Left(29) <-> Right(30)
    32, 31,    # Foot index: Left(31) <-> Right(32)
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
    Horizontally mirror landmark sequence (T, 345).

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

        # --- 3. Face (225..345) ---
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
        Augment a sequence array of shape (T, 345).

        Returns augmented array of shape (T_aug, 345).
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
