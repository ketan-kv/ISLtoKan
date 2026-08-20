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
