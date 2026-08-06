"""
VideoInferencePipeline — stub satisfying the main.py import.

    from video_model.inference.inference_pipeline import VideoInferencePipeline

A full implementation will replace this once the downstream sequence model
(LSTM / Transformer) is trained on the INCLUDE .npy features.

The stub returns a safe default response so main.py can run without crashing
when the video model is not yet available.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, Optional

import numpy as np


_DEFAULT_RESPONSE: Dict[str, Any] = {
    "word": "-",
    "confidence": 0.0,
    "stability": 0.0,
    "sequence_len": 0,
    "status": "Model not loaded",
}

# Minimum consecutive frames a word must be predicted before committing
_MIN_STABLE_FRAMES = 8
_SEQUENCE_WINDOW   = 30   # frames kept for inference
_CONF_THRESHOLD    = 0.55


class VideoInferencePipeline:
    """
    Sequence-level sign word inference pipeline.

    Accumulates per-frame (345,) feature vectors, runs a sequence model
    over a sliding window, and returns the committed word prediction.

    This is a **stub** — load_model() will raise NotImplementedError until
    a trained model is available.  process_frame_landmarks() returns a safe
    default dict so the UI does not crash.

    Parameters
    ----------
    project_root : Path | str
        Project root directory.  The model file is expected at
        ``<project_root>/video_model/video_model.pkl`` (or .pt / .h5).
    """

    def __init__(self, project_root: Optional[Path | str] = None) -> None:
        self._project_root = Path(project_root) if project_root else Path.cwd()
        self._model: Any = None
        self._classes: list[str] = []
        self._buffer: Deque[np.ndarray] = deque(maxlen=_SEQUENCE_WINDOW)
        self._stable_count: int = 0
        self._last_word: str = "-"
        self._last_conf: float = 0.0

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    def load_model(self) -> None:
        """
        Load the trained sequence model from disk.

        Raises
        ------
        NotImplementedError
            Until a trained model exists.  main.py catches this as a warning
            and disables the video pipeline gracefully.
        """
        model_candidates = [
            self._project_root / "video_model" / "video_model.pkl",
            self._project_root / "video_model" / "video_model.pt",
            self._project_root / "video_model" / "video_model.h5",
        ]
        for candidate in model_candidates:
            if candidate.exists():
                self._load_from_path(candidate)
                return

        raise NotImplementedError(
            "No trained video sequence model found. "
            "Train a model on the INCLUDE .npy features first, then place it at: "
            f"{self._project_root / 'video_model' / 'video_model.pkl'}"
        )

    def _load_from_path(self, path: Path) -> None:
        """Load model from a specific path (internal)."""
        suffix = path.suffix.lower()
        if suffix == ".pkl":
            import joblib
            data = joblib.load(str(path))
            if isinstance(data, dict):
                self._model = data.get("model")
                self._classes = data.get("classes", [])
            else:
                self._model = data
        elif suffix == ".pt":
            import torch  # type: ignore[import]
            checkpoint = torch.load(str(path), map_location="cpu")
            self._model = checkpoint.get("model") or checkpoint
            self._classes = checkpoint.get("classes", [])
        else:
            raise ValueError(f"Unsupported model format: {suffix}")

        print(f"[VideoInferencePipeline] Model loaded from {path} | "
              f"{len(self._classes)} classes")

    # ------------------------------------------------------------------
    # Per-frame inference
    # ------------------------------------------------------------------

    def process_frame_landmarks(
        self, landmarks: np.ndarray
    ) -> Dict[str, Any]:
        """
        Ingest one frame's (345,) feature vector and return a prediction dict.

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

        self._buffer.append(landmarks.astype(np.float32))
        seq_len = len(self._buffer)

        if seq_len < _SEQUENCE_WINDOW // 2:
            return {
                **_DEFAULT_RESPONSE,
                "sequence_len": seq_len,
                "status": f"Buffering ({seq_len}/{_SEQUENCE_WINDOW})",
            }

        # Build sequence array (T, 345)
        seq = np.stack(list(self._buffer), axis=0)

        try:
            word, conf = self._run_inference(seq)
        except Exception as exc:
            return {**_DEFAULT_RESPONSE, "status": f"Inference error: {exc}"}

        # Stability tracking
        if word == self._last_word and conf >= _CONF_THRESHOLD:
            self._stable_count = min(self._stable_count + 1, _SEQUENCE_WINDOW)
        else:
            self._stable_count = max(0, self._stable_count - 2)
            if conf >= _CONF_THRESHOLD:
                self._last_word = word

        self._last_conf = conf
        stability = 100.0 * self._stable_count / _MIN_STABLE_FRAMES

        committed_word = word if (
            conf >= _CONF_THRESHOLD and self._stable_count >= _MIN_STABLE_FRAMES
        ) else "-"

        return {
            "word": committed_word,
            "confidence": conf,
            "stability": min(stability, 100.0),
            "sequence_len": seq_len,
            "status": "Ready" if committed_word != "-" else "Accumulating",
        }

    def _run_inference(self, seq: np.ndarray) -> tuple[str, float]:
        """
        Run the loaded model on a (T, 345) sequence.
        Returns (class_label, confidence).  Override for different model types.
        """
        # Flatten for sklearn-style models: (1, T*345)
        flat = seq.flatten().reshape(1, -1)
        probs = self._model.predict_proba(flat)[0]
        best_idx = int(np.argmax(probs))
        return str(self._classes[best_idx]), float(probs[best_idx])

    def reset(self) -> None:
        """Clear the frame buffer and stability counters."""
        self._buffer.clear()
        self._stable_count = 0
        self._last_word = "-"
        self._last_conf = 0.0
