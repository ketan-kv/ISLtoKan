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
