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
