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
