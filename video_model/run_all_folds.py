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
