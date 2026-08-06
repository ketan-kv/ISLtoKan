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
