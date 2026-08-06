"""
Evaluation Script for Sign Language LSTM Models (Folds 0 & 2 Analysis).

Evaluates best_model_fold0.pt (Signer S01 holdout) and best_model_fold2.pt (Signer S03 holdout).

Outputs:
  - Per-class accuracy and lowest performing classes/categories
  - Top confused sign pairs (True Label -> Predicted Label)
  - Signer-level category breakdown report

Usage:
  python video_model/evaluate.py
  python video_model/evaluate.py --folds 0 2
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Path Bootstrap
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent                # video_model/
_PROJECT = _HERE.parent                                # project root
if str(_PROJECT) not in sys.path:
    sys.path.insert(0, str(_PROJECT))

from video_model.dataset.sequence_dataset import SequenceDataset, pad_sequence_collate
from video_model.models.lstm_model import SignLanguageLSTM


def evaluate_fold(
    fold: int,
    ckpt_path: Path,
    device: torch.device,
    metadata_df: pd.DataFrame,
) -> Dict[str, Any]:
    """Run full evaluation on a specific fold's validation set."""

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at: {ckpt_path}")

    # 1. Load Checkpoint
    checkpoint = torch.load(str(ckpt_path), map_location=device)
    state_dict = checkpoint.get("model_state_dict") or checkpoint.get("model")
    classes = checkpoint.get("classes", [])

    num_classes = len(classes)
    label_to_idx = {cls: i for i, cls in enumerate(classes)}
    idx_to_label = {i: cls for i, cls in enumerate(classes)}

    # 2. Instantiate & Load Model
    model = SignLanguageLSTM(
        input_dim=345,
        hidden_dim=256,
        num_layers=2,
        num_classes=num_classes,
        bidirectional=True,
        dropout=0.3,
    ).to(device)

    model.load_state_dict(state_dict)
    model.eval()

    # 3. Create Validation DataLoader
    val_ds = SequenceDataset(
        dataset_name="include",
        split_fold=fold,
        split_type="val",
        max_seq_len=60,
    )

    def collate_fn(batch):
        return pad_sequence_collate(batch, max_seq_len=60)

    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=32, shuffle=False, collate_fn=collate_fn
    )

    # Map video path stem to category from metadata_df
    stem_to_category = dict(zip(metadata_df["stem"], metadata_df["category"]))
    stem_to_signer   = dict(zip(metadata_df["stem"], metadata_df["signer_id"]))

    all_preds: List[int] = []
    all_targets: List[int] = []
    all_top5: List[List[int]] = []
    sample_info: List[Dict[str, Any]] = []

    # 4. Evaluation Loop
    with torch.no_grad():
        sample_idx = 0
        for features, labels, lengths in val_loader:
            features = features.to(device)
            labels_dev = labels.to(device)
            lengths  = lengths.to(device)

            logits = model(features, lengths)
            probs  = torch.softmax(logits, dim=1)

            top1 = torch.argmax(probs, dim=1).cpu().numpy()
            top5 = torch.topk(probs, k=min(5, num_classes), dim=1).indices.cpu().numpy()

            all_preds.extend(top1.tolist())
            all_targets.extend(labels.numpy().tolist())
            all_top5.extend(top5.tolist())

            for i in range(len(labels)):
                npy_path, _ = val_ds._samples[sample_idx + i]
                stem = npy_path.stem
                cat  = stem_to_category.get(stem, "Unknown")
                signer = stem_to_signer.get(stem, f"Fold{fold}")

                sample_info.append({
                    "stem": stem,
                    "target_idx": labels[i].item(),
                    "pred_idx": top1[i],
                    "target_cls": val_ds.idx_to_label[labels[i].item()],
                    "pred_cls": val_ds.idx_to_label[top1[i]],
                    "is_correct": bool(labels[i].item() == top1[i]),
                    "category": cat,
                    "signer_id": signer,
                })

            sample_idx += len(labels)

    targets_arr = np.array(all_targets)
    preds_arr   = np.array(all_preds)

    # 5. Calculate Metrics
    top1_acc = float((targets_arr == preds_arr).mean())
    top5_acc = float(np.mean([t in top5 for t, top5 in zip(all_targets, all_top5)]))

    # Per-Class Accuracy
    class_correct = defaultdict(int)
    class_total   = defaultdict(int)
    confusion_pairs = defaultdict(int)

    for info in sample_info:
        tgt = info["target_cls"]
        prd = info["pred_cls"]
        class_total[tgt] += 1
        if info["is_correct"]:
            class_correct[tgt] += 1
        else:
            confusion_pairs[(tgt, prd)] += 1

    class_acc = {
        cls: (class_correct[cls] / class_total[cls]) if class_total[cls] > 0 else 0.0
        for cls in val_ds.label_to_idx.keys()
        if class_total[cls] > 0
    }

    # Category Accuracy
    cat_correct = defaultdict(int)
    cat_total   = defaultdict(int)
    for info in sample_info:
        cat = info["category"]
        cat_total[cat] += 1
        if info["is_correct"]:
            cat_correct[cat] += 1

    cat_acc = {
        cat: (cat_correct[cat] / cat_total[cat]) if cat_total[cat] > 0 else 0.0
        for cat in cat_total
    }

    # Top-10 Most Confused Pairs
    top_confused = sorted(confusion_pairs.items(), key=lambda x: -x[1])[:10]

    return {
        "fold": fold,
        "num_val_samples": len(val_ds),
        "top1_acc": top1_acc,
        "top5_acc": top5_acc,
        "class_acc": class_acc,
        "class_total": dict(class_total),
        "category_acc": cat_acc,
        "category_total": dict(cat_total),
        "top_confused": top_confused,
        "sample_info": sample_info,
    }


def print_fold_report(res: Dict[str, Any], signer_id: str) -> None:
    """Print comprehensive report for a fold evaluation."""
    fold = res["fold"]
    top1 = res["top1_acc"] * 100
    top5 = res["top5_acc"] * 100

    print()
    print("=" * 68)
    print(f"  EVALUATION REPORT -- FOLD {fold} (Holdout Signer: {signer_id})")
    print("=" * 68)
    print(f"  Validation Samples      : {res['num_val_samples']}")
    print(f"  Top-1 Accuracy          : {top1:.2f}%")
    print(f"  Top-5 Accuracy          : {top5:.2f}%")
    print("-" * 68)

    # Category Breakdown
    print("\n  CATEGORY ACCURACY BREAKDOWN:")
    print(f"    {'Category':<22} {'Accuracy':<12} {'Correct/Total':<14}")
    print("    " + "-" * 48)
    sorted_cats = sorted(res["category_acc"].items(), key=lambda x: x[1])
    for cat, acc in sorted_cats:
        corr = int(round(acc * res["category_total"][cat]))
        tot  = res["category_total"][cat]
        print(f"    {cat:<22} : {acc * 100:>6.2f}%       ({corr:>3}/{tot:>3})")

    # Lowest Performing Classes
    print("\n  WEAKEST CLASSES (0% Accuracy Classes):")
    zero_acc_classes = [cls for cls, acc in res["class_acc"].items() if acc == 0.0]
    print(f"    Total classes with 0% accuracy: {len(zero_acc_classes)} / {len(res['class_acc'])}")
    print("    Sample 10 weakest classes:")
    for cls in sorted(zero_acc_classes)[:10]:
        tot = res["class_total"][cls]
        print(f"      - {cls:<25} (0/{tot} correct)")

    # Top Confused Pairs
    print("\n  TOP 10 MISCLASSIFIED SIGN PAIRS (True -> Predicted):")
    for (tgt, prd), cnt in res["top_confused"]:
        print(f"    {tgt:<25} ->  {prd:<25} ({cnt} times)")

    print()
    print("=" * 68)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate LSTM models on Folds 0 & 2.")
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 2], help="Folds to evaluate (default: 0 2)")
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    # Load metadata CSV to map stems to category/signer
    meta_path = _HERE / "dataset" / "include_metadata.csv"
    if not meta_path.exists():
        print(f"[ERROR] Missing metadata CSV at: {meta_path}")
        return 1
    metadata_df = pd.read_csv(meta_path)
    metadata_df["stem"] = metadata_df["video_path"].apply(lambda p: Path(p).stem)

    signer_map = {0: "S01", 2: "S03"}

    for fold in args.folds:
        ckpt_path = _HERE / "checkpoints" / f"best_model_fold{fold}.pt"
        if not ckpt_path.exists():
            print(f"[WARNING] Checkpoint not found: {ckpt_path}. Skipping Fold {fold}.")
            continue

        res = evaluate_fold(fold, ckpt_path, device, metadata_df)
        signer_id = signer_map.get(fold, f"Fold_{fold}")
        print_fold_report(res, signer_id)

    return 0


if __name__ == "__main__":
    sys.exit(main())
