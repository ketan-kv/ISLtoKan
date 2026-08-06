import sys
from pathlib import Path
import pandas as pd
import torch
from collections import Counter

# Add _PROJECT to path to import video_model
sys.path.insert(0, str(Path(".").resolve()))

from video_model.evaluate import evaluate_fold

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta_path = Path("video_model/dataset/include_metadata.csv")
    metadata_df = pd.read_csv(meta_path)
    metadata_df['stem'] = metadata_df['filename'].apply(lambda x: Path(x).stem)
    
    ckpt_path = Path("video_model/run_seq_60/checkpoints/best_model_fold0.pt")
    if not ckpt_path.exists():
        print(f"Checkpoint not found: {ckpt_path}")
        return

    print("Running evaluation on Fold 0...")
    # Run evaluation
    res = evaluate_fold(fold=0, ckpt_path=ckpt_path, device=device, metadata_df=metadata_df)
    
    sample_info = res["sample_info"]
    
    # Count true labels vs predicted labels
    true_counts = Counter(info["target_cls"] for info in sample_info)
    pred_counts = Counter(info["pred_cls"] for info in sample_info)
    
    over_predicted = []
    for cls in pred_counts:
        pred_cnt = pred_counts[cls]
        true_cnt = true_counts.get(cls, 0)
        diff = pred_cnt - true_cnt
        if diff > 0:
            over_predicted.append((cls, pred_cnt, true_cnt, diff))
            
    # Sort by the absolute difference
    over_predicted.sort(key=lambda x: x[3], reverse=True)
    
    print("\n=== TOP 20 OVER-PREDICTED CLASSES in Fold 0 (Signer S01) ===")
    print(f"{'Class Name':<30} | {'Pred Count':<10} | {'True Count':<10} | {'Diff':<10}")
    print("-" * 70)
    for cls, p_cnt, t_cnt, diff in over_predicted[:20]:
        print(f"{cls:<30} | {p_cnt:<10} | {t_cnt:<10} | +{diff:<10}")

    artist_pred = pred_counts.get("94. Artist", 0)
    artist_true = true_counts.get("94. Artist", 0)
    print(f"\n'94. Artist' stats: Predicted {artist_pred} times, True count {artist_true}")

if __name__ == "__main__":
    main()
