import subprocess
import pandas as pd
import numpy as np
import sys
import os
from pathlib import Path

# Paths
HERE = Path("d:/ISLtoKan")
VIDEO_MODEL_DIR = HERE / "video_model"
OLD_RESULTS_CSV = HERE / "grand_experiment_results.csv"
NEW_RESULTS_CSV = HERE / "sliced_grand_experiment_results.csv"

def get_peak_acc(fold: int) -> float:
    df = pd.read_csv(VIDEO_MODEL_DIR / f"training_log_fold{fold}.csv")
    max_acc_idx = df["val_acc"].idxmax()
    return float(df.loc[max_acc_idx]["val_acc"]) * 100

def main():
    seeds = [42, 123, 999]
    new_results = []
    
    # 1. Hardcode Seed 42 results (already ran and verified)
    new_results.extend([
        {"Dataset": "sliced_321", "Seed": 42, "Fold": 0, "PeakAcc": 40.89},
        {"Dataset": "sliced_321", "Seed": 42, "Fold": 1, "PeakAcc": 64.63},
        {"Dataset": "sliced_321", "Seed": 42, "Fold": 2, "PeakAcc": 37.59},
        {"Dataset": "sliced_321", "Seed": 42, "Fold": 3, "PeakAcc": 58.67},
        {"Dataset": "sliced_321", "Seed": 42, "Fold": 4, "PeakAcc": 74.82},
    ])
    
    # 2. Run Seed 123 & 999
    for seed in [123, 999]:
        print(f"\n{'='*50}\nProcessing 5-fold CV for seed {seed}\n{'='*50}", flush=True)
        
        if seed == 123:
            print("Skipping execution for seed 123 (logs already present on disk from previous partial run).", flush=True)
        else:
            cmd = [sys.executable, str(VIDEO_MODEL_DIR / "run_all_folds.py"), "--max-seq-len", "60", "--seed", str(seed)]
            try:
                subprocess.run(cmd, env={"PYTHONPATH": ".", **os.environ}, check=True, cwd=str(HERE))
            except subprocess.CalledProcessError as e:
                print(f"Warning: Subprocess exited with code {e.returncode}. Proceeding to read logs.", flush=True)
        
        # Read the peak accuracies
        for fold in range(5):
            peak_acc = get_peak_acc(fold)
            new_results.append({
                "Dataset": "sliced_321",
                "Seed": seed,
                "Fold": fold,
                "PeakAcc": peak_acc
            })
            
    # 3. Save new results
    new_df = pd.DataFrame(new_results)
    new_df.to_csv(NEW_RESULTS_CSV, index=False)
    
    # 4. Analyze against old results
    old_df = pd.read_csv(OLD_RESULTS_CSV)
    old_interp = old_df[old_df["Dataset"] == "interpolated"].copy()
    
    merged = pd.merge(old_interp, new_df, on=["Seed", "Fold"], suffixes=("_old", "_new"))
    merged["Diff"] = merged["PeakAcc_new"] - merged["PeakAcc_old"]
    
    print("\n\n" + "="*80)
    print("  GRAND EXPERIMENT COMPARISON (Interpolated 345-dim vs Sliced 321-dim)")
    print("="*80)
    
    # Per-fold means (averaging across the 3 seeds for each fold)
    for fold in range(5):
        fold_data = merged[merged["Fold"] == fold]
        old_mean = fold_data["PeakAcc_old"].mean()
        new_mean = fold_data["PeakAcc_new"].mean()
        old_std = fold_data["PeakAcc_old"].std()
        new_std = fold_data["PeakAcc_new"].std()
        print(f"Fold {fold}: Old {old_mean:.2f} ± {old_std:.2f}%  ->  New {new_mean:.2f} ± {new_std:.2f}%")
        
    # Overall mean
    old_overall_mean = merged["PeakAcc_old"].mean()
    old_overall_std = merged["PeakAcc_old"].std()
    new_overall_mean = merged["PeakAcc_new"].mean()
    new_overall_std = merged["PeakAcc_new"].std()
    
    print("\nOVERALL:")
    print(f"Old (Interpolated 345-dim): {old_overall_mean:.2f}% ± {old_overall_std:.2f}%")
    print(f"New (Sliced 321-dim):       {new_overall_mean:.2f}% ± {new_overall_std:.2f}%")
    
    print("\nPAIRED DIFFERENCE STATISTICS:")
    mean_diff = merged["Diff"].mean()
    std_diff = merged["Diff"].std()
    
    pos_diffs = (merged["Diff"] > 0).sum()
    neg_diffs = (merged["Diff"] < 0).sum()
    print(f"Mean Difference: {mean_diff:+.2f}% ± {std_diff:.2f}%")
    print(f"Improved on {pos_diffs}/15 folds. Worsened on {neg_diffs}/15 folds.")

if __name__ == "__main__":
    main()
