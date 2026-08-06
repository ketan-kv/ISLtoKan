import os
import subprocess
import pandas as pd

def run_cmd(cmd):
    print(f"Running: {cmd}")
    try:
        subprocess.run(cmd, shell=True, check=True)
    except subprocess.CalledProcessError as e:
        print(f"Command returned non-zero exit status {e.returncode}. Continuing anyway (ignoring shutdown errors).")

def swap_dirs(dir_a, dir_b):
    temp = dir_a + "_temp_swap"
    os.rename(dir_a, temp)
    os.rename(dir_b, dir_a)
    os.rename(temp, dir_b)

def collect_results(seeds, prefix):
    results = []
    for seed in seeds:
        for fold in range(5):
            csv_path = f"video_model/{prefix}_seed_{seed}/training_log_fold{fold}.csv"
            try:
                df = pd.read_csv(csv_path)
                peak_acc = df['val_acc'].max() * 100
                results.append({"Dataset": prefix, "Seed": seed, "Fold": fold, "PeakAcc": peak_acc})
            except Exception as e:
                print(f"Error reading {csv_path}: {e}")
    return results

def main():
    seeds = [42, 123, 999]
    base_dir = "video_model/preprocessing/processed"
    include_dir = f"{base_dir}/include"
    interp_dir = f"{base_dir}/include_interpolated"
    
    all_results = []
    
    # 1. RUN ORIGINAL
    print("\n========================================================")
    print("  PHASE 1: RUNNING ORIGINAL DATASET (Resuming)")
    print("========================================================")
    for seed in [123, 999]: # 42 is already done!
        out_dir = f"video_model/original_seed_{seed}"
        cmd = f"python video_model/run_all_folds.py --out-dir {out_dir} --max-seq-len 60 --seed {seed}"
        run_cmd(cmd)
        
    orig_results = collect_results(seeds, "original")
    all_results.extend(orig_results)
    
    # 2. SWAP DIRS
    print("\n========================================================")
    print("  SWAPPING DIRS TO INTERPOLATED DATASET")
    print("========================================================")
    swap_dirs(include_dir, interp_dir)
    
    # 3. RUN INTERPOLATED
    print("\n========================================================")
    print("  PHASE 2: RUNNING INTERPOLATED DATASET")
    print("========================================================")
    try:
        for seed in seeds:
            out_dir = f"video_model/interpolated_seed_{seed}"
            cmd = f"python video_model/run_all_folds.py --out-dir {out_dir} --max-seq-len 60 --seed {seed}"
            run_cmd(cmd)
            
        interp_results = collect_results(seeds, "interpolated")
        all_results.extend(interp_results)
    finally:
        # 4. SWAP BACK (Cleanup)
        print("\n========================================================")
        print("  SWAPPING DIRS BACK TO ORIGINAL DATASET")
        print("========================================================")
        swap_dirs(include_dir, interp_dir)
    
    # 5. AGGREGATE RESULTS
    df = pd.DataFrame(all_results)
    df.to_csv("grand_experiment_results.csv", index=False)
    print("\nResults saved to grand_experiment_results.csv")
    
    print("\n=== AGGREGATE SUMMARY ===")
    summary = df.groupby(["Dataset", "Fold"])["PeakAcc"].agg(['mean', 'std']).reset_index()
    print(summary)
    
    overall = df.groupby("Dataset")["PeakAcc"].agg(['mean', 'std']).reset_index()
    print("\n=== OVERALL SUMMARY ===")
    print(overall)

if __name__ == "__main__":
    main()
