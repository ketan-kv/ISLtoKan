"""Run Fold 0 with 3 different seeds to estimate natural variance."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(".").resolve()))

from video_model.train_lstm import run_training

seeds = [42, 123, 999]

for seed in seeds:
    out_dir = f"video_model/run_seed_{seed}"
    print(f"\n{'='*64}")
    print(f"  RUNNING FOLD 0 WITH SEED {seed}")
    print(f"{'='*64}\n")
    
    result = run_training(
        smoke_test=False,
        epochs=50,
        batch_size=16,
        lr=1e-3,
        fold=0,
        patience=10,
        augment=True,
        require_cuda=True,
        max_seq_len=60,
        out_dir=out_dir,
        seed=seed,
    )
    
    print(f"\n  SEED {seed} -> Best Val Acc: {result['best_val_acc']*100:.2f}%\n")
