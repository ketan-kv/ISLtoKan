from pathlib import Path
import numpy as np
import random

backup_dir = Path("video_model/preprocessing/processed/include_backup_originals")
current_dir = Path("video_model/preprocessing/processed/include")

backup_files = list(backup_dir.rglob("*.npy"))
random.seed(42)
sample_files = random.sample(backup_files, min(50, len(backup_files)))

mismatches = 0
for bf in sample_files:
    rel = bf.relative_to(backup_dir)
    cf = current_dir / rel
    if not cf.exists():
        print(f"  MISSING: {rel}")
        mismatches += 1
        continue
    if not np.array_equal(np.load(str(bf)), np.load(str(cf))):
        print(f"  MISMATCH: {rel}")
        mismatches += 1

current_files = list(current_dir.rglob("*.npy"))
print(f"Checked 50 random files: {50 - mismatches}/50 match exactly.")
print(f"Backup file count: {len(backup_files)}")
print(f"Current file count: {len(current_files)}")
print(f"Status: {'ORIGINALS RESTORED' if mismatches == 0 else 'ISSUES FOUND'}")
