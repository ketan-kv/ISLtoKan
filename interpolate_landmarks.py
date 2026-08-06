"""
Interpolate zero-vector gaps (<=10 frames) in preprocessed .npy landmark files.

Operates directly on the existing .npy files under
  video_model/preprocessing/processed/include/

Strategy:
  - For each .npy file (shape: [T, 345]), examine 4 sub-segments independently:
      Pose:       dims 0:99
      Left hand:  dims 99:162
      Right hand: dims 162:225
      Face:       dims 225:345
  - A frame's sub-segment is "missing" if ALL values in that sub-segment are 0.
  - For contiguous runs of missing frames (gaps) of length <= MAX_GAP (10):
      * If valid frames exist on BOTH sides: linear interpolation
      * If only one side exists: forward-fill (or backward-fill for leading gaps)
      * If no valid frames exist at all: leave as zero (entire sequence missing)
  - Gaps > MAX_GAP are left untouched (persistent occlusion).
  
Originals are backed up to:
  video_model/preprocessing/processed/include_backup_originals/

Usage:
  python interpolate_landmarks.py
  python interpolate_landmarks.py --dry-run     # report stats without modifying files
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Feature vector sub-segment boundaries (from holistic_extractor.py)
# ---------------------------------------------------------------------------
SEGMENTS = {
    "pose":       (0,   99),
    "left_hand":  (99,  162),
    "right_hand": (162, 225),
    "face":       (225, 345),
}

MAX_GAP = 10  # Only interpolate gaps <= this many frames


def find_gaps(mask: np.ndarray) -> List[Tuple[int, int]]:
    """Find contiguous runs of True (missing) in a boolean mask.
    
    Returns list of (start, end) tuples where end is exclusive.
    """
    gaps = []
    in_gap = False
    start = 0
    for i, is_missing in enumerate(mask):
        if is_missing and not in_gap:
            start = i
            in_gap = True
        elif not is_missing and in_gap:
            gaps.append((start, i))
            in_gap = False
    if in_gap:
        gaps.append((start, len(mask)))
    return gaps


def interpolate_segment(arr: np.ndarray, col_start: int, col_end: int) -> int:
    """Interpolate zero-vector gaps in a single sub-segment of the array.
    
    Args:
        arr: Full array of shape (T, 345), modified IN-PLACE.
        col_start, col_end: Column range for this sub-segment.
        
    Returns:
        Number of frames that were interpolated.
    """
    T = arr.shape[0]
    sub = arr[:, col_start:col_end]  # view into the array
    
    # A frame is "missing" if the entire sub-segment is zero
    is_missing = np.all(sub == 0, axis=1)
    
    if not np.any(is_missing):
        return 0  # nothing to do
    if np.all(is_missing):
        return 0  # entire segment missing, can't interpolate
    
    gaps = find_gaps(is_missing)
    frames_fixed = 0
    
    for gap_start, gap_end in gaps:
        gap_len = gap_end - gap_start
        if gap_len > MAX_GAP:
            continue  # skip long gaps
        
        # Find nearest valid frame before and after
        has_before = gap_start > 0 and not is_missing[gap_start - 1]
        has_after  = gap_end < T and not is_missing[gap_end]
        
        if has_before and has_after:
            # Linear interpolation between boundary frames
            before_vec = sub[gap_start - 1].copy()
            after_vec  = sub[gap_end].copy()
            for i, frame_idx in enumerate(range(gap_start, gap_end)):
                alpha = (i + 1) / (gap_len + 1)
                sub[frame_idx] = before_vec * (1 - alpha) + after_vec * alpha
            frames_fixed += gap_len
            
        elif has_before:
            # Forward-fill (gap at end of sequence)
            fill_vec = sub[gap_start - 1].copy()
            for frame_idx in range(gap_start, gap_end):
                sub[frame_idx] = fill_vec
            frames_fixed += gap_len
            
        elif has_after:
            # Backward-fill (gap at start of sequence)
            fill_vec = sub[gap_end].copy()
            for frame_idx in range(gap_start, gap_end):
                sub[frame_idx] = fill_vec
            frames_fixed += gap_len
    
    return frames_fixed


def process_file(npy_path: Path, dry_run: bool = False) -> dict:
    """Process a single .npy file. Returns stats dict."""
    arr = np.load(str(npy_path))
    
    stats = {"path": str(npy_path), "frames": arr.shape[0], "fixed": {}}
    
    if not dry_run:
        arr = arr.copy()  # work on a copy to avoid partial writes on error
    
    total_fixed = 0
    for seg_name, (col_start, col_end) in SEGMENTS.items():
        if dry_run:
            # Count fixable frames without modifying
            sub = arr[:, col_start:col_end]
            is_missing = np.all(sub == 0, axis=1)
            gaps = find_gaps(is_missing)
            fixable = sum(
                gap_end - gap_start
                for gap_start, gap_end in gaps
                if (gap_end - gap_start) <= MAX_GAP
                   and not np.all(is_missing)
            )
            stats["fixed"][seg_name] = fixable
            total_fixed += fixable
        else:
            fixed = interpolate_segment(arr, col_start, col_end)
            stats["fixed"][seg_name] = fixed
            total_fixed += fixed
    
    stats["total_fixed"] = total_fixed
    
    if not dry_run and total_fixed > 0:
        np.save(str(npy_path), arr)
    
    return stats


def main():
    parser = argparse.ArgumentParser(description="Interpolate zero-vector gaps in .npy landmark files.")
    parser.add_argument("--dry-run", action="store_true", help="Report stats without modifying files.")
    parser.add_argument("--no-backup", action="store_true", help="Skip creating backup (if backup already exists).")
    args = parser.parse_args()
    
    src_dir = Path("video_model/preprocessing/processed/include")
    backup_dir = Path("video_model/preprocessing/processed/include_backup_originals")
    
    if not src_dir.exists():
        print(f"[ERROR] Source directory not found: {src_dir}")
        return 1
    
    # Backup originals
    if not args.dry_run and not args.no_backup:
        if backup_dir.exists():
            print(f"[INFO] Backup already exists at {backup_dir}, skipping backup step.")
        else:
            print(f"[INFO] Backing up originals to {backup_dir} ...")
            t0 = time.time()
            shutil.copytree(str(src_dir), str(backup_dir))
            print(f"[OK]  Backup completed in {time.time() - t0:.1f}s")
    
    # Collect all .npy files
    npy_files = sorted(src_dir.rglob("*.npy"))
    print(f"\n[INFO] Found {len(npy_files)} .npy files to process.")
    
    t_start = time.time()
    
    total_files_modified = 0
    total_frames_fixed = 0
    segment_totals = {seg: 0 for seg in SEGMENTS}
    
    for i, npy_path in enumerate(npy_files):
        stats = process_file(npy_path, dry_run=args.dry_run)
        
        if stats["total_fixed"] > 0:
            total_files_modified += 1
            total_frames_fixed += stats["total_fixed"]
            for seg in SEGMENTS:
                segment_totals[seg] += stats["fixed"].get(seg, 0)
        
        if (i + 1) % 500 == 0 or (i + 1) == len(npy_files):
            elapsed = time.time() - t_start
            print(f"  Processed {i+1}/{len(npy_files)} files ({elapsed:.1f}s)")
    
    elapsed_total = time.time() - t_start
    
    action = "would fix (DRY RUN)" if args.dry_run else "fixed"
    print(f"\n{'=' * 64}")
    print(f"  INTERPOLATION {'DRY-RUN ' if args.dry_run else ''}SUMMARY")
    print(f"{'=' * 64}")
    print(f"  Total .npy files scanned   : {len(npy_files)}")
    print(f"  Files {action}             : {total_files_modified}")
    print(f"  Total frames {action}      : {total_frames_fixed}")
    print(f"  Per-segment breakdown:")
    for seg, count in segment_totals.items():
        print(f"    {seg:<12}: {count:>6} frames")
    print(f"  Processing time            : {elapsed_total:.1f}s")
    print(f"{'=' * 64}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
