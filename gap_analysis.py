import numpy as np
from pathlib import Path

npy_dir = Path('video_model/preprocessing/processed/include')

def analyze_gaps(arr, max_gap):
    # arr is (T, D)
    is_zero = np.all(arr == 0, axis=1)
    
    # find contiguous segments of True
    diff = np.diff(is_zero.astype(int))
    starts = np.where(diff == 1)[0] + 1
    if is_zero[0]:
        starts = np.insert(starts, 0, 0)
    ends = np.where(diff == -1)[0] + 1
    if is_zero[-1]:
        ends = np.append(ends, len(is_zero))
        
    gaps = ends - starts
    short_gaps = [g for g in gaps if g <= max_gap]
    long_gaps = [g for g in gaps if g > max_gap]
    return len(short_gaps), sum(short_gaps), len(long_gaps), sum(long_gaps)

stats = {
    'l_short': 0, 'l_short_frames': 0, 'l_long': 0, 'l_long_frames': 0,
    'r_short': 0, 'r_short_frames': 0, 'r_long': 0, 'r_long_frames': 0
}

max_gap = 10
total_videos = 0

for f in npy_dir.rglob('*.npy'):
    total_videos += 1
    arr = np.load(f)
    left = arr[:, 99:162]
    right = arr[:, 162:225]
    
    ls_count, ls_fr, ll_count, ll_fr = analyze_gaps(left, max_gap)
    rs_count, rs_fr, rl_count, rl_fr = analyze_gaps(right, max_gap)
    
    stats['l_short'] += ls_count
    stats['l_short_frames'] += ls_fr
    stats['l_long'] += ll_count
    stats['l_long_frames'] += ll_fr
    
    stats['r_short'] += rs_count
    stats['r_short_frames'] += rs_fr
    stats['r_long'] += rl_count
    stats['r_long_frames'] += rl_fr

print(f'Analyzed {total_videos} videos.')
print(f'Left Hand:')
print(f'  Short gaps (<= {max_gap} frames): {stats["l_short"]} occurrences, {stats["l_short_frames"]} total frames')
print(f'  Long gaps  (> {max_gap} frames): {stats["l_long"]} occurrences, {stats["l_long_frames"]} total frames')
print(f'Right Hand:')
print(f'  Short gaps (<= {max_gap} frames): {stats["r_short"]} occurrences, {stats["r_short_frames"]} total frames')
print(f'  Long gaps  (> {max_gap} frames): {stats["r_long"]} occurrences, {stats["r_long_frames"]} total frames')
