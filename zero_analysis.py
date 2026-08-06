import numpy as np
from pathlib import Path
import json

npy_dir = Path('video_model/preprocessing/processed/include')
splits_path = Path('video_model/dataset/splits.json')

with open(splits_path) as f:
    splits = json.load(f)

# Fold 0 is S01. Get S01 paths
s01_paths = set()
for p in splits['folds'][0]['val_video_paths']:
    s01_paths.add(Path(p).stem)

stats = {
    'artist': {'total': 0, 'zero_l': 0, 'zero_r': 0, 'zero_b': 0},
    's01': {'total': 0, 'zero_l': 0, 'zero_r': 0, 'zero_b': 0},
    'other': {'total': 0, 'zero_l': 0, 'zero_r': 0, 'zero_b': 0}
}

for f in npy_dir.rglob('*.npy'):
    arr = np.load(f)
    frames = arr.shape[0]
    
    left = arr[:, 99:162]
    right = arr[:, 162:225]
    
    z_l = np.sum(np.all(left == 0, axis=1))
    z_r = np.sum(np.all(right == 0, axis=1))
    z_b = np.sum(np.all(left == 0, axis=1) & np.all(right == 0, axis=1))
    
    is_artist = (f.parent.name.lower() == 'artist')
    is_s01 = f.stem in s01_paths
    
    if is_artist:
        k = 'artist'
    elif is_s01:
        k = 's01'
    else:
        k = 'other'
        
    stats[k]['total'] += frames
    stats[k]['zero_l'] += z_l
    stats[k]['zero_r'] += z_r
    stats[k]['zero_b'] += z_b
    
    if is_artist and is_s01:
        stats['s01']['total'] += frames
        stats['s01']['zero_l'] += z_l
        stats['s01']['zero_r'] += z_r
        stats['s01']['zero_b'] += z_b

for k, v in stats.items():
    tot = max(v['total'], 1)
    print(f'[{k.upper()}] Frames: {tot}')
    print(f'  Zero Left Hand : {v["zero_l"]} ({v["zero_l"]/tot*100:.1f}%)')
    print(f'  Zero Right Hand: {v["zero_r"]} ({v["zero_r"]/tot*100:.1f}%)')
    print(f'  Zero Both Hands: {v["zero_b"]} ({v["zero_b"]/tot*100:.1f}%)')
