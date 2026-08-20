import os
import numpy as np
from pathlib import Path

dir_path = Path("video_model/preprocessing/processed/include")

count_321 = 0
count_345 = 0
other_shapes = []

for file_path in dir_path.rglob("*.npy"):
    try:
        arr = np.load(file_path)
        shape = arr.shape
        if len(shape) == 2:
            if shape[1] == 321:
                count_321 += 1
            elif shape[1] == 345:
                count_345 += 1
                print(f"File with 345-dim: {file_path}")
            else:
                other_shapes.append((file_path, shape))
        else:
            other_shapes.append((file_path, shape))
    except Exception as e:
        print(f"Error loading {file_path}: {e}")

print(f"321-dim count: {count_321}")
print(f"345-dim count: {count_345}")
if other_shapes:
    print("Other shapes:")
    for p, s in other_shapes:
        print(f"  {p}: {s}")
