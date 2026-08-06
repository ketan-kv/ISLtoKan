import json
import statistics
from pathlib import Path
from collections import Counter

# 1. Analyze Training Data Class Distribution for Fold 0
splits_path = Path("video_model/dataset/splits.json")
with open(splits_path) as f:
    splits = json.load(f)

# Get the train video paths for Fold 0
train_paths = splits["folds"][0]["train_video_paths"]

# Extract class names from paths (format: "include/Adjective/Loud/12345.mp4" -> "Loud")
train_classes = [Path(p).parent.name for p in train_paths]

class_counts = Counter(train_classes)
all_counts = list(class_counts.values())

mean_count = statistics.mean(all_counts)
median_count = statistics.median(all_counts)
artist_count = class_counts.get("Artist", 0)

print("=== Class Distribution in Training Data (Fold 0) ===")
print(f"Total Classes: {len(class_counts)}")
print(f"Mean samples per class: {mean_count:.2f}")
print(f"Median samples per class: {median_count:.2f}")
print(f"'Artist' class samples: {artist_count}")
print(f"Is 'Artist' > mean? {artist_count > mean_count}")
print()

# Top 5 most frequent classes in training
print("Top 5 most frequent classes in training:")
for cls, count in class_counts.most_common(5):
    print(f"  {cls}: {count}")

print("\nBottom 5 least frequent classes in training:")
for cls, count in class_counts.most_common()[:-6:-1]:
    print(f"  {cls}: {count}")
