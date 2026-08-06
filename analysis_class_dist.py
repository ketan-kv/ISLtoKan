import json
import statistics
from pathlib import Path
from collections import Counter

splits_path = Path('video_model/dataset/splits.json')
with open(splits_path) as f:
    splits = json.load(f)

train_paths = splits['folds'][0]['train_video_paths']
train_classes = [Path(p).parent.name for p in train_paths]
class_counts = Counter(train_classes)
all_counts = list(class_counts.values())

mean_count = statistics.mean(all_counts)
median_count = statistics.median(all_counts)
artist_count = class_counts.get('94. Artist', 0)

print('=== Class Distribution in Training Data (Fold 0) ===')
print(f'Total Classes: {len(class_counts)}')
print(f'Mean samples per class: {mean_count:.2f}')
print(f'Median samples per class: {median_count:.2f}')
print(f'94. Artist class samples: {artist_count}')

print('\nTop 5 most frequent classes in training:')
for cls, count in class_counts.most_common(5):
    print(f'  {cls}: {count}')
