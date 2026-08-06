# Experiment Results Log

This log tracks the configuration and accuracy of every major cross-validation benchmark run on the dataset.

### 1. Initial Sequence Length Benchmark
* **Data Version**: Original (No Interpolation)
* **Augmentation**: OFF
* **Seed**: Unseeded / Default Initialization

| Max Seq Len | Mean Peak CV Accuracy |
| :--- | :--- |
| `120` | 50.59% ± 18.04% |
| `80` | 52.75% |
| `60` | 55.60% |
*(Note: These runs were single-seed only. We later discovered high initialization variance on Fold 0, prompting the multi-seed Grand Experiment).*

### 2. The Grand Experiment (Data Interpolation & Seed Variance)
* **Max Seq Len**: 60
* **Augmentation**: OFF
* **Setup**: 3 separate 5-fold CV runs per dataset using seeds 42, 123, 999 (15 total folds per dataset).

| Data Version | Overall Mean Peak Acc | Std Dev |
| :--- | :--- | :--- |
| **Original** | 52.14% | ± 18.42% |
| **Interpolated** | 54.22% | ± 15.77% |
*(Note: The paired difference test showed Interpolation was systematically beneficial, particularly for heavily occluded signers like S03, where it yielded up to a +11% gain compared to the exact same seed on original data).*

### 3. Augmented Baseline
* **Data Version**: Interpolated
* **Max Seq Len**: 60
* **Augmentation**: ON
* **Seed(s)**: [Pending]

| Mean Peak CV Accuracy | Status |
| :--- | :--- |
| *TBD* | *Pending* |
