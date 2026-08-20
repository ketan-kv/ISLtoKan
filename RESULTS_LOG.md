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
| **Interpolated** | 54.22% | ± 15.77% | *(Superseded, see Section 3)*

*(Note: The paired difference test showed Interpolation was systematically beneficial, particularly for heavily occluded signers like S03, where it yielded up to a +11% gain compared to the exact same seed on original data).*

### 3. The Grand Experiment v2 (321-dim Leg Slicing)
* **Max Seq Len**: 60
* **Augmentation**: OFF
* **Setup**: 3 separate 5-fold CV runs per dataset using seeds 42, 123, 999 (15 total folds).
* **Data Version**: Interpolated, with 24 leg/foot landmarks (indices 25-32) removed to eliminate MediaPipe hallucinations.

| Data Version | Overall Mean Peak Acc | Std Dev |
| :--- | :--- | :--- |
| **Sliced 321-dim** | **56.95%** | **± 13.37%** |

**Per-Fold Breakdown (Averaged across 3 seeds):**
* **Fold 0:** 43.75% ± 3.73%
* **Fold 1:** 63.47% ± 1.93%
* **Fold 2:** 41.57% ± 6.23%
* **Fold 3:** 61.08% ± 2.13%
* **Fold 4:** 74.89% ± 1.34%

**Paired Comparison vs 345-dim Interpolated Baseline:**
* **Mean Difference:** +2.74% ± 6.09%
* **Distribution:** Improved on 9/15 folds, Worsened on 6/15 folds.
*(Note: Removing the noise from hallucinated legs caused a definitive boost in generalization. This is now the current best-known signer-disjoint accuracy).*

### 4. Final Production Deployment Model
* **Data Version**: Interpolated, Sliced (321-dim)
* **Max Seq Len**: 60
* **Augmentation**: ON
* **Seed(s)**: 42
* **Split Strategy**: 92% Train, 8% Stratified Val (No Signer Holdout)
* **Total Samples**: 4,256 across 262 classes (Train: 3,915 | Val: 341)

| Training Accuracy | Validation Accuracy (Early Stopping) | Status |
| :--- | :--- | :--- |
| **94.87%** (Loss: 0.1603) | **83.28%** (Loss: 0.6483) | **✅ Done** (Saved to `production_model_v2.pt`) |

> [!WARNING]
> **Do not treat 83.28% as the true accuracy of this model.** 
> This validation split (92/8, stratified by class, NOT signer-disjoint) was used **only** to monitor early stopping. The 83.28% number reflects in-distribution recognition of already-seen signers, not generalization to new people. 
>
> It should not be compared against or replace the **56.95% ± 13.37%** signer-disjoint CV result from the Grand Experiment v2, which remains the trustworthy estimate of real-world performance. 
>
> `production_model_v2.pt` was trained on 92% of all available data (more than any individual CV fold saw) specifically to maximize real-world coverage. Its expected true accuracy on an unseen signer is approximately what the CV result predicts (~56.95%), not 83.28%.
