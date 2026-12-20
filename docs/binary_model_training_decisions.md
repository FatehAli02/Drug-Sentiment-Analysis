# Binary Model Training Decisions — Phase 4, Step 2

## Scope and protocol

This step trained four scikit-learn classifier-family implementations with the approved binary Mapping A and the two feasible feature configurations (`k=5,000` and `k=6,000`). It used the training matrices and binary training labels produced by Step 1 in `notebooks/04_binary_classification.ipynb`. Each model's `.fit` received only `X_train_selected` for its k and `y_train`. No test matrix or test label was used for fitting, model choice, or tuning. This step performed no prediction, test evaluation, metric calculation, resampling, or hyperparameter search.

The five original labels remain unchanged in the raw TSV data and in the notebook's raw-label series. Binary targets are separate derived values: Effective = 0, Ineffective = 1. Training has 3,107 records (2,860/247); testing has 1,036 (954/82). The selected matrices have widths 5,000 and 6,000 respectively.

## Baseline configurations

The paper discusses Naive Bayes, Random Forest, SVC, and MLP but does not fully specify library classes or their hyperparameters. These are transparent project baseline assumptions, not claimed author settings.

| Family / implementation | Configuration used | Rationale |
|---|---|---|
| Multinomial Naive Bayes — `MultinomialNB` | `alpha=1.0` | Standard additive smoothing baseline for nonnegative count features. |
| Random Forest — `RandomForestClassifier` | `n_estimators=200`, `max_features="sqrt"`, `random_state=42`, `n_jobs=1`; remaining settings are scikit-learn defaults. | A moderate ensemble size and reproducible randomized tree construction. Serial execution avoids the observed Windows worker-process permission issue. |
| Support Vector Classifier — `SVC` | `kernel="rbf"`, `C=1.0`, `gamma="scale"`, `random_state=42`; `probability=False` (default). | Standard RBF SVC baseline with default-scale gamma and no probability calibration. The paper does not report the kernel or these values. `random_state` has no effect with probability calibration disabled. |
| Multi-layer Perceptron — `MLPClassifier` | `hidden_layer_sizes=(100,)`, `activation="relu"`, `solver="adam"`, `alpha=0.0001`, `max_iter=200`, `early_stopping=True`, `validation_fraction=0.1`, `n_iter_no_change=10`, `random_state=42`; remaining settings are scikit-learn defaults. | A compact one-hidden-layer neural baseline with a reproducible internal training-only early-stopping split. It is not represented as the paper's architecture. |

No class weights, oversampling, undersampling, or other balancing were applied. Random state 42 is set for Random Forest and MLP; SVC receives 42, though it is unused for this no-probability configuration. MultinomialNB has no random component.

## Execution results

Executed with Anaconda base, Python 3.14.6, scikit-learn 1.9.0, and joblib 1.5.3. Wall-clock `fit` times measured with `time.perf_counter()` in this run:

| Classifier | Features | Status | Training time (s) | Warnings |
|---|---:|---|---:|---|
| MultinomialNB | 5,000 | Trained | 0.007503 | None |
| MultinomialNB | 6,000 | Trained | 0.007477 | None |
| Random Forest | 5,000 | Trained | 8.716027 | None |
| Random Forest | 6,000 | Trained | 9.747083 | None |
| SVC (RBF) | 5,000 | Trained | 1.960612 | None |
| SVC (RBF) | 6,000 | Trained | 1.821814 | None |
| MLP | 5,000 | Trained | 16.928925 | None |
| MLP | 6,000 | Trained | 29.783144 | None |

An initial run with Random Forest `n_jobs=-1` failed with `PermissionError: [WinError 5] Access is denied` while joblib attempted to create Windows worker-process IPC. The fit did not complete and no model was saved in that attempt. The final configuration uses `n_jobs=1`; all eight runs then completed. Warnings were captured and recorded; none were emitted, including no MLP convergence warning. Timings depend on the local machine and are not paper-reported results.

## Saved models and validation

Each fitted estimator was persisted using joblib and loaded back for validation:

- `models/binary_classifiers/multinomial_nb_5000.joblib`
- `models/binary_classifiers/multinomial_nb_6000.joblib`
- `models/binary_classifiers/random_forest_5000.joblib`
- `models/binary_classifiers/random_forest_6000.joblib`
- `models/binary_classifiers/svc_5000.joblib`
- `models/binary_classifiers/svc_6000.joblib`
- `models/binary_classifiers/mlp_5000.joblib`
- `models/binary_classifiers/mlp_6000.joblib`

All eight files exist, load successfully, expose classes `[0, 1]`, and have `n_features_in_` equal to their corresponding selected width. The notebook asserts expected split counts, binary labels, training matrix row/width, and original labels before/after training. It does not pass testing inputs to `.fit`.

## Reproducibility limitations

The paper does not identify complete hyperparameters, preprocessing implementation, vectorizer settings, feature ranking implementation, or random seeds. These baseline choices therefore cannot establish exact reproduction. Step 1's approved text processing and feature selection assumptions remain in force; binary chi-square rankings are those saved by Step 1 and were not recalculated here. Training times are environment-specific. No model result or performance claim is made in this training-only step.
