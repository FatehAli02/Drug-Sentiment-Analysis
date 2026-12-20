# Phase 5 Step 1 — Multiclass Linear SVC Decisions

## Scope and target

This step prepares and trains the five-class experiment using the original UCI-provided train and test TSV splits. It uses `benefitsReview` and the shared `preprocess_review` implementation from `src/text_preprocessing.py`. The original effectiveness strings and raw reviews remain unchanged; integer IDs are derived separately in the documented order:

| ID | Original effectiveness label | Training rows | Testing rows |
|---:|---|---:|---:|
| 0 | Highly Effective | 1,330 | 411 |
| 1 | Considerably Effective | 928 | 310 |
| 2 | Moderately Effective | 415 | 157 |
| 3 | Marginally Effective | 187 | 76 |
| 4 | Ineffective | 247 | 82 |

All count assertions passed (3,107 training and 1,036 testing). Phase 4 Mapping A is not applied. Both splits retain their original row order.

## Text preprocessing and limitations

Both splits use the existing Phase 2 function; missing review values become empty strings only for processing. The raw review columns and labels are preserved. Phase 2 uses NLTK TweetTokenizer and custom POS-guided English morphological normalization. This is a documented project deviation from the paper's broadly described but incompletely specified lemmatization procedure; it is not WordNet lemmatization. No new or alternate preprocessing rules were introduced here.

## Vectorization and five-class feature selection

The same Phase 3 CountVectorizer configuration is used: word unigram counts; `tokenizer=str.split`, `preprocessor=None`, `token_pattern=None`, `lowercase=False`, `stop_words=None`, `binary=False`, `min_df=1`, `max_df=1.0`, `max_features=None`, `strip_accents=None`, and `dtype=np.int64`. The vocabulary is fitted only on training text. Test text is transformed with that fitted vocabulary.

The actual training vocabulary has **6,782 features**. Training and testing matrices are 3,107 × 6,782 (86,717 nonzeros) and 1,036 × 6,782 (27,790 nonzeros), respectively. `sklearn.feature_selection.chi2` and `SelectKBest` use the five-class training labels only. Phase 4's binary-specific feature ranking is not used.

| Requested k | Outcome | Training shape | Testing shape |
|---:|---|---|---|
| 5,000 | Selected | 3,107 × 5,000 | 1,036 × 5,000 |
| 6,000 | Selected | 3,107 × 6,000 | 1,036 × 6,000 |
| 7,000 | Unavailable; exceeds vocabulary | — | — |
| 8,000 | Unavailable; exceeds vocabulary | — | — |
| 9,000 | Unavailable; exceeds vocabulary | — | — |

Unavailable feature counts were not forced. The chi-square feature CSV records selected names, ranks, scores, and p-values for the two feasible counts.

## Linear SVC baseline

One `sklearn.svm.LinearSVC` was fitted for each feasible feature configuration. Settings:

- `C=1.0`
- `penalty="l2"`
- `loss="squared_hinge"`
- `dual=True`
- `tol=1e-4`
- `max_iter=5000`
- `random_state=42`
- `class_weight=None`
- `fit_intercept=True`
- Scikit-learn's default one-vs-rest multiclass strategy

This is a reasonable reproducible baseline, not a confirmed author configuration. The paper identifies Linear SVC for the multiclass experiment but does not provide these complete implementation settings. There was no hyperparameter tuning or class balancing.

## Actual training and persistence results

Executed using Anaconda base, Python 3.14.6, scikit-learn 1.9.0, and joblib 1.5.3.

| Model | Features | Training time | Status | Warnings |
|---|---:|---:|---|---|
| Linear SVC | 5,000 | 2.642 s | Trained | None |
| Linear SVC | 6,000 | 2.783 s | Trained | None |

Warning capture was enabled and warnings were printed if present; neither run emitted a warning. Models are saved as:

- `models/multiclass/linear_svc_5000.joblib`
- `models/multiclass/linear_svc_6000.joblib`

Both files load successfully. Their `n_features_in_` values match k and their `classes_` are `[0, 1, 2, 3, 4]`. Training inputs were only the corresponding selected training matrix and encoded five-class training labels. The testing matrix was transformed and checked for shape/alignment but was not passed to model fitting. No predictions or test metrics were produced.

## Output artifacts and reproducibility boundaries

- `results/metrics/multiclass_feature_selection_summary.csv`
- `results/metrics/multiclass_selected_features_chi2.csv`
- `models/multiclass/linear_svc_5000.joblib`
- `models/multiclass/linear_svc_6000.joblib`

The paper's CountVectorizer settings, complete preprocessing implementation, and Linear SVC hyperparameters remain unspecified. Those implementation details can affect feature rankings and later results; this notebook records the choices and does not claim an exact reproduction. Test evaluation is reserved for a separately authorized step.

## Phase 5 Step 2 — Test evaluation

The fitted CountVectorizer and SelectKBest objects were not persisted. Evaluation reconstructed them by executing only the notebook's original data loading, shared preprocessing, training-only vectorizer, five-class chi-square, and selector cells. The reconstructed selected feature sets were checked against the Step 1 saved ranking CSV. The two existing joblib estimators were loaded; neither estimator's `.fit` method was called. No test data participated in vectorizer or selector fitting, training, or tuning.

Class order for all reports and confusion matrices is `[0, 1, 2, 3, 4]`, corresponding to Highly Effective, Considerably Effective, Moderately Effective, Marginally Effective, and Ineffective. Per-class supports were 411, 310, 157, 76, and 82, totaling 1,036.

| Features | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted precision | Weighted recall | Weighted F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5,000 | 0.434363 | 0.384178 | 0.364458 | 0.369441 | 0.415621 | 0.434363 | 0.420880 |
| 6,000 | 0.434363 | 0.385706 | 0.365885 | 0.371677 | 0.418562 | 0.434363 | 0.423558 |

Per-class precision, recall, F1, and support:

| Class ID / label | Precision 5,000 | Recall 5,000 | F1 5,000 | Support | Precision 6,000 | Recall 6,000 | F1 6,000 | Support |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 Highly Effective | 0.511952 | 0.625304 | 0.562979 | 411 | 0.517745 | 0.603406 | 0.557303 | 411 |
| 1 Considerably Effective | 0.361775 | 0.341935 | 0.351575 | 310 | 0.367412 | 0.370968 | 0.369181 | 310 |
| 2 Moderately Effective | 0.313559 | 0.235669 | 0.269091 | 157 | 0.303279 | 0.235669 | 0.265233 | 157 |
| 3 Marginally Effective | 0.227273 | 0.131579 | 0.166667 | 76 | 0.227273 | 0.131579 | 0.166667 | 76 |
| 4 Ineffective | 0.506329 | 0.487805 | 0.496894 | 82 | 0.512821 | 0.487805 | 0.500000 | 82 |

Confusion matrices use true rows and predicted columns in the stated class order:

**5,000 features**

```text
[[257, 105, 29,  7, 13],
 [153, 106, 33, 11,  7],
 [ 54,  51, 37, 10,  5],
 [ 20,  20, 12, 10, 14],
 [ 18,  11,  7,  6, 40]]
```

**6,000 features**

```text
[[248, 109, 33,  8, 13],
 [143, 115, 35, 10,  7],
 [ 50,  55, 37, 11,  4],
 [ 19,  22, 11, 10, 14],
 [ 19,  12,  6,  5, 40]]
```

Both confusion matrices and prediction vectors total 1,036 records. All metrics were finite; predictions were present and limited to IDs 0–4. Original test label strings and row order remained unchanged. No ROC/AUC results or paper comparison were produced in this step.

Evaluation artifacts:

- `results/metrics/multiclass_evaluation_summary.csv`
- `results/metrics/multiclass_classification_report_5000.csv`
- `results/metrics/multiclass_classification_report_6000.csv`
- `results/metrics/multiclass_predictions_5000.csv`
- `results/metrics/multiclass_predictions_6000.csv`
- `results/figures/multiclass_confusion_matrix_5000.png`
- `results/figures/multiclass_confusion_matrix_6000.png`

## Phase 5 Step 3 — One-vs-rest ROC/AUC

The feature pipeline was reconstructed with the same training-only vectorizer and five-class chi-square selector cells as Step 2. The selected feature sets were checked against the saved Step 1 rankings, and their widths were checked against the loaded models' `n_features_in_` (5,000 and 6,000). Both original estimators were loaded from joblib; no estimator `.fit` call, tuning, or probability calibration was performed.

The test labels were binarized in class order `[0, 1, 2, 3, 4]`. For each class, `roc_curve` and `auc` used that class's one-vs-rest binary labels and the corresponding column of `LinearSVC.decision_function` output. Decision values are signed classifier margins, **not probabilities**. The score matrices were `(1,036, 5)`.

- **Per-class AUC:** area under each one-vs-rest curve.
- **Micro AUC:** one-vs-rest labels and decision scores flattened across all five classes before `roc_curve`/`auc`.
- **Macro AUC:** area under the macro ROC formed by interpolating each class TPR on the union of the class FPR points and averaging TPRs.
- **Weighted AUC:** support-weighted mean of the five per-class AUCs, using test class support. This is calculated explicitly because the estimator provides margins rather than multiclass probabilities.

| Features | Micro AUC | Macro AUC | Weighted AUC |
|---:|---:|---:|---:|
| 5,000 | 0.716555 | 0.668576 | 0.637655 |
| 6,000 | 0.718271 | 0.669672 | 0.639927 |

| Class ID / label | Support | AUC (5,000) | AUC (6,000) |
|---|---:|---:|---:|
| 0 Highly Effective | 411 | 0.676529 | 0.679371 |
| 1 Considerably Effective | 310 | 0.535504 | 0.540685 |
| 2 Moderately Effective | 157 | 0.615200 | 0.612396 |
| 3 Marginally Effective | 76 | 0.679160 | 0.679078 |
| 4 Ineffective | 82 | 0.833512 | 0.833832 |

All ten per-class AUCs and all six aggregate AUCs were finite and within `[0, 1]`. Every one-vs-rest target had positive and negative samples, and supports totaled 1,036 for each model. The figures show all five class curves, micro and macro curves, a random-classifier diagonal, and AUC values in the legends. No comparison to paper-reported AUCs was made in this step.

Step 3 artifacts:

- `results/metrics/multiclass_roc_auc_summary.csv`
- `results/metrics/multiclass_roc_auc_per_class.csv`
- `results/figures/multiclass_roc_curve_5000.png`
- `results/figures/multiclass_roc_curve_6000.png`

Limitations: these values depend on the project-approved custom morphology, CountVectorizer assumptions, chi-square selection, and LinearSVC settings. LinearSVC margins are not calibrated probabilities; ROC/AUC assesses ranking behavior and does not turn those margins into probability estimates.
