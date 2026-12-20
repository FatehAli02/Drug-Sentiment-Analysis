# Drug Sentiment Analysis Using Machine Learning Classifiers

## Final Research Reproduction Report

**Course:** AIC354 — Machine Learning Fundamentals  
**Project type:** Research reproduction attempt and experimental validation  
**Research paper:** “Drug Sentiment Analysis using Machine Learning Classifiers”  
**Original authors:** Mohammed Nazim Uddin, Md. Ferdous Bin Hafiz, Sohrab Hossain, and Shah Mohammad Mominul Islam  
**Publication:** _International Journal of Advanced Computer Science and Applications_, Volume 13, Issue 1, 2022  
**DOI:** [10.14569/IJACSA.2022.0130112](https://doi.org/10.14569/IJACSA.2022.0130112)  
**Student:** **************\_\_**************  
**Institution:** ************\_\_\_************

---

## Abstract

This project examined whether review text can be used to classify reported drug effectiveness in the Drug Review Dataset (Druglib.com). It is a reproduction attempt based on the 2022 study by Uddin and colleagues, not a claim of exact replication. The experiments used the original UCI-provided training and testing TSV files, with 3,107 and 1,036 records. The baseline input was the `benefitsReview` field. A shared preprocessing function lowercased and tokenized text, applied punctuation handling, and used custom part-of-speech-guided morphological rules. CountVectorizer word-unigram counts and chi-square feature selection were fitted on training data only. The observed vocabulary contained 6,782 terms, permitting 5,000- and 6,000-feature experiments.

Four binary classifier families were evaluated under a documented project mapping, and LinearSVC was evaluated on all five original categories. Binary accuracy ranged from 0.926641 to 0.943050. The highest accuracy and weighted F1 (0.933559) were obtained by MLP with 5,000 selected features. MLP with 6,000 features produced the highest Ineffective-class F1 (0.522388) and recall (0.426829). Five-class accuracy was 0.434363 for both LinearSVC models; weighted F1 was 0.420880 and 0.423558. Multiclass one-vs-rest ROC AUC for the Ineffective category was 0.833512 and 0.833832, but the Marginally Effective category had F1 0.166667 in both settings.

These results depend on project choices not fully specified in the paper. In particular, the paper does not define the binary aggregation rule, gives inconsistent class counts and support orientation, and omits complete preprocessing, vectorizer, selector, split, and model settings. The custom morphology rules are not WordNet lemmatization. Accordingly, comparisons are descriptive and do not establish exact reproduction or statistical superiority.

## 1. Introduction

Online drug reviews contain patients’ descriptions of perceived treatment benefits, side effects, and experiences. Automatically assigning a drug-effectiveness category could help organize this text for analysis. The task is difficult because reviews vary in length and wording, class frequencies are unequal, and perceived effectiveness in a review is not necessarily a clinical measure.

The selected paper studies drug sentiment/effectiveness classification with machine-learning classifiers and reports both binary and five-class results. This project follows the research-reproduction principle of keeping paper claims, verified dataset facts, and implementation assumptions separate. Where author details are unavailable, the project uses explicit, repeatable baselines and records the resulting limitations.

The scope covers inspection of the original data, text preprocessing, count-based feature extraction, chi-square selection, binary and multiclass experiments, and comparison with the article. It does not establish clinical validity, estimate treatment efficacy, or claim that a classifier should guide care.

## 2. Project objectives

1. Preserve and inspect the original UCI train/test files and their labels.
2. Implement one shared `benefitsReview` preprocessing function.
3. Fit count vectorization and chi-square selection using training data only.
4. Evaluate four binary classifier families under a documented mapping.
5. Evaluate LinearSVC using all five original labels.
6. Compare the saved project metrics with paper-reported values without altering results to force agreement.
7. Document methodological gaps, assumptions, and integrity checks for future reproduction.

## 3. Original research paper overview

Uddin et al. (2022) use Druglib.com reviews from the UCI Drug Review Dataset. The paper discusses tokenization and lemmatization, chi-square feature selection, feature counts from 5,000 to 9,000, and binary classifiers identified as Naive Bayes, Random Forest, SVC, and MLP. It also presents a five-class Linear SVC analysis and class-wise ROC/AUC results. The paper states an 80/20 train/test split.

The paper’s Table V reports binary accuracies by classifier and feature count. Its conclusion separately reports average accuracies of 94.06% for Random Forest, 86.82% for MLP, 88.63% for SVC, and 88.57% for Naive Bayes. Figure 3 (p. 98) displays five class-wise AUC values: 0.56, 0.64, 0.82, 0.65, and 0.59 for classes 0 through 4. It does not provide comparable numeric micro-, macro-, or weighted-AUC values.

Several details required for exact reproduction are missing or internally difficult to reconcile. The text does not define the five-to-two binary mapping; Table VI’s class supports have the opposite orientation to Mapping A under the paper’s stated class meanings. Table II and nearby prose disagree on a category count, and Table II’s marginal/ineffective counts disagree with the source data labels. Table IV’s caption/content and diagonal accuracy are difficult to align with Table V. Full tokenizer, vectorizer, feature-selection, model, hyperparameter, and random-seed settings are not established. These issues are treated as limitations rather than resolved by changing project labels or metrics.

## 4. Dataset description

The project used UCI Machine Learning Repository dataset 461, _Drug Review Dataset (Druglib.com)_, DOI [10.24432/C55G6J](https://doi.org/10.24432/C55G6J). The original train and test files are `data/drugLibTrain_raw.tsv` and `data/drugLibTest_raw.tsv`. They contain 3,107 and 1,036 records respectively, for 4,143 total. The test split was kept in its supplied order; no new split was created. The source dataset files are ignored by Git and are not intended for public repository distribution.

### 4.1 Class distribution

|        ID | Original category      |  Training |   Testing |  Combined |
| --------: | ---------------------- | --------: | --------: | --------: |
|         0 | Highly Effective       |     1,330 |       411 |     1,741 |
|         1 | Considerably Effective |       928 |       310 |     1,238 |
|         2 | Moderately Effective   |       415 |       157 |       572 |
|         3 | Marginally Effective   |       187 |        76 |       263 |
|         4 | Ineffective            |       247 |        82 |       329 |
| **Total** |                        | **3,107** | **1,036** | **4,143** |

The paper’s Table II reports 1,741, 1,238, 572, 329, and 263 for classes 0–4. Its prose reports 529 for class 2 rather than 572. The source TSV labels verify 572 for Moderately Effective, 263 for Marginally Effective, and 329 for Ineffective. Thus the table’s last two values are reversed relative to the source labels, and the prose has a 529/572 discrepancy. Project counts were not altered to match the paper.

### 4.2 Missing review text

`benefitsReview` is missing for 18 training and 5 test records. The preprocessing copy substitutes an empty string for those values. Original rows, original review values, and effectiveness labels remain intact. In the final processed data, 20 training and 5 test records have zero tokens: the missing reviews plus two nonmissing training reviews that yield no tokens after punctuation handling. The small number of empty inputs does not remove records or change target supports.

## 5. Methodology

### 5.1 Text field and preprocessing

The baseline is `benefitsReview`, the field demonstrated in the article. Raw review text is retained separately from processed text. Missing values become empty strings only for the processed representation. The pipeline is implemented once in `src/text_preprocessing.py` and shared across phase notebooks.

The implementation applies Python lowercase conversion and NLTK `TweetTokenizer` with `preserve_case=True`, `reduce_len=False`, `strip_handles=False`, and `match_phone_numbers=False`. It removes Unicode punctuation according to documented token-splitting rules, retaining apostrophes between letters and preserving recognized URL tokens. Digits, contractions, URLs, non-punctuation symbols, and stopwords are not removed by default. NLTK POS tags guide custom morphology rules for verbs, nouns, and a limited set of adjective/adverb forms. Selected ambiguous forms (including “cons” and “pros”) are retained rather than broadly suffix-stripped.

This is custom POS-guided morphological normalization, **not WordNet lemmatization**. WordNet was unavailable, and the project stopped attempts to acquire it at the user’s direction. Rules are explicit but incomplete; POS tagging or suffix rules can still normalize forms incorrectly. The paper’s exact tokenizer and lemmatizer implementation cannot be established from its description, so this is a documented deviation and assumption.

### 5.2 Count vectorization and chi-square selection

CountVectorizer represents preprocessed text with word-unigram counts. It uses the project’s whitespace-tokenized processed strings, no stopword list, no binary conversion, and no document-frequency filtering beyond the documented defaults. The vectorizer is fitted on training text only. Test text is transformed by the fitted training vocabulary. `sklearn.feature_selection.chi2` with `SelectKBest` is fitted separately using training features and the relevant training labels only. The binary and five-class rankings are not reused across targets.

The observed vocabulary is 6,782. The project therefore evaluates `k=5,000` and `k=6,000`; 7,000, 8,000, and 9,000 exceed the available vocabulary and are reported unavailable. No features were fabricated and vectorizer settings were not changed to force the paper’s larger feature counts. The paper does not fully state the vectorizer configuration or every fitting detail, so these are implementation assumptions.

### 5.3 Binary target mapping

The approved project mapping is:

| Original category      | Binary target   |
| ---------------------- | --------------- |
| Highly Effective       | 0 — Effective   |
| Considerably Effective | 0 — Effective   |
| Moderately Effective   | 0 — Effective   |
| Marginally Effective   | 0 — Effective   |
| Ineffective            | 1 — Ineffective |

This yields training supports 2,860 Effective and 247 Ineffective; test supports are 954 and 82. The original string labels remain unchanged. The paper describes class 0 as Effective and class 1 as Ineffective but does not specify how the five original categories are grouped. Its Table VI gives test supports of 82 for class 0 and 954 for class 1, opposite to the approved mapping. The project does not reverse labels to reconcile the paper.

### 5.4 Binary classifiers

All four model families were trained on the training split only at both feasible feature counts. Configurations are project baselines, not confirmed paper settings:

| Model                  | Project configuration                                                                                                                                                                    |
| ---------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| MultinomialNB          | `alpha=1.0`                                                                                                                                                                              |
| RandomForestClassifier | `n_estimators=200`, `max_features="sqrt"`, `random_state=42`, `n_jobs=1`; other parameters at library defaults                                                                           |
| SVC                    | RBF kernel, `C=1.0`, `gamma="scale"`, `probability=False`, `random_state=42` (unused when probability is off)                                                                            |
| MLPClassifier          | One 100-unit hidden layer, ReLU, Adam, `alpha=0.0001`, `max_iter=200`, early stopping with 10% validation fraction, `n_iter_no_change=10`, `random_state=42`; other settings at defaults |

No class balancing or hyperparameter search was used. Eight trained estimators were persisted under `models/binary_classifiers/`. Evaluation loaded them rather than retraining them.

### 5.5 Multiclass LinearSVC

The original five labels were mapped to IDs `[0, 1, 2, 3, 4]` in the order shown above. A separate LinearSVC was trained for 5,000 and 6,000 selected features. Settings were `C=1.0`, L2 penalty, squared-hinge loss, `dual=True`, `tol=1e-4`, `max_iter=5000`, `random_state=42`, no class weights, and intercept enabled. The library’s default one-vs-rest multiclass strategy was used. These choices are project assumptions because the paper does not report complete settings.

### 5.6 Evaluation

Binary results use accuracy and weighted precision, recall, and F1, with per-class precision, recall, and F1. Ineffective is explicitly class 1. Multiclass results use accuracy, macro and weighted precision/recall/F1, per-class metrics, and confusion matrices with labels ordered `[0,1,2,3,4]`. ROC analysis uses one-vs-rest `LinearSVC.decision_function` margins, not predicted class IDs or probabilities. Per-class, micro, macro, and support-weighted AUC are reported. No probability calibration was applied.

## 6. Implementation and experimental setup

The work was run in the existing Anaconda `base` environment using Jupyter notebooks in the VS Code project. At the Phase 7 audit, the installed versions were Python 3.14.6, NumPy 2.4.6, pandas 3.0.3, scikit-learn 1.9.0, NLTK 3.10.0, Matplotlib 3.11.0, seaborn 0.13.2, SciPy 1.18.0, joblib 1.5.3, Jupyter 1.1.1, nbformat 5.10.4, ipykernel 6.31.0, nbconvert 7.17.1, and Markdown 3.10.2. These are the versions observed in the local environment and may change; the project has no pinned dependency manifest.

Leakage prevention is applied at vectorization and feature selection: training text creates the vocabulary, training labels determine chi-square scores, and the test split is only transformed after fitting. Classifier training uses training matrices and targets only. The original UCI test data is then used for the authorized evaluation. No test-label-based tuning was performed. Binary and multiclass outputs, decisions, and notebooks are stored separately enough to preserve their different target definitions.

The current project has no persisted fitted vectorizers or selectors. The saved classifiers cannot directly receive raw text. For evaluation, the pipeline is reconstructed using the shared preprocessing function and training-only fitting, then compared with saved feature rankings and model `n_features_in_`. This reconstruction check supports consistency but does not turn the estimator files into a packaged inference service.

## 7. Binary classification results

The following values are taken from `results/metrics/binary_model_evaluation_summary.csv`. The original test split has 954 Effective and 82 Ineffective records. Weighted F1 reflects both classes according to their support; the Ineffective-specific columns expose the model’s behavior on the minority class.

| Model         | Features |     Accuracy |  Weighted F1 | Ineffective precision | Ineffective recall | Ineffective F1 |
| ------------- | -------: | -----------: | -----------: | --------------------: | -----------------: | -------------: |
| MultinomialNB |    5,000 |     0.927606 |     0.905033 |              0.705882 |           0.146341 |       0.242424 |
| MultinomialNB |    6,000 |     0.926641 |     0.903165 |              0.687500 |           0.134146 |       0.224490 |
| Random Forest |    5,000 |     0.937259 |     0.923917 |              0.774194 |           0.292683 |       0.424779 |
| Random Forest |    6,000 |     0.937259 |     0.923917 |              0.774194 |           0.292683 |       0.424779 |
| SVC           |    5,000 |     0.935328 |     0.919041 |              0.800000 |           0.243902 |       0.373832 |
| SVC           |    6,000 |     0.935328 |     0.919041 |              0.800000 |           0.243902 |       0.373832 |
| MLP           |    5,000 | **0.943050** | **0.933559** |              0.794872 |           0.378049 |       0.512397 |
| MLP           |    6,000 |     0.938224 |     0.931787 |              0.673077 |       **0.426829** |   **0.522388** |

MLP with 5,000 features leads on accuracy and weighted F1. MLP with 6,000 has higher recall and F1 for Ineffective, with lower precision than its 5,000-feature counterpart. NB has high Effective performance but low Ineffective recall. These trade-offs illustrate why accuracy is insufficient when class supports are 954 versus 82.

Paper Table V reports the following accuracy percentages at matching feature counts. The final column is the project accuracy in percent minus the paper percentage; comparisons are descriptive and do not establish a cause for the difference.

| Model         | Features | Paper accuracy | Project accuracy | Difference (percentage points) |
| ------------- | -------: | -------------: | ---------------: | -----------------------------: |
| Random Forest |    5,000 |         94.21% |           93.73% |                          -0.48 |
| Random Forest |    6,000 |         94.02% |           93.73% |                          -0.29 |
| MLP           |    5,000 |         88.71% |           94.31% |                          +5.60 |
| MLP           |    6,000 |         87.55% |           93.82% |                          +6.27 |
| SVC           |    5,000 |         88.80% |           93.53% |                          +4.73 |
| SVC           |    6,000 |         88.90% |           93.53% |                          +4.63 |
| Naive Bayes   |    5,000 |         88.71% |           92.76% |                          +4.05 |
| Naive Bayes   |    6,000 |         88.42% |           92.66% |                          +4.24 |

The project figures use the exact stored accuracy values, rounded to two percentage decimals for this comparison. The paper’s conclusion averages are reported separately and are not directly compared with individual project feature settings because the aggregation basis is unclear. The binary comparison plot is [`binary_paper_vs_our_accuracy.png`](../results/figures/binary_paper_vs_our_accuracy.png); detailed class metrics and reports remain in the results directory.

## 8. Multiclass classification results

### 8.1 Aggregate metrics

| Features | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted precision | Weighted recall | Weighted F1 |
| -------: | -------: | --------------: | -----------: | -------: | -----------------: | --------------: | ----------: |
|    5,000 | 0.434363 |        0.384178 |     0.364458 | 0.369441 |           0.415621 |        0.434363 |    0.420880 |
|    6,000 | 0.434363 |        0.385706 |     0.365885 | 0.371677 |           0.418562 |        0.434363 |    0.423558 |

Accuracy is identical in these saved runs, while the 6,000-feature setting has slightly higher macro and weighted F1. The values do not show a large separation between settings. No significance test was performed.

### 8.2 Per-class metrics

| Class (test support)         | Precision 5k | Recall 5k |    F1 5k | Precision 6k | Recall 6k |    F1 6k |
| ---------------------------- | -----------: | --------: | -------: | -----------: | --------: | -------: |
| Highly Effective (411)       |     0.511952 |  0.625304 | 0.562979 |     0.517745 |  0.603406 | 0.557303 |
| Considerably Effective (310) |     0.361775 |  0.341935 | 0.351575 |     0.367412 |  0.370968 | 0.369181 |
| Moderately Effective (157)   |     0.313559 |  0.235669 | 0.269091 |     0.303279 |  0.235669 | 0.265233 |
| Marginally Effective (76)    |     0.227273 |  0.131579 | 0.166667 |     0.227273 |  0.131579 | 0.166667 |
| Ineffective (82)             |     0.506329 |  0.487805 | 0.496894 |     0.512821 |  0.487805 | 0.500000 |

The Marginally Effective class has the lowest recall and F1 in both runs. Its support is the smallest (76), although Ineffective support is also small (82). The two models’ performance varies by class: the 6,000-feature model modestly improves F1 for Considerably Effective and Ineffective, but not for all categories. The detailed stored reports are [`multiclass_classification_report_5000.csv`](../results/metrics/multiclass_classification_report_5000.csv) and [`multiclass_classification_report_6000.csv`](../results/metrics/multiclass_classification_report_6000.csv).

### 8.3 Confusion matrices

Rows are actual classes and columns predicted classes in order Highly Effective, Considerably Effective, Moderately Effective, Marginally Effective, Ineffective. Each matrix sums to 1,036.

**5,000 features:**

```text
[[257, 105, 29,  7, 13],
 [153, 106, 33, 11,  7],
 [ 54,  51, 37, 10,  5],
 [ 20,  20, 12, 10, 14],
 [ 18,  11,  7,  6, 40]]
```

![Five-class confusion matrix for LinearSVC with 5,000 selected features](../results/figures/multiclass_confusion_matrix_5000.png)

**6,000 features:**

```text
[[248, 109, 33,  8, 13],
 [143, 115, 35, 10,  7],
 [ 50,  55, 37, 11,  4],
 [ 19,  22, 11, 10, 14],
 [ 19,  12,  6,  5, 40]]
```

![Five-class confusion matrix for LinearSVC with 6,000 selected features](../results/figures/multiclass_confusion_matrix_6000.png)

The matrices show frequent confusion among effectiveness categories. Many Highly Effective and Considerably Effective reviews are assigned to each other. Marginally Effective records have only 10 correct predictions in either setting. This is descriptive of the supplied test sample; no causal explanation is established.

### 8.4 ROC/AUC results

ROC curves use one-vs-rest test labels and the five columns of LinearSVC decision-function margins. These are not probabilities. Macro AUC is computed from the interpolated macro ROC curve; weighted AUC is the support-weighted average of per-class AUC. Project aggregate values are:

| Features | Micro AUC | Macro AUC | Support-weighted AUC |
| -------: | --------: | --------: | -------------------: |
|    5,000 |  0.716555 |  0.668576 |             0.637655 |
|    6,000 |  0.718271 |  0.669672 |             0.639927 |

| Class                  | Paper AUC (Figure 3) | Project AUC 5k | Project AUC 6k |
| ---------------------- | -------------------: | -------------: | -------------: |
| Highly Effective       |                 0.56 |       0.676529 |       0.679371 |
| Considerably Effective |                 0.64 |       0.535504 |       0.540685 |
| Moderately Effective   |                 0.82 |       0.615200 |       0.612396 |
| Marginally Effective   |                 0.65 |       0.679160 |       0.679078 |
| Ineffective            |                 0.59 |       0.833512 |       0.833832 |

The paper values are published to two decimals. The ordering differs: the paper’s largest reported AUC is Moderately Effective (0.82), whereas project class-wise AUC is largest for Ineffective in both configurations. This difference should not be interpreted as proof of superiority because data split, preprocessing, feature settings, models, and score construction may differ. The paper does not report directly comparable numeric micro, macro, or weighted AUC. The project plots are [`multiclass_roc_curve_5000.png`](../results/figures/multiclass_roc_curve_5000.png) and [`multiclass_roc_curve_6000.png`](../results/figures/multiclass_roc_curve_6000.png); each shows five class curves, micro/macro curves, a diagonal baseline, and AUC values.

## 9. Discussion

The binary and multiclass scores answer different questions and use different target structures. In binary classification, four categories are combined into Effective, producing a large majority class (954 of 1,036 test reviews). This makes high accuracy possible alongside limited detection of the 82 Ineffective records. For example, the best-accuracy MLP catches 37.8% of Ineffective cases; the 6,000-feature MLP catches 42.7%, at the cost of more false positives reflected in lower precision. The class-specific metrics therefore matter alongside weighted averages.

The five-class task is more demanding because it preserves distinctions that the binary target collapses. Both models have accuracy 0.434363 and lower macro than weighted F1, consistent with uneven class performance and class supports. Marginally Effective is especially difficult in these outputs. Similar broad accuracy does not mean the models make the same errors; the confusion matrices differ in several cells.

Comparisons with the paper are constrained by incomplete methods and inconsistencies. The project’s binary accuracies are higher than the paper’s Table V figures for MLP, SVC, and Naive Bayes, and slightly lower for Random Forest at the two matched feature counts. Such differences cannot be attributed to a single factor from the evidence available. The paper’s class mapping is unspecified; the given UCI split is not the stated 80/20 split; text processing and vectorizer settings are not fully specified; and the larger paper feature counts exceed this project’s observed vocabulary. Model implementations and hyperparameters are also not fully recoverable. The project therefore reports the comparison but does not claim that the code exactly reproduces the authors’ experiment.

The AUC comparison has the same limits. In addition, the project uses decision margins from LinearSVC, while the paper’s exact ROC score source and detailed calculation procedure are not fully defined. AUC is a ranking measure and cannot be interpreted as calibrated confidence. No statistical significance analysis or repeated-split estimate was performed.

## 10. Limitations and research challenges

1. **Incomplete paper specification.** The article omits enough preprocessing, vectorizer, selector, hyperparameter, random-seed, and score details to prevent exact reconstruction.
2. **Binary mapping ambiguity.** The article states class names but not the five-to-two aggregation. Table VI support orientation conflicts with the approved project mapping and written class meanings.
3. **Paper/dataset class-count inconsistency.** Table II and prose disagree for class 2; Table II’s last two counts are reversed relative to source label counts.
4. **Split difference.** The source files used here contain 3,107/1,036 records (about 75/25); the paper states 80/20. The supplied split was retained as the project’s primary protocol.
5. **Morphology deviation.** The project’s POS-guided custom rules are not a lexical WordNet lemmatizer. They are incomplete and may create errors. This is an implementation deviation, not an author-method claim.
6. **Vocabulary ceiling.** The fitted vocabulary of 6,782 terms prevents requested feature sizes 7,000–9,000 under this configuration.
7. **Imbalanced target distributions.** Binary test support is 954/82; five-class supports range from 76 to 411. Aggregate accuracy can obscure minority-class behavior.
8. **Single test split.** Results describe one fixed test set and have no reported confidence intervals or significance tests.
9. **Pipeline packaging.** Fitted vectorizers and selectors were not persisted. The models alone cannot transform raw text; evaluation reconstructs the pipeline from training data and checks selected features.
10. **Environment portability.** Versions were recorded at audit time but no dependency lockfile or environment manifest exists. Results may vary with package/runtime versions.
11. **Dataset distribution.** Raw data are excluded from Git; licensing/redistribution terms should be reviewed at the authoritative source before sharing data.
12. **No clinical interpretation.** Categories reflect review labels and text, not verified therapeutic outcomes or medical recommendations.

## 11. Conclusion

This project completed an auditable reproduction attempt for the paper’s binary and five-class drug-review classification tasks using the supplied UCI train/test data. It preserved raw records and labels, fitted text representation and feature selection on training data only, trained the documented classifier baselines, and reported test-set results from saved outputs. Among the binary models, MLP with 5,000 features produced the highest accuracy (0.943050) and weighted F1 (0.933559), while MLP with 6,000 features had the highest Ineffective-class F1 (0.522388) and recall (0.426829). For five-class LinearSVC, both feature configurations had accuracy 0.434363; 6,000 features produced a slightly higher weighted F1 (0.423558). The strongest project class-wise AUC was for Ineffective, while Marginally Effective had the lowest F1.

These are results of the stated project implementation, not definitive confirmation of the paper’s results. Mapping ambiguity, source count discrepancies, differences in split and preprocessing, limited vocabulary, and missing author configuration details constrain comparability. The project’s main contribution is a clear record of the dataset, assumptions, fitted-scope safeguards, outputs, and unresolved gaps. Future work could use a verified author protocol and persist a complete fitted text pipeline, but that work is outside this report’s scope.

## References

1. Uddin, M. N., Hafiz, M. F. B., Hossain, S., & Islam, S. M. M. (2022). Drug Sentiment Analysis using Machine Learning Classifiers. _International Journal of Advanced Computer Science and Applications_, 13(1). https://doi.org/10.14569/IJACSA.2022.0130112.
2. UCI Machine Learning Repository. _Drug Review Dataset (Druglib.com)_ (Dataset 461). https://doi.org/10.24432/C55G6J.
3. Bird, S., Klein, E., & Loper, E. (2009). _Natural Language Processing with Python_. O’Reilly Media. (NLTK toolkit reference; project-specific morphology rules are not supplied by this source.)

## Appendix A. Reproducibility artifacts

### A.1 Main project files

- Shared preprocessing: [`src/text_preprocessing.py`](../src/text_preprocessing.py).
- Binary decisions: [`binary_label_mapping_decisions.md`](binary_label_mapping_decisions.md), [`binary_model_training_decisions.md`](binary_model_training_decisions.md).
- Feature selection decisions: [`feature_extraction_decisions.md`](feature_extraction_decisions.md).
- Multiclass decisions and results: [`multiclass_model_decisions.md`](multiclass_model_decisions.md).
- Paper comparison and discrepancies: [`phase_6_evaluation_comparison.md`](phase_6_evaluation_comparison.md).
- Binary aggregate metrics: [`binary_model_evaluation_summary.csv`](../results/metrics/binary_model_evaluation_summary.csv).
- Multiclass aggregate and per-class metrics: [`multiclass_evaluation_summary.csv`](../results/metrics/multiclass_evaluation_summary.csv), [`multiclass_roc_auc_per_class.csv`](../results/metrics/multiclass_roc_auc_per_class.csv).

### A.2 Notebook locations

The environment/import check is the root [`test.ipynb`](../test.ipynb), not the handover’s expected `notebooks/00_environment_check.ipynb`. The actual phase notebooks are `01_dataset_inspection.ipynb`, `02_preprocessing.ipynb`, `03_feature_extraction.ipynb`, `04_binary_classification.ipynb`, `04_multiclass_classification.ipynb`, and `05_evaluation_comparison.ipynb` under `notebooks/`. These names reflect the current workspace and were not changed during final documentation.
