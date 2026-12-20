# Phase 6 — Evaluation and Comparison with the Research Paper

## Scope, sources, and evidence types

This phase consolidates saved Phase 4 and Phase 5 test results and compares them with the published paper. No models were trained, fit, tuned, or modified; raw TSVs and previous result artifacts were not written. The comparison notebook reads prior CSVs/reports and writes only new comparison outputs.

Primary paper source: Uddin et al., “Drug Sentiment Analysis using Machine Learning Classifiers,” *International Journal of Advanced Computer Science and Applications*, 13(1), 2022, [publisher PDF](https://thesai.org/Downloads/Volume13No1/Paper_12-Drug_Sentiment_Analysis_using_Machine_Learning.pdf). Values below are paper-reported facts transcribed from the article, with page/table/figure references. Project values come from saved Phase 4 and Phase 5 artifacts. Implementation details in the comparison are project decisions or assumptions, not attributed to the authors.

## Binary classification

The paper's Table V (p. 97) reports accuracy by feature count. The matching configurations in our saved Phase 4 evaluation are 5,000 and 6,000 features only. Deltas below are project accuracy minus Table V accuracy, in percentage points.

| Classifier | Features | Paper Table V accuracy | Project accuracy | Difference (pp) |
|---|---:|---:|---:|---:|
| Random Forest | 5,000 | 94.21% | 93.73% | -0.48 |
| Random Forest | 6,000 | 94.02% | 93.73% | -0.29 |
| MLP | 5,000 | 88.71% | 94.31% | +5.60 |
| MLP | 6,000 | 87.55% | 93.82% | +6.27 |
| SVC | 5,000 | 88.80% | 93.53% | +4.73 |
| SVC | 6,000 | 88.90% | 93.53% | +4.63 |
| Naive Bayes | 5,000 | 88.71% | 92.76% | +4.05 |
| Naive Bayes | 6,000 | 88.42% | 92.66% | +4.24 |

Our actual weighted F1 and Ineffective-class F1/recall, which are not supplied as matching values for every paper configuration, are preserved in `binary_paper_vs_our_comparison.csv` as project-only fields. The paper conclusion separately gives average accuracy values (p. 99): RF 94.06%, MLP 86.82%, SVC 88.63%, and Naive Bayes 88.57%. The paper does not make the averaging basis sufficiently clear for a feature-matched comparison, so these conclusion values are reported as context and are not differenced against our individual configurations.

Paper Table V also contains 7,000, 8,000, and 9,000-feature results. Our training vocabulary was 6,782 terms, so those selections were unavailable under the approved CountVectorizer configuration. Project values and deltas for those rows are blank in the comparison CSV; they were not estimated or forced.

### Binary mapping and paper inconsistencies

The project uses approved Mapping A: Highly Effective, Considerably Effective, Moderately Effective, and Marginally Effective map to Effective (0); Ineffective maps to Ineffective (1). Test supports are therefore 954 for class 0 and 82 for class 1. In Methodology (p. 94), the paper says class 0 means effective and class 1 means ineffective but does not define how the five source categories were aggregated. Its Random Forest Table VI (p. 97) reports class 0 support 82 and class 1 support 954, reversing the supports implied by those stated meanings under Mapping A. Labels were not reversed to force agreement.

Table IV (p. 97) is captioned as accuracy by feature count, while the Results discussion calls it confusion matrices for “all features.” It prints unlabeled RF values `[[938, 16], [46, 36]]`. The diagonal implies (938 + 36) / 1,036 = 94.02%, which differs from Table V's 5,000-feature RF value 94.21%; the matrix axes are not labeled, so their class orientation cannot be established from the table. The paper's RF report supports (82, 954), and its accuracy is rounded to 0.94. These paper figures are internally difficult to reconcile and do not justify altering our labels or results.

## Multiclass classification

Paper Figure 3 (p. 98) reports five class-wise AUC values to two decimals. Project values are one-vs-rest AUCs from the saved Phase 5 LinearSVC decision-function margins. Differences are signed `project AUC - paper AUC`, computed against the paper's rounded values. They are descriptive; no statistical significance testing was performed.

| ID | Category | Paper AUC | Project AUC, 5,000 | Difference | Project AUC, 6,000 | Difference |
|---:|---|---:|---:|---:|---:|---:|
| 0 | Highly Effective | 0.56 | 0.676529 | +0.116529 | 0.679371 | +0.119371 |
| 1 | Considerably Effective | 0.64 | 0.535504 | -0.104496 | 0.540685 | -0.099315 |
| 2 | Moderately Effective | 0.82 | 0.615200 | -0.204800 | 0.612396 | -0.207604 |
| 3 | Marginally Effective | 0.65 | 0.679160 | +0.029160 | 0.679078 | +0.029078 |
| 4 | Ineffective | 0.59 | 0.833512 | +0.243512 | 0.833832 | +0.243832 |

The paper's Figure 3 discussion highlights class 2 at 0.82. In our outputs, class 4 has the largest class-wise AUC for both feature settings. This difference in per-class pattern is descriptive and does not establish which method is superior because split, preprocessing, feature representation, selection details, and model settings are not fully aligned or specified.

The saved project aggregate AUCs are:

| Features | Micro AUC | Macro AUC | Support-weighted AUC |
|---:|---:|---:|---:|
| 5,000 | 0.716555 | 0.668576 | 0.637655 |
| 6,000 | 0.718271 | 0.669672 | 0.639927 |

The paper describes one-vs-rest ROC analysis but does not give numerical micro-, macro-, or support-weighted AUC values for comparison. Project weighted AUC is explicitly the support-weighted mean of per-class one-vs-rest AUCs. LinearSVC `decision_function` margins—not probabilities—were used, with no calibration. The paper's individual AUCs are shown at their published two-decimal precision; our values are not substituted for them.

Other actual Phase 5 metrics, from the saved evaluation summaries:

| Features | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted precision | Weighted recall | Weighted F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5,000 | 0.434363 | 0.384178 | 0.364458 | 0.369441 | 0.415621 | 0.434363 | 0.420880 |
| 6,000 | 0.434363 | 0.385706 | 0.365885 | 0.371677 | 0.418562 | 0.434363 | 0.423558 |

The paper's Figure 3 does not report those classification metrics for the multiclass Linear SVC; they are project results only.

Project per-class precision, recall, and F1 from the saved classification reports:

| Class | Precision 5,000 | Recall 5,000 | F1 5,000 | Precision 6,000 | Recall 6,000 | F1 6,000 |
|---|---:|---:|---:|---:|---:|---:|
| Highly Effective | 0.511952 | 0.625304 | 0.562979 | 0.517745 | 0.603406 | 0.557303 |
| Considerably Effective | 0.361775 | 0.341935 | 0.351575 | 0.367412 | 0.370968 | 0.369181 |
| Moderately Effective | 0.313559 | 0.235669 | 0.269091 | 0.303279 | 0.235669 | 0.265233 |
| Marginally Effective | 0.227273 | 0.131579 | 0.166667 | 0.227273 | 0.131579 | 0.166667 |
| Ineffective | 0.506329 | 0.487805 | 0.496894 | 0.512821 | 0.487805 | 0.500000 |

## Methodology comparison

| Aspect | Original paper | Project implementation |
|---|---|---|
| Dataset | UCI Drug Review Dataset; Table II gives five-class statistics (p. 94). | Original UCI train/test TSV files: 3,107/1,036 records, approximately 75/25. |
| Text column | Table III demonstrates `benefitsReview` (p. 95); complete column policy is not specified. | `benefitsReview` baseline. |
| Tokenization | Section III.A describes whitespace-oriented tokenization and mentions punctuation/lowercase processing generally (p. 94); no software tokenizer is named. | Shared NLTK TweetTokenizer pipeline, followed by the documented punctuation handling and lowercasing. |
| Lemmatization / normalization | Section III.B explains lemma concepts and gives examples such as better → good and brought → bring; no exact tool/resource is specified (pp. 94–95). | Custom POS-guided morphological normalization. This is not verified WordNet lemmatization. |
| Missing reviews | No explicit missing-review policy is identified. | Missing text becomes empty only in processed text; records are retained. |
| Vectorization | Chi-square and feature counts are discussed, but full vectorizer settings are not reported. | CountVectorizer word unigrams, count values, whitespace tokenization, no stopword list, fit on training text only. |
| Feature selection | Chi-square is described (p. 95), without a complete selector/fitting specification. | `chi2` and `SelectKBest`, fitted using training text and labels only. Binary and five-class rankings are separate. |
| Binary mapping | Class 0 is called effective and class 1 ineffective (p. 94); source-category grouping is unspecified and Table VI support orientation conflicts with Mapping A. | Project-approved Mapping A; original labels retained. |
| Binary classifiers | Naive Bayes, Random Forest, SVC, and MLP are named; complete implementations/settings are not established. | MultinomialNB, RandomForestClassifier, RBF SVC, and MLPClassifier with documented baseline settings in Phase 4 decisions. |
| Multiclass classifier | Linear SVC is named for five classes; exact settings are not given. | scikit-learn LinearSVC with the documented Phase 5 baseline settings. |
| Hyperparameters | Exact binary and multiclass parameters and random seeds are not fully specified. | Explicit project baseline settings and seeds documented in Phase 4/5 decisions; not claimed as author settings. |
| Train/test split | Section IV says 80% train/20% test (p. 96); binary support totals 1,036. | Supplied UCI split, 3,107 train/1,036 test (about 75/25). |
| Evaluation | Binary accuracy, precision, recall, F1/confusion matrix and feature-count accuracy; five multiclass class-wise AUCs in Figure 3. | Binary test metrics for eight runs; multiclass test metrics and class-wise/micro/macro/weighted ROC-AUC from saved outputs. |

The complete CSV version of this table is `results/metrics/methodology_comparison.csv`.

## Discrepancies and reproducibility limitations

1. **Paper class counts:** Table II (p. 94) lists Highly Effective 1,741; Considerably Effective 1,238; Moderately Effective 572; Marginally Effective 329; Ineffective 263. The same page's prose says class 2 is 529. The original project TSV counts are 1,741; 1,238; 572; 263; and 329, respectively. Thus the paper prose differs for class 2, and its Table II marginal/ineffective counts are reversed relative to the source-file labels.
2. **Binary mapping/support:** the paper names binary IDs but omits the source-category aggregation rule. Table VI supports 82 for class 0 and 954 for class 1, in conflict with the written class meanings under approved Mapping A.
3. **Split protocol:** the paper states 80/20, while the original supplied data used here has 3,107/1,036 records. The results' support total of 1,036 does not resolve the article's split description.
4. **Preprocessing:** tokenizer details and complete normalization are missing. The project uses custom POS-guided morphology because WordNet was unavailable; it is an explicit deviation and may change vocabulary and results. The paper's examples do not fully specify missing text, stopwords, URLs, contractions, or symbol rules.
5. **Vectorization and selection:** complete vectorizer settings and selector details/fitting scope are not fully described by the paper. Project CountVectorizer and training-only chi-square settings are assumptions. Vocabulary size 6,782 makes 7,000–9,000 features unavailable in this implementation.
6. **Models:** exact classifier libraries, hyperparameters, architectures, and random seeds are unspecified or incomplete in the article. Project scikit-learn classes/settings are reproducible baselines, not confirmed author settings.
7. **Reported results:** Table IV's caption/content and its RF diagonal accuracy do not align cleanly with Table V and conclusion; Table VI's support orientation also conflicts with the method text. Our outputs are preserved as calculated, with no labels or metrics altered to force a match.
8. **ROC/AUC:** project ROC uses LinearSVC margins, not probabilities. Published paper class AUCs are rounded to two decimals, and no numeric micro/macro/weighted AUC counterparts are reported. Difference values are descriptive, not statistical tests.

This project is a transparent reproduction attempt, not a guaranteed exact reproduction. The artifacts show what our specified implementation produced and where the article lacks enough detail for exact matching.

## Phase 6 outputs

- `notebooks/05_evaluation_comparison.ipynb`
- `results/metrics/binary_paper_vs_our_comparison.csv`
- `results/metrics/multiclass_paper_vs_our_comparison.csv`
- `results/metrics/methodology_comparison.csv`
- `results/figures/binary_paper_vs_our_accuracy.png`
- `results/figures/multiclass_paper_vs_our_auc.png`

The notebook was executed using saved result artifacts only. Its assertions check matching feature configurations, preservation of missing values for unavailable binary comparisons, class order, signed AUC arithmetic, and output existence. No model or pipeline fitting was performed. Previous phase artifacts and raw data were read only.
