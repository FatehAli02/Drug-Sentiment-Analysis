# Binary Label Mapping Investigation

## Scope and evidence types

This investigation reads the supplied paper, project notes, and original train/test TSV label columns. It does not create binary targets, train models, or calculate new model performance.

- **Paper facts** below are statements or values printed in the 2022 article.
- **Dataset calculations** are independently counted from `drugLibTrain_raw.tsv` and `drugLibTest_raw.tsv` in this project.
- **Mapping A/B** are the two explicit hypotheses requested for comparison, not claims about the authors’ code.

Source: [local paper PDF](Paper_12-Drug_Sentiment_Analysis_using_Machine_Learning.pdf); publisher copy: [Drug Sentiment Analysis using Machine Learning Classifiers, IJACSA 13(1), 2022](https://thesai.org/Downloads/Volume13No1/Paper_12-Drug_Sentiment_Analysis_using_Machine_Learning.pdf).

## Paper passages and artifacts relevant to binary labels

| Location | What the paper says or shows | Relevance to mapping |
|---|---|---|
| Abstract, p. 92 | Describes four binary classifiers (Naive Bayes, Random Forest, SVC, MLP) and a separate multiclass Linear SVC experiment. | Establishes two experiment types; gives no five-to-two grouping. |
| Introduction, p. 93 | Contrasts prior binary classification with the paper’s five effectiveness categories. | General motivation only; no conversion rule. |
| Section III, “Methodology,” p. 94 | Explicitly calls binary class 0 “effective” and class 1 “ineffective.” | This defines the intended meanings of the two binary IDs, but does **not** say which of the five source categories are grouped into either ID. |
| Table II, “Data Statistics for Classification,” p. 94 | Lists the original five multiclass categories and counts: Highly Effective 1,741; Considerably Effective 1,238; Moderately Effective 572; Marginally Effective 329; Ineffective 263. | Describes the five-class target only; it does not map those five entries to the binary classes. The paper’s nearby prose instead says the Class 2 count is 529, another internal discrepancy. |
| Section III, “A. Tokenization” and “B. Lemmatization,” p. 94 | Describes text normalization; the lemmatization example uses `benefitsReview`. | No binary grouping rule. |
| Section III, “C. Chi-Squared for Feature Selection,” p. 95 | Describes two positive/negative classes for chi-square and a list of discriminative terms. | Does not identify those positive/negative classes with source categories or class IDs. |
| Section IV, “Results,” p. 96 | Describes binary prediction/confusion-matrix metrics and says 80% was used for training and 20% for testing. | No binary mapping rule. The stated split also does not match the supplied files’ 3,107/1,036 (about 75/25) split. |
| Table IV, p. 97; discussion beginning p. 96 | The Results text calls Table IV the confusion matrices for all features and says Random Forest is best at about 94%. The printed Table IV caption instead says “Accuracy for 5000, 6000, 7000, 8000 and 9000 features.” | Caption/content inconsistency. The body is four 2×2 matrices, with headers RF, MLP, SVC, NB; no row/column class names or axis order are printed in the extracted table. |
| Table V, “Accuracy for 5000, 6000, 7000, 8000 and 9000 features,” p. 97 | Reports feature-count accuracies for the four binary classifiers. | Accuracy values do not state the binary grouping. |
| Table VI, “Classification Report for RF,” p. 97 | Reports class 0 support 82 and class 1 support 954, total 1,036; accuracy 0.94. | Numeric supports constrain the possible grouping, but conflict with the class-ID meanings stated in Section III under Mapping A. |
| Figure 3 and its caption, p. 98 | ROC curves are for multiclass Linear SVC and original classes 0–4. The surrounding discussion explains one-vs-rest ROC. | This is the separate multiclass experiment; one-vs-rest does not specify the binary experiment’s five-to-two mapping. |
| Conclusion, p. 99 | Gives average accuracies for the four binary classifiers and says RF precision, recall, and F1 were higher for effective than ineffective drugs. | Reports binary outcomes but does not clarify how the five categories were collapsed. |

No other figure caption in the paper supplies the missing binary aggregation rule. Figure 1 is a word cloud and Figure 2 discusses chi-square terms; neither defines the binary labels.

## Exact binary figures reported by the paper

### Table IV: confusion-matrix entries

The paper’s Table IV shows these four 2×2 numeric blocks under the RF, MLP, SVC, and NB headings:

| Classifier | Printed matrix rows (top to bottom) |
|---|---|
| RF | `[[938, 16], [46, 36]]` |
| MLP | `[[829, 49], [75, 83]]` |
| SVC | `[[872, 6], [113, 45]]` |
| NB | `[[857, 21], [96, 62]]` |

The paper does not print class names on the matrix axes, nor explain the row/column order. For RF, row sums are 954 and 82. The diagonal sum is 938 + 36 = 974, which divided by 1,036 is **94.02%** (derived arithmetic from the printed matrix, not an additional paper statement). The text on p. 96 rounds the RF result to “94%.”

### Table VI: Random Forest classification report, p. 97

| Report row | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Class 0 | 0.69 | 0.44 | 0.54 | 82 |
| Class 1 | 0.95 | 0.98 | 0.97 | 954 |
| Accuracy | — | — | 0.94 | 1,036 |
| Macro average | 0.82 | 0.71 | 0.75 | 1,036 |
| Weighted average | 0.93 | 0.94 | 0.93 | 1,036 |

The RF matrix’s row totals (954, 82) align with Table VI’s supports if the matrix rows are ordered Class 1 then Class 0. The paper does not state that ordering, so that is an arithmetic consistency observation, not an identified matrix convention.

### Other reported accuracy figures

Table V (p. 97) reports:

| Features | RF | MLP | SVC | NB |
|---:|---:|---:|---:|---:|
| 5,000 | 94.21% | 88.71% | 88.80% | 88.71% |
| 6,000 | 94.02% | 87.55% | 88.90% | 88.42% |
| 7,000 | 93.92% | 84.75% | 88.51% | 88.71% |
| 8,000 | 94.02% | 84.75% | 88.51% | 88.42% |
| 9,000 | 94.11% | 88.32% | 88.42% | 88.61% |

The Conclusion (p. 99) calls its figures calculated average accuracy and reports RF **94.06%**, MLP **86.82%**, SVC **88.63%**, and NB **88.57%**. The reported RF confusion-matrix accuracy of 94.02%, Table V’s RF 5,000-feature value of 94.21%, and the conclusion’s 94.06% are distinct paper figures; the article does not reconcile them.

## Independent counts from the original TSV files

Counts were calculated from the original string labels directly; no labels were recoded or changed.

### Original label counts

| Label | Train (3,107) | Test (1,036) | Combined (4,143) |
|---|---:|---:|---:|
| Highly Effective | 1,330 | 411 | 1,741 |
| Considerably Effective | 928 | 310 | 1,238 |
| Moderately Effective | 415 | 157 | 572 |
| Marginally Effective | 187 | 76 | 263 |
| Ineffective | 247 | 82 | 329 |

### Candidate mappings

| Candidate mapping | Train Effective | Train Ineffective | Test Effective | Test Ineffective | Combined Effective | Combined Ineffective |
|---|---:|---:|---:|---:|---:|---:|
| **A:** first four categories → Effective; Ineffective → Ineffective | 2,860 | 247 | 954 | 82 | 3,814 | 329 |
| **B:** first three categories → Effective; last two → Ineffective | 2,673 | 434 | 878 | 158 | 3,551 | 592 |

The test split contains no missing effectiveness labels. Both mappings retain the original rows; these are counts only, not classifier results.

## Comparison and interpretation

- The Table VI support pair is **82 and 954**. Mapping A yields the same two test group sizes, **954 and 82**, but in the reverse order from Table VI’s class-ID supports.
- Under the mapping statement in Section III (class 0 = Effective, class 1 = Ineffective), Mapping A would imply class 0 support **954** and class 1 support **82**. Table VI instead reports class 0 support **82** and class 1 support **954**. Thus the support figures numerically resemble Mapping A’s partition but contradict the stated class-ID meanings.
- Mapping B yields supports **878 and 158** (or reversed), which do not match Table VI or the RF matrix row totals.
- The matrix’s unlabeled axes prevent using Table IV to resolve the class-ID direction. Table VI repeats the support reversal explicitly, but the paper does not explain it.
- The exact match of the unordered support pair to Mapping A is evidence that the paper likely used the first-four-versus-Ineffective partition for the reported test set. It does **not** prove that the class IDs or positive/negative conventions were implemented as described. A different data split or reporting/label-order error cannot be ruled out from the paper alone.

## Conclusion and recommendation

The paper explicitly defines the **names** of its binary IDs (0 effective, 1 ineffective), but it does **not** explicitly define how the five original effectiveness categories are aggregated into those two IDs. Numerically, Mapping A is the only requested candidate consistent with the unordered test supports; however, its expected class-ID supports are reversed relative to Table VI and the paper’s stated class meanings. Mapping B is unsupported by the reported supports.

Therefore, the paper does not provide enough internally consistent evidence to identify the authors’ complete mapping with confidence. The defensible reproduction record is to preserve both facts: Mapping A is numerically suggested by support totals, while the reported class-ID orientation contradicts the stated semantics. Do not reverse labels or otherwise alter data to force a match. Any binary mapping used in a later experiment must be reported as an explicit project decision or assumption, not as a confirmed author mapping.
