# Drug Sentiment Analysis Using Machine Learning Classifiers

Research reproduction attempt for the AIC354 Machine Learning Fundamentals project. It implements the binary and five-class experiments described in the 2022 paper and records what the available paper and data do not specify. **This is not an exact reproduction.**

## Original research paper

Mohammed Nazim Uddin, Md. Ferdous Bin Hafiz, Sohrab Hossain, and Shah Mohammad Mominul Islam, “Drug Sentiment Analysis using Machine Learning Classifiers,” *International Journal of Advanced Computer Science and Applications*, 13(1), 2022. DOI: [10.14569/IJACSA.2022.0130112](https://doi.org/10.14569/IJACSA.2022.0130112).

The paper PDF is stored at [`docs/02_research_paper/Paper_12-Drug_Sentiment_Analysis_using_Machine_Learning.pdf`](docs/02_research_paper/Paper_12-Drug_Sentiment_Analysis_using_Machine_Learning.pdf).

## Project objectives

- Inspect the UCI Drug Review Dataset (Druglib.com) and preserve its supplied split.
- Implement documented text preprocessing, count features, and training-only chi-square feature selection.
- Train and evaluate four binary classifier families and a five-class LinearSVC baseline.
- Compare saved project metrics with paper-reported values while documenting ambiguities and deviations.

## Dataset

The source is the [UCI Drug Review Dataset (Druglib.com), dataset 461](https://archive.ics.uci.edu/dataset/461/drug+review+dataset+druglib+com), DOI [10.24432/C55G6J](https://doi.org/10.24432/C55G6J).

The project uses:

- `drugLibTrain_raw.tsv` — 3,107 records
- `drugLibTest_raw.tsv` — 1,036 records
- Total — 4,143 records

The five original effectiveness labels are Highly Effective, Considerably Effective, Moderately Effective, Marginally Effective, and Ineffective. `benefitsReview` is the baseline text field.

Raw TSV files are intentionally excluded from Git. Obtain the dataset from UCI and place the original files, without editing them, under `data/` with the exact filenames above. Review the current UCI dataset terms before redistributing any data.

## Technologies and environment

The inspected Anaconda `base` interpreter was Python 3.14.6. Installed versions at audit time:

| Package | Version |
|---|---:|
| NumPy | 2.4.6 |
| pandas | 3.0.3 |
| scikit-learn | 1.9.0 |
| NLTK | 3.10.0 |
| Matplotlib | 3.11.0 |
| seaborn | 0.13.2 |
| SciPy | 1.18.0 |
| joblib | 1.5.3 |
| Jupyter | 1.1.1 |
| nbformat | 5.10.4 |
| ipykernel | 6.31.0 |
| nbconvert | 7.17.1 |

These are observed local versions, not a pinned environment specification. No `requirements.txt`, `environment.yml`, or package project file is present. Use the existing Anaconda `base` environment. The NLTK English POS tagger resource is needed by preprocessing. WordNet is not used.

## Project structure

The documentation section below reflects the **organized docs layout**. Move the existing files into these folders as shown; do not duplicate them.

```text
Drug-Sentiment-Analysis/
├── AGENTS.md
├── README.md
├── test.ipynb                         # environment/import check
├── .gitignore
├── data/                              # private original TSVs; ignored by Git
├── docs/
│   ├── README.md                      # documentation index
│   ├── 01_project_overview/
│   │   └── Drug_Sentiment_Analysis_Complete_Project_Plan.md
│   ├── 02_research_paper/
│   │   └── Paper_12-Drug_Sentiment_Analysis_using_Machine_Learning.pdf
│   ├── 03_phase_documentation/
│   │   ├── dataset_inspection_summary.md
│   │   ├── preprocessing_decisions.md
│   │   ├── feature_extraction_decisions.md
│   │   ├── phase_4_binary_classification/
│   │   │   ├── binary_label_mapping_investigation.md
│   │   │   ├── binary_label_mapping_decisions.md
│   │   │   └── binary_model_training_decisions.md
│   │   ├── multiclass_model_decisions.md
│   │   └── phase_6_evaluation_comparison.md
│   └── 04_final_report/
│       ├── Drug_Sentiment_Analysis_Final_Report.md
│       └── Drug_Sentiment_Analysis_Final_Report.docx
├── notebooks/
│   ├── 01_dataset_inspection.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_feature_extraction.ipynb
│   ├── 04_binary_classification.ipynb
│   ├── 04_multiclass_classification.ipynb
│   └── 05_evaluation_comparison.ipynb
├── src/
│   └── text_preprocessing.py
├── models/
│   ├── binary_classifiers/            # eight saved binary estimators
│   └── multiclass/                    # two saved LinearSVC estimators
└── results/
    ├── metrics/
    └── figures/
```

The actual environment/import check is the root-level `test.ipynb`, not `notebooks/00_environment_check.ipynb`. The binary and multiclass notebooks both use the `04_` prefix because they are separate experiments. The tree above describes the intended organized documentation layout; the remaining project directories retain their existing locations.

## Methodology and workflow

The notebooks inspect the two original TSV splits, then use the shared `src/text_preprocessing.py` function on `benefitsReview`. Missing review values become empty strings only in processed text; no rows or labels are changed. The project lowercases and tokenizes with NLTK TweetTokenizer, applies documented punctuation handling, and uses custom POS-guided morphological normalization. It does not use WordNet lemmatization, remove stopwords, or deliberately strip digits, contractions, or URLs.

CountVectorizer uses word unigrams and counts. The vocabulary and `SelectKBest(chi2)` rankings are fitted on training data and labels only; the test split is transformed with those fitted objects. The observed vocabulary is 6,782 terms, so 5,000 and 6,000 feature selections are feasible; 7,000–9,000 are not. Binary and five-class selectors are separate.

Binary Mapping A maps the first four original categories to Effective (0) and Ineffective to Ineffective (1). The five-class experiment retains IDs 0–4 in the original order. Binary models are MultinomialNB, RandomForestClassifier, RBF SVC, and MLPClassifier at both feasible feature counts. The multiclass experiment uses LinearSVC at both counts. Settings are project baseline assumptions, not confirmed author hyperparameters. Test metrics are computed only after model training and are not used for tuning.

## Setup and execution order

1. Use the existing Anaconda `base` environment in VS Code/Jupyter. The checked notebook import cell is `test.ipynb` at the repository root.
2. Download the official UCI dataset and put the unchanged files at `data/drugLibTrain_raw.tsv` and `data/drugLibTest_raw.tsv`.
3. Open and run notebooks in this order:
   1. [`test.ipynb`](test.ipynb) — environment and imports.
   2. [`notebooks/01_dataset_inspection.ipynb`](notebooks/01_dataset_inspection.ipynb).
   3. [`notebooks/02_preprocessing.ipynb`](notebooks/02_preprocessing.ipynb).
   4. [`notebooks/03_feature_extraction.ipynb`](notebooks/03_feature_extraction.ipynb).
   5. [`notebooks/04_binary_classification.ipynb`](notebooks/04_binary_classification.ipynb) — binary setup, training, and evaluation.
   6. [`notebooks/04_multiclass_classification.ipynb`](notebooks/04_multiclass_classification.ipynb) — five-class training, evaluation, and ROC/AUC.
   7. [`notebooks/05_evaluation_comparison.ipynb`](notebooks/05_evaluation_comparison.ipynb) — comparison using saved outputs.

Use the project’s existing interpreter and packages; no package installation command is provided because there is no pinned dependency manifest. The saved estimators alone are not a raw-text inference pipeline: fitted vectorizer and selectors were not persisted. Evaluation reconstructs these components from the training split and verifies selected feature rankings/dimensions before using the models.

## Results overview

Binary results on the untouched 1,036-record test split:

| Classifier | Features | Accuracy | Weighted F1 | Ineffective F1 | Ineffective recall |
|---|---:|---:|---:|---:|---:|
| MultinomialNB | 5,000 | 0.927606 | 0.905033 | 0.242424 | 0.146341 |
| MultinomialNB | 6,000 | 0.926641 | 0.903165 | 0.224490 | 0.134146 |
| Random Forest | 5,000 | 0.937259 | 0.923917 | 0.424779 | 0.292683 |
| Random Forest | 6,000 | 0.937259 | 0.923917 | 0.424779 | 0.292683 |
| SVC | 5,000 | 0.935328 | 0.919041 | 0.373832 | 0.243902 |
| SVC | 6,000 | 0.935328 | 0.919041 | 0.373832 | 0.243902 |
| MLP | 5,000 | **0.943050** | **0.933559** | 0.512397 | 0.378049 |
| MLP | 6,000 | 0.938224 | 0.931787 | **0.522388** | **0.426829** |

MLP/5,000 has the highest accuracy and weighted F1 among these eight runs; MLP/6,000 has the highest Ineffective F1 and recall. The minority-class support is 82, so accuracy alone does not describe detection quality. Source: [`binary_model_evaluation_summary.csv`](results/metrics/binary_model_evaluation_summary.csv).

Multiclass results:

| Features | Accuracy | Macro F1 | Weighted F1 | Micro AUC | Macro AUC | Weighted AUC |
|---:|---:|---:|---:|---:|---:|---:|
| 5,000 | 0.434363 | 0.369441 | 0.420880 | 0.716555 | 0.668576 | 0.637655 |
| 6,000 | 0.434363 | 0.371677 | 0.423558 | 0.718271 | 0.669672 | 0.639927 |

The highest class-wise AUC was for Ineffective (0.833512 and 0.833832); Marginally Effective had the lowest F1 (0.166667 for both settings). AUC values use LinearSVC decision margins, not probabilities.

Full metrics:
- [`multiclass_evaluation_summary.csv`](results/metrics/multiclass_evaluation_summary.csv)
- [`multiclass_roc_auc_summary.csv`](results/metrics/multiclass_roc_auc_summary.csv)
- [`multiclass_classification_report_5000.csv`](results/metrics/multiclass_classification_report_5000.csv)
- [`multiclass_classification_report_6000.csv`](results/metrics/multiclass_classification_report_6000.csv)

Important figures:
- [Binary accuracy comparison](results/figures/binary_paper_vs_our_accuracy.png)
- [Multiclass confusion matrix — 5,000 features](results/figures/multiclass_confusion_matrix_5000.png)
- [Multiclass confusion matrix — 6,000 features](results/figures/multiclass_confusion_matrix_6000.png)
- [Multiclass ROC — 5,000 features](results/figures/multiclass_roc_curve_5000.png)
- [Multiclass ROC — 6,000 features](results/figures/multiclass_roc_curve_6000.png)
- [Paper vs project multiclass AUC](results/figures/multiclass_paper_vs_our_auc.png)

## Research decisions, deviations, and limitations

- `benefitsReview` is the baseline text column, chosen because the paper demonstrates it; the paper does not fully define its text-column policy.
- There are 18 missing training and 5 missing test reviews. Processed text uses empty strings, while all original rows, labels, and raw review values are retained.
- The custom POS-guided morphology rules are not WordNet lemmatization. They are a documented fallback after WordNet resources could not be obtained; they are approximate and can normalize ambiguous forms incorrectly.
- The project preserves the original UCI 3,107/1,036 split (about 75/25), while the paper states 80/20. The project does not claim the splits match.
- The paper names binary class meanings but does not specify how five labels become two. Approved Mapping A is a project decision. Paper Table VI supports (82,954) in class order where Mapping A and the stated meanings imply (954,82); labels were not reversed to force agreement.
- Paper class statistics also conflict: prose reports 529 Moderately Effective, Table II reports 572, and Table II assigns 329 Marginally Effective / 263 Ineffective versus source data counts of 263 / 329.
- The actual 6,782-term vocabulary prevents 7,000–9,000-feature experiments without changing vectorization; those settings were not forced.
- Exact paper tokenizer, vectorizer, selector details, model implementations/settings, and seeds are incomplete. Project configurations are assumptions, not author settings. Table IV, Table V, and the paper conclusion also contain results that are difficult to reconcile.
- The test set is a single supplied split; no uncertainty or statistical significance testing was done. Class imbalance affects interpretation. AUC from LinearSVC margins is ranking analysis, not calibrated probability quality.
- Fitted vectorizers/selectors are not saved. The model files cannot accept raw review text directly. Reconstructing preprocessing and selection is needed, and the saved feature rankings provide a check.
- The workspace has no dependency lock/manifest. Reproducibility is tied to the recorded local package versions. Dataset redistribution terms are not resolved here.

## Documentation guide

The `docs/` directory is organized by purpose:

| Folder | Contents |
|---|---|
| [`docs/01_project_overview/`](docs/01_project_overview/) | Complete project plan and handover |
| [`docs/02_research_paper/`](docs/02_research_paper/) | Original research paper PDF |
| [`docs/03_phase_documentation/`](docs/03_phase_documentation/) | Dataset, preprocessing, feature extraction, binary, multiclass, and evaluation decisions |
| [`docs/04_final_report/`](docs/04_final_report/) | Final Markdown and editable Word report |
| [`docs/README.md`](docs/README.md) | Index of documentation files |

See [`AGENTS.md`](AGENTS.md), the [complete project plan](docs/01_project_overview/Drug_Sentiment_Analysis_Complete_Project_Plan.md), and the [final project report](docs/04_final_report/Drug_Sentiment_Analysis_Final_Report.md) for phase decisions and detailed results. Result CSVs and notebooks are the record of the implemented analysis; the paper’s figures and tables are not treated as project outputs.

## References

1. Uddin, M. N., Hafiz, M. F. B., Hossain, S., & Islam, S. M. M. (2022). “Drug Sentiment Analysis using Machine Learning Classifiers.” *International Journal of Advanced Computer Science and Applications*, 13(1). https://doi.org/10.14569/IJACSA.2022.0130112.
2. UCI Machine Learning Repository. *Drug Review Dataset (Druglib.com)*, dataset 461. https://doi.org/10.24432/C55G6J.
