# Drug Sentiment Analysis Using ML Classifiers

## Complete Project Handover and Implementation Plan

**Course:** AIC354 --- Machine Learning Fundamentals\
**Project type:** Research Paper Reproduction and Experimental
Validation\
**Selected paper:** *Drug Sentiment Analysis using Machine Learning
Classifiers* (2022)\
**Current workflow:** VS Code + Jupyter Notebook + Anaconda `base`\
**Primary storage:** Google Drive (local synchronization workflow
pending)\
**Version control:** GitHub

------------------------------------------------------------------------

## 1. Purpose of This Handover

This document is the single source of truth for continuing the project
in another ChatGPT conversation. The next assistant should follow the
decisions and constraints below, avoid reopening settled choices, and
guide implementation incrementally.

This is a **research paper reproduction and experimental validation
project**. It is not merely a demo or a new-model project.

The next assistant must: - Use this document as project context. - Guide
the user one step at a time. - Ask the user to run code and share actual
outputs before interpreting results. - Never invent dataset statistics,
execution results, screenshots, or model performance. - Distinguish
paper-reported values, dataset-verified facts, and group implementation
assumptions. - Preserve the paper's methodology as closely as the paper
and data allow. - Record ambiguities and deviations instead of silently
resolving them.

## 2. Selected Research Paper

**Title:** Drug Sentiment Analysis using Machine Learning Classifiers\
**Authors:** Mohammed Nazim Uddin, Md. Ferdous Bin Hafiz, Sohrab
Hossain, Shah Mohammad Mominul Islam\
**Year:** 2022\
**Journal:** International Journal of Advanced Computer Science and
Applications (IJACSA)\
**Volume/Issue:** Volume 13, Issue 1\
**DOI:** https://doi.org/10.14569/IJACSA.2022.0130112

**Publisher page:**\
https://thesai.org/Publications/ViewPaper?Code=IJACSA&Issue=1&SerialNo=12&Volume=13

**Paper PDF:**\
https://thesai.org/Downloads/Volume13No1/Paper_12-Drug_Sentiment_Analysis_using_Machine_Learning.pdf

**Dataset:** Drug Review Dataset (Druglib.com), UCI Machine Learning
Repository, Dataset 461\
**Dataset DOI:** https://doi.org/10.24432/C55G6J\
**Dataset page:**\
https://archive.ics.uci.edu/dataset/461/drug+review+dataset+druglib+com

The selected paper is final. Candidate 1 and other candidates were
dropped. Do not reopen candidate selection unless the user explicitly
asks.

**Quartile requirement:** The course requires a Q3-ranked journal. Do
not claim a quartile without documented ranking source, category, and
year. Prefer publication-year evidence where available.

## 3. Project Objective and Reproduction Principles

Reproduce the original paper's methodology and reported results as
closely as feasible using the same dataset, preprocessing approach,
feature selection, classifiers, and evaluation protocol.

The project must: 1. Obtain and inspect the original UCI dataset. 2.
Reconstruct preprocessing and feature extraction as far as described. 3.
Implement the binary and multiclass experiments. 4. Evaluate using
metrics and plots reported by the paper. 5. Compare reproduced results
with paper-reported results. 6. Document missing methodological details,
assumptions, deviations, and threats to reproducibility. 7. Provide
runnable notebooks/source code, environment information, dataset access
instructions, logs, figures, and a technical report.

Do not promise exact reproduction. The paper omits or ambiguously
describes implementation details. The defensible goal is a transparent
implementation that distinguishes confirmed methodology from
assumptions.

## 4. Current Project Status

### Completed

-   Research paper selected.
-   Assignment 3 completed and submitted.
-   Assignment 4 review and reproduction plan prepared.
-   Project-building notes prepared previously.
-   Google Drive project folder structure created.
-   GitHub repository created.
-   VS Code opened with the project folder.
-   Jupyter notebook created and executed.
-   Anaconda `base` environment selected.
-   Required library imports tested successfully.
-   A small Scikit-learn `CountVectorizer` test ran successfully.

### Pending

-   Google Drive desktop synchronization or another local-to-Drive
    workflow is not configured.
-   GitHub remote/commit/push/pull workflow has not yet been fully
    verified in the current local workspace.
-   Original dataset files have not yet been confirmed in the local
    `data/` folder.
-   Dataset inspection has not been completed.
-   Preprocessing and model implementation have not started.
-   No project model results have been generated.

**Important:** The user decided to stop troubleshooting Colab
authentication and proceed with VS Code. Colab is optional and is not
the current execution environment.

## 5. Final Workspace and Tooling Decisions

### Main workflow

-   **VS Code:** Main editor and project workspace.
-   **Jupyter Notebook:** Interactive experiments.
-   **Anaconda `base`:** Python environment. The user explicitly prefers
    `base`; do not create a new Conda environment unless the user
    changes this decision.
-   **Google Drive:** Intended permanent storage and backup.
-   **GitHub:** Version control and portfolio repository.
-   **Local computer:** Executes Python and model training.

### Computer specifications

-   RAM: 16 GB
-   CPU: Intel Core i7, 8th generation
-   Dedicated NVIDIA GPU: No

This computer is suitable. The dataset is small (about 4,143 records),
and the planned algorithms are traditional ML classifiers. GPU/CUDA is
not required. SVC may take longer depending on feature dimensionality
and settings, but the experiments should be manageable.

### Google Drive and Colab history

Colab Drive mounting repeatedly failed with:
`MessageError: credential propagation was unsuccessful`

Both `drive.mount()` and `auth.authenticate_user()` produced the same
error. The authorization popup unexpectedly identified the requesting
app as "Google Drive for desktop." The cause was not established.

**Decision:** Stop troubleshooting Colab authentication. Do not claim
installing Google Drive for Desktop will fix Colab. Google Drive for
Desktop may be installed later to expose Drive files in Windows File
Explorer and make Drive the local working folder, but it has not yet
been installed/confirmed.

Until Drive for Desktop or another sync workflow is configured, work in
the local project folder and later synchronize/copy files to Drive.
Avoid editing the same notebook simultaneously in multiple locations.

### GitHub

The repository has been created, but its URL/remote has not been
provided. Ask for it only when needed to configure or verify Git.

Keep raw dataset files private and out of the public repository. Never
commit credentials, tokens, `.env` files, caches, temporary files, or
large redundant intermediate data.

## 6. Existing Project Folder Structure

The user has already created this structure. Do not ask them to recreate
it.

``` text
Drug-Sentiment-Analysis/
│
├── .vscode/
├── data/
│   └── (private original UCI TSV files)
│
├── docs/
│   └── (paper notes, project documentation, report drafts)
│
├── notebooks/
│   ├── 00_environment_check.ipynb
│   ├── 01_dataset_inspection.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_binary_classification.ipynb
│   ├── 04_multiclass_classification.ipynb
│   └── 05_evaluation_comparison.ipynb
│
├── results/
│   ├── metrics/
│   ├── figures/
│   └── logs/
│
├── src/
│   └── (reusable Python modules)
│
├── .gitignore
└── README.md
```

The VS Code screenshot showed `.vscode`, `data`, `docs`, `notebooks`,
`results`, `src`, `.gitignore`, and `README.md`.

The user created `00_environment_check.ipynb` and confirmed
environment/library and vectorization tests were completed.

## 7. Python Environment and Libraries

The user wants to use the existing Anaconda **base** environment.

Imports tested successfully: - `numpy` - `pandas` - `sklearn` -
`matplotlib` - `seaborn` - `nltk`

A basic `CountVectorizer` test also ran successfully.

Do not install or upgrade libraries unnecessarily. First check installed
versions and only install missing packages. Record versions for
reproducibility.

Potential additional packages may be needed later: - `scipy` -
`joblib` - `jupyter` - `ipykernel`

Do not assume they are missing. Check imports first.

Record Python and all actually used package versions.

## 8. Dataset Facts to Verify

The selected UCI dataset is the Drug Review Dataset (Druglib.com).
Expected original files:

-   `drugLibTrain_raw.tsv`
-   `drugLibTest_raw.tsv`

Expected overall size is 4,143 records. This is a paper/dataset-reported
expectation and must be verified against downloaded files.

### Expected substantive fields

-   `urlDrugName`
-   `rating`
-   `effectiveness`
-   `sideEffects`
-   `condition`
-   `benefitsReview`
-   `sideEffectsReview`
-   `commentsReview`

The actual schema may include an identifier or other metadata. Inspect
the real columns before deciding what to use.

### Five effectiveness classes

-   Class 0: Highly Effective
-   Class 1: Considerably Effective
-   Class 2: Moderately Effective
-   Class 3: Marginally Effective
-   Class 4: Ineffective

### Paper-reported class counts (Table II)

-   Class 0: 1,741
-   Class 1: 1,238
-   Class 2: 572
-   Class 3: 329
-   Class 4: 263

These add to 4,143. However, the paper's prose reports Class 2 as 529
rather than 572. Record this discrepancy. Independently count labels in
the downloaded data; do not silently correct the paper.

### Dataset license caution

UCI metadata displays CC BY 4.0, but additional information appears to
include research-only/non-commercial/no-redistribution restrictions.
Treat licensing as ambiguous. Do not claim permission has been obtained.
Do not upload raw TSV files to public GitHub. Keep data private and
provide official UCI access instructions in README.

## 9. Paper Methodology and Known Ambiguities

### Classifiers described

Binary: - Naive Bayes - Random Forest - SVC - MLP

Multiclass: - Linear SVC

Potential Scikit-learn implementations: - `MultinomialNB` -
`RandomForestClassifier` - `SVC` - `MLPClassifier` - `LinearSVC`

These are proposed implementation classes, not proof the authors used
identical library implementations or defaults.

### Text processing and feature selection

The paper discusses: - Tokenization - Lemmatization - Chi-square feature
selection - Feature counts: 5,000, 6,000, 7,000, 8,000, and 9,000

The paper demonstrates lemmatization on `benefitsReview`, but does not
clearly specify all text columns used. Start with `benefitsReview` as
the clearest documented baseline. Other individual columns or combined
review text should be separate experiments/extensions, not claimed
author methodology.

Exact vectorizer settings are not fully specified. `CountVectorizer` is
a reasonable group implementation assumption if needed, but document it
as an assumption.

Fit vectorizer and chi-square selector on training data only, then
transform test data. Never fit feature selection on the full dataset
(test leakage).

### Train/test split ambiguity

The paper states an 80/20 split, but reported confusion
matrices/classification support indicate 1,036 test records. The
supplied UCI train/test files are expected to be approximately 3,107 and
1,036, around 75/25. Verify actual file sizes.

**Primary experiment:** Use the original UCI-provided train and test
files.

**Secondary experiment:** A separate stratified 80/20 split may be
conducted as a supplementary experiment. Label it clearly; do not call
the supplied UCI split 80/20 if actual counts do not support that.

### Binary label mapping ambiguity

The paper says Class 0 is effective and Class 1 is ineffective but does
not clearly explain how the five original classes are grouped. A
provisional group assumption considered was combining the first four
categories as Effective and the last as Ineffective. However, paper
Random Forest support values (82 and 954) do not straightforwardly match
this mapping.

Do not claim a group mapping is the authors' mapping. Investigate label
definitions, counts, confusion matrices, and reported support. If a
mapping must be selected, document it as a group assumption. Never
manipulate labels to force a match.

### Missing author implementation details

The paper does not clearly provide: - Exact binary label mapping - All
text columns used - Full vectorizer settings - Exact hyperparameters -
Random seeds - MLP architecture/configuration - Full details of some
evaluation procedures

Document these gaps and any assumptions.

## 10. Paper-Reported Results (Reference Values Only)

These are published paper values, **not our implementation results**.

### Binary average accuracy (paper conclusion, p. 99)

-   Random Forest: 94.06%
-   MLP: 86.82%
-   SVC: 88.63%
-   Naive Bayes: 88.57%

### Table V feature-count accuracies (p. 97)

    Features   Random Forest      MLP      SVC   Naive Bayes
  ---------- --------------- -------- -------- -------------
       5,000          94.21%   88.71%   88.80%        88.71%
       6,000          94.02%   87.55%   88.90%        88.42%
       7,000          93.92%   84.75%   88.51%        88.71%
       8,000          94.02%   84.75%   88.51%        88.42%
       9,000          94.11%   88.32%   88.42%        88.61%

### Multiclass Linear SVC AUC (Figure 3, p. 98)

-   Class 0, Highly Effective: 0.56
-   Class 1, Considerably Effective: 0.64
-   Class 2, Moderately Effective: 0.82
-   Class 3, Marginally Effective: 0.65
-   Class 4, Ineffective: 0.59

Best reported class AUC: Class 2, 0.82.

### Confusion matrix discrepancy

A Random Forest confusion matrix discussed in Assignment 4 has diagonal
values 938 and 36, total 1,036: (938 + 36) / 1,036 = 94.02%.

This differs from Table V's 94.21% for 5,000 features. Explicitly flag
this discrepancy. Do not select whichever value looks better.

Table IV caption/details are confusing; do not assign unsupported
meanings to its values. Table VI contains Random Forest
precision/recall/F1/support. Figure 3 includes five one-vs-rest ROC
curves and a precision-recall plot.

## 11. Implementation Roadmap

### Phase 0 --- Environment and workspace (largely complete)

-   VS Code project folder opened.
-   Anaconda base interpreter selected.
-   Jupyter notebook execution tested.
-   Required library imports tested.
-   Basic Scikit-learn vectorization tested.
-   Google Drive synchronization pending.
-   GitHub push/pull verification pending.

### Phase 1 --- Dataset acquisition and inspection (next task)

1.  Download official UCI dataset.
2.  Extract both original TSV files into `data/`.
3.  Keep raw files unchanged.
4.  Open `notebooks/01_dataset_inspection.ipynb`.
5.  Define project/data paths robustly.
6.  Load files with `pandas.read_csv(..., sep="\t")`.
7.  Print train/test shapes and combined record count.
8.  Inspect columns and sample rows.
9.  Inspect data types and missing values.
10. Count effectiveness labels in train, test, and combined data.
11. Verify counts against Table II and identify the 529-vs-572
    discrepancy.
12. Save a concise inspection summary.

Do not preprocess or train models until this phase is complete and
actual outputs have been reviewed.

### Phase 2 --- Preprocessing

-   Inspect nulls, duplicates, data types, and text quality.
-   Decide missing-text/label handling based on actual evidence.
-   Preserve target labels.
-   Implement documented tokenization and lemmatization.
-   Start with `benefitsReview` as baseline.
-   Document assumptions and transformations.
-   Record any row removals and reasons.

### Phase 3 --- Vectorization and feature selection

-   Implement count-based text representation if supported by
    inspection.
-   Implement chi-square feature selection.
-   Evaluate feature counts 5,000--9,000 where feasible.
-   Fit vectorizer and selector on training only.
-   Transform test using fitted training objects.
-   Save configuration and selected feature counts.
-   Record assumptions caused by missing paper details.

### Phase 4 --- Binary classification

-   Resolve and document a defensible binary mapping first.
-   Implement Naive Bayes, Random Forest, SVC, and MLP.
-   Use original UCI split as primary.
-   Evaluate accuracy and other useful/reported metrics.
-   Use reproducible seeds where applicable and record them.
-   Do not tune hyperparameters on the test set.
-   Save metrics and logs.

### Phase 5 --- Multiclass classification

-   Preserve all five original classes.
-   Implement Linear SVC.
-   Evaluate multiclass performance.
-   Produce one-vs-rest ROC/AUC where supported and meaningful.
-   Compare class-wise AUC with Figure 3.
-   Document limitations caused by missing paper details.

### Phase 6 --- Evaluation and comparison

-   Build comparison tables against paper-reported results.
-   Clearly label our values as experimental/reproduced results.
-   Compare metrics and feature-count settings.
-   Investigate discrepancies without manipulating data or metrics.
-   Generate confusion matrices, classification reports, ROC/PR plots
    where appropriate.
-   Save figures in `results/figures/`, metrics in `results/metrics/`,
    logs in `results/logs/`.

### Phase 7 --- Final documentation and report

-   Complete README with setup, dataset access instructions, execution
    order, assumptions, and limitations.
-   Record package versions and environment details.
-   Document deviations and reproducibility gaps.
-   Prepare technical report (course brief indicates 6--10 pages
    excluding references/appendix).
-   Include methodology, experiments, results, comparison, limitations,
    and conclusion.
-   Use only genuine implementation outputs in screenshots, figures, and
    tables.
-   Prepare a runnable demonstration and viva explanation.

## 12. Notebook Responsibilities

  --------------------------------------------------------------------------
  Notebook                               Purpose
  -------------------------------------- -----------------------------------
  `00_environment_check.ipynb`           Environment and library checks;
                                         completed

  `01_dataset_inspection.ipynb`          Dataset loading, schema, shapes,
                                         missing values, label counts

  `02_preprocessing.ipynb`               Text cleaning, tokenization,
                                         lemmatization, preprocessing
                                         decisions

  `03_binary_classification.ipynb`       Binary mapping and four binary
                                         classifiers

  `04_multiclass_classification.ipynb`   Five-class Linear SVC

  `05_evaluation_comparison.ipynb`       Metrics, plots, paper comparison,
                                         reproducibility analysis
  --------------------------------------------------------------------------

Reusable functions can later move into `src/`. Keep notebooks
understandable and reproducible; do not over-engineer prematurely.

## 13. GitHub and Data Management Rules

### Commit to GitHub

-   Notebooks (without sensitive data or unnecessary bulky outputs)
-   `src/` code
-   README
-   `requirements.txt` or environment specification
-   `.gitignore`
-   Documentation
-   Small, useful metrics and plots
-   Reproducibility configuration

### Do not commit

-   Original raw UCI TSV files
-   Credentials, access tokens, passwords, `.env`
-   Large temporary files, caches, runtime checkpoints
-   Redundant intermediate datasets
-   Private personal information

README should explain how to obtain the dataset from UCI. Do not
redistribute raw data while licensing terms are ambiguous.

The GitHub repository exists, but its exact URL and successful push/pull
status still need confirmation.

## 14. Rules for the Next ChatGPT

1.  Treat this file as the definitive project handover.
2.  Do not ask the user to repeat decisions already stated.
3.  Do not restart paper/candidate selection.
4.  Do not send the user back to Colab authentication troubleshooting.
5.  Use VS Code, Jupyter, and Anaconda `base`.
6.  Do not create another Conda environment without user approval.
7.  Work step by step: one manageable task, then wait for actual output.
8.  Debug using exact traceback/output rather than guessing.
9.  Never fabricate dataset counts, execution results, metrics,
    screenshots, or paper details.
10. Keep paper-reported, dataset-verified, and group-assumption
    information distinct.
11. Do not silently resolve paper inconsistencies.
12. Prevent test leakage in vectorization and feature selection.
13. Use original UCI train/test files as the primary experiment.
14. Treat separate 80/20 split as supplementary only.
15. Keep raw dataset files out of public GitHub.
16. Do not claim exact reproduction when missing details prevent it.
17. Preserve the existing folder structure.
18. Check package availability before installing.
19. Do not train models before dataset inspection and protocol
    decisions.
20. Explain implementation choices so the user can defend them in the
    viva.

## 15. Immediate Next Action

**Start Phase 1: Dataset Inspection.**

The user should: 1. Download the official UCI Drug Review Dataset. 2.
Extract `drugLibTrain_raw.tsv` and `drugLibTest_raw.tsv`. 3. Put both
files in the existing `data/` folder. 4. Open
`notebooks/01_dataset_inspection.ipynb`. 5. Begin by verifying file
paths and loading both TSV files.

The next assistant should help with the first dataset-inspection cell,
not repeat environment setup.

**Official dataset page:**\
https://archive.ics.uci.edu/dataset/461/drug+review+dataset+druglib+com

## 16. Final Project Principle

The strongest project is not the one that produces the highest accuracy.
It is the one that transparently and reproducibly explains: - What the
original paper did. - What the dataset actually contains. - What could
be reproduced. - What assumptions were necessary. - What results our
implementation produced. - Why results may differ from the published
paper.

**Reproducibility, honest reporting, and defensible methodology take
priority over matching a published number at any cost.**
