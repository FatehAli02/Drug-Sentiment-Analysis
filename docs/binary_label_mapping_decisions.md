# Binary Label Mapping and Feature Selection Decisions

## Approved Mapping A

For Phase 4, the project explicitly approves this target mapping:

| Original `effectiveness` string | Binary target | Meaning |
|---|---:|---|
| Highly Effective | 0 | Effective |
| Considerably Effective | 0 | Effective |
| Moderately Effective | 0 | Effective |
| Marginally Effective | 0 | Effective |
| Ineffective | 1 | Ineffective |

This is a project-approved mapping. It is not represented as a verified reconstruction of the paper’s exact implementation. The raw TSV label strings remain unchanged; binary targets are separate derived series.

## Expected and validated target counts

| Split | Effective (0) | Ineffective (1) | Total |
|---|---:|---:|---:|
| Training | 2,860 | 247 | 3,107 |
| Testing | 954 | 82 | 1,036 |

## Paper support-orientation inconsistency

The paper’s Methodology section says binary class 0 is effective and class 1 ineffective, but its Random Forest classification report gives support 82 for class 0 and 954 for class 1. Those supports numerically match Mapping A’s two test group sizes in reverse order. The paper does not explain the class-ID reversal or provide an aggregation rule. The approved project mapping follows the user’s decision and expected dataset counts; no labels are reversed to force agreement with the paper.

See `docs/binary_label_mapping_investigation.md` for the full evidence, confusion matrices, tables, and accuracy references.

## Binary feature selection

`notebooks/04_binary_classification.ipynb` imports the same `preprocess_review` function from `src/text_preprocessing.py` used in the preceding phases. It uses the Phase 3 CountVectorizer configuration: word unigrams, `str.split`, no extra preprocessing/lowercasing/stopwords, count values, `min_df=1`, `max_df=1.0`, no vocabulary cap, and fit on training text only.

Chi-square scores and both `SelectKBest` configurations are recalculated from the binary training matrix and binary training labels only. Phase 3’s five-class ranking is not reused. Test data is transformed with the fitted training vocabulary and selectors; test labels are not used for fitting.

The vectorizer and feature settings are implementation assumptions because the paper does not provide a complete specification. The existing Phase 2 custom POS-guided morphology remains a deviation from WordNet lemmatization and may affect the vocabulary and rankings.
