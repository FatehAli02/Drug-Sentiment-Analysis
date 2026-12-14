
# Dataset Inspection Summary

## Dataset Information
- Dataset: Drug Review Dataset (Druglib.com)
- Source: UCI Machine Learning Repository
- Total records: 4143
- Training records: 3107
- Testing records: 1036
- Train/test split: Approximately 75/25
- Total columns: 9

## Effectiveness Distribution

| Effectiveness | Count |
|---|---:|
| Highly Effective | 1741 |
| Considerably Effective | 1238 |
| Moderately Effective | 572 |
| Marginally Effective | 263 |
| Ineffective | 329 |

## Missing Values

| Column | Training | Testing |
|---|---:|---:|
| condition | 1 | 0 |
| benefitsReview | 18 | 5 |
| sideEffectsReview | 75 | 23 |
| commentsReview | 12 | 1 |

All other columns have zero missing values.

## Data Integrity
- No overlapping IDs between train and test.
- No duplicate rows within training.
- No duplicate rows within testing.
- No missing effectiveness labels.

## Research Paper Discrepancies
1. Paper Table II reports 572 Moderately Effective records,
   while its prose reports 529.
2. Original UCI files contain a 75/25 split,
   whereas the paper mentions an 80/20 split.

## Initial Observations
- Dataset contains five effectiveness categories.
- Class distribution is imbalanced.
- Unnamed: 0 appears to be an identifier column.
- Raw dataset files remain unchanged.

## Preprocessing Status
Not started. All original data is preserved.
