# Phase 3 Feature Extraction and Selection Decisions

## Scope

This phase vectorizes the approved `benefitsReview` processed text and ranks/selects features using multiclass chi-square. The original five string labels are kept. No binary mapping, classifier, accuracy, or tuning is involved.

## Shared preprocessing

Phase 3 imports `preprocess_review` from `src/text_preprocessing.py`, the same shared function imported by `notebooks/02_preprocessing.ipynb`. It applies the approved Phase 2 lowercase, tokenization, punctuation handling, and custom POS-guided morphology normalization. It remains **custom morphology, not WordNet lemmatization**. No Phase 2 transformation rules were changed for this phase.

## CountVectorizer assumptions

The paper discusses tokenization/lemmatization and chi-square feature selection but does not specify complete vectorizer settings. The implementation explicitly uses:

- `analyzer="word"`, `ngram_range=(1, 1)` (unigrams only).
- `tokenizer=str.split`, `preprocessor=None`, `token_pattern=None`, `lowercase=False`. The shared preprocessing function already lowercases and serializes its tokens with spaces; whitespace splitting preserves contraction/URL token boundaries.
- `stop_words=None`, `binary=False`, `min_df=1`, `max_df=1.0`, `max_features=None`, `strip_accents=None`, `dtype=np.int64`.

This is a documented project choice, not a confirmed paper setting. CountVectorizer vocabulary is fit only on training text. The resulting training vocabulary is used to transform testing text.

## Chi-square procedure

`sklearn.feature_selection.chi2` scores terms using `X_train` and the original five-class `train_labels` only. For each feasible requested k, `SelectKBest(score_func=chi2, k=k)` is fit on those same training inputs and then transforms both train and test matrices. Test text and labels are never used by `.fit` or `chi2`.

## Actual run

Executed with Anaconda Python 3.14.6 and scikit-learn 1.9.0. The fitted training vocabulary contained **6,782 features**. Thus 5,000 and 6,000 are feasible; 7,000, 8,000, and 9,000 exceed vocabulary and are reported unavailable. No features were invented or vectorizer settings changed to reach those counts.

- Training matrix: 3,107 × 6,782, 86,717 nonzeros (0.411534% density).
- Testing matrix: 1,036 × 6,782, 27,790 nonzeros (0.395522% density).
- Chi-square scores (training only): min 0.196122, median 2.518743, mean 4.852481, max 556.758783; zero scores 0; non-finite p-values 0.
- Selected widths: k=5,000 → train 3,107 × 5,000 and test 1,036 × 5,000; k=6,000 → train 3,107 × 6,000 and test 1,036 × 6,000.
- The notebook saved all 11,000 selected feature names with train-only chi-square scores/p-values, plus the run configuration and feasibility summary under `results/metrics/`.

## Validation

The notebook verifies the 3,107/1,036 dimensions, five unchanged original class names in both splits, all requested selections are exactly k when feasible, same feature names/order and widths for each train/test pair, and that vectorizer/scorer/selectors fit only using training text/matrix and labels. No test data participates in fitting.

## Limitations

- The paper’s vectorizer details are incomplete, so the unigram/whitespace CountVectorizer configuration is an implementation assumption.
- The Phase 2 custom morphology fallback is not WordNet lemmatization, which may change vocabulary and chi-square ranks relative to the paper.
- Feature-count settings above the actual training vocabulary are not evaluable under this configuration; they are reported unavailable rather than forced.
