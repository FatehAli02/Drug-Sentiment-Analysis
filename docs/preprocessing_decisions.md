# Phase 2 Text Preprocessing Decisions

## Status and scope

Phase 2 uses the approved `benefitsReview` baseline. The approved function is implemented once in `src/text_preprocessing.py` and imported by the Phase 2 and Phase 3 notebooks. The processed frames are in notebook memory; no transformed dataset is saved. The original TSVs are read only. This phase performs no vectorization, feature selection, or classifier training.

## Approved decisions

- Retain all 3,107 training and 1,036 testing records.
- Replace missing review values with empty strings only in processed text.
- Preserve original effectiveness labels and original review text in a separate raw column.
- Lowercase, tokenize, remove punctuation, and apply POS-guided custom morphological normalization.
- Preserve digits, contractions, URLs, and non-punctuation symbols. Do not remove stopwords.
- Apply the same stateless pipeline independently to both splits.

## Exact implementation

1. Source NaNs become `""` only for processing. The original value, including NaN, is copied to `benefitsReview_raw`.
2. Apply Python `str.lower()`.
3. Tokenize with NLTK `TweetTokenizer(preserve_case=True, reduce_len=False, strip_handles=False, match_phone_numbers=False)`. It needs no Punkt resource; common contractions are kept as one token and recognized URLs are retained.
4. Remove Unicode punctuation (characters whose category starts with `P`) by splitting tokens at punctuation. Keep apostrophes only when between letters inside a token. Keep URL tokens intact. Digits and non-punctuation symbols pass through.
5. POS-tag with `nltk.pos_tag(tokens, lang="eng")`. Apply a **custom POS-guided morphological normalization** rule set:
   - Verbs: listed irregular forms, `-ies/-ied/-ing/-ed`, and third-person `-s` rules.
   - Nouns: listed irregular forms and plural rules.
   - Adjectives/adverbs: small explicit comparative/superlative mapping; no broad `-er/-est` stripping.
   - A small explicit mapping restores final `e` in selected verb stems.
   - Keep `cons`, `pros`, `news`, `series`, `species`, and `gas` unchanged to avoid clear or ambiguous over-stripping.
   - URLs and tokens without alphabetic characters bypass morphology rules.
6. Join tokens with one space. No stopword removal is performed.

This is **not WordNet lemmatization**. NLTK 3.10.0 and the English POS tagger are available in Anaconda base, but the WordNet corpus is not. Attempts to obtain it stalled; investigation was stopped at the user’s direction. No packages or further NLTK resources were installed or downloaded for this task. The hand-coded morphology rules are approximate, incomplete, and can still normalize ambiguous forms incorrectly.

## Paper relationship and deviation

The paper broadly describes tokenization, lemmatization, lowercasing, and punctuation removal and demonstrates `benefitsReview`. It does not specify this tokenizer, POS mapping, punctuation behavior, missing-text handling, URL/number/contraction rules, or a complete reproducible lemmatizer. The current morphology normalization is a documented implementation fallback, not a claim about the paper’s method. It deviates from a lexical WordNet lemmatizer and should be reported as a reproducibility limitation.

## Regression checks

`notebooks/02_preprocessing.ipynb` imports the shared `src/text_preprocessing.py` implementation and asserts 14 expected mappings covering irregular verbs (`was`, `went`, `did`), plural nouns (`children`, `reviews`, `studies`), comparative adjectives (`bigger`, `better`), `other`, and ambiguous/singular `cons`, `pros`, `series`, `news`, and `gas`. The checks passed. They catch clear suffix over-stripping but do not establish linguistic completeness.

## Executed results

The notebook’s 11 code cells were executed using Anaconda Python 3.14.6 and NLTK 3.10.0. Actual token statistics after the final rule corrections:

| Split | Records | Total processed tokens | Zero-token records | Mean tokens/record | Median | Maximum |
|---|---:|---:|---:|---:|---:|---:|
| Training | 3,107 | 113,757 | 20 | 36.61 | 28 | 391 |
| Testing | 1,036 | 38,375 | 5 | 37.04 | 27 | 355 |
| Combined | 4,143 | 152,132 | 25 | 36.72 | 28 | 391 |

All integrity assertions passed: split counts and row order, unchanged effectiveness labels, unchanged original review text, no missing processed strings, and string type for all processed reviews. The 23 source NaNs remain in raw columns and become empty strings in processed text; 25 rows have zero processed tokens (those 23 plus two nonmissing reviews that contain no tokens after punctuation handling). A preservation probe passed for `can't`, `10mg`, a URL, and a symbol.

No vectorizer, selector, or classifier was fitted. Raw dataset files were not modified.

