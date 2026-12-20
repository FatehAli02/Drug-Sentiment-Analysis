"""Approved Phase 2 text normalization shared by project notebooks."""

import re
import unicodedata

import nltk
import pandas as pd
from nltk.tokenize import TweetTokenizer

TOKENIZER = TweetTokenizer(
    preserve_case=True,
    reduce_len=False,
    strip_handles=False,
    match_phone_numbers=False,
)
URL_TOKEN_RE = re.compile(r"^(?:https?://|www\.)\S+$", flags=re.IGNORECASE)
IRREGULAR_BY_POS = {
    "V": {
        "am": "be", "is": "be", "are": "be", "was": "be", "were": "be",
        "been": "be", "being": "be", "has": "have", "had": "have",
        "does": "do", "did": "do", "done": "do", "went": "go", "gone": "go",
        "took": "take", "taken": "take", "felt": "feel", "left": "leave",
    },
    "N": {
        "children": "child", "men": "man", "women": "woman", "teeth": "tooth",
        "feet": "foot", "mice": "mouse", "people": "person",
    },
    "J": {"better": "good", "best": "good", "worse": "bad", "worst": "bad"},
}
COMPARATIVE_LEMMAS = {
    "bigger": "big", "biggest": "big", "smaller": "small", "smallest": "small",
    "stronger": "strong", "strongest": "strong", "higher": "high", "highest": "high",
    "lower": "low", "lowest": "low", "longer": "long", "longest": "long",
    "shorter": "short", "shortest": "short", "faster": "fast", "fastest": "fast",
    "slower": "slow", "slowest": "slow", "easier": "easy", "easiest": "easy",
}
# Keep these words unchanged: their final -s is lexical or ambiguous in common usage,
# including the conventional pair "pros and cons".
UNCHANGED_S_FORMS = {"cons", "pros", "news", "series", "species", "gas"}
RESTORE_E_FORMS = {
    "mak": "make", "tak": "take", "giv": "give", "writ": "write",
    "driv": "drive", "mov": "move", "improv": "improve", "chang": "change",
    "reduc": "reduce", "los": "lose", "leav": "leave", "us": "use",
    "clos": "close", "rais": "raise", "danc": "dance", "com": "come",
    "caus": "cause", "stabiliz": "stabilize", "contemplat": "contemplate",
}


def is_internal_contraction_apostrophe(token, index):
    return (
        token[index] in {"'", "’"}
        and index > 0
        and index < len(token) - 1
        and token[index - 1].isalpha()
        and token[index + 1].isalpha()
    )


def remove_punctuation_from_token(token):
    """Split on Unicode punctuation, preserving contraction apostrophes/URLs."""
    if URL_TOKEN_RE.fullmatch(token):
        return [token]
    fragments, current = [], []
    for index, char in enumerate(token):
        is_punctuation = unicodedata.category(char).startswith("P")
        if is_punctuation and not is_internal_contraction_apostrophe(token, index):
            if current:
                fragments.append("".join(current))
                current = []
        else:
            current.append(char)
    if current:
        fragments.append("".join(current))
    return fragments


def lemmatize_english_morphology(token, penn_tag):
    """POS-guided morphology fallback; not a lexical/WordNet lemmatizer."""
    if token in UNCHANGED_S_FORMS:
        return token
    pos = penn_tag[:1]
    irregular = IRREGULAR_BY_POS.get(pos, {})
    if token in irregular or not token.isalpha():
        return irregular.get(token, token)

    if pos == "N":
        if len(token) > 4 and token.endswith("ies"):
            return token[:-3] + "y"
        if len(token) > 4 and token.endswith(("ches", "shes", "sses", "xes", "zes")):
            return token[:-2]
        if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
            return token[:-1]
    elif pos == "V":
        if len(token) > 4 and token.endswith("ies"):
            return token[:-3] + "y"
        if len(token) > 5 and token.endswith("ing"):
            stem = token[:-3]
            if len(stem) > 2 and stem[-1] == stem[-2]:
                stem = stem[:-1]
            return RESTORE_E_FORMS.get(stem, stem)
        if len(token) > 4 and token.endswith("ied"):
            return token[:-3] + "y"
        if len(token) > 4 and token.endswith("ed"):
            stem = token[:-2]
            if len(stem) > 2 and stem[-1] == stem[-2]:
                stem = stem[:-1]
            return RESTORE_E_FORMS.get(stem, stem)
        if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
            return token[:-1]
    elif pos in {"J", "R"}:
        return COMPARATIVE_LEMMAS.get(token, token)
    return token


def preprocess_review(value):
    """Lowercase, tokenize, remove punctuation, and POS-guide lemmatization."""
    if pd.isna(value):
        value = ""
    lowered = str(value).lower()
    raw_tokens = TOKENIZER.tokenize(lowered)
    tokens = [
        fragment
        for token in raw_tokens
        for fragment in remove_punctuation_from_token(token)
        if fragment
    ]
    if not tokens:
        return ""

    tagged_tokens = nltk.pos_tag(tokens, lang="eng")
    normalized = []
    for token, penn_tag in tagged_tokens:
        if URL_TOKEN_RE.fullmatch(token) or not any(char.isalpha() for char in token):
            normalized.append(token)
        else:
            normalized.append(lemmatize_english_morphology(token, penn_tag))
    return " ".join(normalized)
