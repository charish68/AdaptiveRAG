"""Deterministic lexical, numeric, and polarity helpers for evidence evaluation."""

from __future__ import annotations

import re

STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can",
        "could", "did", "do", "does", "for", "from", "had", "has", "have", "he",
        "her", "his", "how", "i", "if", "in", "into", "is", "it", "its", "may",
        "might", "more", "most", "much", "must", "no", "not", "of", "on", "or",
        "our", "out", "over", "she", "should", "so", "some", "such", "than",
        "that", "the", "their", "them", "then", "there", "these", "they", "this",
        "those", "through", "to", "too", "under", "up", "very", "was", "we",
        "were", "what", "when", "where", "which", "who", "whom", "whose", "why",
        "will", "with", "would", "you", "your",
    }
)

NEGATION_MARKERS: frozenset[str] = frozenset(
    {
        "no", "not", "never", "none", "neither", "nor", "nothing", "nowhere",
        "cannot", "cant", "didnt", "doesnt", "dont", "isnt", "wasnt", "werent",
        "havent", "hasnt", "hadnt", "wont", "wouldnt", "shouldnt", "couldnt",
        "false", "incorrect", "untrue", "denied", "refuted", "without",
    }
)

ABSTENTION_PHRASES: tuple[str, ...] = (
    "insufficient evidence",
    "not enough information",
    "does not contain enough information",
    "does not provide enough information",
    "cannot be determined from the provided",
    "cannot answer based on the provided",
    "no evidence passages retrieved",
    "i do not know",
    "i don't know",
)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")
_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def tokenize_terms(text: str, *, drop_stopwords: bool = True) -> list[str]:
    """Extract normalized lowercase alphanumeric tokens in appearance order."""
    tokens = _TOKEN_RE.findall(text.lower())
    cleaned = [tok.replace("'", "") for tok in tokens]
    if not drop_stopwords:
        return cleaned
    return [tok for tok in cleaned if (tok not in STOPWORDS and len(tok) > 1) or tok.isdigit()]


def content_term_set(text: str) -> set[str]:
    """Return unique non-stopword normalized content terms."""
    return set(tokenize_terms(text, drop_stopwords=True))


def extract_numbers(text: str) -> set[str]:
    """Extract normalized numeric tokens (years, counts, decimals, percentages)."""
    return {match.replace(",", "") for match in _NUMBER_RE.findall(text)}


def split_sentences(text: str) -> list[str]:
    """Split text deterministically into non-empty sentence-like spans."""
    return [part.strip() for part in _SENTENCE_SPLIT_RE.split(text) if part.strip()]


def has_negation(text: str) -> bool:
    """Return ``True`` if ``text`` contains explicit negation or refutation markers."""
    raw_tokens = {tok.replace("'", "") for tok in _TOKEN_RE.findall(text.lower())}
    return bool(raw_tokens & NEGATION_MARKERS)


def contains_abstention_phrase(answer: str) -> bool:
    """Return ``True`` if the generated text explicitly states insufficient evidence."""
    lowered = answer.strip().lower()
    if not lowered:
        return True
    return any(phrase in lowered for phrase in ABSTENTION_PHRASES)
