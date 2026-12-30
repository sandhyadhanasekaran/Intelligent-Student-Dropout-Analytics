"""
nlp_analysis.py - language analysis of the transcript.

Measures: word counts, vocabulary richness, speaking pace (WPM), filler words,
sentiment (VADER) and relevance to a job description (TF-IDF cosine similarity + keyword coverage).
"""

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional

FILLERS = ["you know", "i mean", "sort of", "kind of", "umm", "uhh", "um", "uh", "erm", "er",
           "like", "basically", "actually", "literally", "honestly"]
_FILLER_RE = re.compile(r"\b(" + "|".join(sorted(map(re.escape, FILLERS), key=len, reverse=True)) + r")\b")

# words that appear in almost every job description and say nothing about the skills needed
_GENERIC_JD_WORDS = {
    "looking", "skilled", "strong", "skills", "skill", "experience", "experienced", "role", "team", "work",
    "working", "candidate", "ability", "able", "required", "requirements", "responsibilities", "must", "good",
    "excellent", "knowledge", "understanding", "years", "year", "preferred", "plus", "join", "company",
    "opportunity", "including", "etc", "will", "need", "needs", "seeking", "hire", "hiring", "position",
}


@dataclass
class NLPReport:
    word_count: int = 0
    unique_word_count: int = 0
    vocabulary_richness: float = 0.0     # unique / total words (type-token ratio)
    vocabulary_index: float = 0.0        # unique / sqrt(total): fairer for long answers
    words_per_minute: float = 0.0
    filler_word_count: int = 0
    filler_ratio: float = 0.0
    filler_word_breakdown: Dict[str, int] = field(default_factory=dict)
    sentiment_label: str = "Neutral"
    sentiment_compound: float = 0.0
    job_match_score: Optional[float] = None   # 0-100, None when no job description was given
    cosine_similarity: float = 0.0
    matched_keywords: List[str] = field(default_factory=list)
    missing_keywords: List[str] = field(default_factory=list)


def _stopwords():
    try:
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
        return set(ENGLISH_STOP_WORDS)
    except Exception:  # pragma: no cover
        return {"a", "an", "the", "and", "or", "of", "in", "to", "for", "with", "on", "at", "is", "are", "we", "you", "i"}


def _sentiment(text: str):
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        compound = SentimentIntensityAnalyzer().polarity_scores(text)["compound"]
    except Exception:
        return "Neutral", 0.0   # VADER not installed: stay neutral rather than crash
    label = "Positive" if compound >= 0.05 else ("Negative" if compound <= -0.05 else "Neutral")
    return label, round(float(compound), 3)


def _tokens(text: str):
    return [t.rstrip(".") for t in re.findall(r"[a-z][a-z0-9+#.]*", text.lower()) if t.rstrip(".")]


def _jd_keywords(job_description: str, top_n: int = 12) -> List[str]:
    stop = _stopwords() | _GENERIC_JD_WORDS
    seen, order = Counter(), []
    for tok in _tokens(job_description):
        if len(tok) < 3 or tok in stop:
            continue
        if tok not in seen:
            order.append(tok)
        seen[tok] += 1
    position = {t: i for i, t in enumerate(order)}          # first appearance breaks ties
    return sorted(order, key=lambda t: (-seen[t], position[t]))[:top_n]


def _present(keyword: str, tokens: set) -> bool:
    return keyword in tokens or keyword + "s" in tokens or (keyword.endswith("s") and keyword[:-1] in tokens)


def _cosine(job_description: str, text: str) -> float:
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        m = TfidfVectorizer(stop_words="english", ngram_range=(1, 2)).fit_transform([job_description, text])
        return float(cosine_similarity(m[0], m[1])[0][0])
    except Exception:
        return 0.0


def analyze_transcript(text: str, duration_seconds: float, job_description: str = "") -> NLPReport:
    words = re.findall(r"[A-Za-z']+", (text or "").lower())
    total = len(words)
    report = NLPReport()
    if total == 0:
        return report

    unique = len(set(words))
    report.word_count = total
    report.unique_word_count = unique
    report.vocabulary_richness = round(unique / total, 3)
    report.vocabulary_index = round(unique / math.sqrt(total), 2)
    report.words_per_minute = round(total / (duration_seconds / 60), 1) if duration_seconds and duration_seconds > 0 else 0.0

    fillers = Counter(m.group(1) for m in _FILLER_RE.finditer((text or "").lower()))
    report.filler_word_breakdown = dict(fillers.most_common())
    report.filler_word_count = int(sum(fillers.values()))
    report.filler_ratio = round(report.filler_word_count / total, 4)

    report.sentiment_label, report.sentiment_compound = _sentiment(text)

    if job_description and job_description.strip():
        keywords = _jd_keywords(job_description)
        tokens = set(_tokens(text))
        report.matched_keywords = [k for k in keywords if _present(k, tokens)]
        report.missing_keywords = [k for k in keywords if k not in report.matched_keywords]
        coverage = len(report.matched_keywords) / len(keywords) if keywords else 0.0
        report.cosine_similarity = round(_cosine(job_description, text), 3)
        # half semantic similarity (0.45 or more counts as a full match), half keyword coverage
        report.job_match_score = round(100 * (0.5 * min(1.0, report.cosine_similarity / 0.45) + 0.5 * coverage), 1)
    return report
