"""
scoring.py - turns the raw measurements into three transparent 0-100 scores.

    Communication = 0.35 pace + 0.40 filler words + 0.25 vocabulary
    Confidence    = pitch variation + pauses/flow + volume consistency (+ face presence = 20% when video exists)
    Content       = job-description match (neutral 60 if no job description was supplied)
    Overall       = 0.35 * Communication + 0.30 * Confidence + 0.35 * Content

Every score is rule-based, so each one can be traced back to a measurable signal. Tune the numbers below
if you have real labelled interviews to calibrate against.
"""

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

W_COMMUNICATION, W_CONFIDENCE, W_CONTENT = 0.35, 0.30, 0.35
NEUTRAL_CONTENT = 60.0


def _curve(x, xs, ys):
    """Piecewise-linear score; values outside the range stay at the end value."""
    return float(np.interp(x, xs, ys))


@dataclass
class Scores:
    communication_score: float = 0.0
    confidence_score: float = 0.0
    content_score: float = 0.0
    overall_score: float = 0.0
    feedback: List[str] = field(default_factory=list)
    breakdown: Dict[str, float] = field(default_factory=dict)


def compute_scores(nlp, audio, video) -> Scores:
    if nlp.word_count == 0:   # nothing was said: do not invent a score
        return Scores(feedback=["No speech was detected in the recording, so no scores could be computed."])
    b: Dict[str, float] = {}

    # ── Communication ──
    b["Speaking pace"] = _curve(nlp.words_per_minute, [0, 60, 120, 160, 230, 400], [0, 0, 100, 100, 0, 0])
    b["Filler words"] = _curve(nlp.filler_ratio, [0.0, 0.01, 0.10], [100, 100, 0])
    vocab_idx = getattr(nlp, "vocabulary_index", 0.0)
    b["Vocabulary"] = (_curve(vocab_idx, [3, 7], [0, 100]) if vocab_idx
                       else _curve(nlp.vocabulary_richness, [0.25, 0.60], [0, 100]))
    communication = 0.35 * b["Speaking pace"] + 0.40 * b["Filler words"] + 0.25 * b["Vocabulary"]

    # ── Confidence ──
    b["Pitch variation"] = 50.0 if audio.pitch_mean_hz <= 0 else _curve(audio.pitch_std_hz, [8, 25], [20, 100])
    minutes = max(audio.duration_seconds / 60.0, 1e-6)
    pause_rate = audio.pause_count / minutes
    b["Pauses and flow"] = (0.6 * _curve(pause_rate, [1, 6], [100, 0])
                            + 0.4 * _curve(audio.speaking_ratio, [0.45, 0.80], [0, 100]))
    b["Volume"] = (0.7 * _curve(audio.volume_std_db, [5, 12], [100, 20])
                   + 0.3 * _curve(audio.volume_mean_db, [-45, -30], [0, 100]))
    has_video = video is not None and getattr(video, "frames_sampled", 0) > 0
    if has_video:
        b["Face presence"] = _curve(video.face_presence_ratio, [0.3, 0.85], [20, 100])
        confidence = (0.30 * b["Pitch variation"] + 0.30 * b["Pauses and flow"]
                      + 0.20 * b["Volume"] + 0.20 * b["Face presence"])
    else:
        confidence = 0.375 * b["Pitch variation"] + 0.375 * b["Pauses and flow"] + 0.25 * b["Volume"]

    # ── Content relevance ──
    if nlp.job_match_score is None:
        content = NEUTRAL_CONTENT
    else:
        content = float(nlp.job_match_score)
    b["Job relevance"] = content

    overall = W_COMMUNICATION * communication + W_CONFIDENCE * confidence + W_CONTENT * content

    return Scores(
        communication_score=round(communication, 1), confidence_score=round(confidence, 1),
        content_score=round(content, 1), overall_score=round(overall, 1),
        feedback=_feedback(nlp, audio, video, has_video, b), breakdown={k: round(v, 1) for k, v in b.items()},
    )


def _feedback(nlp, audio, video, has_video, b) -> List[str]:
    out: List[str] = []
    wpm = nlp.words_per_minute
    if wpm and wpm < 110:
        out.append(f"Speaking pace is slow ({wpm:.0f} words per minute). Aim for about 120-160 so answers sound energetic.")
    elif wpm > 170:
        out.append(f"Speaking pace is fast ({wpm:.0f} words per minute). Slow down slightly and pause between points.")
    elif wpm:
        out.append(f"Good speaking pace ({wpm:.0f} words per minute).")

    if nlp.filler_ratio > 0.03:
        top = ", ".join(f"'{w}'" for w in list(nlp.filler_word_breakdown)[:3])
        out.append(f"Filler words make up {nlp.filler_ratio * 100:.1f}% of speech (mostly {top}). Replace them with a short silent pause.")
    elif nlp.word_count:
        out.append("Very few filler words, so the delivery sounds clean.")

    if b["Vocabulary"] < 45:
        out.append("Vocabulary is repetitive. Use more varied, specific words and concrete examples.")

    if audio.pitch_mean_hz > 0 and audio.pitch_std_hz < 12:
        out.append("Voice is fairly monotone. Vary pitch and emphasis on key points to sound more engaged.")
    elif audio.pitch_mean_hz > 0:
        out.append("Voice has healthy variation in pitch.")

    if audio.pause_count >= 3 and audio.duration_seconds > 0 and audio.pause_count / (audio.duration_seconds / 60) > 3:
        out.append(f"{audio.pause_count} long pauses ({audio.total_pause_seconds:.0f}s in total). Prepare structured answers (for example STAR) to keep the flow.")
    if audio.volume_std_db > 9:
        out.append("Volume changes a lot. Keep a steadier distance from the microphone and a consistent level.")
    if audio.volume_mean_db and audio.volume_mean_db < -40:
        out.append("Audio is very quiet. Speak up or move closer to the microphone.")

    if has_video:
        if video.face_presence_ratio < 0.6:
            out.append("Face was visible in only part of the video. Keep your face centred and well lit in the frame.")
        else:
            out.append("Good on-camera presence: the face stays in frame.")

    if nlp.job_match_score is None:
        out.append("No job description was supplied, so content relevance is a neutral 60. Paste one to measure relevance.")
    else:
        if nlp.missing_keywords:
            out.append("Job-relevant skills not mentioned: " + ", ".join(nlp.missing_keywords[:6]) + ". Work them into your answers if you have them.")
        if nlp.matched_keywords:
            out.append("Matched job keywords: " + ", ".join(nlp.matched_keywords[:6]) + ".")
    if nlp.sentiment_label == "Negative":
        out.append("The overall tone sounded negative. Frame experiences positively and focus on what you learned.")
    return out
