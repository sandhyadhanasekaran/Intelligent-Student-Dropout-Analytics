"""
transcription.py - speech-to-text using faster-whisper (runs offline on the CPU after the first model download).

    transcript = transcribe("interview.mp4", model_size="base")
    transcript.full_text, transcript.duration_seconds
"""

from dataclasses import dataclass, field
from typing import Dict, List

# Whisper tends to "clean up" um/uh. A prompt that contains disfluencies nudges it to keep them,
# so the filler-word metrics are not artificially zero. (A hint, not a guarantee.)
_DISFLUENCY_PROMPT = "Umm, let me think, like, hmm... Okay, so, uh, basically, you know, I mean, it is, um, like this."

_MODEL_CACHE: Dict[str, object] = {}


@dataclass
class Transcript:
    full_text: str = ""
    segments: List[dict] = field(default_factory=list)
    duration_seconds: float = 0.0
    language: str = ""


def _get_model(model_size: str):
    if model_size not in _MODEL_CACHE:
        try:
            from faster_whisper import WhisperModel
        except ImportError as e:  # pragma: no cover
            raise ImportError("faster-whisper is not installed. Run: pip install faster-whisper") from e
        # int8 on CPU = small and fast; the first call downloads the model once (needs internet).
        _MODEL_CACHE[model_size] = WhisperModel(model_size, device="cpu", compute_type="int8")
    return _MODEL_CACHE[model_size]


def transcribe(path: str, model_size: str = "base") -> Transcript:
    model = _get_model(model_size)
    segments_iter, info = model.transcribe(
        path, beam_size=1, vad_filter=True, initial_prompt=_DISFLUENCY_PROMPT
    )
    segments = [{"start": float(s.start), "end": float(s.end), "text": s.text.strip()} for s in segments_iter]
    full_text = " ".join(s["text"] for s in segments if s["text"]).strip()
    return Transcript(
        full_text=full_text,
        segments=segments,
        duration_seconds=float(getattr(info, "duration", 0.0) or (segments[-1]["end"] if segments else 0.0)),
        language=str(getattr(info, "language", "") or ""),
    )
