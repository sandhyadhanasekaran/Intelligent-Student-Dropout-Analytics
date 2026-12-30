"""
audio_analysis.py - voice and delivery analysis (pitch, volume, pauses).

Uses only NumPy + ffmpeg (no librosa / numba), so it installs easily on Windows.
ffmpeg is found on the system, or comes bundled with the `imageio-ffmpeg` package.
Any audio or video file is first converted to 16 kHz mono WAV, then analysed.
"""

import os
import shutil
import subprocess
import tempfile
import wave
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np

SR = 16000
FRAME = 400            # 25 ms analysis window
HOP = 160              # 10 ms step
LONG_PAUSE_SECONDS = 1.0
MERGE_GAP_SECONDS = 0.3   # gaps shorter than this are normal breathing/word gaps, not pauses


@dataclass
class AudioReport:
    duration_seconds: float = 0.0
    pitch_mean_hz: float = 0.0
    pitch_std_hz: float = 0.0
    volume_mean_db: float = 0.0
    volume_std_db: float = 0.0
    pause_count: int = 0
    total_pause_seconds: float = 0.0
    long_pauses: List[Tuple[float, float]] = field(default_factory=list)
    speaking_ratio: float = 0.0


# ── loading ──────────────────────────────────────────────────────────────────
def _ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _read_wav(path):
    with wave.open(path, "rb") as w:
        ch, width, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    if width == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    elif width == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {width} bytes")
    if ch > 1:
        data = data[: len(data) // ch * ch].reshape(-1, ch).mean(axis=1)
    return data, sr


def load_audio(path: str):
    """Return (mono float32 samples at 16 kHz, 16000) for any audio/video file."""
    exe = _ffmpeg_exe()
    err = "ffmpeg was not found"
    if exe:
        fd, tmp = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            proc = subprocess.run([exe, "-y", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(SR), "-f", "wav", tmp],
                                  capture_output=True)
            if proc.returncode == 0 and os.path.getsize(tmp) > 44:
                return _read_wav(tmp)
            err = proc.stderr.decode(errors="ignore")[-300:] or "ffmpeg could not decode the file"
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
    if path.lower().endswith(".wav"):  # last resort: read the WAV directly
        try:
            data, sr = _read_wav(path)
            if sr != SR and len(data):
                data = np.interp(np.arange(0, len(data), sr / SR), np.arange(len(data)), data).astype(np.float32)
            return data, SR
        except (wave.Error, EOFError, ValueError) as e:
            err = f"not a valid WAV file ({e})"
    raise RuntimeError(f"Could not read audio from '{os.path.basename(path)}': {err}. "
                       "Install the bundled ffmpeg with: pip install imageio-ffmpeg")


# ── analysis helpers ─────────────────────────────────────────────────────────
def _frame_db(y: np.ndarray, win: int, hop: int):
    """Frame loudness in dB (relative to full scale) using a cumulative sum, so it is O(n)."""
    sq = np.concatenate([[0.0], np.cumsum(y.astype(np.float64) ** 2)])
    starts = np.arange(0, max(len(y) - win, 0) + 1, hop)
    energy = (sq[starts + win] - sq[starts]) / win
    return starts, 10 * np.log10(energy + 1e-12)


def _runs(mask: np.ndarray):
    """(start, end) index pairs of consecutive True values (end exclusive)."""
    if not mask.any():
        return []
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def _speech_intervals(db: np.ndarray):
    """Speech = frames within 30 dB of the loud speech level (and above an absolute floor)."""
    ref = np.percentile(db, 95)
    if ref < -55.0:                      # essentially silence / background hiss: there is no speech
        return [], np.zeros(len(db), dtype=bool)
    voiced = db > max(ref - 30.0, -60.0)
    runs = _runs(voiced)
    merged = []
    gap_frames = int(MERGE_GAP_SECONDS / (HOP / SR))
    for s, e in runs:
        if merged and s - merged[-1][1] < gap_frames:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return merged, voiced


def _pitch_track(y: np.ndarray, starts: np.ndarray, fmin=65, fmax=400, win=1024) -> np.ndarray:
    """Autocorrelation pitch estimate for the given frame starts. Returns f0 values (Hz) of voiced frames."""
    starts = starts[starts + win <= len(y)]
    if len(starts) == 0:
        return np.array([])
    lag_min, lag_max = int(SR / fmax), int(SR / fmin)
    window = np.hanning(win).astype(np.float32)
    out = []
    for i in range(0, len(starts), 3000):                       # chunks keep memory small
        idx = starts[i:i + 3000][:, None] + np.arange(win)[None, :]
        fr = y[idx] * window
        fr = fr - fr.mean(axis=1, keepdims=True)
        spec = np.fft.rfft(fr, n=2 * win, axis=1)
        ac = np.fft.irfft(spec * np.conj(spec), axis=1)[:, : lag_max + 1]
        seg = ac[:, lag_min: lag_max + 1]
        k = seg.argmax(axis=1)
        peak = seg[np.arange(len(seg)), k] / (ac[:, 0] + 1e-9)
        ok = peak > 0.35                                       # clearly periodic = voiced
        out.append(SR / (k[ok] + lag_min))
    return np.concatenate(out) if out else np.array([])


# ── public API ───────────────────────────────────────────────────────────────
def analyze_audio(path: str) -> AudioReport:
    y, _ = load_audio(path)
    duration = len(y) / SR
    if duration < 0.5:
        return AudioReport(duration_seconds=round(duration, 2))

    starts, db = _frame_db(y, FRAME, HOP)
    intervals, voiced = _speech_intervals(db)
    if not intervals:
        return AudioReport(duration_seconds=round(duration, 2))

    sec = HOP / SR
    speech_time = sum(e - s for s, e in intervals) * sec
    span = (intervals[-1][1] - intervals[0][0]) * sec
    speaking_ratio = speech_time / span if span > 0 else 0.0

    pauses = []
    for (_, e1), (s2, _) in zip(intervals[:-1], intervals[1:]):
        if (s2 - e1) * sec >= LONG_PAUSE_SECONDS:
            pauses.append((round(float(e1 * sec), 2), round(float(s2 * sec), 2)))
    total_pause = float(sum(b - a for a, b in pauses))

    speech_mask = np.zeros(len(db), dtype=bool)
    for s, e in intervals:
        speech_mask[s:e] = True
    speech_db = db[speech_mask & voiced]
    vol_mean = float(speech_db.mean()) if len(speech_db) else 0.0
    vol_std = float(speech_db.std()) if len(speech_db) else 0.0

    pitch_starts = starts[speech_mask & voiced][::2]            # every 20 ms is plenty
    f0 = _pitch_track(y, pitch_starts)
    if len(f0) >= 10:
        lo, hi = np.percentile(f0, [5, 95])                     # trim octave-jump outliers
        f0 = f0[(f0 >= lo) & (f0 <= hi)]
    pitch_mean = float(f0.mean()) if len(f0) else 0.0
    pitch_std = float(f0.std()) if len(f0) else 0.0

    return AudioReport(
        duration_seconds=round(duration, 2),
        pitch_mean_hz=round(pitch_mean, 1), pitch_std_hz=round(pitch_std, 1),
        volume_mean_db=round(vol_mean, 1), volume_std_db=round(vol_std, 1),
        pause_count=len(pauses), total_pause_seconds=round(total_pause, 2),
        long_pauses=pauses, speaking_ratio=round(float(speaking_ratio), 3),
    )
