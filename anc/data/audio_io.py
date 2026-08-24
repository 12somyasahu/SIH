"""Audio loading with resampling, offsets and no librosa dependency.

Deliberately thin: soundfile for I/O, scipy.signal.resample_poly for rate
conversion. librosa pulls in numba and a long import time, which is felt on
every DataLoader worker start -- and on Windows workers are *spawned*, not
forked, so every worker pays the full import cost of this module.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

__all__ = ["load_audio", "probe", "AudioInfo", "rms", "active_rms", "peak_normalise"]

EPS = 1e-10


class AudioInfo:
    __slots__ = ("frames", "samplerate", "channels", "duration")

    def __init__(self, frames: int, samplerate: int, channels: int):
        self.frames = frames
        self.samplerate = samplerate
        self.channels = channels
        self.duration = frames / samplerate if samplerate else 0.0

    def __repr__(self) -> str:
        return f"AudioInfo(dur={self.duration:.2f}s sr={self.samplerate} ch={self.channels})"


@lru_cache(maxsize=65536)
def probe(path: str) -> AudioInfo:
    """Cheap header read -- no decode. Cached because manifest building and the
    sampler both hit the same files repeatedly."""
    info = sf.info(path)
    return AudioInfo(info.frames, info.samplerate, info.channels)


def load_audio(
    path: str | Path,
    sr: int,
    offset: float = 0.0,
    duration: float | None = None,
    mono: bool = True,
) -> np.ndarray:
    """Load (a slice of) an audio file as float32, resampled to ``sr``.

    Offset/duration are given in seconds *at the target rate* and translated to
    native frames, so callers never have to think about the source rate.
    """
    path = str(path)
    info = probe(path)
    native_sr = info.samplerate

    start = int(round(offset * native_sr))
    frames = -1 if duration is None else int(math.ceil(duration * native_sr))

    with sf.SoundFile(path) as f:
        f.seek(min(start, max(info.frames - 1, 0)))
        x = f.read(frames=frames, dtype="float32", always_2d=True)

    if mono and x.shape[1] > 1:
        x = x.mean(axis=1, keepdims=True)
    x = x[:, 0] if mono else x.T

    if native_sr != sr:
        g = math.gcd(int(native_sr), int(sr))
        x = resample_poly(x, sr // g, native_sr // g, axis=-1).astype(np.float32)

    if duration is not None:
        want = int(round(duration * sr))
        x = _fit(x, want)
    return np.ascontiguousarray(x, dtype=np.float32)


def _fit(x: np.ndarray, n: int) -> np.ndarray:
    """Loop-pad or truncate to exactly n samples along the last axis."""
    cur = x.shape[-1]
    if cur == n:
        return x
    if cur > n:
        return x[..., :n]
    if cur == 0:
        return np.zeros(x.shape[:-1] + (n,), dtype=np.float32)
    reps = int(math.ceil(n / cur))
    return np.concatenate([x] * reps, axis=-1)[..., :n]


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + EPS))


def active_rms(x: np.ndarray, sr: int, frame_ms: float = 20.0, thresh_db: float = -40.0) -> float:
    """Speech-active RMS, in the spirit of ITU-T P.56.

    Plain RMS over an utterance is dominated by its pauses, so mixing noise
    against it silently makes the effective SNR during speech higher than the
    label says. Measuring only over frames within ``thresh_db`` of the loudest
    frame keeps the SNR label honest -- which matters here because the whole
    evaluation is stratified by SNR.
    """
    n = max(1, int(sr * frame_ms / 1000.0))
    pad = (-len(x)) % n
    if pad:
        x = np.concatenate([x, np.zeros(pad, dtype=x.dtype)])
    frames = x.reshape(-1, n)
    fr = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1) + EPS)
    peak = fr.max()
    if peak <= EPS:
        return EPS
    mask = fr > peak * (10.0 ** (thresh_db / 20.0))
    if not mask.any():
        mask = fr >= peak
    return float(np.sqrt(np.mean(fr[mask] ** 2)))


def peak_normalise(x: np.ndarray, peak: float = 0.99) -> np.ndarray:
    m = float(np.abs(x).max())
    return x if m <= EPS else (x * (peak / m)).astype(np.float32)
