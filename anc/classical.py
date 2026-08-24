"""Classical baselines: spectral subtraction, Wiener, and two-mic NLMS.

These are not filler. The problem statement's premise is that these methods
"assume stationary noise characteristics and often introduce artifacts or speech
distortion under rapidly changing conditions". That claim has to be *measured*
on the same evaluation set as the model, or the submission is asserting its own
motivation rather than demonstrating it.

They also carry the demo. The single most persuasive artefact this project can
produce is one 30-second clip containing a gunshot, processed three ways, with
spectrograms side by side.

The NLMS implementation additionally exists to make one specific point: it
cancels the *talker* when speech leaks into the reference microphone, which is
the classical two-mic failure mode. The mixer deliberately models that leakage
(and a non-trivial inter-mic transfer function), so the comparison is honest
rather than rigged.
"""

from __future__ import annotations

import numpy as np

__all__ = ["spectral_subtraction", "wiener_filter", "nlms_cancel", "CLASSICAL_METHODS"]

EPS = 1e-10


def _stft(x, n_fft, hop):
    w = np.hanning(n_fft + 1)[:-1].astype(np.float32)
    pad = (-(len(x) - n_fft)) % hop
    x = np.concatenate([x, np.zeros(pad + n_fft, dtype=np.float32)])
    idx = np.arange(0, len(x) - n_fft + 1, hop)
    frames = np.stack([x[i : i + n_fft] * w for i in idx])
    return np.fft.rfft(frames, axis=-1), w


def _istft(spec, w, hop, length):
    frames = np.fft.irfft(spec, axis=-1) * w
    n_fft = frames.shape[1]
    out = np.zeros((len(frames) - 1) * hop + n_fft, dtype=np.float64)
    norm = np.zeros_like(out)
    for i, f in enumerate(frames):
        out[i * hop : i * hop + n_fft] += f
        norm[i * hop : i * hop + n_fft] += w**2
    out /= np.maximum(norm, 1e-8)
    return out[:length].astype(np.float32)


# --------------------------------------------------------------------------- #
def spectral_subtraction(
    x: np.ndarray,
    sr: int = 16_000,
    n_fft: int = 512,
    hop: int = 256,
    alpha: float = 2.0,
    floor: float = 0.05,
    noise_frames: int = 8,
    adapt: float = 0.98,
) -> np.ndarray:
    """Magnitude spectral subtraction with a spectral floor.

    The noise estimate is a slow running average updated only on low-energy
    frames. That is exactly the assumption that breaks on impulsive noise: a
    gunshot is not represented in the running average (so it is not subtracted),
    and if it *does* leak into the estimate it inflates it, over-subtracting the
    speech that follows. Both artefacts are audible in the output, which is the
    point of keeping this baseline around.
    """
    X, w = _stft(x.astype(np.float32), n_fft, hop)
    mag, phase = np.abs(X), np.angle(X)
    power = mag**2

    noise = power[: max(1, noise_frames)].mean(axis=0)
    thresh = None
    out = np.empty_like(power)
    for t in range(power.shape[0]):
        fr = power[t]
        e = fr.sum()
        thresh = e if thresh is None else 0.9 * thresh + 0.1 * e
        if e < 1.5 * thresh:  # "probably noise-only" -- the fragile assumption
            noise = adapt * noise + (1 - adapt) * fr
        out[t] = np.maximum(fr - alpha * noise, floor * fr)

    return _istft(np.sqrt(out) * np.exp(1j * phase), w, hop, len(x))


def wiener_filter(
    x: np.ndarray,
    sr: int = 16_000,
    n_fft: int = 512,
    hop: int = 256,
    alpha: float = 0.98,
    noise_frames: int = 8,
    min_gain: float = 0.05,
) -> np.ndarray:
    """Wiener gain with decision-directed a-priori SNR (Ephraim-Malah style)."""
    X, w = _stft(x.astype(np.float32), n_fft, hop)
    power = np.abs(X) ** 2
    noise = power[: max(1, noise_frames)].mean(axis=0)

    gains = np.empty_like(power)
    prev = np.zeros_like(noise)
    thresh = None
    for t in range(power.shape[0]):
        fr = power[t]
        e = fr.sum()
        thresh = e if thresh is None else 0.9 * thresh + 0.1 * e
        if e < 1.5 * thresh:
            noise = 0.98 * noise + 0.02 * fr
        post = fr / (noise + EPS)
        prio = alpha * prev + (1 - alpha) * np.maximum(post - 1.0, 0.0)
        g = np.maximum(prio / (1.0 + prio), min_gain)
        gains[t] = g
        prev = g**2 * post

    return _istft(X * gains, w, hop, len(x))


def nlms_cancel(
    primary: np.ndarray,
    reference: np.ndarray,
    taps: int = 256,
    mu: float = 0.1,
    eps: float = 1e-6,
) -> np.ndarray:
    """Classical two-mic adaptive noise cancellation (Widrow NLMS).

    ``e[n] = d[n] - w^T x[n]``, ``w += mu * x[n] * e[n] / (||x||^2 + eps)``

    Convergence time scales with ``taps / mu`` and lands in the hundreds of
    milliseconds -- two orders of magnitude slower than a muzzle blast's 1-3 ms
    rise. The filter has not begun to adapt before the event is over, then spends
    the following few hundred ms mis-adapted to an event that no longer exists.
    That is the mechanism behind the problem statement's complaint, and it is
    directly observable in this output.
    """
    d = np.asarray(primary, dtype=np.float64)
    u = np.asarray(reference, dtype=np.float64)
    n = min(len(d), len(u))
    d, u = d[:n], u[:n]

    w = np.zeros(taps)
    x = np.zeros(taps)
    out = np.empty(n)
    p = eps
    for i in range(n):
        x[1:] = x[:-1]
        x[0] = u[i]
        p += x[0] ** 2 - (x[-1] ** 2 if i >= taps else 0.0)
        y = float(np.dot(w, x))
        e = d[i] - y
        w += (mu * e / (p + eps)) * x
        out[i] = e
    return out.astype(np.float32)


CLASSICAL_METHODS = {
    "spectral_subtraction": spectral_subtraction,
    "wiener": wiener_filter,
}
