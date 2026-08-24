"""Analysis / synthesis and frequency-scale utilities.

Everything in this module is written so that the offline (whole-utterance) path
and the streaming (frame-at-a-time) path execute *identical* arithmetic.

That is the reason the STFT is hand-rolled from unfold + rfft instead of using
``torch.stft``: torch's ``center=True`` applies reflection padding, which is
non-causal and would silently diverge from the streaming runtime. Chasing that
divergence in week 4 is one of the classic ways this kind of project fails, so
it is designed out here rather than debugged later.

Conventions used throughout the repo
------------------------------------
* Spectra are ``[B, T, F]`` complex, time-major (not the ``[B, F, T]`` that
  torch.stft returns). Frame ``t`` covers input samples ``[t*hop, t*hop+n_fft)``
  of the front-padded signal.
* Analysis and synthesis both use sqrt-Hann. Their product is a periodic Hann
  window, which sums to exactly 1.0 at 50 % overlap, so overlap-add is exact in
  the interior with no normalisation pass.
* Algorithmic latency of the analysis/synthesis pair is ``n_fft`` samples
  (32 ms at 16 kHz with n_fft=512). There is no lookahead anywhere in v1.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor

__all__ = [
    "sqrt_hann",
    "STFT",
    "erb_filterbank",
    "erb_band_index",
    "power_compress",
    "power_uncompress",
    "apply_deep_filter",
    "to_ri",
    "from_ri",
    "ri_mul",
    "hz_to_erb",
    "erb_to_hz",
]


# --------------------------------------------------------------------------- #
# windows
# --------------------------------------------------------------------------- #
def sqrt_hann(win_length: int, device=None, dtype=torch.float32) -> Tensor:
    """sqrt of a periodic Hann window.

    Used for BOTH analysis and synthesis so that ``w_a * w_s == hann``, which
    satisfies COLA at 50 % overlap (sums to 1.0).
    """
    return torch.hann_window(win_length, periodic=True, device=device, dtype=dtype).sqrt()


# --------------------------------------------------------------------------- #
# STFT / iSTFT
# --------------------------------------------------------------------------- #
class STFT(torch.nn.Module):
    """Causal STFT/iSTFT pair with explicit, streamable framing.

    The signal is padded at the *front* with ``n_fft - hop`` zeros so that the
    first frame is complete. No padding is added at the back and no reflection
    padding is used anywhere, so frame ``t`` depends only on samples at or
    before ``t*hop + n_fft``.
    """

    def __init__(self, n_fft: int = 512, hop_length: int = 256, win_length: int | None = None):
        super().__init__()
        win_length = win_length or n_fft
        if win_length != n_fft:
            raise ValueError("v1 assumes win_length == n_fft (keeps OLA/COLA trivially exact)")
        if n_fft % hop_length != 0 or n_fft // hop_length != 2:
            raise ValueError(
                f"v1 assumes 50% overlap (n_fft=2*hop); got n_fft={n_fft} hop={hop_length}"
            )
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.n_freq = n_fft // 2 + 1
        self.pad_front = n_fft - hop_length
        # Tail padding matters: without it the last frame gets only single-window
        # overlap-add coverage and COLA fails over the final `hop` samples. That
        # shows up as a plausible-looking waveform with a corrupted tail, which
        # is easy to miss by ear and poisons every metric computed on it.
        self.pad_back = n_fft - hop_length
        self.register_buffer("window", sqrt_hann(win_length), persistent=False)

    # -- analysis ----------------------------------------------------------- #
    def forward(self, x: Tensor) -> Tensor:
        """``[B, N]`` real waveform -> ``[B, T, F]`` complex spectrum."""
        if x.dim() == 1:
            x = x.unsqueeze(0)
        x = F.pad(x, (self.pad_front, self.pad_back))
        n_frames = max(1, math.ceil((x.shape[-1] - self.n_fft) / self.hop_length) + 1)
        needed = (n_frames - 1) * self.hop_length + self.n_fft
        if x.shape[-1] < needed:
            x = F.pad(x, (0, needed - x.shape[-1]))
        frames = x.unfold(-1, self.n_fft, self.hop_length)  # [B, T, n_fft]
        frames = frames * self.window
        return torch.fft.rfft(frames, n=self.n_fft, dim=-1)  # [B, T, F]

    # -- synthesis ---------------------------------------------------------- #
    def inverse(self, spec: Tensor, length: int | None = None) -> Tensor:
        """``[B, T, F]`` complex -> ``[B, N]`` real waveform."""
        frames = torch.fft.irfft(spec, n=self.n_fft, dim=-1)  # [B, T, n_fft]
        frames = frames * self.window
        b, t, _ = frames.shape
        out_len = (t - 1) * self.hop_length + self.n_fft
        # fold expects [B, C*kernel, L]
        y = F.fold(
            frames.transpose(1, 2),
            output_size=(1, out_len),
            kernel_size=(1, self.n_fft),
            stride=(1, self.hop_length),
        ).reshape(b, out_len)
        y = y[..., self.pad_front:]  # drop the front-pad ramp-up
        if length is not None:
            y = y[..., :length] if y.shape[-1] >= length else F.pad(y, (0, length - y.shape[-1]))
        return y

    def n_frames_for(self, n_samples: int) -> int:
        padded = n_samples + self.pad_front + self.pad_back
        return max(1, math.ceil((padded - self.n_fft) / self.hop_length) + 1)


# --------------------------------------------------------------------------- #
# ERB scale
# --------------------------------------------------------------------------- #
def hz_to_erb(f):
    """Glasberg & Moore ERB-rate scale."""
    if isinstance(f, Tensor):
        return 21.4 * torch.log10(1.0 + 0.00437 * f)
    return 21.4 * math.log10(1.0 + 0.00437 * f)


def erb_to_hz(e):
    if isinstance(e, Tensor):
        return (torch.pow(10.0, e / 21.4) - 1.0) / 0.00437
    return (10.0 ** (e / 21.4) - 1.0) / 0.00437


def erb_band_index(n_freq: int, sr: int, n_bands: int) -> Tensor:
    """Map each FFT bin to an ERB band index. Returns ``[n_freq]`` int64.

    Bands are non-overlapping and tile the whole spectrum (DeepFilterNet-style
    rectangular ERB grouping rather than overlapping triangular filters). This
    makes the inverse mapping a plain gather, which is cheap and exactly
    invertible -- important because the gain path has to expand band gains back
    to bins on every frame.
    """
    if n_bands > n_freq:
        raise ValueError(f"n_bands ({n_bands}) must be <= n_freq ({n_freq})")
    nyq = sr / 2.0
    edges_erb = torch.linspace(hz_to_erb(0.0), hz_to_erb(nyq), n_bands + 1)
    edges_hz = erb_to_hz(edges_erb)
    edges_bin = torch.round(edges_hz / nyq * (n_freq - 1)).long()
    # force strict monotonicity so no band ends up empty
    for i in range(1, n_bands + 1):
        edges_bin[i] = torch.clamp(edges_bin[i], min=edges_bin[i - 1] + 1)
    # if we overran, pull the top edges back down
    overrun = int(edges_bin[-1].item()) - (n_freq - 1)
    if overrun > 0:
        for i in range(n_bands, 0, -1):
            edges_bin[i] = max(int(edges_bin[i].item()) - overrun, int(edges_bin[i - 1].item()) + 1)
            overrun = int(edges_bin[i].item()) - (n_freq - 1 if i == n_bands else int(edges_bin[i].item()))
            if overrun <= 0:
                break
    edges_bin[0] = 0
    edges_bin[-1] = n_freq - 1

    idx = torch.zeros(n_freq, dtype=torch.long)
    for b in range(n_bands):
        lo = int(edges_bin[b].item())
        hi = int(edges_bin[b + 1].item()) if b < n_bands - 1 else n_freq
        idx[lo:hi] = b
    return idx


def erb_filterbank(n_freq: int, sr: int, n_bands: int) -> tuple[Tensor, Tensor]:
    """Return ``(compress_fb, band_index)``.

    ``compress_fb`` is ``[n_freq, n_bands]`` with each column summing to 1, so
    ``energy @ compress_fb`` is the mean energy per band. ``band_index`` is
    ``[n_freq]`` for expanding band gains back to bins via gather.
    """
    idx = erb_band_index(n_freq, sr, n_bands)
    fb = torch.zeros(n_freq, n_bands)
    fb[torch.arange(n_freq), idx] = 1.0
    fb = fb / fb.sum(dim=0, keepdim=True).clamp_min(1.0)
    return fb, idx


# --------------------------------------------------------------------------- #
# compression
# --------------------------------------------------------------------------- #
def power_compress(spec: Tensor, c: float = 0.3, eps: float = 1e-10) -> Tensor:
    """Power-law magnitude compression preserving phase.

    ``y = |x|^c * exp(j*angle(x))``. Compression is applied to features and to
    the training loss; it is the single most reliable perceptual-alignment trick
    in the DNS-challenge literature and costs nothing.
    """
    mag = spec.abs().clamp_min(eps)
    return spec * mag.pow(c - 1.0)


def power_uncompress(spec: Tensor, c: float = 0.3, eps: float = 1e-10) -> Tensor:
    mag = spec.abs().clamp_min(eps)
    return spec * mag.pow(1.0 / c - 1.0)


# --------------------------------------------------------------------------- #
# deep filtering
# --------------------------------------------------------------------------- #
def to_ri(spec: Tensor) -> Tensor:
    """``[B, T, F]`` complex -> ``[B, 2, T, F]`` real (real, imag)."""
    return torch.stack([spec.real, spec.imag], dim=1)


def from_ri(ri: Tensor) -> Tensor:
    """``[B, 2, T, F]`` real -> ``[B, T, F]`` complex."""
    return torch.complex(ri[:, 0], ri[:, 1])


def ri_mul(a: Tensor, b: Tensor, dim: int = 1) -> Tensor:
    """Complex multiply on real tensors carrying (real, imag) along ``dim``."""
    ar, ai = a.narrow(dim, 0, 1), a.narrow(dim, 1, 1)
    br, bi = b.narrow(dim, 0, 1), b.narrow(dim, 1, 1)
    return torch.cat([ar * br - ai * bi, ar * bi + ai * br], dim=dim)


def apply_deep_filter(spec_ri: Tensor, coefs_ri: Tensor, lookahead: int = 0) -> Tensor:
    """Multi-frame complex FIR filtering, per frequency bin.

    ``out[t, f] = sum_i coefs[i, t, f] * spec[t + lookahead - i, f]``

    This is the mechanism that lets the model reconstruct a harmonic that a
    transient partially masked: a per-bin scalar mask can only rescale what is
    already there, whereas an FIR across neighbouring frames can pull the fine
    structure back out of adjacent frames. It is the architectural counterpart
    of the transient-weighted loss.

    Operates on **real** tensors carrying (real, imag) rather than on torch
    complex dtypes, because ``torch.complex`` and complex multiply do not
    survive ONNX export -- and ONNX/TensorRT conversion is a hard requirement
    here, not a nice-to-have.

    Args:
        spec_ri:  ``[B, 2, T, F]``
        coefs_ri: ``[B, 2, order, T, F]``
        lookahead: frames of future context. v1 uses 0 -- the streaming runtime
            asserts this, since anything >0 requires an output delay line.
    """
    order = coefs_ri.shape[2]
    pad_front = order - 1 - lookahead
    if pad_front < 0:
        raise ValueError("lookahead must be < order")
    padded = F.pad(spec_ri, (0, 0, pad_front, lookahead))  # pad along T
    t = spec_ri.shape[2]
    out = torch.zeros_like(spec_ri)
    for i in range(order):
        start = order - 1 - i
        seg = padded[:, :, start : start + t]
        out = out + ri_mul(coefs_ri[:, :, i], seg, dim=1)
    return out
