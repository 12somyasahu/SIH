"""Training objectives.

The headline decision here is that **SI-SNR is not the primary loss**, which is
a deliberate departure from what the problem statement lists first. Two
independent lines of evidence:

* The Aug-2024 controlled comparison of six architectures across SNR bands down
  to -20 dB found multi-scale and multi-target objectives clearly beat SI-SDR,
  and that gap widens as SNR falls (arXiv 2408.14582).
* Loss-function surveys put the correlation between SI-SNR and PESQ below 0.9,
  and note its guiding effect *degrades* as the model improves -- it stops being
  informative exactly where the last few tenths of PESQ are won.

There is also a mechanism specific to this problem. SI-SNR is a single
energy-dominated scalar over the whole utterance. A 3 ms gunshot occupies
~0.03 % of a 10 s clip's duration but a large share of its energy, so the
gradient concentrates on a handful of frames and the cheapest way to satisfy it
is to zero those frames -- taking the speech in them along. That scores well and
punches an audible hole through the talker at exactly the moment that matters.

SI-SNR is still computed and reported as a metric (the acceptance criteria are
written in SNR), just not optimised directly.

Composite = compressed complex spectral + multi-resolution STFT (short windows)
+ an onset-weighted term that up-weights the 200 ms following each transient.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

__all__ = [
    "compressed_complex_loss",
    "MultiResSTFTLoss",
    "onset_weights",
    "EnhancementLoss",
    "si_snr",
]

EPS = 1e-8


# --------------------------------------------------------------------------- #
def si_snr(est: Tensor, ref: Tensor, eps: float = EPS) -> Tensor:
    """Scale-invariant SNR in dB. Reported, not optimised -- see module docstring."""
    est = est - est.mean(dim=-1, keepdim=True)
    ref = ref - ref.mean(dim=-1, keepdim=True)
    proj = (est * ref).sum(-1, keepdim=True) * ref / (ref.pow(2).sum(-1, keepdim=True) + eps)
    noise = est - proj
    return 10 * torch.log10(proj.pow(2).sum(-1) / (noise.pow(2).sum(-1) + eps) + eps)


# --------------------------------------------------------------------------- #
def compressed_complex_loss(
    est_ri: Tensor, ref_ri: Tensor, c: float = 0.3, alpha: float = 0.5, eps: float = 1e-10
) -> Tensor:
    """Power-law-compressed magnitude + complex loss on ``[B, 2, T, F]`` spectra.

    Compression by c~=0.3 is the single most reliable perceptual-alignment trick
    in the DNS-challenge literature: it stops loud bins from dominating and
    weights the quiet spectral detail that intelligibility actually rides on.
    The complex term is what forces phase to be estimated rather than copied.
    """
    def comp(x: Tensor) -> tuple[Tensor, Tensor]:
        mag = (x[:, 0].pow(2) + x[:, 1].pow(2)).clamp_min(eps).sqrt()
        cm = mag.pow(c)
        scale = (cm / mag).unsqueeze(1)
        return cm, x * scale

    est_mag, est_c = comp(est_ri)
    ref_mag, ref_c = comp(ref_ri)
    mag_loss = F.mse_loss(est_mag, ref_mag)
    cplx_loss = F.mse_loss(est_c, ref_c)
    return alpha * mag_loss + (1.0 - alpha) * cplx_loss


# --------------------------------------------------------------------------- #
class MultiResSTFTLoss(nn.Module):
    """Spectral-convergence + log-magnitude loss at several STFT resolutions.

    Window set is shifted **short** relative to the usual {512, 1024, 2048}.
    Short windows resolve time, long windows resolve frequency; a 3 ms transient
    is simply invisible to a 2048-sample window at 16 kHz (128 ms). Buying
    temporal resolution is the entire point here.
    """

    def __init__(self, ffts: tuple[int, ...] = (128, 256, 512), hop_ratio: float = 0.25):
        super().__init__()
        self.ffts = ffts
        self.hops = [max(1, int(n * hop_ratio)) for n in ffts]
        for n in ffts:
            self.register_buffer(f"w{n}", torch.hann_window(n), persistent=False)

    def forward(self, est: Tensor, ref: Tensor) -> Tensor:
        total = est.new_zeros(())
        for n, hop in zip(self.ffts, self.hops):
            w = getattr(self, f"w{n}")
            e = torch.stft(est, n, hop, window=w, return_complex=True).abs()
            r = torch.stft(ref, n, hop, window=w, return_complex=True).abs()
            sc = torch.norm(r - e, p="fro") / (torch.norm(r, p="fro") + EPS)
            mag = F.l1_loss(torch.log(e.clamp_min(EPS)), torch.log(r.clamp_min(EPS)))
            total = total + sc + mag
        return total / len(self.ffts)


# --------------------------------------------------------------------------- #
def onset_weights(
    noise: Tensor,
    n_fft: int,
    hop: int,
    beta: float = 4.0,
    decay_frames: int = 12,
) -> Tensor:
    """Per-frame loss weights derived from transient onsets in the noise track.

    Returns ``[B, T]`` with baseline 1.0, rising to ~``1 + beta`` on frames where
    the noise energy jumps, and decaying over ``decay_frames`` afterwards
    (12 frames at a 16 ms hop ~= 200 ms -- the window where a model that gated
    the transient leaves an audible hole in the speech).

    Computed from the *noise* signal, which is available at training time
    because the mixer produced it. That is cheaper and far more reliable than
    trying to detect onsets in the mixture.
    """
    with torch.no_grad():
        w = torch.hann_window(n_fft, device=noise.device)
        e = torch.stft(noise, n_fft, hop, window=w, return_complex=True).abs().pow(2).sum(1)
        e = torch.log10(e.clamp_min(1e-10))                        # [B, T]
        d = F.relu(e[:, 1:] - e[:, :-1])
        d = F.pad(d, (1, 0))
        # normalise per-utterance so the weight means the same thing at any level
        d = d / (d.amax(dim=1, keepdim=True) + EPS)
        # causal exponential smear forwards in time
        k = torch.exp(-torch.arange(decay_frames, device=noise.device, dtype=d.dtype) / (decay_frames / 3.0))
        smear = F.conv1d(F.pad(d, (decay_frames - 1, 0)).unsqueeze(1), k.flip(0).view(1, 1, -1)).squeeze(1)
        smear = smear / (smear.amax(dim=1, keepdim=True) + EPS)
        return 1.0 + beta * smear


# --------------------------------------------------------------------------- #
@dataclass
class LossWeights:
    spectral: float = 1.0
    mrstft: float = 0.5
    transient: float = 1.0     # set 0.0 to ablate -- this is the headline ablation
    sisnr: float = 0.0         # available, off by default; see module docstring


class EnhancementLoss(nn.Module):
    def __init__(
        self,
        n_fft: int = 512,
        hop: int = 256,
        weights: LossWeights | None = None,
        compress_c: float = 0.3,
        beta: float = 4.0,
    ):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        self.w = weights or LossWeights()
        self.c = compress_c
        self.beta = beta
        self.mrstft = MultiResSTFTLoss()

    def forward(
        self,
        est_ri: Tensor,
        ref_ri: Tensor,
        est_wav: Tensor | None = None,
        ref_wav: Tensor | None = None,
        noise_wav: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, float]]:
        parts: dict[str, float] = {}
        total = est_ri.new_zeros(())

        if self.w.spectral:
            l = compressed_complex_loss(est_ri, ref_ri, self.c)
            total = total + self.w.spectral * l
            parts["spectral"] = float(l.detach())

        if self.w.transient and noise_wav is not None:
            wts = onset_weights(noise_wav, self.n_fft, self.hop, self.beta)  # [B, T']
            t = min(wts.shape[1], est_ri.shape[2])
            wts = wts[:, :t]
            e, r = est_ri[:, :, :t], ref_ri[:, :, :t]
            mag_e = (e[:, 0].pow(2) + e[:, 1].pow(2)).clamp_min(1e-10).pow(self.c / 2)
            mag_r = (r[:, 0].pow(2) + r[:, 1].pow(2)).clamp_min(1e-10).pow(self.c / 2)
            per_frame = (mag_e - mag_r).pow(2).mean(dim=-1)                  # [B, T]
            l = (per_frame * wts).sum() / (wts.sum() + EPS)
            total = total + self.w.transient * l
            parts["transient"] = float(l.detach())

        if self.w.mrstft and est_wav is not None:
            l = self.mrstft(est_wav, ref_wav)
            total = total + self.w.mrstft * l
            parts["mrstft"] = float(l.detach())

        if self.w.sisnr and est_wav is not None:
            l = -si_snr(est_wav, ref_wav).mean()
            total = total + self.w.sisnr * l
            parts["sisnr"] = float(l.detach())

        parts["total"] = float(total.detach())
        return total, parts
