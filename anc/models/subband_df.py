"""SubBandDF -- the enhancement model.

Design rationale (long form in docs/DECISIONS.md):

* **Two-stage output.** Stage 1 predicts a real gain per ERB band and applies it
  across the whole spectrum -- cheap, and it does the bulk of the work on
  stationary and slowly-varying noise. Stage 2 predicts a complex multi-frame
  FIR ("deep filter") over the low bins only and applies it on top. Stage 2 is
  what buys transient performance: a per-bin scalar mask cannot rebuild a
  harmonic that a gunshot partially masked, but a filter across neighbouring
  frames can.
* **Complex domain throughout.** The deep filter and the training loss are both
  complex, so phase is estimated rather than copied from the noisy input.
* **Sub-band + full-band.** The dual-path core runs a bidirectional GRU across
  frequency (local / sub-band structure) and a causal GRU across time
  (global / full-band temporal context).
* **Optional reference channel.** ``n_mics=2`` concatenates reference-mic
  features at the input. The model can learn the speech-leakage transfer
  function -- exactly the failure mode that makes classical NLMS cancel the
  talker instead of the noise.
* **Strictly causal, no lookahead.** v1 fixes ``df_lookahead=0`` so the
  streaming runtime needs no output delay line. Algorithmic latency is the
  32 ms STFT window and nothing else.

Everything runs on **real** tensors carrying (real, imag) in a channel
dimension, never on ``torch.complex``. Complex dtypes do not survive ONNX
export, and ONNX/TensorRT conversion is a stated requirement of the problem,
so it is designed in rather than retrofitted. Complex convenience wrappers are
provided for training and evaluation code, which do not care about export.

State is a **flat tuple of real tensors** in a fixed documented order, for the
same reason: it maps one-to-one onto ONNX graph inputs/outputs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
from torch import Tensor

from ..audio import STFT, apply_deep_filter, erb_filterbank, from_ri, ri_mul, to_ri
from .layers import CausalConv2d, DualPathBlock, FreqUpsample, GroupedLinear

__all__ = ["SubBandDF", "SubBandDFConfig"]

# Feature-extraction epsilon. Deliberately fp16-representable (fp16 subnormals
# bottom out near 6e-8) so the value survives even if this ever runs outside the
# fp32 guard in _features. See the note there.
_FEAT_EPS = 1e-6


@dataclass
class SubBandDFConfig:
    sample_rate: int = 16_000
    n_fft: int = 512
    hop_length: int = 256

    n_erb: int = 32
    df_bins: int = 96          # 96 bins @ 31.25 Hz ~= 3.0 kHz -- where voiced
    df_order: int = 5          # harmonics and transient smearing both live
    df_lookahead: int = 0      # v1: strictly causal

    n_mics: int = 1            # 2 == primary + reference
    conv_ch: int = 48
    gru_hidden: int = 64
    n_blocks: int = 2
    compress_c: float = 0.3

    # Gain floor. Stops stage 1 from hard-gating, which is what produces the
    # "hole punched through the speech after every shot" failure mode that a
    # plain SI-SNR objective actively rewards.
    min_gain: float = 0.05

    encoder_strides: tuple[int, ...] = field(default_factory=lambda: (2, 2))


class SubBandDF(nn.Module):
    def __init__(self, cfg: SubBandDFConfig | None = None, **kw):
        super().__init__()
        cfg = cfg or SubBandDFConfig(**kw)
        self.cfg = cfg
        self.stft = STFT(cfg.n_fft, cfg.hop_length)
        self.n_freq = self.stft.n_freq

        if cfg.df_bins > self.n_freq:
            raise ValueError(f"df_bins {cfg.df_bins} > n_freq {self.n_freq}")
        if cfg.df_lookahead != 0:
            raise ValueError("v1 supports df_lookahead=0 only (see docs/DECISIONS.md)")

        fb, band_idx = erb_filterbank(self.n_freq, cfg.sample_rate, cfg.n_erb)
        self.register_buffer("erb_fb", fb, persistent=False)              # [F, Ne]
        self.register_buffer("erb_band_idx", band_idx, persistent=False)  # [F]

        c = cfg.conv_ch

        # ---- ERB encoder -------------------------------------------------- #
        enc, ch_in, bands, band_trace = [], cfg.n_mics, cfg.n_erb, [cfg.n_erb]
        for s in cfg.encoder_strides:
            enc.append(CausalConv2d(ch_in, c, kernel=(2, 3), stride_f=s))
            ch_in = c
            bands = (bands + 2 - 3) // s + 1
            band_trace.append(bands)
        enc.append(CausalConv2d(c, c, kernel=(2, 3), stride_f=1))
        band_trace.append(bands)
        self.encoder = nn.ModuleList(enc)
        self.core_bands = bands
        self._enc_band_trace = band_trace  # input width of each encoder layer

        # ---- dual-path core ----------------------------------------------- #
        self.blocks = nn.ModuleList(
            [DualPathBlock(c, cfg.gru_hidden) for _ in range(cfg.n_blocks)]
        )

        # ---- stage 1: ERB gain decoder ------------------------------------ #
        self.gain_decoder = nn.ModuleList(
            [FreqUpsample(c, c, stride_f=s) for s in reversed(cfg.encoder_strides)]
        )
        self.gain_head = nn.Conv2d(c, 1, kernel_size=1)

        # ---- stage 2: deep filter head ------------------------------------ #
        self.df_expand = GroupedLinear(self.core_bands, cfg.df_bins)
        self.df_in = CausalConv2d(2 * cfg.n_mics, c // 2, kernel=(2, 3), stride_f=1)
        self.df_fuse = CausalConv2d(c + c // 2, c, kernel=(2, 3), stride_f=1)
        self.df_head = nn.Conv2d(c, 2 * cfg.df_order, kernel_size=1)

    # ------------------------------------------------------------------ #
    # state -- flat tuple, fixed order (ONNX-friendly)
    # ------------------------------------------------------------------ #
    def state_spec(self) -> list[tuple[str, tuple[int, ...]]]:
        """Names and per-item shapes (batch omitted) of the state tuple.

        Order: encoder caches, dual-path GRU states, df conv caches, df history.
        The ONNX exporter consumes this directly, so it is the single source of
        truth for the graph's state I/O.
        """
        cfg = self.cfg
        spec: list[tuple[str, tuple[int, ...]]] = []
        for i, layer in enumerate(self.encoder):
            spec.append((f"enc{i}", (layer.in_ch, layer.cache_frames, self._enc_band_trace[i])))
        for i, blk in enumerate(self.blocks):
            spec.append((f"gru{i}", (1, self.core_bands, blk.hidden)))  # note: dim0 is GRU layers
        spec.append(("df_in", (self.df_in.in_ch, self.df_in.cache_frames, cfg.df_bins)))
        spec.append(("df_fuse", (self.df_fuse.in_ch, self.df_fuse.cache_frames, cfg.df_bins)))
        spec.append(("df_hist", (2, cfg.df_order - 1, cfg.df_bins)))
        return spec

    def init_state(self, batch: int = 1, device=None, dtype=torch.float32) -> tuple[Tensor, ...]:
        dev = device or next(self.parameters()).device
        out = []
        for name, shape in self.state_spec():
            if name.startswith("gru"):
                # nn.GRU wants [num_layers, batch*bands, hidden]
                out.append(torch.zeros(shape[0], batch * shape[1], shape[2], device=dev, dtype=dtype))
            else:
                out.append(torch.zeros(batch, *shape, device=dev, dtype=dtype))
        return tuple(out)

    # ------------------------------------------------------------------ #
    # features
    # ------------------------------------------------------------------ #
    def _features(self, mics: list[Tensor]) -> tuple[Tensor, Tensor]:
        """mics: list of ``[B, 2, T, F]``. Returns (log-ERB planes, low-band planes).

        Forced to fp32 even under autocast. Feature extraction takes logs and a
        negative fractional power of the magnitude, and both are catastrophic in
        half precision: fp16's smallest subnormal is ~6e-8, so an epsilon of
        1e-10 *underflows to exactly zero*, making ``log10(0) = -inf`` and
        ``mag ** (c-1) = 0 ** -0.7 = inf``. It only bites on clips containing
        near-silent bins, so it presents as "NaN on GPU for about a quarter of
        batches, never on CPU" -- which is a genuinely expensive bug to find
        later. The cast costs nothing measurable; this is a handful of
        elementwise ops on the smallest tensors in the graph.
        """
        c = self.cfg.compress_c
        erb_planes, lb_planes = [], []
        with torch.amp.autocast(device_type=mics[0].device.type, enabled=False):
            for m in mics:
                m = m.float()
                power = m[:, 0].pow(2) + m[:, 1].pow(2)              # [B, T, F]
                erb = torch.matmul(power, self.erb_fb.float())       # [B, T, Ne]
                erb_planes.append(torch.log10(erb.clamp_min(_FEAT_EPS)))
                lb = m[..., : self.cfg.df_bins]                      # [B, 2, T, Fdf]
                mag = (lb[:, 0].pow(2) + lb[:, 1].pow(2)).clamp_min(_FEAT_EPS).sqrt()
                lb_planes.append(lb * mag.pow(c - 1.0).unsqueeze(1))
            return torch.stack(erb_planes, dim=1), torch.cat(lb_planes, dim=1)

    # ------------------------------------------------------------------ #
    # forward
    # ------------------------------------------------------------------ #
    def forward(
        self,
        spec_ri: Tensor,
        ref_ri: Tensor | None = None,
        state: tuple[Tensor, ...] | None = None,
    ) -> tuple[Tensor, tuple[Tensor, ...]]:
        """Enhance a spectrum.

        Args:
            spec_ri: ``[B, 2, T, F]`` primary microphone (real, imag).
            ref_ri:  ``[B, 2, T, F]`` reference microphone; required iff n_mics==2.
            state:   from ``init_state``. ``None`` == zero-initialised (offline).

        Returns:
            ``(enhanced [B, 2, T, F], new_state)``
        """
        cfg = self.cfg
        if cfg.n_mics == 2 and ref_ri is None:
            raise ValueError("n_mics=2 requires ref_ri")
        mics = [spec_ri] if cfg.n_mics == 1 else [spec_ri, ref_ri]

        n_enc, n_blk = len(self.encoder), len(self.blocks)
        if state is None:
            state = self.init_state(spec_ri.shape[0], spec_ri.device, spec_ri.dtype)
        st_enc = list(state[:n_enc])
        st_blk = list(state[n_enc : n_enc + n_blk])
        st_df = list(state[n_enc + n_blk : n_enc + n_blk + 2])
        df_hist = state[n_enc + n_blk + 2]

        new_state: list[Tensor] = []
        feat_erb, feat_lb = self._features(mics)

        x = feat_erb
        for layer, cache in zip(self.encoder, st_enc):
            x, nc = layer(x, cache)
            new_state.append(nc)

        for blk, s in zip(self.blocks, st_blk):
            x, ns = blk(x, s)
            new_state.append(ns)
        core = x                                                  # [B, C, T, core_bands]

        # ---- stage 1: ERB gains ------------------------------------------ #
        g = core
        for layer in self.gain_decoder:
            g = layer(g)
        g = torch.sigmoid(self.gain_head(g)).squeeze(1)            # [B, T, Ne]
        g = cfg.min_gain + (1.0 - cfg.min_gain) * g
        gain_bins = g[..., self.erb_band_idx].unsqueeze(1)         # [B, 1, T, F]
        y = spec_ri * gain_bins                                    # real gain, so no ri_mul

        # ---- stage 2: deep filter over the low band ---------------------- #
        d = self.df_expand(core)                                   # [B, C, T, Fdf]
        lb, nc = self.df_in(feat_lb, st_df[0])
        new_state.append(nc)
        d, nc = self.df_fuse(torch.cat([d, lb], dim=1), st_df[1])
        new_state.append(nc)

        coefs = self.df_head(d)                                    # [B, 2*order, T, Fdf]
        b, _, t, fdf = coefs.shape
        coefs = coefs.reshape(b, cfg.df_order, 2, t, fdf).transpose(1, 2)  # [B,2,order,T,Fdf]

        # Prepend carried history so the FIR always sees real past frames.
        # Offline this history is zeros, which is exactly what apply_deep_filter
        # would have padded anyway -- so offline and streaming agree by
        # construction rather than by coincidence.
        n_hist = cfg.df_order - 1
        y_lb = torch.cat([df_hist, y[..., : cfg.df_bins]], dim=2)  # [B,2,n_hist+T,Fdf]
        pad = torch.zeros(b, 2, cfg.df_order, n_hist, fdf, dtype=coefs.dtype, device=coefs.device)
        coefs_ext = torch.cat([pad, coefs], dim=3)
        filt = apply_deep_filter(y_lb, coefs_ext, cfg.df_lookahead)[:, :, n_hist:]
        new_state.append(y_lb[:, :, -n_hist:] if n_hist > 0 else df_hist)

        out = torch.cat([filt, y[..., cfg.df_bins :]], dim=-1)
        return out, tuple(new_state)

    # ------------------------------------------------------------------ #
    # complex-valued convenience wrappers (training / eval only)
    # ------------------------------------------------------------------ #
    def enhance_spec(self, spec: Tensor, ref: Tensor | None = None) -> Tensor:
        """``[B, T, F]`` complex in, complex out. Not export-safe -- by design."""
        out, _ = self.forward(to_ri(spec), to_ri(ref) if ref is not None else None)
        return from_ri(out)

    @torch.no_grad()
    def enhance_waveform(self, wav: Tensor, ref: Tensor | None = None) -> Tensor:
        was_1d = wav.dim() == 1
        if was_1d:
            wav = wav.unsqueeze(0)
            ref = ref.unsqueeze(0) if ref is not None else None
        out = self.enhance_spec(self.stft(wav), self.stft(ref) if ref is not None else None)
        y = self.stft.inverse(out, length=wav.shape[-1])
        return y.squeeze(0) if was_1d else y

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
