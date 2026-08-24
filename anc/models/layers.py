"""Building blocks with explicit, streamable state.

Every layer here that has temporal memory takes a ``cache``/``state`` argument
and returns the updated one. Offline training seeds the cache with zeros and
passes the whole sequence; the streaming runtime passes one frame and carries
the cache forward. Because both paths run the *same* ``forward``, streaming
parity is true by construction rather than by hope -- see
``tests/test_streaming_parity.py``, which is the single most important test in
this repo.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

__all__ = ["CausalConv2d", "FreqUpsample", "DualPathBlock", "GroupedLinear"]


class CausalConv2d(nn.Module):
    """Conv2d over ``[B, C, T, F]``: causal along T, 'same' along F.

    Time causality is implemented by prepending ``kt - 1`` frames of cache and
    convolving with no temporal padding, rather than by ``F.pad`` inside the
    layer. That way the streaming path is a literal special case of the offline
    path with T=1.
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel: tuple[int, int] = (2, 3),
        stride_f: int = 1,
        groups: int = 1,
        act: bool = True,
    ):
        super().__init__()
        self.kt, self.kf = kernel
        self.in_ch = in_ch
        self.pad_f = self.kf // 2
        self.conv = nn.Conv2d(
            in_ch, out_ch, kernel_size=kernel, stride=(1, stride_f), padding=(0, self.pad_f), groups=groups
        )
        self.norm = nn.BatchNorm2d(out_ch)
        self.act = nn.PReLU(out_ch) if act else nn.Identity()

    @property
    def cache_frames(self) -> int:
        return self.kt - 1

    def init_cache(self, batch: int, n_freq: int, device=None, dtype=torch.float32) -> Tensor:
        return torch.zeros(batch, self.in_ch, self.cache_frames, n_freq, device=device, dtype=dtype)

    def forward(self, x: Tensor, cache: Tensor | None = None) -> tuple[Tensor, Tensor]:
        if cache is None:
            cache = self.init_cache(x.shape[0], x.shape[-1], x.device, x.dtype)
        xin = torch.cat([cache, x], dim=2)
        new_cache = xin[:, :, -self.cache_frames :] if self.cache_frames > 0 else cache
        y = self.conv(xin)
        y = self.norm(y)
        return self.act(y), new_cache


class FreqUpsample(nn.Module):
    """Transposed conv that upsamples the frequency axis only.

    Deliberately uses ``kernel_t = 1``: all temporal modelling lives in the
    dual-path core, so the decoder needs no time memory at all and cannot
    introduce a causality bug.
    """

    def __init__(self, in_ch: int, out_ch: int, kf: int = 3, stride_f: int = 2, act: bool = True):
        super().__init__()
        self.conv = nn.ConvTranspose2d(
            in_ch,
            out_ch,
            kernel_size=(1, kf),
            stride=(1, stride_f),
            padding=(0, kf // 2),
            output_padding=(0, stride_f - 1),
        )
        self.norm = nn.BatchNorm2d(out_ch)
        self.act = nn.PReLU(out_ch) if act else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        return self.act(self.norm(self.conv(x)))


class DualPathBlock(nn.Module):
    """Sub-band (intra-frame) + full-band (inter-frame) recurrent modelling.

    The problem statement asks for models that "process both full-band and
    sub-band features to capture global and local dependencies". That maps
    directly onto the two paths here:

    * **intra** runs a *bidirectional* GRU across the frequency axis within a
      single frame. Bidirectional is legitimate here -- it crosses frequency,
      not time, so it costs no latency and breaks no causality.
    * **inter** runs a *unidirectional* GRU across time for each band. This is
      the only place temporal context enters, so it is the only place that has
      to carry state when streaming.
    """

    def __init__(self, ch: int, hidden: int | None = None):
        super().__init__()
        hidden = hidden or ch
        self.ch = ch
        self.hidden = hidden

        self.intra_gru = nn.GRU(ch, ch // 2, batch_first=True, bidirectional=True)
        self.intra_fc = nn.Linear(ch, ch)
        self.intra_norm = nn.LayerNorm(ch)

        self.inter_gru = nn.GRU(ch, hidden, batch_first=True, bidirectional=False)
        self.inter_fc = nn.Linear(hidden, ch)
        self.inter_norm = nn.LayerNorm(ch)

    def init_state(self, batch: int, n_bands: int, device=None, dtype=torch.float32) -> Tensor:
        return torch.zeros(1, batch * n_bands, self.hidden, device=device, dtype=dtype)

    def forward(self, x: Tensor, state: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """x: ``[B, C, T, Fb]`` -> same shape; state: ``[1, B*Fb, hidden]``."""
        b, c, t, fb = x.shape

        # ---- intra-frame, across frequency (stateless across time) ---------
        z = x.permute(0, 2, 3, 1).reshape(b * t, fb, c)
        z, _ = self.intra_gru(z)
        z = self.intra_norm(self.intra_fc(z))
        x = x + z.reshape(b, t, fb, c).permute(0, 3, 1, 2)

        # ---- inter-frame, across time (carries state) ----------------------
        if state is None:
            state = self.init_state(b, fb, x.device, x.dtype)
        z = x.permute(0, 3, 2, 1).reshape(b * fb, t, c)
        z, new_state = self.inter_gru(z, state)
        z = self.inter_norm(self.inter_fc(z))
        x = x + z.reshape(b, fb, t, c).permute(0, 3, 2, 1)

        return x, new_state


class GroupedLinear(nn.Module):
    """Shared linear map applied across the frequency axis of ``[B, C, T, Fin]``.

    Used to expand ERB-band resolution up to linear-frequency bins for the deep
    filter head. Sharing one ``Fin -> Fout`` matrix across all channels keeps
    this at a few hundred parameters instead of a few hundred thousand.
    """

    def __init__(self, f_in: int, f_out: int):
        super().__init__()
        self.fc = nn.Linear(f_in, f_out)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc(x)
