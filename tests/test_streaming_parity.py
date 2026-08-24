"""The most important test in this repo.

A streaming enhancement model that diverges from its offline counterpart still
produces plausible-sounding audio. It does not crash, the metrics do not
obviously collapse, and it will not be caught by ear. It gets caught in week 4,
on the demo machine, with no time to fix it.

So parity is asserted at every layer: the STFT round-trip, each stateful layer,
the whole model, and finally the ONNX graph that actually ships.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from anc.audio import STFT, to_ri
from anc.models import SubBandDF, SubBandDFConfig

TOL = 1e-4


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return SubBandDF(SubBandDFConfig(conv_ch=32, gru_hidden=48)).eval()


# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("n", [511, 1000, 16_000, 16_384])
def test_stft_roundtrip_is_exact(n):
    """iSTFT(STFT(x)) == x. Tail padding is what makes the final hop correct."""
    st = STFT(512, 256)
    x = torch.randn(1, n)
    y = st.inverse(st(x), length=n)
    assert torch.allclose(y, x, atol=1e-5), (y - x).abs().max().item()


def test_stft_frame_count_matches_predictor():
    st = STFT(512, 256)
    for n in (511, 1000, 16_000, 32_000):
        assert st(torch.randn(1, n)).shape[1] == st.n_frames_for(n)


def test_stft_is_causal():
    """Changing a late sample must not alter an early frame. Guards against
    anyone 'simplifying' this back to torch.stft(center=True)."""
    st = STFT(512, 256)
    x = torch.randn(1, 8000)
    a = st(x)
    x2 = x.clone()
    x2[0, 6000:] += 10.0
    b = st(x2)
    early = 6000 // 256 - 2
    assert torch.allclose(a[:, :early], b[:, :early], atol=1e-6)


# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("n_mics", [1, 2])
def test_model_streaming_matches_offline(n_mics):
    torch.manual_seed(0)
    m = SubBandDF(SubBandDFConfig(conv_ch=32, gru_hidden=48, n_mics=n_mics)).eval()
    x = torch.randn(2, 16_000)
    r = torch.randn(2, 16_000)
    sp = to_ri(m.stft(x))
    rf = to_ri(m.stft(r)) if n_mics == 2 else None

    with torch.no_grad():
        offline, _ = m(sp, rf)
        state = m.init_state(2)
        chunks = []
        for t in range(sp.shape[2]):
            y, state = m(sp[:, :, t : t + 1], None if rf is None else rf[:, :, t : t + 1], state)
            chunks.append(y)
        streamed = torch.cat(chunks, dim=2)

    err = (streamed - offline).abs().max().item()
    assert err < TOL, f"streaming diverged by {err:.3e}"


def test_multi_frame_chunks_match_single_frame(model):
    """Streaming must be chunk-size agnostic: 1, 4 and 8 frames per call must
    all give the same answer, or the runtime is carrying state incorrectly."""
    x = torch.randn(1, 16_000)
    sp = to_ri(model.stft(x))
    results = {}
    for chunk in (1, 4, 8):
        with torch.no_grad():
            state = model.init_state(1)
            out = []
            for t in range(0, sp.shape[2] - chunk + 1, chunk):
                y, state = model(sp[:, :, t : t + chunk], None, state)
                out.append(y)
            results[chunk] = torch.cat(out, dim=2)
    n = min(v.shape[2] for v in results.values())
    for c in (4, 8):
        err = (results[c][:, :, :n] - results[1][:, :, :n]).abs().max().item()
        assert err < TOL, f"chunk={c} diverged by {err:.3e}"


def test_state_spec_matches_init_state(model):
    spec = model.state_spec()
    state = model.init_state(1)
    assert len(spec) == len(state)
    for (name, shape), t in zip(spec, state):
        if name.startswith("gru"):
            assert tuple(t.shape) == (shape[0], shape[1], shape[2])
        else:
            assert tuple(t.shape) == (1, *shape)


# --------------------------------------------------------------------------- #
def test_no_nan_under_amp_on_degenerate_input():
    """Regression test for the fp16 underflow bug.

    ``clamp_min(1e-10)`` is a no-op in half precision -- fp16 subnormals bottom
    out near 6e-8, so the epsilon itself flushes to zero and ``log10(0)`` /
    ``0 ** -0.7`` produce inf. It only fires on inputs containing near-silent
    bins, so it looked like a random ~25% of GPU batches. Feature extraction is
    now pinned to fp32; this asserts it stays that way.
    """
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    torch.manual_seed(0)
    m = SubBandDF(SubBandDFConfig(conv_ch=32, gru_hidden=48)).cuda().eval()
    x = torch.zeros(2, 16_000, device="cuda")     # digital silence: the worst case
    x[0, ::1000] = 1e-7                           # and one barely-there impulse
    sp = to_ri(m.stft(x))
    with torch.amp.autocast("cuda", enabled=True), torch.no_grad():
        out, _ = m(sp)
    assert torch.isfinite(out).all(), "non-finite output under AMP on silent input"


# --------------------------------------------------------------------------- #
def test_onnx_streaming_matches_torch(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from anc.stream.export import export_onnx
    from anc.stream.runtime import StreamingSession

    torch.manual_seed(0)
    m = SubBandDF(SubBandDFConfig(conv_ch=32, gru_hidden=48)).eval()
    p = export_onnx(m, tmp_path / "m.onnx")

    x = (np.random.RandomState(0).randn(8000) * 0.1).astype(np.float32)
    y_t = StreamingSession(m, "torch").process(x)
    y_o = StreamingSession(m, "onnx", p).process(x)
    err = float(np.abs(y_o - y_t).max())
    assert err < TOL, f"ONNX diverged from torch by {err:.3e}"
