"""Export a checkpoint to a streaming ONNX graph and verify it.

    python scripts/export_onnx.py --ckpt artifacts/runs/base/last.pt \
        --out artifacts/subbanddf_stream.onnx

Verification is not optional here. A graph that exports without error but
diverges numerically is the expensive failure mode -- it produces plausible
audio that is subtly wrong, and it will not be noticed by ear. This checks
ONNX Runtime against PyTorch on the full streaming path before reporting
success.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from anc.stream.export import bench_onnx, bench_torch, export_onnx
from anc.stream.runtime import StreamingSession, load_checkpoint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="artifacts/subbanddf_stream.onnx")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--bench-frames", type=int, default=400)
    ap.add_argument("--tolerance", type=float, default=1e-4)
    a = ap.parse_args()

    model = load_checkpoint(a.ckpt)
    print(f"model: {model.num_parameters():,} params, {model.cfg.n_mics} mic(s)")

    p = export_onnx(model, a.out, opset=a.opset)
    print(f"exported -> {p}  ({p.stat().st_size/1e6:.2f} MB, opset {a.opset})")

    print("\nverifying streaming parity (torch vs onnxruntime) ...")
    x = np.random.randn(16_000).astype(np.float32) * 0.1
    ref = np.random.randn(16_000).astype(np.float32) * 0.1 if model.cfg.n_mics == 2 else None
    y_t = StreamingSession(model, "torch").process(x, ref)
    y_o = StreamingSession(model, "onnx", p).process(x, ref)
    off = model.enhance_waveform(
        torch.from_numpy(x), torch.from_numpy(ref) if ref is not None else None
    ).numpy()

    d_stream = float(np.abs(y_o - y_t).max())
    d_offline = float(np.abs(y_o[: len(off)] - off[: len(y_o)]).max())
    print(f"  onnx vs torch (streaming): {d_stream:.3e}")
    print(f"  onnx vs torch (offline)  : {d_offline:.3e}")
    ok = d_stream < a.tolerance and d_offline < a.tolerance
    print(f"  {'PASS' if ok else 'FAIL'} (tolerance {a.tolerance:g})")

    print("\nbenchmark, single thread, per frame:")
    bt = bench_torch(model, a.bench_frames)
    bo = bench_onnx(p, model, a.bench_frames)
    print(f"  torch eager : {bt['ms_per_frame']:6.3f} ms   RTF {bt['rtf']:.4f}")
    print(f"  onnxruntime : {bo['ms_per_frame']:6.3f} ms   RTF {bo['rtf']:.4f}   "
          f"({bt['ms_per_frame']/max(bo['ms_per_frame'],1e-9):.1f}x faster)")
    print(f"  hop = {bo['hop_ms']} ms; algorithmic latency = "
          f"{model.cfg.n_fft/model.cfg.sample_rate*1000:.1f} ms (window, no lookahead)")

    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
