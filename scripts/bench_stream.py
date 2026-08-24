"""Benchmark streaming inference and print a defensible latency budget.

    python scripts/bench_stream.py --ckpt artifacts/runs/base/last.pt --onnx artifacts/subbanddf_stream.onnx

Run this on the Jetson unchanged when the board arrives -- the numbers it prints are
the deployment evidence. Lock the clocks first (`sudo nvpmodel -m 0 && sudo jetson_clocks`)
or the measurement is not reproducible.
"""

from __future__ import annotations

import argparse
import platform

from anc.stream.export import bench_onnx, bench_torch, export_onnx
from anc.stream.runtime import load_checkpoint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--onnx", help="existing ONNX graph; exported if omitted")
    ap.add_argument("--frames", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()

    model = load_checkpoint(a.ckpt)
    onnx_path = a.onnx or export_onnx(model, "artifacts/_bench_stream.onnx")

    print(f"host   : {platform.processor() or platform.machine()} | {platform.system()}")
    print(f"model  : {model.num_parameters():,} params | {model.cfg.n_mics} mic(s)")
    print(f"frames : {a.frames} | threads {a.threads}\n")

    bt = bench_torch(model, a.frames, a.threads)
    bo = bench_onnx(onnx_path, model, a.frames, a.threads)

    print(f"{'backend':16s} {'ms/frame':>9s} {'RTF':>8s}")
    print("-" * 35)
    print(f"{'torch eager':16s} {bt['ms_per_frame']:9.3f} {bt['rtf']:8.4f}")
    print(f"{'onnxruntime':16s} {bo['ms_per_frame']:9.3f} {bo['rtf']:8.4f}")
    print(f"\nspeedup: {bt['ms_per_frame'] / max(bo['ms_per_frame'], 1e-9):.1f}x")

    sr, n_fft, hop = model.cfg.sample_rate, model.cfg.n_fft, model.cfg.hop_length
    algo = n_fft / sr * 1000
    buf = hop / sr * 1000
    print("\nlatency budget (mouth-to-ear share owned by this component):")
    print(f"  algorithmic (STFT window, no lookahead) : {algo:6.1f} ms")
    print(f"  buffering   (one hop)                   : {buf:6.1f} ms")
    print(f"  compute     (onnxruntime, measured)     : {bo['ms_per_frame']:6.2f} ms")
    print(f"  {'-'*44}")
    print(f"  total owned                             : {algo + buf + bo['ms_per_frame']:6.1f} ms")
    print(f"\n  headroom per frame: {buf - bo['ms_per_frame']:.2f} ms "
          f"({'OK' if bo['rtf'] < 1 else 'OVER BUDGET -- will drop frames'})")


if __name__ == "__main__":
    main()
