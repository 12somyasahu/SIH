"""ONNX export and ONNX Runtime benchmarking for the streaming model.

Why this exists in week 1 rather than week 4
--------------------------------------------
Measured on this repo's dev box, single-threaded PyTorch eager runs the
141 K-parameter model at ~10 ms per 16 ms frame -- an RTF around 0.6 for a
workload of roughly 30 MMAC/frame. That is not compute, it is Python dispatch
overhead: the 141 K model actually benchmarks *faster* than a 68 K one, which
can only happen when per-op overhead dominates.

The consequence is that PyTorch RTF numbers say nothing useful about whether a
given model size is deployable, so capacity cannot be chosen against them. The
ONNX Runtime number is the one that matters, which makes this module a
prerequisite for architecture decisions rather than a packaging step at the end.

Export contract
---------------
Inputs : ``spec`` [1, 2, 1, F] (+ ``ref`` [1, 2, 1, F] when n_mics==2), then one
         tensor per entry of ``model.state_spec()``, in that order.
Outputs: ``enh`` [1, 2, 1, F], then the updated state tensors in the same order.

All shapes are static. Dynamic axes are deliberately not used: for a
frame-at-a-time graph they cost the runtime its best kernels and buy nothing.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ..models import SubBandDF

__all__ = ["StreamingWrapper", "export_onnx", "bench_onnx", "bench_torch"]


class StreamingWrapper(nn.Module):
    """Flattens the model's tuple state into positional args for ONNX tracing."""

    def __init__(self, model: SubBandDF):
        super().__init__()
        self.model = model
        self.n_mics = model.cfg.n_mics

    def forward(self, spec, *args):
        if self.n_mics == 2:
            ref, state = args[0], tuple(args[1:])
        else:
            ref, state = None, tuple(args)
        out, new_state = self.model(spec, ref, state)
        return (out, *new_state)

    # -- names, kept in one place so export and runtime cannot drift apart -- #
    def input_names(self) -> list[str]:
        names = ["spec"] + (["ref"] if self.n_mics == 2 else [])
        return names + [f"in_{n}" for n, _ in self.model.state_spec()]

    def output_names(self) -> list[str]:
        return ["enh"] + [f"out_{n}" for n, _ in self.model.state_spec()]

    def example_inputs(self) -> tuple[torch.Tensor, ...]:
        m = self.model
        f = m.n_freq
        spec = torch.zeros(1, 2, 1, f)
        state = m.init_state(1, device=torch.device("cpu"))
        mics = (spec,) if self.n_mics == 1 else (spec, torch.zeros(1, 2, 1, f))
        return mics + state


def export_onnx(model: SubBandDF, path: str | Path, opset: int = 17) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = StreamingWrapper(model).eval()
    args = wrapper.example_inputs()
    torch.onnx.export(
        wrapper,
        args,
        str(path),
        input_names=wrapper.input_names(),
        output_names=wrapper.output_names(),
        opset_version=opset,
        do_constant_folding=True,
        dynamo=False,
    )
    return path


@torch.no_grad()
def bench_torch(model: SubBandDF, n_frames: int = 400, threads: int = 1) -> dict:
    torch.set_num_threads(threads)
    model = model.eval()
    f = model.n_freq
    spec = torch.randn(1, 2, 1, f)
    ref = torch.randn(1, 2, 1, f) if model.cfg.n_mics == 2 else None
    state = model.init_state(1, device=torch.device("cpu"))
    for _ in range(20):
        _, state = model(spec, ref, state)
    state = model.init_state(1, device=torch.device("cpu"))
    t0 = time.perf_counter()
    for _ in range(n_frames):
        _, state = model(spec, ref, state)
    dt = time.perf_counter() - t0
    return _summarise(dt, n_frames, model)


def bench_onnx(path: str | Path, model: SubBandDF, n_frames: int = 400, threads: int = 1) -> dict:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])

    wrapper = StreamingWrapper(model)
    in_names = wrapper.input_names()
    out_names = wrapper.output_names()
    feed = {
        n: v.numpy().astype(np.float32)
        for n, v in zip(in_names, wrapper.example_inputs())
    }
    n_mic_inputs = 1 if model.cfg.n_mics == 1 else 2

    for _ in range(20):
        outs = sess.run(out_names, feed)
    t0 = time.perf_counter()
    for _ in range(n_frames):
        outs = sess.run(out_names, feed)
        for i, n in enumerate(in_names[n_mic_inputs:]):
            feed[n] = outs[i + 1]
    dt = time.perf_counter() - t0
    return _summarise(dt, n_frames, model)


def _summarise(dt: float, n_frames: int, model: SubBandDF) -> dict:
    hop_s = model.cfg.hop_length / model.cfg.sample_rate
    per_frame_ms = dt / n_frames * 1000.0
    return {
        "frames": n_frames,
        "total_s": round(dt, 4),
        "ms_per_frame": round(per_frame_ms, 4),
        "hop_ms": round(hop_s * 1000, 2),
        "rtf": round(per_frame_ms / (hop_s * 1000), 4),
        "params": model.num_parameters(),
    }
