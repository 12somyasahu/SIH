"""Frame-synchronous streaming runtime.

Holds the three pieces of state a real-time system needs and that the offline
path hides: the STFT input buffer, the model's recurrent/cache state, and the
overlap-add output buffer. ``push()`` takes exactly one hop of new samples and
returns exactly one hop of enhanced output, delayed by the analysis window.

Two backends behind one interface:
  * ``torch``  -- reference, used to verify parity against offline processing.
  * ``onnx``   -- what actually ships. Measured ~9x faster than torch eager on
                  this workload, because per-frame inference is dominated by
                  dispatch overhead rather than arithmetic.

Latency accounting, stated plainly because the submission has to defend it:
    algorithmic : n_fft = 512 samples = 32.0 ms   (analysis window, no lookahead)
    compute     : ~1.7 ms/frame measured, ONNX Runtime, 1 thread
    buffering   : 1 hop = 16.0 ms
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ..models import SubBandDF, SubBandDFConfig

__all__ = ["StreamingSession", "load_checkpoint"]


def load_checkpoint(path: str | Path, device: str = "cpu") -> SubBandDF:
    ck = torch.load(path, map_location=device, weights_only=False)
    model = SubBandDF(SubBandDFConfig(**ck["model_cfg"]))
    model.load_state_dict(ck["model"])
    return model.to(device).eval()


class StreamingSession:
    def __init__(self, model: SubBandDF, backend: str = "torch", onnx_path: str | Path | None = None):
        self.model = model.eval()
        self.cfg = model.cfg
        self.n_fft = self.cfg.n_fft
        self.hop = self.cfg.hop_length
        self.backend = backend
        self.n_mics = self.cfg.n_mics

        self.window = torch.hann_window(self.n_fft, periodic=True).sqrt().numpy().astype(np.float32)

        if backend == "onnx":
            import onnxruntime as ort

            if onnx_path is None:
                raise ValueError("backend='onnx' needs onnx_path")
            so = ort.SessionOptions()
            so.intra_op_num_threads = 1
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
            from .export import StreamingWrapper

            w = StreamingWrapper(model)
            self.in_names = w.input_names()
            self.out_names = w.output_names()
        self.reset()

    # ------------------------------------------------------------------ #
    def reset(self) -> None:
        self.in_buf = np.zeros(self.n_fft, dtype=np.float32)
        self.ref_buf = np.zeros(self.n_fft, dtype=np.float32)
        self.ola = np.zeros(self.n_fft, dtype=np.float32)
        if self.backend == "onnx":
            self.state = [t.numpy() for t in self.model.init_state(1, device=torch.device("cpu"))]
        else:
            self.state = self.model.init_state(1, device=torch.device("cpu"))

    # ------------------------------------------------------------------ #
    def push(self, block: np.ndarray, ref_block: np.ndarray | None = None) -> np.ndarray:
        """One hop in, one hop of enhanced audio out."""
        b = np.asarray(block, dtype=np.float32).reshape(-1)
        if b.size != self.hop:
            raise ValueError(f"expected {self.hop} samples, got {b.size}")

        self.in_buf = np.concatenate([self.in_buf[self.hop :], b])
        spec = np.fft.rfft(self.in_buf * self.window).astype(np.complex64)
        spec_ri = np.stack([spec.real, spec.imag])[None, :, None, :]  # [1,2,1,F]

        ref_ri = None
        if self.n_mics == 2:
            r = np.zeros(self.hop, dtype=np.float32) if ref_block is None else np.asarray(ref_block, np.float32).reshape(-1)
            self.ref_buf = np.concatenate([self.ref_buf[self.hop :], r])
            rs = np.fft.rfft(self.ref_buf * self.window).astype(np.complex64)
            ref_ri = np.stack([rs.real, rs.imag])[None, :, None, :]

        out_ri = self._infer(spec_ri, ref_ri)

        y = np.fft.irfft(out_ri[0, 0, 0] + 1j * out_ri[0, 1, 0], n=self.n_fft).astype(np.float32)
        y *= self.window
        self.ola = np.concatenate([self.ola[self.hop :], np.zeros(self.hop, dtype=np.float32)])
        self.ola += y
        return self.ola[: self.hop].copy()

    # ------------------------------------------------------------------ #
    def _infer(self, spec_ri: np.ndarray, ref_ri: np.ndarray | None) -> np.ndarray:
        if self.backend == "onnx":
            feed = {self.in_names[0]: spec_ri.astype(np.float32)}
            k = 1
            if self.n_mics == 2:
                feed[self.in_names[1]] = ref_ri.astype(np.float32)
                k = 2
            for name, val in zip(self.in_names[k:], self.state):
                feed[name] = val
            outs = self.sess.run(self.out_names, feed)
            self.state = outs[1:]
            return outs[0]

        with torch.no_grad():
            s = torch.from_numpy(spec_ri)
            r = torch.from_numpy(ref_ri) if ref_ri is not None else None
            out, self.state = self.model(s, r, self.state)
        return out.numpy()

    # ------------------------------------------------------------------ #
    def process(self, wav: np.ndarray, ref: np.ndarray | None = None) -> np.ndarray:
        """Run a whole signal through the streaming path, hop by hop.

        Used by tests and by bench_stream.py. Output is delayed by one analysis
        window relative to the input; the delay is compensated here so the
        result lines up with the offline path sample-for-sample.
        """
        wav = np.asarray(wav, dtype=np.float32).reshape(-1)
        pad = (-len(wav)) % self.hop
        x = np.concatenate([wav, np.zeros(pad + self.n_fft, dtype=np.float32)])
        r = None
        if ref is not None:
            r = np.concatenate([np.asarray(ref, np.float32).reshape(-1),
                                np.zeros(pad + self.n_fft, dtype=np.float32)])
        out = []
        for i in range(0, len(x) - self.hop + 1, self.hop):
            out.append(self.push(x[i : i + self.hop], None if r is None else r[i : i + self.hop]))
        y = np.concatenate(out)
        skip = self.n_fft - self.hop
        return y[skip : skip + len(wav)]
