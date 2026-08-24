# Jetson AGX Orin deployment (staged, UNRUN)

No board yet. Nothing in this directory has been executed. It is written now so that
week-4 bring-up is a checklist rather than a research task, and so the exact commands
are already decided.

## Expectation to test first

Measure **ONNX Runtime on the Orin's CPU cores before reaching for TensorRT.**

On this dev box PyTorch eager RTF was 0.80 and ONNX Runtime 0.088 for the identical
graph -- ~9x, entirely dispatch overhead. Published TRT-SE numbers show TensorRT on an
RTX 4080 measuring *slower* than ORT-CPU for per-frame streaming SE (2.2 ms vs 1.0 ms),
because host<->device transfer dominates when the engine runs once per 16 ms frame.

A 141 K-parameter model called once per frame is latency-bound. The GPU may well lose.
That is a finding worth reporting, not a failure.

## Order of operations

(These run on the Jetson, i.e. Linux/bash. The backslash continuations below are
correct *there* -- unlike the Windows dev-box commands, which are all single-line
because PowerShell rejects backslash continuations.)

```bash
# 1. lock clocks -- otherwise DVFS makes every measurement unreproducible
sudo nvpmodel -m 0
sudo jetson_clocks

# 2. CPU baseline first
python scripts/bench_stream.py --ckpt artifacts/runs/base/last.pt --threads 1
python scripts/bench_stream.py --ckpt artifacts/runs/base/last.pt --threads 4

# 3. only then TensorRT. Build ON the device -- engines are not portable across
#    TensorRT versions or GPU architectures.
/usr/src/tensorrt/bin/trtexec \
    --onnx=artifacts/subbanddf_stream.onnx \
    --saveEngine=artifacts/subbanddf_stream.fp16.plan \
    --fp16 --verbose --noDataTransfers --useCudaGraph

# 4. check for op fallbacks before trusting any timing
/usr/src/tensorrt/bin/trtexec --loadEngine=... --dumpLayerInfo --verbose | grep -i fallback
```

## Known conversion hazards (already designed around)

| Hazard | Status here |
|---|---|
| Complex tensors do not export | avoided -- model is real-valued throughout (D2) |
| ONNX has no stateful RNN (`onnx/onnx#3315`) | avoided -- state is explicit graph I/O (D3) |
| `torch.stft` / `irfft` unsupported or slow | avoided -- STFT is outside the graph, in the runtime |
| Dynamic axes cost the best kernels | avoided -- all shapes static, time dim fixed to 1 |
| Gather/scatter in ERB expansion falls back | **check** with `--dumpLayerInfo` |
| INT8 calibration on offline utterances | do not -- calibrate on frames from the streaming loop, if INT8 at all |

## Quantization

FP16 only. Published PTQ on RNN-based SE: uniform INT8 costs **0.30 PESQ**; mixed
FP16/INT8 costs **0.06**. With 64 GB on the Orin there is no memory pressure that would
justify spending 0.30 PESQ. See D8.
