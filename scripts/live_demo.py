"""Live microphone -> enhancement -> headphones, in real time.

    python scripts/live_demo.py --ckpt artifacts/runs/base/last.pt --onnx artifacts/subbanddf_stream.onnx
    python scripts/live_demo.py --list-devices
    python scripts/live_demo.py --ckpt ... --file demo.wav --out enhanced.wav

This satisfies the problem statement's "prototype system demonstrating live
noise cancellation using microphones / headset integration" **without Jetson
hardware**. The board changes where this runs, not whether it works, so the
demo is not blocked on procurement.

Press 'b' + Enter to A/B bypass while it runs -- comparing against the raw mic
live is far more convincing than any number on a slide, and it is the thing
judges will ask for.
"""

from __future__ import annotations

import argparse
import queue
import sys
import threading
from pathlib import Path

import numpy as np

from anc.stream.runtime import StreamingSession, load_checkpoint


def list_devices():
    import sounddevice as sd

    print(sd.query_devices())
    print("\nDefault in/out:", sd.default.device)
    print("\nA two-mic setup needs BOTH channels on ONE device (a shared clock).")
    print("Two separate USB microphones drift by tens of samples/minute, which")
    print("destroys the inter-channel coherence the reference path depends on.")


def run_file(sess: StreamingSession, path: str, out: str | None, sr: int):
    import soundfile as sf

    # soundfile reports a missing file as a bare "System error", which sends you
    # looking for a codec problem instead of a typo.
    p = Path(path)
    if not p.exists():
        raise SystemExit(
            f"no such file: {p}\n"
            f"  (cwd: {Path.cwd()})\n"
            "  try one of the synthetic clips, e.g.\n"
            "  python scripts/live_demo.py --ckpt <ckpt> --file data/synthetic/clean/speech/utt0000.wav"
        )

    x, file_sr = sf.read(path, dtype="float32", always_2d=True)
    if file_sr != sr:
        from scipy.signal import resample_poly
        import math

        g = math.gcd(file_sr, sr)
        x = resample_poly(x, sr // g, file_sr // g, axis=0).astype(np.float32)
    primary = x[:, 0]
    ref = x[:, 1] if (x.shape[1] > 1 and sess.n_mics == 2) else None
    y = sess.process(primary, ref)
    out = out or str(Path(path).with_suffix(".enhanced.wav"))
    sf.write(out, y, sr)
    print(f"wrote {out}  ({len(y)/sr:.2f} s)")


def run_live(sess: StreamingSession, sr: int, hop: int, in_dev, out_dev):
    import sounddevice as sd

    bypass = threading.Event()
    q: queue.Queue = queue.Queue()
    stats = {"blocks": 0, "late": 0}

    def callback(indata, outdata, frames, time_info, status):
        if status:
            stats["late"] += 1
        mono = indata[:, 0]
        ref = indata[:, 1] if (indata.shape[1] > 1 and sess.n_mics == 2) else None
        y = mono if bypass.is_set() else sess.push(mono, ref)
        outdata[:, 0] = y
        if outdata.shape[1] > 1:
            outdata[:, 1] = y
        stats["blocks"] += 1

    channels_in = 2 if sess.n_mics == 2 else 1
    print(f"opening stream: sr={sr} block={hop} ({hop/sr*1000:.1f} ms) in_ch={channels_in}")
    print("commands:  b = toggle bypass,  q = quit\n")

    with sd.Stream(
        samplerate=sr, blocksize=hop, dtype="float32",
        channels=(channels_in, 2), callback=callback,
        device=(in_dev, out_dev), latency="low",
    ):
        while True:
            try:
                cmd = input().strip().lower()
            except (EOFError, KeyboardInterrupt):
                break
            if cmd == "q":
                break
            if cmd == "b":
                if bypass.is_set():
                    bypass.clear()
                    print("  -> ENHANCED")
                else:
                    bypass.set()
                    print("  -> BYPASS (raw mic)")
    print(f"\nblocks: {stats['blocks']}, xruns: {stats['late']}")
    if stats["late"]:
        print("xruns > 0: raise --hop-multiple or use --onnx (torch eager is ~9x slower)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--onnx", help="ONNX graph; strongly recommended for live use")
    ap.add_argument("--file", help="process a wav instead of the microphone")
    ap.add_argument("--out")
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--in-device", type=int)
    ap.add_argument("--out-device", type=int)
    a = ap.parse_args()

    if a.list_devices:
        list_devices()
        return
    if not a.ckpt:
        ap.error("--ckpt is required (or use --list-devices)")

    model = load_checkpoint(a.ckpt)
    backend = "onnx" if a.onnx else "torch"
    sess = StreamingSession(model, backend, a.onnx)
    sr, hop = model.cfg.sample_rate, model.cfg.hop_length
    print(f"model {model.num_parameters():,} params | backend {backend} | "
          f"algorithmic latency {model.cfg.n_fft/sr*1000:.1f} ms")

    if a.file:
        run_file(sess, a.file, a.out, sr)
    else:
        run_live(sess, sr, hop, a.in_device, a.out_device)


if __name__ == "__main__":
    main()
