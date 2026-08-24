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


def run_live(sess: StreamingSession, sr: int, hop: int, in_dev, out_dev,
             limit: float = 0.7, guard: bool = True, record: str | None = None):
    """Live mic -> model -> output loop, with acoustic-feedback protection.

    Feedback is not a software bug -- it is what happens whenever a microphone
    hears its own output. On a laptop the internal mic sits inches from the
    speakers, so unplugging a headset (which silently re-routes input to the
    internal mic) turns a working demo into a howl. Two guards, because doing
    this in front of judges is not the moment to discover it:

    * **limiter** -- soft-clips output so a runaway loop cannot get painfully
      loud or damage hearing/speakers.
    * **feedback detector** -- sustained high output energy trips an auto-mute.
      Howl is characterised by output energy pinned high, unlike speech which
      is bursty, so a sustained-level test separates them without needing
      anything cleverer.
    """
    import sounddevice as sd

    bypass = threading.Event()
    muted = threading.Event()
    tripped = threading.Event()
    stop = threading.Event()
    stats = {"blocks": 0, "late": 0, "trips": 0}
    # Capturing BOTH sides of the live session gives a real A/B pair from an
    # actual voice -- far more useful as a demo artefact than a one-shot listen,
    # and it is the only way to review a session after the fact.
    rec_in: list = []
    rec_out: list = []

    # trips after ~0.4 s of sustained loud output; speech is bursty and does
    # not stay this hot that long, so false trips on talking are unlikely
    trip_rms = 0.35
    trip_blocks = max(4, int(0.4 * sr / hop))
    loud = {"n": 0}

    def callback(indata, outdata, frames, time_info, status):
        if status:
            stats["late"] += 1
        mono = indata[:, 0]
        ref = indata[:, 1] if (indata.shape[1] > 1 and sess.n_mics == 2) else None
        if record:
            rec_in.append(mono.copy())
        y = mono if bypass.is_set() else sess.push(mono, ref)

        if guard:
            rms = float(np.sqrt(np.mean(y * y))) if y.size else 0.0
            if rms > trip_rms:
                loud["n"] += 1
                if loud["n"] >= trip_blocks and not muted.is_set():
                    muted.set()
                    tripped.set()
                    stats["trips"] += 1
            else:
                loud["n"] = max(0, loud["n"] - 1)

        if muted.is_set():
            y = np.zeros_like(y)
        elif limit > 0:
            # soft knee: transparent below the limit, compresses above it
            y = np.tanh(y / limit) * limit

        if record:
            rec_out.append(y.copy())
        outdata[:, 0] = y
        if outdata.shape[1] > 1:
            outdata[:, 1] = y
        stats["blocks"] += 1

    def watchdog():
        # printing inside the audio callback can block it; do it here instead
        while not stop.is_set():
            if tripped.wait(timeout=0.2):
                tripped.clear()
                print("")
                print("  !! FEEDBACK DETECTED -- output muted.")
                print("     The mic is hearing the speakers. Use headphones, or lower")
                print("     the output volume / move the mic away.")
                print("     Press 'r' + Enter to resume.")

    threading.Thread(target=watchdog, daemon=True).start()

    channels_in = 2 if sess.n_mics == 2 else 1
    print(f"opening stream: sr={sr} block={hop} ({hop/sr*1000:.1f} ms) in_ch={channels_in}")
    print(f"feedback guard: {'ON' if guard else 'OFF'}   output limiter: {limit if limit > 0 else 'off'}")
    print("")
    print("  USE HEADPHONES. Mic + speakers in the same room will howl --")
    print("  that is acoustic feedback, not a fault in the model.")
    print("")
    print("commands:  b = bypass,  r = resume after mute,  q = quit")
    print("")

    try:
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
                if cmd == "r":
                    loud["n"] = 0
                    muted.clear()
                    print("  -> resumed")
                if cmd == "b":
                    if bypass.is_set():
                        bypass.clear()
                        print("  -> ENHANCED")
                    else:
                        bypass.set()
                        print("  -> BYPASS (raw mic)")
    finally:
        stop.set()

    if record and rec_in:
        import soundfile as sf

        base = Path(record)
        base.parent.mkdir(parents=True, exist_ok=True)
        a_path = base.with_name(base.stem + '_input.wav')
        b_path = base.with_name(base.stem + '_enhanced.wav')
        sf.write(a_path, np.concatenate(rec_in), sr)
        sf.write(b_path, np.concatenate(rec_out), sr)
        print('')
        print(f'recorded {len(np.concatenate(rec_in))/sr:.1f}s')
        print(f'  raw mic  : {a_path}')
        print(f'  enhanced : {b_path}')
        print('  play them back to back to hear what the model did')

    print("")
    print(f"blocks: {stats['blocks']}, xruns: {stats['late']}, feedback trips: {stats['trips']}")
    if stats["late"]:
        print("xruns > 0: use --onnx (torch eager is ~8x slower)")
    if stats["trips"]:
        print("feedback trips > 0: switch to headphones for the real demo")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--onnx", help="ONNX graph; strongly recommended for live use")
    ap.add_argument("--file", help="process a wav instead of the microphone")
    ap.add_argument("--out")
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--in-device", type=int)
    ap.add_argument("--out-device", type=int)
    ap.add_argument("--limit", type=float, default=0.7,
                    help="output soft-limit ceiling; 0 disables (default 0.7)")
    ap.add_argument("--no-guard", action="store_true",
                    help="disable the acoustic-feedback auto-mute")
    ap.add_argument("--record", metavar="PREFIX",
                    help="save the session: writes PREFIX_input.wav and PREFIX_enhanced.wav")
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
        run_live(sess, sr, hop, a.in_device, a.out_device,
                 limit=a.limit, guard=not a.no_guard, record=a.record)


if __name__ == "__main__":
    main()
