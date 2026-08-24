"""Find out what microphones you actually have, and whether two of them can be
captured coherently enough for two-mic ANC.

Two modes.

**Survey** (default) records a short clip from every distinct input endpoint in
turn and reports which channels are actually live. Windows enumerates one
physical device once per audio API, and a mono mic on a 3.5 mm jack presents as
two channels with the second one dead, so the device list alone tells you very
little.

**Dual** (``--dual A B``) captures two devices *simultaneously* and measures
clock drift, which is the property that decides the whole two-mic track.

Why drift is the deciding factor
--------------------------------
Reference-channel cancellation depends on the two signals staying
sample-coherent. Two independently-clocked devices drift apart continuously; at
tens of samples per minute the inter-channel delay walks out of the filter's
range and the reference stops predicting the noise.

Two capture paths on the *same* audio codec usually share one hardware clock and
do not drift, even though Windows presents them as separate endpoints. An
external mic on the laptop's own jack plus the internal array is therefore a far
better prospect than two USB microphones -- and, unlike the internal array
alone, it gives genuine spatial separation between primary and reference.

Sample-rate handling
--------------------
Devices are opened at a rate they actually support and resampled afterwards.
WASAPI shared mode accepts only the endpoint's native mixer rate (usually 48 kHz)
and raises "Invalid sample rate" for anything else, so asking every device for
16 kHz simply fails. Resampling is deterministic and preserves relative timing,
so drift measured after resampling is still the drift that occurred at capture.

    python scripts/survey_inputs.py
    python scripts/survey_inputs.py --dual 9 10 --seconds 20
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np
from scipy.signal import resample_poly

_VIRTUAL = ("sound mapper", "primary sound", "pc speaker", "stereo mix",
            "what u hear", "wave out mix", "loopback")

TARGET_SR = 16_000


def is_virtual(name: str) -> bool:
    n = name.lower()
    return any(v in n for v in _VIRTUAL)


def supported_rate(device: int, channels: int, prefer: int = TARGET_SR) -> int | None:
    """First rate this device will actually accept."""
    import sounddevice as sd

    info = sd.query_devices(device)
    candidates = [prefer, int(info["default_samplerate"]), 48_000, 44_100, 32_000, 16_000]
    seen = []
    for r in candidates:
        if r in seen:
            continue
        seen.append(r)
        try:
            sd.check_input_settings(device=device, samplerate=r, channels=channels)
            return r
        except Exception:
            continue
    return None


def to_target(x: np.ndarray, sr: int, target: int = TARGET_SR) -> np.ndarray:
    if sr == target:
        return x
    g = math.gcd(int(sr), int(target))
    return resample_poly(x, target // g, sr // g, axis=0)


def chan_stats(c: np.ndarray) -> dict:
    rms = float(np.sqrt(np.mean(c**2)))
    peak = float(np.abs(c).max())
    return {
        "rms": rms,
        "dbfs": 20 * np.log10(rms + 1e-12),
        "crest": peak / (rms + 1e-12),
        # crest >5 == peaky, i.e. something is actually happening on this channel
        "live": rms > 3e-4 and (peak / (rms + 1e-12)) > 5.0,
    }


# --------------------------------------------------------------------------- #
def survey(seconds: float):
    import sounddevice as sd

    rank = {"Windows WASAPI": 0, "Windows WDM-KS": 1, "Windows DirectSound": 2, "MME": 3}
    best: dict[str, tuple[int, dict, str]] = {}
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] < 1 or is_virtual(d["name"]):
            continue
        api = sd.query_hostapis(d["hostapi"])["name"]
        key = d["name"].split(",")[0].strip()
        if key not in best or rank.get(api, 9) < rank.get(best[key][2], 9):
            best[key] = (i, d, api)

    print(f"{len(best)} distinct input device(s). Recording {seconds:.0f}s from each.")
    print("SPEAK CONTINUOUSLY while this runs.\n")

    results = []
    for name, (idx, d, api) in sorted(best.items(), key=lambda kv: kv[1][0]):
        ch = min(2, d["max_input_channels"])
        rate = supported_rate(idx, ch)
        print(f"--- device {idx}: {name}  [{api}]  {d['max_input_channels']}ch ---")
        if rate is None:
            print("    no usable sample rate; skipping\n")
            continue
        try:
            x = sd.rec(int(seconds * rate), samplerate=rate, channels=ch,
                       dtype="float32", device=idx)
            sd.wait()
        except Exception as e:
            print(f"    could not open: {e}\n")
            continue
        x = to_target(x.astype(np.float64), rate)
        live_ch = []
        for c in range(ch):
            s = chan_stats(x[:, c])
            print(f"    ch{c}: {s['dbfs']:7.1f} dBFS  crest {s['crest']:5.1f}  "
                  f"[{'LIVE' if s['live'] else 'dead'}]   (captured @ {rate} Hz)")
            if s["live"]:
                live_ch.append(c)
        results.append((idx, name, live_ch))
        print()

    live = [(i, n, c) for i, n, c in results if c]
    print("=" * 64)
    if len(live) >= 2:
        print(f"{len(live)} devices have a live channel:")
        for i, n, c in live:
            print(f"   device {i:3d}  {n}  (live: {c})")
        print("\nNext: are they the SAME mic seen twice, or two real mics on one clock?")
        print(f"   python scripts/survey_inputs.py --dual {live[0][0]} {live[1][0]} --seconds 20")
    elif len(live) == 1:
        i, n, c = live[0]
        print(f"Only ONE live input: device {i} ({n}), channel(s) {c}.")
        print("Two-mic capture is not possible with this hardware.")
    else:
        print("No live input detected. Was anything making noise? Check mute/permissions.")
    return 0


# --------------------------------------------------------------------------- #
def _aliases(device: int) -> list[int]:
    """All device indices exposing the same physical endpoint, best API first.

    The same microphone appears once per audio API. If a given pairing refuses
    to open concurrently, another pairing of the same two physical devices often
    will -- WASAPI and WDM-KS in particular tend not to coexist in PortAudio.
    """
    import sounddevice as sd

    rank = {"Windows WASAPI": 0, "Windows DirectSound": 1, "MME": 2, "Windows WDM-KS": 3}
    target = sd.query_devices(device)["name"].split(",")[0].strip()
    out = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0 and d["name"].split(",")[0].strip() == target:
            out.append((rank.get(sd.query_hostapis(d["hostapi"])["name"], 9), i))
    out.sort()
    return [i for _, i in out]


def _try_pair(a: int, b: int, seconds: float):
    import sounddevice as sd

    ra, rb = supported_rate(a, 1), supported_rate(b, 1)
    if ra is None or rb is None:
        raise RuntimeError(f"no usable sample rate (A={ra}, B={rb})")

    ba: list[np.ndarray] = []
    bb: list[np.ndarray] = []
    sa = sd.InputStream(device=a, samplerate=ra, channels=1, dtype="float32",
                        callback=lambda i, f, t, s: ba.append(i[:, 0].copy()))
    sb = sd.InputStream(device=b, samplerate=rb, channels=1, dtype="float32",
                        callback=lambda i, f, t, s: bb.append(i[:, 0].copy()))
    with sa, sb:
        time.sleep(seconds)
    if not ba or not bb:
        raise RuntimeError("one stream produced no audio")
    A = to_target(np.concatenate(ba).astype(np.float64), ra)
    B = to_target(np.concatenate(bb).astype(np.float64), rb)
    n = min(len(A), len(B))
    return A[:n], B[:n], ra, rb


def _record_both(dev_a: int, dev_b: int, seconds: float):
    """True simultaneous capture, retrying across API enumerations.

    ``sd.rec`` writes into a module-level context, so calling it twice does not
    give two concurrent captures -- the second call clobbers the first. Two
    explicit streams are used instead, and if a pairing will not open the other
    enumerations of the same two devices are tried before giving up.
    """
    import sounddevice as sd

    last = None
    for ia in _aliases(dev_a):
        for ib in _aliases(dev_b):
            if ia == ib:
                continue
            try:
                A, B, ra, rb = _try_pair(ia, ib, seconds)
                apis = (sd.query_hostapis(sd.query_devices(ia)["hostapi"])["name"],
                        sd.query_hostapis(sd.query_devices(ib)["hostapi"])["name"])
                print(f"  opened A=dev{ia} [{apis[0]}] @ {ra} Hz, B=dev{ib} [{apis[1]}] @ {rb} Hz")
                return A, B
            except Exception as e:
                last = f"dev{ia}+dev{ib}: {e}"
                continue
    raise RuntimeError(f"no API pairing would open both. last error -- {last}")


def _delay(a: np.ndarray, b: np.ndarray, sr: int, span_ms: float = 30.0):
    span = int(span_ms / 1000 * sr)
    xa, xb = a - a.mean(), b - b.mean()
    xc = np.correlate(xa, xb, mode="full")
    mid = len(xc) // 2
    w = xc[mid - span : mid + span + 1]
    q = float(np.abs(w).max() / (np.linalg.norm(xa) * np.linalg.norm(xb) + 1e-12))
    return int(np.argmax(np.abs(w))) - span, q


def dual(dev_a: int, dev_b: int, seconds: float, save: str | None):
    import sounddevice as sd
    import soundfile as sf

    print(f"device A = {dev_a}: {sd.query_devices(dev_a)['name']}")
    print(f"device B = {dev_b}: {sd.query_devices(dev_b)['name']}")
    print(f"\ncapturing {seconds:.0f}s from BOTH simultaneously ...")
    print("  -> CLAP several times, spread across the whole recording\n")

    try:
        A, B = _record_both(dev_a, dev_b, seconds)
    except Exception as e:
        print(f"could not capture both: {e}\n")
        print("No pairing of these endpoints opens concurrently. That is consistent")
        print("with them being the SAME hardware pin -- on most laptops the 3.5 mm mic")
        print("jack and the internal array share one codec input, and jack detection")
        print("switches between them, so only one can ever be captured.")
        print()
        print("Decisive physical test -- run the survey twice:")
        print("   1. with the external mic plugged in:   python scripts/survey_inputs.py")
        print("   2. unplug it, then run it again:       python scripts/survey_inputs.py")
        print()
        print("   Both devices change  -> one shared pin. You have ONE microphone.")
        print("   Device 10 unchanged  -> it is the internal array; two real mics exist,")
        print("                           but they cannot be captured together here.")
        print()
        print("Either way, simultaneous two-mic capture is not available on this")
        print("machine without a single 2-channel interface.")
        return 1

    sr = TARGET_SR
    if save:
        sf.write(save, np.stack([A, B], axis=1).astype(np.float32), sr)
        print(f"saved {save}  ({len(A)/sr:.1f}s)")

    sa, sb = chan_stats(A), chan_stats(B)
    for lbl, s in (("A", sa), ("B", sb)):
        print(f"  {lbl}: {s['dbfs']:7.1f} dBFS  crest {s['crest']:5.1f}  [{'LIVE' if s['live'] else 'dead'}]")
    if not (sa["live"] and sb["live"]):
        print("\nOne stream is dead -- cannot assess drift.")
        return 1

    seg = int(2.0 * sr)
    d0, q0 = _delay(A[:seg], B[:seg], sr)
    d1, q1 = _delay(A[-seg:], B[-seg:], sr)
    span_s = (len(A) - seg) / sr
    drift = (d1 - d0) / max(span_s, 1e-9)
    corr = float(np.corrcoef(A, B)[0, 1])

    print(f"\n  broadband correlation : {corr:+.4f}")
    print(f"  delay at start        : {d0:+5d} samples   (xcorr peak {q0:.3f})")
    print(f"  delay at end          : {d1:+5d} samples   (xcorr peak {q1:.3f})")
    print(f"  drift                 : {drift:+.3f} samples/s  ({drift*60:+.1f} samples/min)")

    print()
    if max(q0, q1) < 0.05:
        print("VERDICT: streams are not correlated. Either they are not hearing the same")
        print("  source, or one is dead. Re-run and clap loudly.")
        return 1
    if corr > 0.98 and abs(d0) <= 1 and abs(d1) <= 1:
        print("VERDICT: SAME MICROPHONE seen through two APIs.")
        print(f"  correlation {corr:.4f} at zero delay -- this is one capsule, not two.")
        print("  Two-mic capture is not possible with this hardware.")
        return 1
    if abs(drift) < 0.5:
        print("VERDICT: TWO MICS ON A SHARED CLOCK -- drift is negligible.")
        print(f"  {abs(drift)*60:.1f} samples/min is well inside what a reference-channel")
        print("  filter tolerates. The two-mic track is viable on this hardware.")
        print("\n  Enable it:  model.n_mics: 2   and   mix.ref_prob: 0.8")
        return 0
    print("VERDICT: INDEPENDENT CLOCKS -- the streams drift apart.")
    print(f"  {abs(drift)*60:.1f} samples/min walks the inter-channel delay out of range.")
    print("  Coherent two-mic processing is not reliable across these two devices.")
    print("  Options: a single 2-channel interface, or drop the two-mic track.")
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dual", nargs=2, type=int, metavar=("A", "B"),
                    help="measure clock drift between two device indices")
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--save", default="dual_capture.wav")
    a = ap.parse_args()

    if a.dual:
        return dual(a.dual[0], a.dual[1], max(a.seconds, 15.0), a.save)
    return survey(a.seconds)


if __name__ == "__main__":
    raise SystemExit(main())
