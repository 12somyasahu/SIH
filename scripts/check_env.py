"""Environment check. Run this first, and after any pip install.

Exists because of a real failure: a fresh venv installed `torch 2.13.0+cpu`
(PyPI's default Windows wheel is CPU-only), and the only symptom was a single
line reading `device: cpu` in the training output. Training silently ran ~20x
slower with nothing else to indicate anything was wrong.

Every check here maps to something that degrades the project quietly rather
than loudly.

    python scripts/check_env.py
"""

from __future__ import annotations

import platform
import sys

OK, WARN, FAIL = "  OK  ", " WARN ", " FAIL "
problems: list[str] = []


def line(status: str, name: str, detail: str = "") -> None:
    print(f"[{status}] {name:28s} {detail}")


def main() -> int:
    print(f"python {sys.version.split()[0]}  |  {platform.system()} {platform.machine()}")
    print(f"executable: {sys.executable}\n")

    # ---- torch + CUDA ---------------------------------------------------- #
    try:
        import torch

        cuda = torch.cuda.is_available()
        if cuda:
            name = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory / 2**30
            line(OK, "torch", f"{torch.__version__} | {name} | {vram:.1f} GiB")
            if vram < 7:
                line(WARN, "VRAM", f"{vram:.1f} GiB -- keep batch_size<=8, use amp:true")
        else:
            line(FAIL, "torch CUDA", f"{torch.__version__} -- CPU ONLY, training will be ~20x slower")
            problems.append(
                "CPU-only torch. PyPI's default Windows wheel has no CUDA. Fix:\n"
                "     pip uninstall -y torch\n"
                "     pip install --index-url https://download.pytorch.org/whl/cu128 torch"
            )
    except ImportError:
        line(FAIL, "torch", "not installed")
        problems.append("torch missing -- see README quickstart")

    # ---- metrics --------------------------------------------------------- #
    try:
        from anc.metrics import metrics_available

        avail = metrics_available()
        line(OK if avail["stoi"] else FAIL, "pystoi", "" if avail["stoi"] else "missing")
        if avail["pesq"]:
            line(OK, "pesq", "available")
        else:
            line(WARN, "pesq", "MISSING -- PESQ > 2.5 is an acceptance criterion")
            problems.append(
                "pesq not installed. No cp312 Windows wheel; needs the MSVC\n"
                '     "Desktop development with C++" workload (the Build Tools shell\n'
                "     alone is NOT enough), then: pip install pesq"
            )
    except ImportError as e:
        line(FAIL, "anc package", f"not importable: {e}")
        problems.append("run: pip install -e .")

    # ---- deployment ------------------------------------------------------ #
    for mod, label, why in (
        ("onnx", "onnx", "needed for export"),
        ("onnxruntime", "onnxruntime", "needed for the ~9x faster streaming backend"),
        ("sounddevice", "sounddevice", "needed for the live mic demo"),
        ("soundfile", "soundfile", "needed for all audio I/O"),
    ):
        try:
            __import__(mod)
            line(OK, label)
        except ImportError:
            line(WARN, label, f"missing -- {why}")

    # ---- audio devices --------------------------------------------------- #
    try:
        import sounddevice as sd

        ins = [d for d in sd.query_devices() if d["max_input_channels"] > 0]
        line(OK if ins else WARN, "input devices", f"{len(ins)} found")
        if ins:
            multi = [d for d in ins if d["max_input_channels"] >= 2]
            line(
                OK if multi else WARN,
                "2-channel input",
                f"{len(multi)} device(s)" if multi else "none -- two-mic track not testable here",
            )
    except Exception as e:
        line(WARN, "audio devices", f"could not query: {e}")

    # ---- summary --------------------------------------------------------- #
    print()
    if problems:
        print(f"{len(problems)} problem(s) to fix:\n")
        for i, p in enumerate(problems, 1):
            print(f"  {i}. {p}\n")
        return 1
    print("environment OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
