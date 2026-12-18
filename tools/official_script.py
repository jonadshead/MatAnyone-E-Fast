"""Runs the official script itself on the test clips and records the speed it prints: a check
on the figures that `timing` gives for the official model.

    python tools/official_script.py                     # 1280x720 and 1920x1080, 3 runs each
    python tools/official_script.py --sizes 1024x1024 --repeats 5

The official script times its model in its own way: the median time of `processor.step` over
the frames after the first 50, with its own work on the CPU (each frame's matte and
composite, for the videos it writes) between one frame and the next. A run here is the
script's `main`, unchanged and not compiled (`torch.compile` needs Triton, which has no
official Windows build), in a process of its own. Each size is run once uncounted and then
`--repeats` times; the average is written to work/official_script.json and printed.

Needs `pip install imageio-ffmpeg`, and on its first run the official script downloads the
ImageNet weights of two ResNets (see tools/end_to_end.py). It keeps the whole clip in RAM as
float32, 100 MB a frame at 3840x2160, which is why the largest size is not run by default.
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SAID = re.compile(r"([0-9.]+) ms/frame = ([0-9.]+) FPS \(median of (\d+) frames\)")


def one(size: str) -> None:
    """One run of the official script's `main` on the size's test clip; prints the result as JSON."""
    import contextlib
    import importlib.util
    import io
    import tempfile
    import time
    import types

    import torch

    from matanyone_e_trt import upstream
    from matanyone_e_trt.testclips import clip_paths
    width, height = (int(v) for v in size.split("x"))
    clip, mask = (str(p) for p in clip_paths(width, height))
    upstream.add_to_path()
    if importlib.util.find_spec("requests") is None:  # its downloader imports it; nothing is downloaded with it here
        sys.modules["requests"] = types.ModuleType("requests")
    import inference_matanyone_e as official
    torch.cuda.init()
    free = torch.cuda.mem_get_info()[0]
    text, start = io.StringIO(), time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(text):
        official.main(clip, mask, tmp, str(upstream.CHECKPOINT), compile=False)
    found = SAID.search(text.getvalue())
    if not found:
        raise SystemExit(f"the official script printed no speed:\n{text.getvalue()[-1000:]}")
    print("RESULT " + json.dumps({
        "ms_per_frame": float(found[1]), "fps": float(found[2]), "frames": int(found[3]),
        "seconds": time.perf_counter() - start,
        "peak_tensors_gb": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gb": torch.cuda.max_memory_reserved() / 2**30,
        "taken_from_gpu_gb": (free - torch.cuda.mem_get_info()[0]) / 2**30, "torch": torch.__version__}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sizes", nargs="*", default=["1280x720", "1920x1080"])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--one", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.one:
        return one(args.one)
    results = {}
    for size in args.sizes:
        runs = []
        for index in range(args.repeats + 1):
            done = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--one", size], cwd=ROOT,
                                  capture_output=True, text=True, encoding="utf-8", errors="replace")
            line = next((l for l in done.stdout.splitlines() if l.startswith("RESULT ")), None)
            if done.returncode or line is None:
                raise SystemExit(f"{size}: the official script failed:\n{(done.stderr or done.stdout)[-2000:]}")
            if index:
                runs.append(json.loads(line[7:]))
        mean = lambda key: sum(r[key] for r in runs) / len(runs)
        results[size] = {"repeats": len(runs), "frames": runs[0]["frames"], "torch": runs[0]["torch"],
                         "ms_per_frame": [r["ms_per_frame"] for r in runs], "fps": [r["fps"] for r in runs],
                         "mean_ms_per_frame": mean("ms_per_frame"), "mean_fps": mean("fps"),
                         "mean_seconds": mean("seconds"),
                         "peak_tensors_gb": max(r["peak_tensors_gb"] for r in runs),
                         "peak_reserved_gb": max(r["peak_reserved_gb"] for r in runs),
                         "taken_from_gpu_gb": max(r["taken_from_gpu_gb"] for r in runs)}
        fps = results[size]["fps"]
        print(f"{size}: the official script prints {mean('fps'):.1f} FPS ({min(fps):.1f}-{max(fps):.1f}; the median of "
              f"{runs[0]['frames']} frames, {len(runs)} runs), its tensors' peak {results[size]['peak_tensors_gb']:.2f} GB", flush=True)
    path = ROOT / "work" / "official_script.json"
    previous = json.loads(path.read_text()) if path.is_file() else {}
    previous.update(results)
    path.write_text(json.dumps(previous, indent=2))


if __name__ == "__main__":
    main()
