"""Runs every measurement behind the README's tables, for the benchmark sizes that are converted.

    python -m matanyone_e_trt.testclips                # once: the test clips
    python tools/measure.py                            # every converted benchmark size
    python tools/measure.py --sizes 1920x1080 --repeats 5
    python tools/update_readme.py                      # the tables, from what was measured

For each size, in a process of its own each time:

    reference   the official model's mattes of the test clip, in FP32 and in its mixed precision
                (work/ref/; made once and kept)
    samples     inputs and outputs of every network, recorded from the PyTorch model
    bench       each engine on those samples, and the plain frame loop       -> work/bench/<size>.json
    validate    the engines' mattes against the official FP32 ones           -> work/accuracy/<size>_engines.json
                the same with the INT8 engines of the safe level             -> work/accuracy/<size>_int8.json
                and with the INT8 frame encoder as well, where a model has   -> work/accuracy/<size>_int8_encoder.json
                these engines (convert --int8, --int8 encoder)
                the official mixed precision against the official FP32       -> work/accuracy/<size>_official_amp.json
                a model converted with --plugin off --out work/<size>-noplugin,
                where there is one                                           -> work/accuracy/<size>_noplugin.json

and then `timing` for all of them (work/timing/<size>.json): the three tools, warmed, several
runs each, next to the official model. Close other programs that use the GPU first.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matanyone_e_trt.project import has_engines, int8_sets, model_dir  # noqa: E402
from matanyone_e_trt.specs import NETWORKS  # noqa: E402
from matanyone_e_trt.testclips import SIZES, clip_paths  # noqa: E402

WORK = ROOT / "work"


def step(title: str, module: str, *arguments) -> bool:
    print(f"=== {title} ({time.strftime('%H:%M:%S')})", flush=True)
    code = subprocess.call([sys.executable, "-m", f"matanyone_e_trt.{module}", *(str(a) for a in arguments)], cwd=ROOT)
    if code:
        print(f"    {module} failed (exit code {code})", flush=True)
    return code == 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sizes", nargs="*", default=None, help="e.g. 1280x720 1920x1080 (default: the benchmark "
                                                                 "sizes that are converted)")
    parser.add_argument("--repeats", type=int, default=5, help="timed runs per measurement of `timing` (default 5)")
    parser.add_argument("--no-timing", action="store_true", help="everything but `timing`")
    parser.add_argument("--no-official", action="store_true", help="`timing` without the official PyTorch model")
    args = parser.parse_args()
    sizes = args.sizes or [f"{w}x{h}" for w, h in SIZES]
    ready, failed = [], []
    for size in sizes:
        width, height = (int(v) for v in size.split("x"))
        model, (clip, mask) = model_dir(width, height), clip_paths(width, height)
        if not has_engines(model, NETWORKS) or not clip.is_file():
            if args.sizes:
                print(f"{size}: no model or no test clip (python -m matanyone_e_trt.convert --width {width} --height "
                      f"{height}; python -m matanyone_e_trt.testclips)")
                failed.append(size)
            continue
        ready.append(size)
        source = ("-i", clip, "-m", mask)
        fp32, amp = WORK / "ref" / f"c{size}_fp32", WORK / "ref" / f"c{size}_amp"
        accuracy = WORK / "accuracy"
        for folder in (WORK / "bench", accuracy):
            folder.mkdir(parents=True, exist_ok=True)
        ok = True
        if not (fp32 / "alphas.npy").is_file():
            ok &= step(f"{size}: the official model in FP32", "reference", *source, "-o", fp32)
        if not (amp / "alphas.npy").is_file():
            ok &= step(f"{size}: the official model in mixed precision", "reference", *source, "-o", amp, "--precision", "amp")
        ok &= step(f"{size}: samples", "samples", "--model", model, *source)
        ok &= step(f"{size}: each engine and the plain loop", "bench", "--model", model, *source,
                   "--json", WORK / "bench" / f"{size}.json")
        compare = ("validate", *source, "--reference", fp32, "--model", model)
        ok &= step(f"{size}: accuracy of the engines", *compare, "--fp16", "--json", accuracy / f"{size}_engines.json")
        levels = int8_sets(model)
        for level, flags, name in (("safe", ["--fp16-encoder"], f"{size}_int8.json"), ("encoder", [], f"{size}_int8_encoder.json")):
            if level in levels:
                ok &= step(f"{size}: accuracy with the INT8 engines ({', '.join(levels[level])})", *compare, *flags,
                           "--json", accuracy / name)
            else:
                (accuracy / name).unlink(missing_ok=True)
        ok &= step(f"{size}: accuracy of the official mixed precision", "validate", "--reference", fp32, "--recorded", amp,
                   "--json", accuracy / f"{size}_official_amp.json")
        plain = model_dir(width, height, "noplugin")  # the size converted with --plugin off, where there is one
        if (plain / "model.json").is_file() and has_engines(plain, NETWORKS):
            ok &= step(f"{size}: the model converted without the plugin library", "validate", *source, "--reference", fp32,
                       "--model", plain, "--json", accuracy / f"{size}_noplugin.json")
        if not ok:
            failed.append(size)
    if ready and not args.no_timing:
        extra = ["--no-official"] if args.no_official else []
        if not step("the three tools, timed", "timing", "--sizes", *ready, "--repeats", args.repeats, *extra):
            failed.append("timing")
    print(f"measured: {', '.join(ready) or 'nothing'}" + (f"; with failures: {', '.join(failed)}" if failed else "")
          + f" ({time.strftime('%H:%M:%S')})")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
