"""Times the video loop of a model converted without the plugin library next to the default
model of the same size, both the way `timing` does: warmed, several runs, frames on the GPU.

    python -m matanyone_e_trt.convert --width 1280 --height 720 --plugin off --out work/1280x720-noplugin
    python tools/noplugin_timing.py                    # 1280x720, 5 timed runs of each

Each model is timed in a process of its own. The result goes to work/timing/<size>_noplugin.json
and is printed; `tools/update_readme.py` puts it into the pages.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def one(size: str, variant: str, repeats: int) -> None:
    """The video loop of one model, with and without look-ahead; prints the result as JSON."""
    import torch

    from matanyone_e_trt import timing
    from matanyone_e_trt.project import model_dir
    from matanyone_e_trt.testclips import clip_paths
    from matanyone_e_trt.trt_runtime import TrtBackend
    from matanyone_e_trt.video_io import iter_frames, load_mask
    width, height = (int(v) for v in size.split("x"))
    clip, mask = (str(p) for p in clip_paths(width, height))
    # The FP16 engines of both: a model converted with --int8 would otherwise be loaded with its
    # INT8 engines, and the model without the plugin has none.
    backend = TrtBackend(model_dir(width, height, variant), int8=False)
    arrays = list(iter_frames(clip, timing.frames_on_gpu(height, width, 10**6)))
    frames = [torch.from_numpy(a).to(backend.device).permute(2, 0, 1).unsqueeze(0).contiguous() for a in arrays]
    mask_t = torch.from_numpy(load_mask(mask) / 255.0)
    result = {"model": str(backend.model), "geometry": backend.geo.describe(), "int8": sorted(backend.int8),
              "one_by_one": timing.time_video_loop(backend, frames, mask_t, repeats, lookahead=False),
              "with_lookahead": timing.time_video_loop(backend, frames, mask_t, repeats, lookahead=True)}
    print("RESULT " + json.dumps(result))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sizes", nargs="*", default=["1280x720"])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--one", nargs=2, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.one:
        return one(args.one[0], args.one[1].strip("-"), args.repeats)
    from matanyone_e_trt import timing
    for size in args.sizes:
        entry = {"repeats": args.repeats}
        for name, variant in (("plugin", "-"), ("noplugin", "noplugin")):
            done = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--one", size, variant,
                                   "--repeats", str(args.repeats)], cwd=ROOT, capture_output=True, text=True,
                                  encoding="utf-8", errors="replace")
            line = next((l for l in done.stdout.splitlines() if l.startswith("RESULT ")), None)
            if done.returncode or line is None:
                raise SystemExit(f"{size}, {name}: could not be timed:\n{(done.stderr or done.stdout)[-2000:]}")
            entry[name] = json.loads(line[7:])
        ms = lambda name, loop: timing.centre(entry[name][loop].get("ms_per_frame"))
        print(f"{size}: the video loop takes {ms('noplugin', 'with_lookahead'):.2f} ms per frame without the plugin "
              f"library and {ms('plugin', 'with_lookahead'):.2f} ms with it (one frame at a time: "
              f"{ms('noplugin', 'one_by_one'):.2f} and {ms('plugin', 'one_by_one'):.2f} ms); average of {args.repeats} warmed runs",
              flush=True)
        path = ROOT / "work" / "timing" / f"{size}_noplugin.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(entry, indent=2))


if __name__ == "__main__":
    main()
