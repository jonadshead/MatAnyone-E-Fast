"""Times the two whole commands from start to finish on one test clip: the official script and
this project's `run`, each as a user would start it.

    python tools/end_to_end.py                      # 1920x1080, 3 timed runs each
    python tools/end_to_end.py --sizes 1280x720 1920x1080 --repeats 5
    python tools/end_to_end.py --frames 288         # on a longer clip: the test clip played back and forth

A whole command is everything: starting Python, loading the model or the engines, reading the
clip, matting it and writing the two output videos. Each command is run once untimed first (so
that its files are in the system's cache) and then `--repeats` times; the result is the average,
written to work/end_to_end.json and printed.

The official script is run as it is, with `--no_compile` (`torch.compile` needs Triton, which
has no official Windows build). It writes its videos with imageio's FFmpeg plugin, which is
not among this project's requirements: `pip install imageio-ffmpeg` first. It keeps the whole
clip in RAM as float32, 25 MB a frame at 1920x1080 and 100 MB a frame at 3840x2160, which is
why this is not run at the largest sizes by default and why `--frames` should stay modest. On its first run it also downloads the
ImageNet weights of two ResNets (149 MB, from download.pytorch.org into PyTorch's cache),
which the checkpoint then replaces; this project's own loader skips that download.
"""
import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matanyone_e_trt import upstream  # noqa: E402
from matanyone_e_trt.project import model_dir  # noqa: E402
from matanyone_e_trt.testclips import clip_paths  # noqa: E402

# The official script imports `requests` for its downloader, which is not among this project's
# requirements; nothing is downloaded, so an empty module stands in for it where it is missing.
OFFICIAL = ("import importlib.util, runpy, sys, types\n"
            "if importlib.util.find_spec('requests') is None:\n"
            "    sys.modules['requests'] = types.ModuleType('requests')\n"
            "sys.argv = ['inference_matanyone_e.py'] + sys.argv[1:]\n"
            "runpy.run_path('inference_matanyone_e.py', run_name='__main__')\n")


def timed(command, cwd, repeats: int):
    """Seconds of each of `repeats` runs of the command, after one run that is not counted."""
    seconds = []
    for index in range(repeats + 1):
        with tempfile.TemporaryDirectory() as tmp:
            start = time.perf_counter()
            done = subprocess.run([*command, "-o", tmp], cwd=cwd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                  text=True, encoding="utf-8", errors="replace")
            took = time.perf_counter() - start
            if done.returncode:
                raise SystemExit(f"{' '.join(str(c) for c in command[:4])} ... failed:\n{done.stderr[-2000:]}")
            written = sorted(p.name for p in Path(tmp).rglob("*.mp4"))
        if index:
            seconds.append(took)
    return seconds, written


def longer_clip(clip: Path, frames: int) -> Path:
    """The clip played back and forth until it has `frames` frames, written next to it: one
    long take without a cut, whose first frame is the clip's first frame, so its mask still fits."""
    import av
    import numpy as np

    from matanyone_e_trt.video_io import iter_frames, video_fps
    target = clip.with_name(f"{clip.stem}_{frames}frames.mp4")
    if target.is_file():
        return target
    images = list(iter_frames(str(clip), None))
    period = max(1, 2 * (len(images) - 1))
    order = [min(i % period, period - i % period) for i in range(frames)]
    from fractions import Fraction
    container = av.open(str(target), "w")
    stream = container.add_stream("libx264", rate=Fraction(video_fps(str(clip))).limit_denominator(100000))
    context = stream.codec_context
    context.height, context.width = images[0].shape[:2]
    context.pix_fmt, context.options = "yuv420p", {"crf": "12", "preset": "medium"}
    for index in order:
        for packet in stream.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(images[index]), format="rgb24")):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sizes", nargs="*", default=["1920x1080"])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--frames", type=int, default=None,
                        help="time the commands on the test clip played back and forth until it has this many frames")
    args = parser.parse_args()
    import av
    results = {}
    for size in args.sizes:
        width, height = (int(v) for v in size.split("x"))
        clip, mask = clip_paths(width, height)
        if args.frames:
            clip = longer_clip(clip, args.frames)
        with av.open(str(clip)) as container:
            frames = sum(1 for _ in container.decode(video=0))
        official, written = timed([sys.executable, "-c", OFFICIAL, "-i", clip, "-m", mask, "-c", upstream.CHECKPOINT, "--no_compile"],
                                  upstream.UPSTREAM_DIR, args.repeats)
        ours, written_ours = timed([sys.executable, "-m", "matanyone_e_trt.run", "-i", clip, "-m", mask,
                                    "--model", model_dir(width, height)], ROOT, args.repeats)
        mean = lambda values: sum(values) / len(values)
        results[size + (f":{frames}" if args.frames else "")] = {"frames": frames, "repeats": args.repeats,
                         "official_seconds": official, "ours_seconds": ours,
                         "official_mean_seconds": mean(official), "ours_mean_seconds": mean(ours),
                         "official_outputs": written, "ours_outputs": written_ours}
        print(f"{size}, {frames} frames, whole command: official script {mean(official):.1f} s "
              f"({min(official):.1f}-{max(official):.1f}), run {mean(ours):.1f} s ({min(ours):.1f}-{max(ours):.1f}), "
              f"{mean(official) / mean(ours):.1f}x", flush=True)
    path = ROOT / "work" / "end_to_end.json"
    previous = json.loads(path.read_text()) if path.is_file() else {}
    previous.update(results)
    path.write_text(json.dumps(previous, indent=2))


if __name__ == "__main__":
    main()
