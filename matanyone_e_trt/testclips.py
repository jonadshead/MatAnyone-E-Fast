"""Make test clips at the benchmark resolutions from one of upstream's examples.

    python -m matanyone_e_trt.testclips

Writes work/clips/<width>x<height>.mp4 and the matching first-frame mask <width>x<height>.png
for 1024x1024, 1280x720, 1920x1080, 2560x1440 and 3840x2160, all from upstream's
`test-sample2` (1920x1088, a little under 100 frames): scaled for the 16:9 sizes, and cut out
around the subject for the square one. The two largest are therefore enlarged footage, which is
softer than a camera's at those sizes; timings do not depend on that, and the accuracy figures
compare against the official model on the very same frames.
"""
import argparse
from fractions import Fraction
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np

from matanyone_e_trt import upstream
from matanyone_e_trt.video_io import iter_frames, video_fps

SIZES = ((1024, 1024), (1280, 720), (1920, 1080), (2560, 1440), (3840, 2160))  # (width, height)
BASE = (1920, 1080)  # the size of the example's mask; its video is the same picture at 1920x1088


def clip_paths(width: int, height: int, folder: Path = None) -> Tuple[Path, Path]:
    folder = Path(folder) if folder else upstream.REPO_ROOT / "work" / "clips"
    return folder / f"{width}x{height}.mp4", folder / f"{width}x{height}.png"


def _resize(image: np.ndarray, width: int, height: int, nearest: bool = False) -> np.ndarray:
    if (image.shape[1], image.shape[0]) == (width, height):
        return image
    if nearest:
        how = cv2.INTER_NEAREST
    else:
        how = cv2.INTER_AREA if width < image.shape[1] else cv2.INTER_LANCZOS4
    return cv2.resize(image, (width, height), interpolation=how)


def _window(mask: np.ndarray, width: int, height: int) -> Tuple[int, int]:
    """Top left corner of the [height, width] window that is centred on the mask as far as the frame allows."""
    ys, xs = np.nonzero(mask)
    top = int(round((ys.min() + ys.max() + 1) / 2 - height / 2))
    left = int(round((xs.min() + xs.max() + 1) / 2 - width / 2))
    return min(max(top, 0), mask.shape[0] - height), min(max(left, 0), mask.shape[1] - width)


def make_clips(video: str, mask: str, folder: Path = None, sizes=SIZES, crf: int = 12, max_frames: int = None) -> Dict:
    import av
    from PIL import Image
    base_mask = np.array(Image.open(mask).convert("L"))
    if (base_mask.shape[1], base_mask.shape[0]) != BASE:
        raise ValueError(f"expected a {BASE[0]}x{BASE[1]} mask, got {base_mask.shape[1]}x{base_mask.shape[0]}")
    fps = Fraction(video_fps(video)).limit_denominator(100000)
    outputs, writers = {}, {}
    for width, height in sizes:
        clip, mask_out = clip_paths(width, height, folder)
        clip.parent.mkdir(parents=True, exist_ok=True)
        crop = None
        if width * BASE[1] != height * BASE[0]:  # not 16:9: cut it out of the base picture at its own scale
            if width > BASE[0] or height > BASE[1]:
                raise ValueError(f"{width}x{height} does not fit in the {BASE[0]}x{BASE[1]} example")
            crop = _window(base_mask, width, height)
            cut = base_mask[crop[0]:crop[0] + height, crop[1]:crop[1] + width]
        else:
            cut = _resize(base_mask, width, height, nearest=True)
        Image.fromarray(cut).save(mask_out)
        container = av.open(str(clip), "w")
        stream = container.add_stream("libx264", rate=fps)
        context = stream.codec_context
        context.width, context.height, context.pix_fmt = width, height, "yuv420p"
        context.options = {"crf": str(crf), "preset": "medium"}
        writers[(width, height)] = (container, stream, crop)
        outputs[f"{width}x{height}"] = {"clip": str(clip), "mask": str(mask_out)}
    frames = 0
    for frame in iter_frames(video, max_frames):
        base = _resize(frame, *BASE)
        for (width, height), (container, stream, crop) in writers.items():
            if crop is not None:
                image = base[crop[0]:crop[0] + height, crop[1]:crop[1] + width]
            else:
                image = _resize(base, width, height)
            out = av.VideoFrame.from_ndarray(np.ascontiguousarray(image), format="rgb24")
            for packet in stream.encode(out):
                container.mux(packet)
        frames += 1
    for container, stream, _ in writers.values():
        for packet in stream.encode():
            container.mux(packet)
        container.close()
    for entry in outputs.values():
        entry["frames"] = frames
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    examples = upstream.UPSTREAM_DIR / "inputs"
    parser.add_argument("-i", "--input", default=str(examples / "video" / "test-sample2.mp4"))
    parser.add_argument("-m", "--mask", default=str(examples / "mask" / "test-sample2.png"))
    parser.add_argument("-o", "--output", default=None, help="folder (default work/clips)")
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args()
    upstream.ensure_upstream()
    for size, entry in make_clips(args.input, args.mask, args.output, max_frames=args.max_frames).items():
        print(f"  {size}: {entry['clip']} ({entry['frames']} frames), mask {entry['mask']}")


if __name__ == "__main__":
    main()
