"""Compare a backend against the recorded outputs of the official model.

    python -m matanyone_e_trt.validate -i clip.mp4 -m mask.png --reference work/ref/clip_fp32 --model work/1920x1080

`--backend torch` runs the same networks in PyTorch instead of TensorRT, which separates
errors of the re-implementation from errors of the conversion. `--recorded <folder>` compares
another recording of `matanyone_e_trt.reference` instead of running anything, e.g. the official
model in mixed precision against itself in FP32.

The clip's first frame is also matted as a still image, through the networks made for still
images where the model has them, and compared with the reference's first frame (`still_image`).

A model with INT8 engines (`convert --int8`) is run with them; `--fp16` runs its FP16 engines,
`--fp16-encoder` its FP16 frame encoder with the other INT8 engines.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from matanyone_e_trt import upstream
from matanyone_e_trt.pipeline import MattingPipeline, TorchBackend
from matanyone_e_trt.project import add_precision_arguments, load_geometry, precision_choice
from matanyone_e_trt.video_io import iter_frames, load_mask


def alpha_metrics(pred: np.ndarray, ref: np.ndarray) -> dict:
    """Matting error metrics between two alpha stacks [n, H, W] in [0, 1] (the usual x1000 scaling).

    `dtssd_x1000` is the temporal one: how far the change from each frame to the next is from
    the reference's (root mean square of the difference of the two changes). A matte that is
    off by the same amount in every frame scores zero there; one that flickers does not.
    `pixels_off_by_more_than_..._of_255` are shares of all pixels; the one for 64 counts what
    is plainly wrong (off by a quarter of the range), which the means hide when it is rare.
    `largest_wrong_patch_pixels` tells a wrong patch from wrong pixels that are scattered: the
    largest group of touching pixels that are plainly wrong in one frame (`..._frame` says
    which), and `frames_with_wrong_patch` counts the frames with such a group of 100 or more.
    """
    per_frame, squares, largest, off, temporal, previous = [], 0.0, 0.0, np.zeros(3), [], None
    patches = []  # per frame, the largest group of touching pixels off by more than 64/255
    for a, b in zip(pred, ref):  # frame by frame: a clip of large frames does not fit in memory several times over
        signed = a.astype(np.float32) - b.astype(np.float32)
        diff = np.abs(signed)
        per_frame.append(float(diff.mean(dtype=np.float64)))
        squares += float((diff.astype(np.float64) ** 2).mean())
        largest = max(largest, float(diff.max()))
        off += [float((diff > step / 255).mean()) for step in (1, 16, 64)]
        wrong = (diff > 64 / 255).astype(np.uint8)
        patches.append(int(cv2.connectedComponentsWithStats(wrong, connectivity=8)[2][1:, cv2.CC_STAT_AREA].max())
                       if wrong.any() else 0)
        if previous is not None:  # (a - a') - (b - b') = (a - b) - (a' - b')
            temporal.append(float(((signed - previous).astype(np.float64) ** 2).mean()))
        previous = signed
    per_frame = np.array(per_frame)
    result = {"mad_x1000": float(per_frame.mean() * 1e3), "mse_x1000": squares / len(per_frame) * 1e3,
              "rms_x1000": float(np.sqrt(squares / len(per_frame)) * 1e3),
              "max_abs": largest, "worst_frame_mad_x1000": float(per_frame.max() * 1e3),
              "worst_frame": int(per_frame.argmax()),
              "pixels_off_by_more_than_1_of_255": float(off[0] / len(per_frame)),
              "pixels_off_by_more_than_16_of_255": float(off[1] / len(per_frame)),
              "pixels_off_by_more_than_64_of_255": float(off[2] / len(per_frame)),
              "largest_wrong_patch_pixels": max(patches), "largest_wrong_patch_frame": int(np.argmax(patches)),
              "frames_with_wrong_patch": int(sum(area >= 100 for area in patches))}
    if temporal:
        result.update(dtssd_x1000=float(np.sqrt(np.mean(temporal)) * 1e3),
                      worst_frame_dtssd_x1000=float(np.sqrt(np.max(temporal)) * 1e3))
    return result


def run_pipeline(pipeline: MattingPipeline, video: str, mask: str, n_warmup: int = 10, max_frames=None):
    device = pipeline.device
    mask_t = torch.from_numpy(load_mask(mask) / 255.0)
    alphas, times = [], []
    for i, frame in enumerate(iter_frames(video, max_frames)):
        image = torch.from_numpy(frame).to(device).permute(2, 0, 1).unsqueeze(0).contiguous()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        alpha = pipeline.start(image, mask_t, n_warmup) if i == 0 else pipeline.step(image)
        torch.cuda.synchronize()
        if i > 0:
            times.append((time.perf_counter() - t0) * 1e3)
        alphas.append(alpha.float().cpu().numpy().astype(np.float16))
    return np.stack(alphas), np.array(times)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-i", "--input", default=None)
    parser.add_argument("-m", "--mask", default=None)
    parser.add_argument("--reference", required=True, help="folder written by matanyone_e_trt.reference")
    parser.add_argument("--model", default=None, help="model folder")
    parser.add_argument("--recorded", default=None,
                        help="another folder written by matanyone_e_trt.reference, compared instead of a model")
    parser.add_argument("--json", default=None, help="also write the result to this file")
    parser.add_argument("--backend", choices=["trt", "torch"], default="trt")
    parser.add_argument("--engines", default=None, help="engine folder (default <model>/engines)")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--save", default=None, help="optional .npy path for the produced alphas")
    add_precision_arguments(parser)
    args = parser.parse_args()
    int8 = precision_choice(args)

    ref = np.load(Path(args.reference) / "alphas.npy", mmap_mode="r")
    if args.max_frames:
        ref = ref[:args.max_frames]
    if args.recorded:
        other = np.load(Path(args.recorded) / "alphas.npy", mmap_mode="r")[:len(ref)]
        result = {"recorded": str(args.recorded), "frames": int(len(other)), **alpha_metrics(other, ref)}
        print(json.dumps(result, indent=2))
        if args.json:
            Path(args.json).write_text(json.dumps(result, indent=2))
        return
    if not (args.model and args.input and args.mask):
        parser.error("--model, --input and --mask are needed to run a model (or pass --recorded)")
    geo = load_geometry(args.model)
    print(geo.describe())
    if tuple(ref.shape[1:]) != (geo.height, geo.width):
        raise SystemExit(f"The reference is {ref.shape[2]}x{ref.shape[1]} but the model is {geo.width}x{geo.height}")
    if args.backend == "torch":
        backend = TorchBackend(upstream.load_model(device="cuda"), geo, still=geo.plugin)
    else:
        from matanyone_e_trt.trt_runtime import TrtBackend
        backend = TrtBackend(args.model, args.engines, int8=int8)
    pipeline = MattingPipeline(backend, geo)
    alphas, times = run_pipeline(pipeline, args.input, args.mask, max_frames=args.max_frames)
    result = {"backend": args.backend, "frames": int(len(alphas)), **alpha_metrics(alphas, ref)}
    if args.backend == "trt":
        result["int8"] = list(backend.int8)
    overflow = pipeline.refine_overflow()
    # The first frame as a still image.
    if args.backend == "trt":  # one set of engines at a time on the GPU
        del pipeline, backend
        torch.cuda.empty_cache()
        backend = TrtBackend(args.model, args.engines, networks=TrtBackend.still_networks(args.model, args.engines),
                             int8=int8)
        pipeline = MattingPipeline(backend, geo)
    first = torch.from_numpy(next(iter(iter_frames(args.input, 1)))).to(pipeline.device).permute(2, 0, 1)[None].contiguous()
    still = pipeline.matte_image(first, torch.from_numpy(load_mask(args.mask) / 255.0))
    pipeline.sync()
    still = alpha_metrics(still.float().cpu().numpy().astype(np.float16)[None], ref[:1])
    result["still_image"] = {"networks": "for still images" if backend.has("decode_still") else "for video",
                             "mad_x1000": still["mad_x1000"], "max_abs": still["max_abs"],
                             "first_frame_of_the_clip_mad_x1000": alpha_metrics(alphas[:1], ref[:1])["mad_x1000"]}
    if args.backend == "trt":
        result["still_image"]["int8"] = list(backend.int8)
    if len(times) > 25:
        result["ms_per_frame"] = float(np.mean(times[20:]))  # the mean: every fifth frame takes longer
        result["ms_per_frame_median"] = float(np.median(times[20:]))
        result["fps"] = float(1000 / np.mean(times[20:]))
    if overflow:
        result["refinement"] = overflow
    print(json.dumps(result, indent=2))
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=2))
    if args.save:
        np.save(args.save, alphas)


if __name__ == "__main__":
    main()
