"""Run the official PyTorch model on a clip and record its outputs.

This mirrors upstream's `inference_matanyone_e.py` (same mask preprocessing, warm-up and stepping)
so that every later stage (static PyTorch re-implementation, ONNX, TensorRT) has a ground truth.

    python -m matanyone_e_trt.reference -i clip.mp4 -m mask.png -o work/ref/clip --precision fp32
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from matanyone_e_trt import upstream
from matanyone_e_trt.video_io import load_mask, read_frames


class SmpStats:
    """Counts the coarse cells Sparse Memory Propagation refines per frame (the data-dependent part)."""

    def __init__(self, memory_manager):
        self.frames = []  # per frame: list of (selected, total) per level transition
        self._current = None
        orig_up, orig_smp = memory_manager._up, memory_manager._sparse_memory_propagation

        def up(x, r, h, w):
            if x.dtype == torch.bool and x.dim() == 2 and self._current is not None:
                self._current.append((int(x.sum()), x.numel()))
            return orig_up(x, r, h, w)

        def smp(*args, **kwargs):
            self._current = []
            out = orig_smp(*args, **kwargs)
            self.frames.append(self._current)
            self._current = None
            return out

        memory_manager._up, memory_manager._sparse_memory_propagation = up, smp

    def summary(self) -> dict:
        if not self.frames:
            return {}
        levels = max(len(f) for f in self.frames)
        out = {}
        for lv in range(levels):
            frac = np.array([f[lv][0] / f[lv][1] for f in self.frames if len(f) > lv])
            out[f"level{lv}"] = {"cells": self.frames[-1][lv][1], "mean": float(frac.mean()),
                                 "p50": float(np.percentile(frac, 50)), "p95": float(np.percentile(frac, 95)),
                                 "max": float(frac.max())}
        return out


@torch.inference_mode()
def run_reference(video: str, mask: str, precision: str = "fp32", n_warmup: int = 10, r_erode: int = 10,
                  r_dilate: int = 10, max_frames: int = None, device: str = "cuda", keep_outputs: bool = True):
    """Returns (alphas [n,H,W] float16 or None, info dict)."""
    upstream.add_to_path()
    from matanyone_e.inference.inference_core import InferenceCore
    # PyTorch runs convolutions in TF32 on RTX cards by default (about 3 significant digits).
    # The ground truth must be real FP32; "amp" keeps PyTorch's defaults, as upstream users get.
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = (precision != "fp32")

    model = upstream.load_model(device=device)
    processor = InferenceCore(model, cfg=model.cfg, device=torch.device(device))
    # The warm-up only rebuilds the memory manager's stores, so hooks on the manager itself persist.
    stats = SmpStats(processor.memory)

    frames, fps = read_frames(video, max_frames)
    mask_t = torch.from_numpy(load_mask(mask, r_dilate, r_erode)).float().to(device)
    sync = torch.cuda.synchronize if device.startswith("cuda") else (lambda: None)

    alphas, step_ms = [], []
    with torch.autocast(device_type=device.split(":")[0], enabled=(precision == "amp")):
        for ti in range(len(frames) + n_warmup):
            frame = frames[max(ti - n_warmup, 0)]  # the first frame repeats during warm-up
            image = (torch.from_numpy(frame).permute(2, 0, 1).float() / 255.).to(device)
            if ti == 0:
                processor.step(image, mask_t, objects=[1])
                prob = processor.step(image, first_frame_pred=True)
            elif ti <= n_warmup:
                prob = processor.step(image, first_frame_pred=True)
            else:
                sync()
                t0 = time.perf_counter()
                prob = processor.step(image)
                sync()
                step_ms.append((time.perf_counter() - t0) * 1000)
            if ti >= n_warmup and keep_outputs:
                alphas.append(processor.output_prob_to_mask(prob).float().cpu().numpy().astype(np.float16))

    info = {"video": str(video), "mask": str(mask), "precision": precision, "frames": len(frames),
            "height": int(frames[0].shape[0]), "width": int(frames[0].shape[1]), "fps": fps,
            "n_warmup": n_warmup, "smp": stats.summary(), "torch": torch.__version__}
    if len(step_ms) > 20:
        steady = np.array(step_ms[20:])  # after the memory bank is full
        info["model_ms_median"] = float(np.median(steady))
        info["model_fps"] = float(1000 / np.median(steady))
    if device.startswith("cuda"):
        info["peak_gpu_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
    return (np.stack(alphas) if alphas else None), info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-i", "--input", required=True, help="video file or folder of frames")
    parser.add_argument("-m", "--mask", required=True, help="first-frame segmentation mask")
    parser.add_argument("-o", "--output", required=True, help="folder for alphas.npy and info.json")
    parser.add_argument("--precision", choices=["fp32", "amp"], default="fp32",
                        help="fp32 = ground truth; amp = how upstream runs by default")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    alphas, info = run_reference(args.input, args.mask, args.precision, args.warmup,
                                 max_frames=args.max_frames, device=args.device)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "alphas.npy", alphas)
    (out / "info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
