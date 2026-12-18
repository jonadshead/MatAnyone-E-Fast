"""Record real inputs/outputs of each network from the PyTorch pipeline, and check ONNX against them.

The recordings are the ground truth for per-network checks of the ONNX graphs and of the
TensorRT engines (which isolates conversion or precision problems to a single network).

    python -m matanyone_e_trt.samples --model work/1920x1080 -i clip.mp4 -m mask.png     # record + check ONNX

The networks for still images are recorded on the clip's first frame, matted as a still image.
"""
import argparse
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import torch

from matanyone_e_trt import upstream
from matanyone_e_trt.geometry import Geometry
from matanyone_e_trt.pipeline import MattingPipeline, TorchBackend
from matanyone_e_trt.project import load_geometry, model_networks
from matanyone_e_trt.specs import NETWORKS, STILL_NETWORKS
from matanyone_e_trt.video_io import iter_frames, load_mask


class RecordingBackend:
    """Wraps a backend and saves every call made while `frame` is set; with `only`, the calls
    of those networks, and with `last_call` only the last call of each (written by `flush`)."""

    def __init__(self, backend, out_dir: Path):
        self.backend, self.out_dir = backend, Path(out_dir)
        self.frame, self.only, self.last_call = None, None, False
        self._pending = {}
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def __getattr__(self, name):  # device, stream, zeros, dtype_of
        return getattr(self.backend, name)

    def __call__(self, name: str, _into=None, **inputs):
        outputs = self.backend(name, _into=_into, **inputs)
        if self.frame is not None and (self.only is None or name in self.only):
            data = {f"in.{k}": v.cpu().numpy() for k, v in inputs.items()}
            data.update({f"out.{k}": v.float().cpu().numpy() for k, v in outputs.items()})
            path = self.out_dir / f"{name}_{self.frame:04d}.npz"
            if self.last_call:
                self._pending[path] = data
            else:
                np.savez(path, **data)
        return outputs

    def flush(self) -> None:
        for path, data in self._pending.items():
            np.savez(path, **data)
        self._pending = {}


def record(geo: Geometry, video: str, mask: str, frames: Iterable[int], out_dir: Path,
           still: bool = False) -> None:
    """Records the networks' calls on these frames of the clip; with `still` also the networks
    for still images, on the clip's first frame matted as a still image (`still_start` runs
    once there, and of the other two the last of the passes is kept)."""
    frames = set(frames)
    backend = RecordingBackend(TorchBackend(upstream.load_model(device="cuda"), geo, still=still), out_dir)
    pipeline = MattingPipeline(backend, geo)
    mask_t = torch.from_numpy(load_mask(mask) / 255.0)
    first = None
    for i, frame in enumerate(iter_frames(video, max(frames) + 1)):
        image = torch.from_numpy(frame).cuda().permute(2, 0, 1).unsqueeze(0).contiguous()
        if i == 0:
            first = image
            pipeline.start(image, mask_t)
        else:
            backend.frame = i if i in frames else None
            pipeline.step(image)
    backend.frame = None
    if still:
        del pipeline
        backend.frame, backend.only, backend.last_call = 0, STILL_NETWORKS, True
        MattingPipeline(backend, geo).matte_image(first, mask_t)
        backend.flush()
        backend.frame = None


def load_samples(sample_dir: Path, name: str) -> List[Dict[str, Dict[str, np.ndarray]]]:
    """The recorded calls of network `name`, in frame order."""
    out = []
    for path in sorted(Path(sample_dir).glob(f"{name}_*.npz")):
        if not path.stem[len(name) + 1:].isdigit():  # another network's: `decode_still_0000` is not `decode`'s
            continue
        data = np.load(path)
        out.append({"inputs": {k[3:]: data[k] for k in data.files if k.startswith("in.")},
                    "outputs": {k[4:]: data[k] for k in data.files if k.startswith("out.")},
                    "frame": int(path.stem.rsplit("_", 1)[1])})
    return out


def compare(got: np.ndarray, ref: np.ndarray) -> Dict[str, float]:
    got, ref = got.astype(np.float64), ref.astype(np.float64)
    err = np.abs(got - ref)
    scale = max(float(np.abs(ref).max()), 1e-12)
    return {"max_abs": float(err.max()), "mean_abs": float(err.mean()), "ref_max": scale,
            "rel_max": float(err.max() / scale)}


def check_onnx(onnx_dir: Path, sample_dir: Path, geo: Geometry, networks=NETWORKS, tol: float = 1e-3):
    """Runs each ONNX graph (onnxruntime, CPU) and the PyTorch module (CPU) on recorded inputs.

    Both sides run on the CPU on purpose: the decoder's attention masks are hard thresholds, so
    comparing a CPU result with a GPU one can differ visibly through a single flipped mask bit
    even though both are correct. Returns whether they agree, or None if every graph has plugin
    layers and nothing could be compared.
    """
    import onnx
    import onnxruntime as ort
    from matanyone_e_trt.plugin import OP_DOMAIN
    from matanyone_e_trt.modules import build_modules
    modules = build_modules(upstream.load_model(device="cpu"), geo, still=any(name in STILL_NETWORKS for name in networks))
    ok, compared = True, 0
    for name in networks:
        samples = load_samples(sample_dir, name)
        if not samples:
            continue
        path = Path(onnx_dir) / f"{name}.onnx"
        # The graph itself says whether it has nodes of the plugin library's domain, which only TensorRT runs.
        custom = sorted({node.op_type for node in onnx.load(str(path), load_external_data=False).graph.node
                         if node.domain == OP_DOMAIN})
        if custom:
            print(f"  {name:17s} skipped: it contains plugin layers ({', '.join(custom)}), which only TensorRT "
                  "can run (see matanyone_e_trt.plugin_test)")
            continue
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        module = modules[name]
        compared += 1
        for sample in samples:
            outputs = session.run(None, {k: sample["inputs"][k] for k in module.input_names})
            with torch.inference_mode():
                expected = module(*[torch.from_numpy(sample["inputs"][k]) for k in module.input_names])
            expected = (expected,) if isinstance(expected, torch.Tensor) else expected
            worst = max(compare(got, ref.float().numpy())["rel_max"] for got, ref in zip(outputs, expected))
            ok &= worst < tol
            print(f"  {name:17s} frame {sample['frame']:3d}: largest relative error {worst:.1e}"
                  + ("" if worst < tol else "   <-- MISMATCH"))
    return ok if compared else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="model folder (the clip must have its resolution)")
    parser.add_argument("-i", "--input", required=True)
    parser.add_argument("-m", "--mask", required=True)
    parser.add_argument("--frames", type=int, nargs="*", default=[1, 25])
    parser.add_argument("--skip-onnx-check", action="store_true")
    parser.add_argument("--check-only", action="store_true", help="reuse existing recordings")
    parser.add_argument("--out", default=None, help="folder for the recordings (default <model>/samples)")
    args = parser.parse_args()
    model = Path(args.model)
    geo = load_geometry(model)
    out = Path(args.out) if args.out else model / "samples"
    print(geo.describe())
    networks = model_networks(model)
    if not args.check_only:
        still = any(name in STILL_NETWORKS for name in networks)
        if not all(name in networks for name in NETWORKS):
            raise SystemExit(f"{model} was converted for still images only; the recordings are made from a clip, "
                             "which needs the video networks too")
        record(geo, args.input, args.mask, args.frames, out, still=still)
        print(f"Recorded frames {args.frames}" + (" and the first frame as a still image" if still else "") + f" -> {out}")
    if not args.skip_onnx_check:
        print("ONNX (onnxruntime, CPU) against PyTorch:")
        matches = check_onnx(model / "onnx", out, geo, networks)
        print("  nothing left for onnxruntime to compare: validate checks the engines against the official model"
              if matches is None else "  ONNX matches PyTorch" if matches else "  MISMATCH")


if __name__ == "__main__":
    main()
