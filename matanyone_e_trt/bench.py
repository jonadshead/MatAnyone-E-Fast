"""Time and check each engine on recorded samples, and time the whole frame loop.

    python -m matanyone_e_trt.bench --model work/1920x1080 [-i clip.mp4 -m mask.png]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from matanyone_e_trt.geometry import Geometry
from matanyone_e_trt.pipeline import MattingPipeline
from matanyone_e_trt.project import int8_engines, int8_sets
from matanyone_e_trt.samples import compare, load_samples
from matanyone_e_trt.specs import MEMORY_NETWORKS, NETWORKS, STILL_NETWORKS
from matanyone_e_trt.trt_runtime import TrtBackend
from matanyone_e_trt.video_io import iter_frames, load_mask


def time_engines(backend: TrtBackend, sample_dir: Path, iters: int = 100, warmup: int = 20, only=None) -> dict:
    """Median latency of each engine alone (of those in `only`, if given), and its error against
    the recorded PyTorch FP32 outputs."""
    results = {}
    for name, engine in backend.engines.items():
        if only is not None and name not in only:
            continue
        samples = load_samples(sample_dir, name)
        if not samples:
            continue
        sample = samples[-1]
        inputs = {k: backend.to_engine(k, torch.from_numpy(sample["inputs"][k])) for k in engine.inputs}
        sync = backend.stream.synchronize
        times = []
        with torch.cuda.stream(backend.stream):
            for _ in range(warmup):
                backend(name, **inputs)
            sync()
            for _ in range(iters):
                t0 = time.perf_counter()
                backend(name, **inputs)
                sync()
                times.append((time.perf_counter() - t0) * 1e3)
            outputs = backend(name, **inputs)
            sync()
        errors = {k: compare(backend.from_engine(k, v).float().cpu().numpy(), sample["outputs"][k])
                  for k, v in outputs.items()}
        results[name] = {"ms_median": float(np.median(times)), "ms_p10": float(np.percentile(times, 10)),
                         "ms_p90": float(np.percentile(times, 90)),
                         "mean_rel_error": {k: e["mean_abs"] / e["ref_max"] for k, e in errors.items()},
                         "max_abs_error": {k: e["max_abs"] for k, e in errors.items()}}
    return results


def profile_engines(backend: TrtBackend, sample_dir: Path, top: int = 12, iters: int = 30, only=None) -> dict:
    """Per-layer times of every engine (of those in `only`, if given) on a recorded sample
    (TensorRT's profiler; runs synchronously)."""
    import collections
    from matanyone_e_trt.trt_utils import import_tensorrt
    trt = import_tensorrt()

    class Profiler(trt.IProfiler):
        def __init__(self):
            super().__init__()
            self.times = collections.defaultdict(float)

        def report_layer_time(self, layer_name, ms):
            self.times[layer_name] += ms

    results = {}
    for name, engine in backend.engines.items():
        if only is not None and name not in only:
            continue
        samples = load_samples(sample_dir, name)
        if not samples:
            continue
        inputs = {k: backend.to_engine(k, torch.from_numpy(samples[-1]["inputs"][k])) for k in engine.inputs}
        profiler = Profiler()
        graph, engine.cuda_graph = engine.cuda_graph, False  # the profiler needs real launches
        with torch.cuda.stream(backend.stream):
            for _ in range(5):
                backend(name, **inputs)
            backend.stream.synchronize()
            engine.context.profiler = profiler
            for _ in range(iters):
                backend(name, **inputs)
            backend.stream.synchronize()
        engine.cuda_graph = graph
        layers = sorted(((ms / iters, layer) for layer, ms in profiler.times.items()), reverse=True)
        total = sum(ms for ms, _ in layers)
        results[name] = {"total_ms": total, "layers": [(layer, ms) for ms, layer in layers]}
        print(f"  {name}: {total:.2f} ms in {len(layers)} layers")
        for ms, layer in layers[:top]:
            print(f"    {ms:7.3f} ms  {100 * ms / total:4.1f}%  {layer[:150]}")
    return results


def time_pipeline(backend: TrtBackend, geo: Geometry, video: str, mask: str, max_frames: int = None,
                  repeats: int = 3) -> dict:
    """Steady-state time per frame of the whole loop with frames already on the GPU (model time
    only), and how long after a frame arrives its matte is ready (`matte_ms_*`): the rest of the
    frame's time only prepares the next frame. The mean is what the frame rate follows from:
    every fifth frame also enters the memory bank, which the median leaves out."""
    frames = [torch.from_numpy(f).to(backend.device).permute(2, 0, 1).unsqueeze(0).contiguous()
              for f in iter_frames(video, max_frames)]
    mask_t = torch.from_numpy(load_mask(mask) / 255.0)
    best = None
    for _ in range(repeats):
        pipeline = MattingPipeline(backend, geo)
        pipeline.start(frames[0], mask_t)
        times, matte, ready = [], [], torch.cuda.Event()
        for frame in frames[1:]:
            pipeline.sync()
            t0 = time.perf_counter()
            pipeline.step(frame, on_matte=lambda alpha: ready.record())
            ready.synchronize()
            t1 = time.perf_counter()
            pipeline.sync()
            times.append((time.perf_counter() - t0) * 1e3)
            matte.append((t1 - t0) * 1e3)
        first = min(21, len(times) // 2)  # the memory bank is full from frame 21 on
        steady, matte = np.array(times[first:]), np.array(matte[first:])
        result = {"ms_mean": float(steady.mean()), "ms_median": float(np.median(steady)),
                  "ms_p10": float(np.percentile(steady, 10)),
                  "ms_p90": float(np.percentile(steady, 90)), "fps": float(1000 / steady.mean()),
                  "matte_ms_median": float(np.median(matte)), "matte_ms_p90": float(np.percentile(matte, 90)),
                  "frames_timed": int(len(steady))}
        if best is None or result["ms_mean"] < best["ms_mean"]:
            best = result
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="model folder")
    parser.add_argument("--engines", default=None, help="engine folder (default <model>/engines)")
    parser.add_argument("-i", "--input", default=None, help="clip for the whole-loop timing")
    parser.add_argument("-m", "--mask", default=None)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--profile", action="store_true", help="print the slowest layers of every engine")
    parser.add_argument("--no-cuda-graph", action="store_true", help="launch layer by layer instead of as CUDA graphs")
    parser.add_argument("--top", type=int, default=12, help="layers listed per engine with --profile")
    parser.add_argument("--json", default=None, help="also write the timings to this file")
    args = parser.parse_args()
    base = Path(args.model)
    backend = TrtBackend(base, args.engines, cuda_graph=not args.no_cuda_graph, int8=False)  # INT8 engines: further down
    geo = backend.geo
    free, total = torch.cuda.mem_get_info()
    print(f"{geo.describe()}\nGPU: {torch.cuda.get_device_name(0)}, {free / 2**30:.1f} of {total / 2**30:.1f} GB free")
    working = backend.working_memory()
    print(f"Working memory of the engines: {working['held'] / 2**20:.0f} MB in shared blocks "
          f"({working['unshared'] / 2**20:.0f} MB with a block each)")
    per_engine = time_engines(backend, base / "samples", args.iters)
    if not per_engine:
        print(f"  No recorded samples in {base / 'samples'}, so the engines are not timed or checked one by one. "
              "Record some with:\n    python -m matanyone_e_trt.samples --model "
              f"{base} -i clip.mp4 -m mask.png")
        if not args.input:
            parser.error("nothing to measure: pass -i/-m for the whole-loop timing, or record samples first")
    total_ms = 0.0
    for name, r in per_engine.items():
        worst = max(r["mean_rel_error"].items(), key=lambda kv: kv[1])
        every = f" (every {geo.mem_every}th frame)" if name in MEMORY_NETWORKS else ""
        total_ms += r["ms_median"] / (geo.mem_every if name in MEMORY_NETWORKS else 1)
        print(f"  {name:17s} {r['ms_median']:7.2f} ms  [p10 {r['ms_p10']:.2f}, p90 {r['ms_p90']:.2f}]{every}   "
              f"mean error vs FP32: {worst[1]:.1e} of range ({worst[0]})")
    if per_engine:
        print(f"  sum               {total_ms:7.2f} ms per frame -> {1000 / total_ms:.1f} FPS if engines were the only cost")
    result = {"engines": per_engine}
    if args.input:
        result["pipeline"] = time_pipeline(backend, geo, args.input, args.mask)
        p = result["pipeline"]
        print(f"  whole loop        {p['ms_mean']:7.2f} ms per frame [median {p['ms_median']:.2f}, p90 {p['ms_p90']:.2f}] "
              f"-> {p['fps']:.1f} FPS; a frame's matte is ready after {p['matte_ms_median']:.2f} ms "
              f"[p90 {p['matte_ms_p90']:.2f}]")
    if args.profile and per_engine:  # after the timings: an attached profiler makes every later call synchronous
        print("Slowest layers:")
        profile_engines(backend, base / "samples", args.top)
    # One set of engines at a time from here on: at large frame sizes two together want more
    # memory than a 10 GB card has to spare.
    del backend
    torch.cuda.empty_cache()
    # The INT8 engines, and the loop with them: once per INT8 level the model has engines for.
    timed = set()
    for level in int8_sets(base, args.engines, NETWORKS):
        quantized = TrtBackend(base, args.engines, cuda_graph=not args.no_cuda_graph, int8=level)
        fresh = [name for name in quantized.int8 if name not in timed]
        timed.update(fresh)
        entry = result.setdefault("int8", {})[level] = {"engines": time_engines(quantized, base / "samples", args.iters, only=fresh)}
        for name, r in entry["engines"].items():
            worst = max(r["mean_rel_error"].items(), key=lambda kv: kv[1])
            print(f"  {name:17s} {r['ms_median']:7.2f} ms  [p10 {r['ms_p10']:.2f}, p90 {r['ms_p90']:.2f}] (INT8)   "
                  f"mean error vs FP32: {worst[1]:.1e} of range ({worst[0]})")
        if args.input:
            p = entry["pipeline"] = time_pipeline(quantized, geo, args.input, args.mask)
            print(f"  whole loop, INT8 ({', '.join(quantized.int8)})\n"
                  f"                    {p['ms_mean']:7.2f} ms per frame [median {p['ms_median']:.2f}, p90 {p['ms_p90']:.2f}] "
                  f"-> {p['fps']:.1f} FPS; a frame's matte is ready after {p['matte_ms_median']:.2f} ms "
                  f"[p90 {p['matte_ms_p90']:.2f}]")
        if args.profile and entry["engines"]:
            print(f"Slowest layers of the INT8 engines ({', '.join(fresh)}):")
            profile_engines(quantized, base / "samples", args.top, only=fresh)
        del quantized
        torch.cuda.empty_cache()
    if TrtBackend.still_networks(base, args.engines):
        # The networks for still images, on what the clip's first frame gave them as a still image.
        still_backend = TrtBackend(base, args.engines, cuda_graph=not args.no_cuda_graph, networks=STILL_NETWORKS, int8=False)
        result["still"] = time_engines(still_backend, base / "samples", args.iters)
        for name, r in result["still"].items():
            worst = max(r["mean_rel_error"].items(), key=lambda kv: kv[1])
            print(f"  {name:17s} {r['ms_median']:7.2f} ms  [p10 {r['ms_p10']:.2f}, p90 {r['ms_p90']:.2f}] (still images)   "
                  f"mean error vs FP32: {worst[1]:.1e} of range ({worst[0]})")
        if not result["still"]:
            print("  The networks for still images have no recorded samples yet; record them with "
                  f"python -m matanyone_e_trt.samples --model {base} -i clip.mp4 -m mask.png")
        elif args.profile:
            print("Slowest layers of the networks for still images:")
            profile_engines(still_backend, base / "samples", args.top)
        del still_backend
        torch.cuda.empty_cache()
        if result["still"] and int8_engines(base, args.engines, STILL_NETWORKS):
            quantized = TrtBackend(base, args.engines, cuda_graph=not args.no_cuda_graph, networks=STILL_NETWORKS, int8=True)
            timed = result.setdefault("int8", {})["still"] = time_engines(quantized, base / "samples", args.iters,
                                                                         only=quantized.int8)
            for name, r in timed.items():
                worst = max(r["mean_rel_error"].items(), key=lambda kv: kv[1])
                print(f"  {name:17s} {r['ms_median']:7.2f} ms  [p10 {r['ms_p10']:.2f}, p90 {r['ms_p90']:.2f}] (still images, INT8)   "
                      f"mean error vs FP32: {worst[1]:.1e} of range ({worst[0]})")
            if args.profile:
                print("Slowest layers of the INT8 engines for still images:")
                profile_engines(quantized, base / "samples", args.top, only=quantized.int8)
            del quantized
            torch.cuda.empty_cache()
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(dict(result, geometry=geo.describe(), gpu=torch.cuda.get_device_name(0)),
                                              indent=2))


if __name__ == "__main__":
    main()
