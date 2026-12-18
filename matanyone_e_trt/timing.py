"""Time the three pipelines (video, image, live) at the benchmark resolutions, next to the
official PyTorch model on the same clips.

    python -m matanyone_e_trt.testclips                    # once: makes work/clips/
    python -m matanyone_e_trt.timing --sizes 1280x720 1920x1080

Every figure is a warmed one: each measurement is run once untimed (engines loaded, their
launch sequences recorded, the GPU at speed) and then `--repeats` times. A run's time per frame
is the mean over its frames once the memory bank is full (every fifth frame also enters the
memory bank and takes longer, so a median would leave that out); a latency is the median over
those frames. What is reported is the average of the runs with their lowest and highest, and a
frame rate is the average of the runs' frame rates. The engines' GPU memory is the most a
process holds at any moment, measured in passes of their own that are not timed (the median of
three). Other programs that use the GPU inflate everything, so the GPU's load is sampled first
and printed with the results.

The models have to exist (`python -m matanyone_e_trt.convert --width W --height H`). Results go
to work/timing/<size>.json and are printed as tables. A model with INT8 engines (`convert
--int8`) is timed once more per INT8 level it has: with its FP16 engines, as the tables' main
figures, with the INT8 engines of the safe level in their place, and with the INT8 frame
encoder as well.
"""
import argparse
import gc
import json
import os
import platform
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from matanyone_e_trt import upstream
from matanyone_e_trt.project import int8_sets, model_dir
from matanyone_e_trt.testclips import SIZES, clip_paths
from matanyone_e_trt.video_io import iter_frames, load_mask

RESULTS = upstream.REPO_ROOT / "work" / "timing"
STEADY_FROM = 21  # frames; the memory bank is full from here on
TIMED_FRAMES = 75  # frames per run that count, after those
FRAME_BUDGET = 400 * 2**20  # bytes of GPU memory for the frames of a clip
MEMORY_PASSES = 3  # times each peak of the engines' GPU memory is measured; the median is kept


def frames_on_gpu(height: int, width: int, available: int) -> int:
    """How many frames of a clip are kept on the GPU: large frames would take the memory the
    networks need, so only the first few are kept and played forwards and backwards."""
    return max(8, min(available, FRAME_BUDGET // (3 * height * width)))


def back_and_forth(count: int, length: int) -> List[int]:
    """`length` frame numbers out of `count` frames: 0, 1, ..., count - 1, count - 2, ..., 0, 1, ...
    Played like that, a short piece of a clip is one long clip without a cut."""
    period = max(1, 2 * (count - 1))
    return [min(i % period, period - i % period) for i in range(length)]


def spread(values: Sequence[float]) -> Dict[str, float]:
    """A measurement's warmed runs: their average, which is what the tables give, the lowest and
    the highest, and the runs themselves."""
    values = np.asarray(list(values), dtype=np.float64)
    return {"mean": float(values.mean()), "median": float(np.median(values)), "min": float(values.min()),
            "max": float(values.max()), "runs": int(len(values)), "values": [float(v) for v in values]}


def centre(entry: Optional[Dict]) -> Optional[float]:
    """The figure a measurement is reported by: the average of its runs (the median in results
    recorded before the runs were kept)."""
    if not entry or "median" not in entry:
        return None
    return entry.get("mean", entry["median"])


def frame_rate(entry: Optional[Dict]) -> Optional[float]:
    """Frames per second of a measurement in milliseconds per frame: the average of its runs'
    frame rates."""
    if not entry or "median" not in entry:
        return None
    if entry.get("values"):
        return float(np.mean([1000.0 / v for v in entry["values"]]))
    return 1000.0 / centre(entry)


def gpu_load(seconds: float = 3.0) -> Optional[float]:
    """Mean utilisation of the GPU by whatever is running now, in percent (None without nvidia-smi)."""
    samples = []
    end = time.time() + seconds
    while time.time() < end:
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=10).stdout
            samples.append(float(out.strip().splitlines()[0]))
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            return None
        time.sleep(0.25)
    return float(np.mean(samples)) if samples else None


def gpu_driver() -> Optional[str]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10).stdout
        return out.strip().splitlines()[0].strip()
    except (OSError, IndexError, subprocess.SubprocessError):
        return None


# ---- the engines ---------------------------------------------------------------------------------
def time_video_loop(backend, frames: List[torch.Tensor], mask: torch.Tensor, repeats: int, lookahead: bool) -> Dict:
    """Time per frame of the matting loop with the frames already on the GPU: the networks only.
    With `lookahead` the loop is the video tool's: the next frame's encoder overlaps the current
    frame, and a frame is queued while the one before it is still being worked on. Without,
    frames are handled strictly one after the other, and `matte_ms` is how long after a frame is
    handed over its matte exists (a live source's view)."""
    from matanyone_e_trt.pipeline import MattingPipeline
    pipeline = MattingPipeline(backend, backend.geo)
    if lookahead and not pipeline.enable_lookahead():
        return {}
    stream = backend.stream
    order = back_and_forth(len(frames), STEADY_FROM + TIMED_FRAMES + 1)
    ready = torch.cuda.Event()
    done = [torch.cuda.Event() for _ in range(3)]  # a frame is finished: taken in turn
    runs, mattes = [], []
    for run in range(repeats + 1):
        with torch.cuda.stream(stream):
            pipeline.image.copy_(frames[order[0]])
        pipeline.start(pipeline.image, mask)
        if lookahead:
            with torch.cuda.stream(pipeline.lookahead_stream):
                pipeline.next_image.copy_(frames[order[1]])
            pipeline.prepare()
        pipeline.sync()
        times, matte = [], []
        earlier, last = None, time.perf_counter()
        for i in range(1, len(order)):
            if lookahead:
                pipeline.step()
                if i + 1 < len(order):  # the frame after this one: handed over while this one is worked on
                    if earlier is not None:  # its buffer still holds the frame before this one
                        pipeline.lookahead_stream.wait_event(earlier)
                    with torch.cuda.stream(pipeline.lookahead_stream):
                        pipeline.next_image.copy_(frames[order[i + 1]])
                    pipeline.prepare()
                finished = done[i % len(done)]
                finished.record(stream)
                if earlier is not None:  # the time between two frames being finished
                    earlier.synchronize()
                    times.append((time.perf_counter() - last) * 1e3)
                    last += times[-1] / 1e3
                earlier = finished
                continue
            with torch.cuda.stream(stream):
                pipeline.image.copy_(frames[order[i]])
            pipeline.sync()
            t0 = time.perf_counter()
            pipeline.step(pipeline.image, on_matte=lambda alpha: ready.record())
            ready.synchronize()
            matte.append((time.perf_counter() - t0) * 1e3)
            pipeline.sync()
            times.append((time.perf_counter() - t0) * 1e3)
        if earlier is not None:
            earlier.synchronize()
            times.append((time.perf_counter() - last) * 1e3)
        if run:  # the first run only warms up
            runs.append(float(np.mean(times[STEADY_FROM:])))
            if matte:
                mattes.append(float(np.median(matte[STEADY_FROM:])))
    result = {"ms_per_frame": spread(runs)}
    if mattes:
        result["matte_ms"] = spread(mattes)
    return result


def time_runner(clip: str, mask: str, model: Path, repeats: int, int8=False) -> Dict:
    """Frames per second of the whole video tool once running: the GPU's decoder, the matting,
    and the GPU's encoder writing both output videos."""
    from matanyone_e_trt.run import run
    fps, how = [], ""
    with tempfile.TemporaryDirectory() as tmp:
        for index in range(repeats + 1):
            stats = run(clip, mask, tmp, str(model), progress=False, int8=int8)
            if index:
                fps.append(stats["fps_running"])
            how = f"{stats['decoded_on']} decode, {stats['codec']} fed from {stats['encoder_fed_from']} memory"
    return {"fps": spread(fps), "ms_per_frame": spread([1000.0 / f for f in fps]), "io": how}


def time_images(backend, images: List[np.ndarray], mask: np.ndarray, repeats: int) -> Dict:
    """Time per still image, from the image in CPU memory to its matte on the GPU: one image on
    its own, and images in a row (the next one's encoder then overlaps the current image)."""
    from matanyone_e_trt.image import ImageMatter
    result = {}
    for name, lookahead in (("single_ms", False), ("in_a_row_ms", True)):
        matter = ImageMatter(None, lookahead=lookahead, backend=backend)
        if lookahead and not matter.lookahead:
            continue
        runs = []
        for run in range(repeats + 1):
            times = []
            if lookahead:
                matter.load(images[0], mask)
                for i in range(1, len(images) + 1):
                    t0 = time.perf_counter()
                    matter.matte()
                    if i < len(images):
                        matter.load(images[i], mask)
                    matter.finish()
                    times.append((time.perf_counter() - t0) * 1e3)
            else:
                for image in images:
                    t0 = time.perf_counter()
                    matter(image, mask)
                    times.append((time.perf_counter() - t0) * 1e3)
            if run:
                runs.append(float(np.median(times[:-1] if lookahead else times)))
        result[name] = spread(runs)
        del matter
    return result


def time_live(backend, frames: List[np.ndarray], mask: str, repeats: int, rates: Sequence[float] = (30.0, 60.0),
              seconds: float = 6.0) -> Dict:
    """Frames arriving like a camera's at each rate (from memory, so the source itself costs
    nothing): how long after a frame arrives its matte is ready, and the share of frames that
    had to be skipped because the previous one was still busy. `fastest` is the rate at which
    frames are matted when one is always waiting. The first rate is also measured the way it
    is with `--no-keep-busy`, the GPU left to lower its clocks between frames (`..._idle`)."""
    from matanyone_e_trt.live import LiveMatting, MemorySource
    result = {}
    for rate, keep_busy in [(rate, True) for rate in rates] + [(rates[0], False), (None, True)]:
        latency, p90, skipped, fastest = [], [], [], []
        for run in range(repeats + 1):
            live = LiveMatting(MemorySource(frames, rate), mask=mask, backend=backend, keep_busy=keep_busy)
            try:
                stats = live.run(max_seconds=seconds)
            finally:
                live.close()
            if run:  # the first run only warms up
                latency.append(stats["latency_ms"]["median"])
                p90.append(stats["latency_ms"]["p90"])
                skipped.append(1.0 - stats["matted_fraction"])
                fastest.append(stats["process_ms"]["mean"])
            del live
        if rate is None:
            result["fastest"] = {"fps": spread([1000.0 / ms for ms in fastest]), "ms_per_frame": spread(fastest)}
        else:
            result[f"{rate:g}fps" + ("" if keep_busy else "_idle")] = {
                "latency_ms": spread(latency), "latency_p90_ms": spread(p90), "skipped": spread(skipped)}
    return result


def _memory_meter():
    """Returns a function that says how much GPU memory this process has taken since now, in
    GB, as far as the amount that is free tells."""
    torch.cuda.init()
    free = torch.cuda.mem_get_info()[0]

    def used() -> float:
        torch.cuda.empty_cache()
        return round((free - torch.cuda.mem_get_info()[0]) / 2**30, 2)
    return used


def time_engines(size: str, repeats: int, pipelines: Sequence[str], int8=False) -> Dict:
    """The video loop, the live tool and the video tool at this size: with the FP16 engines, or
    (`int8`: a level of `specs.INT8_LEVELS`) with the model's INT8 engines of that level in
    place of their FP16 counterparts."""
    from matanyone_e_trt.trt_runtime import TrtBackend
    width, height = (int(v) for v in size.split("x"))
    clip, mask = (str(p) for p in clip_paths(width, height))
    model = model_dir(width, height)
    used = _memory_meter()
    backend = TrtBackend(model, int8=int8)
    device = backend.device
    arrays = list(iter_frames(clip, frames_on_gpu(height, width, 10**6)))
    mask_array = load_mask(mask)
    result = {"model": str(model), "geometry": backend.geo.describe(), "frames_on_gpu": len(arrays),
              "int8": list(backend.int8), "gpu_memory_gb": {"engines_loaded": used()}}
    if "video" in pipelines:
        frames = [torch.from_numpy(a).to(device).permute(2, 0, 1).unsqueeze(0).contiguous() for a in arrays]
        mask_t = torch.from_numpy(mask_array / 255.0)
        result["video"] = {"one_by_one": time_video_loop(backend, frames, mask_t, repeats, lookahead=False)}
        del frames  # measured without the clip's frames, which a real source does not keep on the GPU
        result["gpu_memory_gb"]["running"] = used()
        frames = [torch.from_numpy(a).to(device).permute(2, 0, 1).unsqueeze(0).contiguous() for a in arrays]
        result["video"]["with_lookahead"] = time_video_loop(backend, frames, mask_t, repeats, lookahead=True)
        del frames
        result["gpu_memory_gb"]["running_with_lookahead"] = used()
    if "live" in pipelines:
        result["live"] = time_live(backend, arrays, mask, repeats)
    del backend
    torch.cuda.empty_cache()
    if "video" in pipelines:  # last: it loads the engines itself
        result["video"]["tool"] = time_runner(clip, mask, model, repeats, int8)
    return result


def time_image_engines(size: str, repeats: int, int8=False) -> Dict:
    """Still images at this size, with the engines the image tool loads: those made for still
    images where the model has them. In a process of its own, so that the memory it reports is
    what a process that only mattes images takes."""
    from matanyone_e_trt.trt_runtime import TrtBackend
    width, height = (int(v) for v in size.split("x"))
    clip, mask = (str(p) for p in clip_paths(width, height))
    model = model_dir(width, height)
    used = _memory_meter()
    networks = TrtBackend.still_networks(model)
    backend = TrtBackend(model, networks=networks, int8=int8)
    memory = {"image_engines_loaded": used()}
    result = {"image": time_images(backend, list(iter_frames(clip, 12)), load_mask(mask), repeats)}
    result["image"]["networks"] = "for still images" if networks else "for video"
    memory["image_running"] = used()
    return dict(result, gpu_memory_gb=memory)


class PeakMemory:
    """The most GPU memory this process holds at any moment from now on, in GB, as far as the
    amount that is free tells: a thread of its own asks about every millisecond. For passes that
    are not timed, because the asking costs the loop time. The CUDA context, which exists
    before this is made, is not counted, as it is not in PyTorch's figures for the official
    model."""

    def __init__(self, interval: float = 0.001):
        torch.cuda.init()
        torch.cuda.empty_cache()
        self.free = self.low = torch.cuda.mem_get_info()[0]
        self._interval, self._stop = interval, threading.Event()
        self._thread = threading.Thread(target=self._watch, name="peak-memory", daemon=True)
        self._thread.start()

    def _watch(self) -> None:
        while not self._stop.is_set():
            self.low = min(self.low, torch.cuda.mem_get_info()[0])
            time.sleep(self._interval)

    def peak(self) -> float:
        self.low = min(self.low, torch.cuda.mem_get_info()[0])
        return round((self.free - self.low) / 2**30, 3)

    def close(self) -> float:
        self._stop.set()
        self._thread.join()
        return self.peak()


def peak_memory(size: str, mode: str, int8=False) -> Dict:
    """The most GPU memory a process takes for one way of running the engines at this size, from
    before they are loaded until the loop has run for a while. `mode`: "video" (the video
    loop with look-ahead, its frames put on the GPU beforehand and not counted; also gives what
    the engines take once loaded), "one-by-one" (the same loop without look-ahead), "live"
    (the live tool, frames arriving in CPU memory as fast as they are taken), "live-no-overlap"
    (the same without its second encoder), "image" (the image tool on a few images), "tool"
    (the whole video tool: the GPU's decoder and its two encoders as well) or
    "tool-one-by-one" (the whole video tool without look-ahead). One way per process: memory
    that an earlier loop has given back stays reserved by PyTorch and would be counted with the
    next. Nothing here is timed."""
    from matanyone_e_trt.trt_runtime import TrtBackend
    width, height = (int(v) for v in size.split("x"))
    clip, mask = (str(p) for p in clip_paths(width, height))
    model = model_dir(width, height)
    torch.cuda.init()
    result = {}
    if mode in ("tool", "tool-one-by-one"):
        from matanyone_e_trt.run import run
        meter = PeakMemory()
        with tempfile.TemporaryDirectory() as tmp:
            run(clip, mask, tmp, str(model), progress=False, lookahead=mode == "tool", int8=int8)
        result["video_tool" if mode == "tool" else "video_tool_one_by_one"] = meter.close()
        return result
    arrays = list(iter_frames(clip, 12))
    mask_array = load_mask(mask)
    if mode in ("video", "one-by-one"):
        # The clip's frames first: a real source does not keep them on the GPU, so they are not counted.
        frames = [torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1))[None]).cuda() for a in arrays]
        meter = PeakMemory()
        backend = TrtBackend(model, int8=int8)
        mask_t = torch.from_numpy(mask_array / 255.0)
        if mode == "video":
            result["engines_loaded"] = meter.peak()
            time_video_loop(backend, frames, mask_t, 1, lookahead=True)
            result["video"] = meter.close()
        else:
            time_video_loop(backend, frames, mask_t, 1, lookahead=False)
            result["video_one_by_one"] = meter.close()
    elif mode in ("live", "live-no-overlap"):
        from matanyone_e_trt.live import LiveMatting, MemorySource
        meter = PeakMemory()
        backend = TrtBackend(model, int8=int8)
        live = LiveMatting(MemorySource(arrays, None), mask=mask, backend=backend, overlap=mode == "live")
        try:
            live.run(max_seconds=4.0)
        finally:
            live.close()
        result["live" if mode == "live" else "live_no_overlap"] = meter.close()
    elif mode == "image":
        from matanyone_e_trt.image import ImageMatter
        meter = PeakMemory()
        backend = TrtBackend(model, networks=TrtBackend.still_networks(model), int8=int8)
        matter = ImageMatter(None, lookahead=False, backend=backend)
        for image in arrays[:3]:
            matter(image, mask_array)
        backend.stream.synchronize()
        result["image"] = meter.close()
    else:
        raise ValueError(mode)
    return result


def shared_gpu_memory_gb() -> Optional[float]:
    """How much of this process's GPU memory Windows keeps in shared system memory, in GB; None
    where that cannot be told (another system, or counters that cannot be read).

    When the GPU's own memory runs out Windows hands out system memory instead of failing, and
    what runs from there is many times slower. A process that fits has some 70 MB there from
    start to end; one at the GPU's limit twice that, and one beyond it everything that did not
    fit."""
    if platform.system() != "Windows":
        return None
    command = (f"(Get-Counter '\\GPU Process Memory(pid_{os.getpid()}_*)\\Shared Usage' -ErrorAction Stop)"
               ".CounterSamples | ForEach-Object { [int64]$_.CookedValue }")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", command], capture_output=True, text=True, timeout=60)
        values = [int(line) for line in out.stdout.split()]
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return sum(values) / 2**30 if values else None


# ---- the official model --------------------------------------------------------------------------
@torch.inference_mode()
def time_official(size: str, repeats: int, speed_settings: bool, n_warmup: int = 10) -> Dict:
    """The official PyTorch model in mixed precision, timed as the official script times it: a
    frame is put on the GPU first and `processor.step` is what counts. Time per video frame,
    and for the first frame with its warm-up passes, which is what a still image costs.
    `speed_settings` applies what the official script sets before compiling (cuDNN's
    auto-tuner, fast matrix products, average pooling for area resizing); `torch.compile`
    itself is not used, since it needs Triton, which has no Windows build.

    The clip's frames stay in CPU memory, as in the official script, so the model has the GPU's
    memory to itself. A run's time per frame is the mean over its frames, as for the engines;
    the official script prints the median, which is recorded as well
    (`video_median_ms_per_frame`)."""
    import torch.nn.functional as F
    upstream.add_to_path()
    from matanyone_e.inference.inference_core import InferenceCore
    width, height = (int(v) for v in size.split("x"))
    clip, mask = (str(p) for p in clip_paths(width, height))
    device = "cuda"
    free_before = torch.cuda.mem_get_info()[0]
    shared_before = shared_gpu_memory_gb()
    if speed_settings:
        import importlib.util
        import types
        if importlib.util.find_spec("requests") is None:
            # The official script's downloader imports it; nothing is downloaded here.
            sys.modules["requests"] = types.ModuleType("requests")
        import inference_matanyone_e as official
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True
        F.interpolate = official._interpolate_area_as_avgpool
    model = upstream.load_model(device=device)
    frames = [torch.from_numpy(a).permute(2, 0, 1).contiguous()  # (the same frames as the engines are given)
              for a in iter_frames(clip, frames_on_gpu(height, width, 10**6))]
    order = back_and_forth(len(frames), STEADY_FROM + TIMED_FRAMES + 1)
    mask_t = torch.from_numpy(load_mask(mask)).float().to(device)
    sync = torch.cuda.synchronize
    video, medians, image = [], [], []
    # The peak of the model's tensors while it mattes a still image and while it mattes video
    # frames, over the timed runs: the first run, in which cuDNN tries its algorithms out where
    # the speed settings ask it to, is left out, as it is from the times.
    peaks = {"image": 0, "video": 0, "all": 0, "reserved": 0}

    def peak_since_reset() -> int:
        peaks["all"] = max(peaks["all"], torch.cuda.max_memory_allocated())
        peaks["reserved"] = max(peaks["reserved"], torch.cuda.max_memory_reserved())
        return torch.cuda.max_memory_allocated()

    with torch.autocast(device_type="cuda", enabled=True):
        for run in range(repeats + 1):
            processor = InferenceCore(model, cfg=model.cfg, device=torch.device(device))
            first = frames[order[0]].to(device).float() / 255.0
            sync()
            peak_since_reset()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            processor.step(first, mask_t, objects=[1])
            for _ in range(n_warmup + 1):
                prob = processor.step(first, first_frame_pred=True)
            processor.output_prob_to_mask(prob)
            sync()
            first_ms = (time.perf_counter() - t0) * 1e3
            image_peak = peak_since_reset()
            torch.cuda.reset_peak_memory_stats()
            times = []
            for index in order[1:]:
                frame = frames[index].to(device).float() / 255.0  # as the official script does per frame; not timed
                sync()
                t0 = time.perf_counter()
                processor.step(frame)
                sync()
                times.append((time.perf_counter() - t0) * 1e3)
            video_peak = peak_since_reset()
            if run:
                video.append(float(np.mean(times[STEADY_FROM:])))
                medians.append(float(np.median(times[STEADY_FROM:])))
                image.append(first_ms)
                peaks["image"], peaks["video"] = max(peaks["image"], image_peak), max(peaks["video"], video_peak)
            del processor, first, frame, prob
            gc.collect()  # nothing of this run's memory is left to count in the next one's peak
    # What the model needed beyond what the GPU had left came out of shared system memory
    # (Windows hands that out instead of failing), and a model that runs from there is many
    # times slower than the model itself. Windows says how much of the process is there; what
    # PyTorch reserved against what was free says it less well, because the driver stops short
    # of the GPU's last few hundred megabytes: at 3840x2160 on a 10 GB card with 8.88 GB free,
    # a run that reserved 8.25 GB took 240 ms a frame and left the process's shared memory as
    # it was (0.07 GB), one that reserved 8.60 GB took 330 to 520 ms and doubled it, and one
    # that reserved 8.66 GB took 790 ms.
    reserved = max(peaks["reserved"], torch.cuda.max_memory_reserved())
    taken = free_before - torch.cuda.mem_get_info()[0]
    shared = shared_gpu_memory_gb()
    if shared is not None and shared_before is not None:
        over = shared - shared_before > 0.03
    else:
        over = reserved > free_before
    # (`clip_frames_gb`: how much of the memory figures is frames of the clip kept on the GPU.
    # None are; earlier versions of this measurement kept them there.)
    return {"video_ms_per_frame": spread(video), "video_median_ms_per_frame": spread(medians),
            "image_ms": spread(image), "speed_settings": speed_settings, "clip_frames_gb": 0.0,
            "peak_gpu_mem_gb": peaks["all"] / 2**30, "peak_reserved_gb": reserved / 2**30,
            "video_peak_gpu_mem_gb": peaks["video"] / 2**30, "image_peak_gpu_mem_gb": peaks["image"] / 2**30,
            "taken_from_gpu_gb": taken / 2**30,
            "gpu_free_before_gb": free_before / 2**30, "shared_memory_before_gb": shared_before,
            "shared_memory_gb": shared, "over_gpu_memory": bool(over), "torch": torch.__version__}


def engine_peaks(size: str, pipelines: Sequence[str], common: Sequence[str]) -> Dict:
    """The most GPU memory each way of running the engines takes, in passes of their own that are
    not timed. A peak is read from the GPU's free memory, which other programs move as well, so
    each pass is made several times, in a process of its own, and the median is kept."""
    samples = {}
    modes = ([m for m in ("video", "live", "image") if m in pipelines]
             + ["one-by-one", "tool", "tool-one-by-one"] * ("video" in pipelines) + ["live-no-overlap"] * ("live" in pipelines))
    for mode in modes:
        for _ in range(MEMORY_PASSES):
            peak = _child(["--one", f"memory-{mode}:{size}", *common])
            if "error" in peak:
                print(f"{size}: the peak memory ({mode}) could not be measured ({peak['error']}; the messages are above)")
                break
            for name, value in peak.items():
                samples.setdefault(name, []).append(value)
    return {"peak_gpu_memory_gb": {name: float(np.median(values)) for name, values in samples.items()},
            "peak_gpu_memory_samples_gb": samples}


def best_official(variants: Sequence[Dict]) -> Dict:
    """The official model at its best, from its runs with and without the speed settings: the
    faster of them for video and the faster of them for a still image, each time among the runs
    that stayed within the GPU's memory if there is one. `speed_settings` and
    `image_speed_settings` say which each figure is from."""
    rank = lambda key: (lambda r: (r["over_gpu_memory"], centre(r[key])))
    video, image = min(variants, key=rank("video_ms_per_frame")), min(variants, key=rank("image_ms"))
    return dict(video, image_ms=image["image_ms"], image_peak_gpu_mem_gb=image.get("image_peak_gpu_mem_gb"),
                image_speed_settings=image["speed_settings"])


# ---- command line --------------------------------------------------------------------------------
def _child(args: List[str]) -> Dict:
    """Runs one measurement in a process of its own (a clean GPU state for each) and returns its result."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "result.json"
        code = subprocess.call([sys.executable, "-m", "matanyone_e_trt.timing", *args, "--json", str(out)])
        if code or not out.is_file():
            return {"error": f"exit code {code}"}
        return json.loads(out.read_text())


def _fmt(entry: Optional[Dict], digits: int = 1, unit: str = "") -> str:
    if not entry or "median" not in entry:
        return "-"
    return f"{centre(entry):.{digits}f}{unit} ({entry['min']:.{digits}f}-{entry['max']:.{digits}f})"


def official_memory(official: Dict) -> Dict[str, Optional[float]]:
    """The official model's GPU memory in GB, without the frames of the clip that the
    measurement keeps on the GPU (the engines' figures are taken without them too): the peak
    of its tensors while it mattes video frames ("video") and a still image ("image"), the most
    PyTorch reserved from the GPU at any moment ("reserved"; with the speed settings that
    includes what cuDNN tries out in the first run and gives back) and what the process held
    of the GPU at the end of the measurement, the CUDA context aside ("taken")."""
    frames = official.get("clip_frames_gb") or 0.0  # (not recorded by older results)
    keys = {"video": "video_peak_gpu_mem_gb", "image": "image_peak_gpu_mem_gb", "reserved": "peak_reserved_gb",
            "taken": "taken_from_gpu_gb"}
    out = {name: (official[key] - frames if official.get(key) is not None else None) for name, key in keys.items()}
    if out["video"] is None and official.get("peak_gpu_mem_gb") is not None:  # older results: one peak for both
        out["video"] = out["image"] = official["peak_gpu_mem_gb"] - frames
    return out


def engines_memory(engines: Dict) -> Dict[str, Optional[float]]:
    """The engines' GPU memory in GB for each way of running them: the most the process held at
    any moment (`peak_memory`), or, from results without those passes, what it held after
    running."""
    peaks, after = engines.get("peak_gpu_memory_gb", {}), engines.get("gpu_memory_gb", {})
    pick = lambda peak, old: peaks.get(peak, after.get(old))
    return {"loaded": pick("engines_loaded", "engines_loaded"), "video": pick("video", "running_with_lookahead"),
            "one_by_one": pick("video_one_by_one", "running"), "live": pick("live", "running"),
            "live_no_overlap": peaks.get("live_no_overlap"), "image": pick("image", "image_running"),
            "tool": peaks.get("video_tool"), "tool_one_by_one": peaks.get("video_tool_one_by_one")}


OVER_MEMORY_NOTE = ("[1] The official model needed more GPU memory than was free at this size, so part of it ran from "
                    "shared system memory: the figure says more about the memory than about the model.")


def tables(results: Dict[str, Dict]) -> Dict[str, str]:
    """The results of several sizes as Markdown tables: video, image, live, memory, and a note if one applies."""
    over = {size for size, r in results.items() if r.get("official", {}).get("over_gpu_memory")}
    mark = lambda size: " [1]" if size in over else ""
    lines = ["| Size | Official PyTorch, ms per frame | Engines one by one | its matte ready after | Engines with look-ahead "
             "| Video tool, frames per second |", "|---|---|---|---|---|---|"]
    for size, r in results.items():
        video, official = r.get("engines", {}).get("video", {}), r.get("official", {})
        lines.append(f"| {size} | {_fmt(official.get('video_ms_per_frame'))}{mark(size)} | "
                     f"{_fmt(video.get('one_by_one', {}).get('ms_per_frame'), 2)} | "
                     f"{_fmt(video.get('one_by_one', {}).get('matte_ms'), 2)} | "
                     f"{_fmt(video.get('with_lookahead', {}).get('ms_per_frame'), 2)} | "
                     f"{_fmt(video.get('tool', {}).get('fps'))} |")
    out = {"video": "\n".join(lines)}
    lines = ["| Size | Official PyTorch, ms per image | One image | Images in a row |", "|---|---|---|---|"]
    for size, r in results.items():
        image, official = r.get("engines", {}).get("image", {}), r.get("official", {})
        lines.append(f"| {size} | {_fmt(official.get('image_ms'), 0)}{mark(size)} | {_fmt(image.get('single_ms'))} | "
                     f"{_fmt(image.get('in_a_row_ms'))} |")
    out["image"] = "\n".join(lines)
    lines = ["| Size | Matte after, at 30 fps | Skipped | The same, GPU left idle between frames | Matte after, at 60 fps "
             "| Skipped | Fastest, frames per second |", "|---|---|---|---|---|---|---|"]
    for size, r in results.items():
        live = r.get("engines", {}).get("live", {})
        cells = []
        for rate in ("30fps", "60fps"):
            entry = live.get(rate, {})
            skipped = entry.get("skipped")
            cells += [_fmt(entry.get("latency_ms"), 2, " ms"), f"{100 * centre(skipped):.1f}%" if skipped else "-"]
            if rate == "30fps":
                cells.append(_fmt(live.get("30fps_idle", {}).get("latency_ms"), 2, " ms"))
        lines.append(f"| {size} | {' | '.join(cells)} | {_fmt(live.get('fastest', {}).get('fps'))} |")
    out["live"] = "\n".join(lines)
    gb = lambda value: f"{value:.2f} GB" if value is not None else "-"
    lines = ["| Size | Engines: loaded | video loop | without look-ahead | live tool | without overlap | image tool "
             "| whole video tool | without look-ahead | Official PyTorch, its tensors: video | still image "
             "| most reserved by PyTorch | held at the end |",
             "|---" * 13 + "|"]
    for size, r in results.items():
        ours, official = engines_memory(r.get("engines", {})), official_memory(r.get("official", {}))
        lines.append(f"| {size} | "
                     + " | ".join(gb(ours.get(k)) for k in ("loaded", "video", "one_by_one", "live", "live_no_overlap",
                                                             "image", "tool", "tool_one_by_one"))
                     + f" | {gb(official['video'])}{mark(size)} | "
                     + " | ".join(gb(official[k]) for k in ("image", "reserved", "taken")) + " |")
    out["memory"] = "\n".join(lines)
    for name, key in INT8_RESULTS.items():
        if any(key in r for r in results.values()):
            out[name] = int8_table(results, key)
    out["note"] = OVER_MEMORY_NOTE if over else ""
    return out


# Where the results with the INT8 engines of each level go: the name of the table, and the key in a size's results.
INT8_RESULTS = {"int8": "engines_int8", "int8_encoder": "engines_int8_encoder"}
INT8_KEYS = {"safe": "engines_int8", "encoder": "engines_int8_encoder"}


def int8_table(results: Dict[str, Dict], key: str = "engines_int8", lead_titles: Sequence[str] = (),
               lead: Optional[Dict[str, List[str]]] = None) -> str:
    """What the INT8 engines of one level (`key`: where their results are) change at each size:
    the same measurements, with the difference to the FP16 engines' average. `lead`: cells to
    put in front of each size's row, under `lead_titles`."""
    columns = (("Engines one by one, ms per frame", ("video", "one_by_one", "ms_per_frame"), 2),
               ("its matte ready after", ("video", "one_by_one", "matte_ms"), 2),
               ("Engines with look-ahead", ("video", "with_lookahead", "ms_per_frame"), 2),
               ("Video tool, frames per second", ("video", "tool", "fps"), 1),
               ("One image, ms", ("image", "single_ms"), 1),
               ("Live at 30 fps, matte after", ("live", "30fps", "latency_ms"), 2))

    def find(entry: Dict, path: Sequence[str]) -> Optional[Dict]:
        for key in path:
            entry = entry.get(key, {}) if isinstance(entry, dict) else {}
        return entry if isinstance(entry, dict) and "median" in entry else None

    lines = ["| Size | " + " | ".join([*lead_titles, *(title for title, _, _ in columns)]) + " |",
             "|---" * (len(lead_titles) + len(columns) + 1) + "|"]
    for size, r in results.items():
        if key not in r:
            continue
        cells = list((lead or {}).get(size, ["-"] * len(lead_titles)))
        for _, path, digits in columns:
            new, old = find(r[key], path), find(r.get("engines", {}), path)
            if new is None:
                cells.append("-")
            else:
                change = f" ({100 * (centre(new) / centre(old) - 1):+.0f}%)" if old else ""
                cells.append(f"{centre(new):.{digits}f}{change}")
        lines.append(f"| {size} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def report(results: Dict[str, Dict]) -> str:
    return "\n\n".join(text for text in tables(results).values() if text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sizes", nargs="*", default=[f"{w}x{h}" for w, h in SIZES], help="e.g. 1280x720 1920x1080")
    parser.add_argument("--repeats", type=int, default=5, help="timed runs per measurement, after one untimed (default 5)")
    parser.add_argument("--pipelines", nargs="*", default=["video", "image", "live"], choices=["video", "image", "live"])
    parser.add_argument("--no-official", action="store_true", help="skip the official PyTorch model")
    parser.add_argument("--no-engines", action="store_true", help="only time the official PyTorch model")
    parser.add_argument("--memory-only", action="store_true",
                        help="only measure the engines' peak GPU memory again, into the results that are there")
    parser.add_argument("--one", default=None, help=argparse.SUPPRESS)  # a child process: one measurement
    parser.add_argument("--int8", default=None, help=argparse.SUPPRESS)  # for that measurement: the INT8 level
    parser.add_argument("--json", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.one:
        kind, size = args.one.split(":")
        if kind == "engines":
            result = time_engines(size, args.repeats, args.pipelines, args.int8 or False)
        elif kind == "images":
            result = time_image_engines(size, args.repeats, args.int8 or False)
        elif kind.startswith("memory-"):
            result = peak_memory(size, kind.split("-", 1)[1], args.int8 or False)
        else:
            result = time_official(size, args.repeats, speed_settings=(kind == "official-fast"))
        Path(args.json).write_text(json.dumps(result, indent=2))
        return
    load = gpu_load()
    if load is not None:
        print(f"GPU load before starting: {load:.0f}%" + ("  <- other programs are using the GPU; the figures "
                                                           "below will be too high" if load > 5 else ""))
    RESULTS.mkdir(parents=True, exist_ok=True)
    results = {}
    common = ["--repeats", str(args.repeats), "--pipelines", *args.pipelines]
    for size in args.sizes:
        width, height = (int(v) for v in size.split("x"))
        if not clip_paths(width, height)[0].is_file():
            print(f"{size}: no test clip; run python -m matanyone_e_trt.testclips")
            continue
        if args.memory_only:
            path = RESULTS / f"{size}.json"
            previous = json.loads(path.read_text()) if path.is_file() else {}
            if "engines" not in previous or "error" in previous["engines"]:
                print(f"{size}: no timing results to add the memory to; run timing without --memory-only first")
                continue
            print(f"{size}: measuring the engines' peak GPU memory ...", flush=True)
            previous["engines"].update(engine_peaks(size, args.pipelines, common))
            path.write_text(json.dumps(previous, indent=2))
            results[size] = previous
            print(tables({size: previous})["memory"], flush=True)
            continue
        entry = {"gpu": torch.cuda.get_device_name(0), "gpu_load_before": load, "repeats": args.repeats,
                 "system": f"{platform.system()} {platform.release()}", "driver": gpu_driver()}
        stale = []
        if not args.no_engines:
            # The FP16 engines, and once more per INT8 level the model has engines for.
            sets = [("engines", "the engines", [])]
            levels = int8_sets(model_dir(width, height))
            for level, key in INT8_KEYS.items():
                if level in levels:
                    sets.append((key, f"the INT8 engines ({', '.join(levels[level])})", ["--int8", level]))
                else:
                    stale.append(key)
            for key, what, flag in sets:
                print(f"{size}: timing {what} ...", flush=True)
                entry[key] = _child(["--one", f"engines:{size}", *common, *flag])
                if "image" in args.pipelines:
                    images = _child(["--one", f"images:{size}", *common, *flag])
                    if "error" in images:
                        print(f"{size}: still images could not be timed ({images['error']}; the messages are above)")
                    elif "error" not in entry[key]:
                        entry[key]["image"] = images["image"]
                        entry[key]["gpu_memory_gb"].update(images["gpu_memory_gb"])
                if key == "engines" and "error" not in entry[key]:
                    entry[key].update(engine_peaks(size, args.pipelines, common))
        if not args.no_official:
            print(f"{size}: timing the official model ...", flush=True)
            plain = _child(["--one", f"official:{size}", *common])
            fast = _child(["--one", f"official-fast:{size}", *common])
            entry["official_plain"], entry["official_fast"] = plain, fast
            for kind, r in (("as it is", plain), ("with the official script's speed settings", fast)):
                if "error" in r:
                    print(f"{size}: the official model {kind} could not be timed ({r['error']}; its messages are above)")
            both = [r for r in (plain, fast) if "video_ms_per_frame" in r]
            if both:
                entry["official"] = best_official(both)
        path = RESULTS / f"{size}.json"
        previous = json.loads(path.read_text()) if path.is_file() else {}
        previous.update(entry)
        for key in stale:
            previous.pop(key, None)
        path.write_text(json.dumps(previous, indent=2))
        results[size] = previous
        print(report({size: previous}), flush=True)
    print("\nAll sizes (average of the runs, with the lowest and highest):\n" + report(results))


if __name__ == "__main__":
    main()
