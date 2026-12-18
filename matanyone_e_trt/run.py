"""Matte a video with the TensorRT engines.

    python -m matanyone_e_trt.run -i clip.mp4 -m first_frame_mask.png

Writes <name>_pha.mp4 (the alpha matte) and <name>_fgr.mp4 (the subject on a green screen) to
`results/`, like the official script. Engines for the clip's resolution are built on first use.
"""
import argparse
import ctypes
import os
import queue
import threading
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch

from matanyone_e_trt import plugin
from matanyone_e_trt.pipeline import MattingPipeline
from matanyone_e_trt.project import (META_NAME, add_precision_arguments, has_engines, is_current, load_geometry, model_dir,
                                     precision_choice)
from matanyone_e_trt.specs import IMAGE_NETWORKS, NETWORKS, PIPELINES
from matanyone_e_trt.video_io import (ColorInfo, FrameReader, GpuVideoUnavailable, GpuVideoWriter, VideoWriter,
                                      load_mask, output_stem, pick_video_codec, probe)

GREEN = (120, 255, 155)  # upstream's green-screen colour (RGB)


class Composer:
    """Turns (frame, alpha) into encoder-ready frames on the GPU.

    Produces 4:2:0 Y'CbCr images of the alpha matte and of the subject over a flat background, in
    the colour description of the source (`colors`). They come out either as yuv420p arrays in
    page-locked CPU memory, which the CPU only has to copy into a video encoder, or, with
    `on_device`, as NV12 images that stay on the GPU for `GpuVideoWriter`. With the plugin library
    built, the image maths is one kernel of that library; otherwise a series of PyTorch operations
    that compute the same thing (to within one level of rounding).
    """

    def __init__(self, height: int, width: int, device, colors: ColorInfo = ColorInfo(),
                 background: Sequence[int] = GREEN, ring: int = 10, rgb: bool = False, native: bool = True,
                 on_device: bool = False):
        self.h, self.w, self.device, self.on_device = height, width, device, on_device
        self.background = torch.tensor(background, dtype=torch.float32, device=device).view(3, 1, 1)
        matrix, offset = colors.from_rgb()  # RGB (0..255) -> Y'CbCr
        self.matrix = torch.tensor(matrix, dtype=torch.float32, device=device).view(3, 3, 1, 1)
        self.offset = torch.tensor(offset, dtype=torch.float32, device=device).view(1, 3, 1, 1)
        self.luma = colors.luma_of_unit()  # the matte as luma: alpha * scale + offset
        size = height * width * 3 // 2
        if not on_device:
            self.gpu = {k: torch.empty(size, dtype=torch.uint8, device=device) for k in ("pha", "fgr")}
            self.gpu["pha"][height * width:] = 128  # neutral chroma, written once
            self.host = {k: [torch.empty(size, dtype=torch.uint8).pin_memory() for _ in range(ring)]
                         for k in ("pha", "fgr")}
        self.rgb = rgb  # also produce 8-bit alpha and RGB composite images (for PNG frames)
        if rgb:
            shapes = (("pha", 1), ("fgr", 3))
            self.rgb_gpu = {k: torch.empty((height, width, c), dtype=torch.uint8, device=device) for k, c in shapes}
            self.rgb_host = {k: [torch.empty((height, width, c), dtype=torch.uint8).pin_memory() for _ in range(ring)]
                             for k, c in shapes}
        self.ring = ring
        self.index = 0
        self._native = None
        kernels = plugin.image_kernels() if native and height % 2 == 0 and width % 2 == 0 else None
        if kernels is not None:
            args = plugin.ComposeArgs(height=height, width=width, interleaved=int(on_device),
                                      pha_scale=self.luma[0], pha_offset=self.luma[1])
            args.background[:] = [float(v) for v in background]
            args.matrix[:] = [float(v) for v in matrix.flatten()]
            args.offset[:] = [float(v) for v in offset]
            self._native = (kernels["compose"], args)

    def __call__(self, image: torch.Tensor, alpha: torch.Tensor) -> dict:
        """image: uint8 [1, 3, H, W]; alpha: float [H, W]. Queues the work on the current stream.

        Returns {"pha": ..., "fgr": ...}, valid once that stream is synchronised: images of shape
        [H * 3 // 2, W], as page-locked arrays in yuv420p layout or, with `on_device`, as new CUDA
        tensors in NV12 layout (the luma rows, then the rows of interleaved chroma).
        """
        h, w = self.h, self.w
        slot = self.index % self.ring
        self.index += 1
        if self.on_device:
            # New memory every frame: the encoder reads it later, straight from the GPU.
            images = {k: torch.empty((h * 3 // 2, w), dtype=torch.uint8, device=self.device) for k in ("pha", "fgr")}
            planes = {"pha": images["pha"][:h], "pha_chroma": images["pha"][h:], "fgr": images["fgr"][:h],
                      "chroma": images["fgr"][h:]}
        else:  # the matte's chroma is constant and already in place
            planes = {"pha": self.gpu["pha"][:h * w], "pha_chroma": None, "fgr": self.gpu["fgr"][:h * w],
                      "chroma": self.gpu["fgr"][h * w:]}
        native = (self._native is not None and alpha.dtype == torch.float32 and alpha.stride(1) == 1
                  and image.is_contiguous())
        if native:
            function, args = self._native
            args.image, args.alpha, args.alpha_stride = image.data_ptr(), alpha.data_ptr(), alpha.stride(0)
            args.pha, args.fgr, args.fgr_chroma = (planes[k].data_ptr() for k in ("pha", "fgr", "chroma"))
            args.pha_chroma = planes["pha_chroma"].data_ptr() if self.on_device else None
            error = function(ctypes.byref(args), torch.cuda.current_stream().cuda_stream)
            if error:
                raise RuntimeError(f"the compositing kernel failed with CUDA error {error}")
        if not native or self.rgb:
            alpha = alpha.float().clamp(0, 1)
            composite = image[0].float() * alpha + self.background * (1 - alpha)  # [3, H, W], 0..255
        if not native:
            planes["pha"].view(h, w).copy_((alpha * self.luma[0] + (self.luma[1] + 0.5)).to(torch.uint8))
            # composite -> Y'CbCr, chroma averaged over 2x2
            ycc = torch.nn.functional.conv2d(composite.unsqueeze(0), self.matrix) + self.offset
            planes["fgr"].view(h, w).copy_((ycc[0, 0] + 0.5).clamp_(0, 255).to(torch.uint8))
            chroma = (torch.nn.functional.avg_pool2d(ycc[:, 1:], 2)[0] + 0.5).clamp_(0, 255).to(torch.uint8)
            if self.on_device:
                planes["chroma"].view(h // 2, w // 2, 2).copy_(chroma.permute(1, 2, 0))
                planes["pha_chroma"].fill_(128)
            else:
                planes["chroma"].view(2, h // 2, w // 2).copy_(chroma)
        if self.on_device:
            out = dict(images)
        else:
            out = {}
            for k in ("pha", "fgr"):
                host = self.host[k][slot]
                host.copy_(self.gpu[k], non_blocking=True)
                out[k] = host.numpy().reshape(h * 3 // 2, w)
        if self.rgb:
            self.rgb_gpu["pha"][..., 0] = (alpha * 255.0 + 0.5).to(torch.uint8)
            self.rgb_gpu["fgr"].copy_((composite + 0.5).clamp(0, 255).to(torch.uint8).permute(1, 2, 0))
            for k in ("pha", "fgr"):
                host = self.rgb_host[k][slot]
                host.copy_(self.rgb_gpu[k], non_blocking=True)
                out[f"{k}_rgb"] = host.numpy()
        return out


class FrameSaver:
    """Writes PNG frames on a few background threads (PNG compression is slow)."""

    def __init__(self, folder: Path, workers: int = 4):
        import cv2
        self.folder = Path(folder)
        for sub in ("pha", "fgr"):
            (self.folder / sub).mkdir(parents=True, exist_ok=True)
        self._queue = queue.Queue(maxsize=workers * 2)

        def work():
            while True:
                item = self._queue.get()
                if item is None:
                    break
                index, pha, fgr = item
                cv2.imwrite(str(self.folder / "pha" / f"{index:04d}.png"), pha)
                cv2.imwrite(str(self.folder / "fgr" / f"{index:04d}.png"), fgr[..., ::-1])

        self._threads = [threading.Thread(target=work, daemon=True) for _ in range(workers)]
        for thread in self._threads:
            thread.start()

    def write(self, index: int, pha: np.ndarray, fgr: np.ndarray) -> None:
        self._queue.put((index, pha.copy(), fgr.copy()))

    def close(self) -> None:
        for _ in self._threads:
            self._queue.put(None)
        for thread in self._threads:
            thread.join()


def ensure_model(width: int, height: int, model: Optional[str], convert_missing: bool = True,
                 image: bool = False) -> Path:
    """The model folder for this resolution, converting first if it has no engines yet. With
    `image`, a model converted for still images only will do."""
    path = Path(model) if model else model_dir(width, height)
    ready = ((path / META_NAME).is_file() and is_current(path)
             and (has_engines(path, NETWORKS) or (image and has_engines(path, IMAGE_NETWORKS))))
    if not ready:
        if model or not convert_missing:
            only_images = (path / META_NAME).is_file() and is_current(path) and has_engines(path, IMAGE_NETWORKS)
            raise FileNotFoundError(
                (f"{path} was converted for still images only. " if only_images else f"No engines of this version in {path}. ")
                + f"Run: python -m matanyone_e_trt.convert --width {width} --height {height}"
                + (f" --out {path}" if model else "") + (" --complete" if only_images else ""))
        print(f"No engines for {width}x{height} yet; converting (needed once per resolution, takes a while).")
        from matanyone_e_trt.convert import convert
        # For the image tool, only what still images need; a model that has that already is completed.
        convert(width, height, pipelines=("image",) if image else PIPELINES, complete=True)
    geo = load_geometry(path)
    if (geo.width, geo.height) != (width, height):
        raise ValueError(f"{path} is for {geo.width}x{geo.height}, but the input is {width}x{height}")
    return path


def open_writers(out_dir: Path, name: str, width: int, height: int, fps: float, codec: str, quality: int,
                 colors: ColorInfo, device, video_io: str = "auto", depth: int = 8, time_base=None):
    """Opens <name>_pha.mp4 and <name>_fgr.mp4 in `out_dir`: on the GPU's encoder, fed from GPU
    memory, when `video_io` and `codec` allow it and it is available, else on an encoder fed from
    the CPU. Returns (writers by kind, whether they take GPU images, the codec used).
    `time_base`: for frames that are written with times of their own (`VideoWriter`)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    on_device = False
    if video_io != "cpu" and (codec == "auto" or codec.endswith("_nvenc")):
        try:
            GpuVideoWriter.check("h264_nvenc" if codec == "auto" else codec, device)
            codec, on_device = ("h264_nvenc" if codec == "auto" else codec), True
        except GpuVideoUnavailable as error:
            if video_io == "gpu":
                raise
            print(f"Encoding from CPU memory (the GPU's encoder cannot be fed directly: {error}).")
    if on_device:
        writers = {k: GpuVideoWriter(out_dir / f"{name}_{k}.mp4", width, height, fps, codec, quality, depth=depth,
                                     colors=colors, device=device, time_base=time_base) for k in ("pha", "fgr")}
    else:
        codec = pick_video_codec(codec)
        writers = {k: VideoWriter(out_dir / f"{name}_{k}.mp4", width, height, fps, codec, quality, depth=depth,
                                  colors=colors, time_base=time_base) for k in ("pha", "fgr")}
    return writers, on_device, codec


def run(input_path: str, mask_path: str, output: str = "results", model: Optional[str] = None, n_warmup: int = 10,
        r_erode: int = 10, r_dilate: int = 10, suffix: str = "", save_frames: bool = False, codec: str = "auto",
        quality: int = 16, max_frames: Optional[int] = None, convert_missing: bool = True, progress: bool = True,
        lookahead: bool = True, video_io: str = "auto", on_frame=None, backend=None,
        _queue_ahead: bool = True, int8=None) -> dict:
    """Mattes one clip. `video_io` chooses where video is decoded and encoded: 'gpu' (the GPU's
    hardware decoder and encoder, frames never leave the GPU), 'cpu', or 'auto' (each side on the
    GPU when it can be). The mattes are the same either way. `on_frame(index, image, alpha)` is
    called for every frame with the tensors the engines read and wrote (uint8 [1, 3, H, W] and
    float [H, W], valid until the next frame), on the engines' stream: GPU work it queues there
    runs when the frame is done. `backend`: the engines of the clip's size, if they are loaded
    already (`TrtBackend`). `int8`: False for the FP16 engines throughout, "safe" for the FP16
    frame encoder (`TrtBackend`)."""
    from matanyone_e_trt import plugin
    from matanyone_e_trt.trt_runtime import TrtBackend
    width, height, fps, total = probe(input_path)
    if width % 2 or height % 2:
        raise ValueError(f"{input_path} is {width}x{height}, but the output videos (4:2:0) need an even width and "
                         "height. Crop or pad the input by one pixel first.")
    if backend is None:
        backend = TrtBackend(ensure_model(width, height, model, convert_missing), int8=int8)
    model_path, geo = backend.model, backend.geo
    if (geo.width, geo.height) != (width, height):
        raise ValueError(f"the engines are for {geo.width}x{geo.height}, {input_path} is {width}x{height}")
    print(f"Model: {model_path} - {geo.describe()}{backend.precision_note()}")
    if geo.use_smp and not geo.plugin and plugin.available():
        print("  These engines were converted without the plugin, which has been built since. Converting again "
              f"gives faster engines: python -m matanyone_e_trt.convert --width {width} --height {height}")
    pipeline = MattingPipeline(backend, geo)
    device = backend.device
    mask = torch.from_numpy(load_mask(mask_path, r_dilate, r_erode) / 255.0)

    name = output_stem(input_path) + (f"_{suffix}" if suffix else "")
    out_dir = Path(output)
    depth = 8
    # Decoding: on the GPU when the file allows it, so that frames go from the decoder to the
    # networks without a detour through the CPU.
    # (The loop below queues a frame's conversion a frame before the GPU gets to it, so a frame
    # from the reader is still in use when the third one after it has been read.)
    reader = FrameReader(input_path, device, max_frames, hardware=video_io != "cpu", held=3)
    if reader.hardware_error is not None:
        if video_io == "gpu":
            reader.close()
            raise GpuVideoUnavailable(f"cannot decode {input_path} on the GPU: {reader.hardware_error}")
        print(f"Decoding on the CPU (the GPU's decoder is not available for this input: {reader.hardware_error}).")
    colors = reader.colors
    # Encoding: the GPU's encoder fed from GPU memory, else an encoder fed from the CPU.
    try:
        writers, on_device, codec = open_writers(out_dir, name, width, height, fps, codec, quality, colors, device,
                                                 video_io, depth)
    except GpuVideoUnavailable:
        reader.close()
        raise
    saver = FrameSaver(out_dir / name) if save_frames else None
    composer = Composer(height, width, device, colors, ring=depth + 3, rgb=save_frames, on_device=on_device)
    if lookahead:
        # The file's next frame is known, so its encoder runs alongside the rest of the current
        # frame's work (needs a second encoder instance, a few hundred MB of GPU memory).
        try:
            lookahead = pipeline.enable_lookahead()
        except RuntimeError as error:
            print(f"Not enough GPU memory to encode one frame ahead ({error}); continuing without.")
            lookahead = False

    def upload(frame: torch.Tensor, target: torch.Tensor, stream) -> None:
        """A frame from the reader -> the engines' [1, 3, H, W] input buffer `target`."""
        with torch.cuda.stream(stream):
            reader.to_rgb(frame, target[0])

    bar = None
    if progress:
        import tqdm
        bar = tqdm.tqdm(total=reader.num_frames, unit="frame")
    frames, done_at = 0, []
    # Where the loop's time goes, per frame: queueing the networks, waiting for the decoder,
    # handing over the next frame, queueing the compositing, waiting for the GPU to finish the
    # frame before, and waiting for room in the encoders' queues. (The GPU works through all of
    # them: the largest of the three waits tells which part sets the pace.)
    parts = {k: [] for k in ("queue networks", "wait for decoder", "hand over next frame", "queue compositing",
                             "wait for GPU", "wait for encoders")}
    # The loop stays one frame ahead of the GPU: a frame's work is queued while the frame before
    # it is still being worked on, and what the loop waits for is that earlier frame, whose
    # images it then hands to the encoders. So the GPU never runs out of work between two frames.
    done_events = [torch.cuda.Event() for _ in range(3)]  # a frame is finished: taken in turn
    earlier = None  # (images, index, event) of the frame queued before the current one

    def deliver(entry) -> float:
        """Waits for a frame and hands its images to the encoders; returns when it was finished."""
        out, index, done = entry
        done.synchronize()
        finished = time.perf_counter()
        for k, writer in writers.items():
            writer.write(out[k])
        if saver is not None:
            saver.write(index, out["pha_rgb"], out["fgr_rgb"])
        return finished

    t_start = time.perf_counter()
    try:
        source = iter(reader)
        frame = next(source, None)
        while frame is not None:
            t0 = time.perf_counter()
            if frames == 0 or not lookahead:
                # Frames are written straight into the engines' input buffer.
                upload(frame, pipeline.image, backend.stream)
                alpha = pipeline.start(pipeline.image, mask, n_warmup) if frames == 0 else pipeline.step(pipeline.image)
            else:
                alpha = pipeline.step()  # this frame was handed over during the previous one
            image = pipeline.image
            if on_frame is not None:
                with torch.inference_mode(), torch.cuda.stream(backend.stream):
                    on_frame(frames, image, alpha)
            t1 = time.perf_counter()
            frame = next(source, None)
            t2 = time.perf_counter()
            if lookahead and frame is not None:
                if earlier is not None:
                    # The buffer the next frame goes into still holds the frame before this one.
                    pipeline.lookahead_stream.wait_event(earlier[2])
                upload(frame, pipeline.next_image, pipeline.lookahead_stream)
                pipeline.prepare()
            t3 = time.perf_counter()
            done = done_events[frames % len(done_events)]
            with torch.cuda.stream(backend.stream):
                out = composer(image, alpha)
                done.record()
            t4 = time.perf_counter()
            if not _queue_ahead:
                done.synchronize()
            t5 = deliver(earlier) if earlier is not None else time.perf_counter()
            earlier = (out, frames, done)
            t6 = time.perf_counter()
            if frames > 0:
                for k, seconds in zip(parts, (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t6 - t5)):
                    parts[k].append(seconds * 1e3)
            done_at.append(t6)
            frames += 1
            if bar is not None:
                bar.update(1)
        if earlier is not None:
            deliver(earlier)
    finally:
        if bar is not None:
            bar.close()
        reader.close()
        for writer in writers.values():
            writer.close()
        if saver is not None:
            saver.close()
    seconds = time.perf_counter() - t_start
    # Throughput once the first frame's warm-up passes and the start-up of the encoders are over.
    # Means, not medians: every fifth frame also enters the memory bank and takes longer.
    skip = min(21, frames // 2)
    running = (frames - 1 - skip) / (done_at[-1] - done_at[skip]) if frames - 1 > skip else 0.0
    stats = {"frames": frames, "size": f"{width}x{height}", "codec": codec, "seconds": seconds, "lookahead": bool(lookahead),
             "decoded_on": reader.decoded_on, "encoder_fed_from": "GPU" if on_device else "CPU",
             "fps_end_to_end": frames / seconds if seconds > 0 else 0.0, "fps_running": running,
             "ms_per_frame": 1000.0 / running if running else 0.0,
             "loop_ms": {k: float(np.mean(v[skip:])) if v[skip:] else 0.0 for k, v in parts.items()},
             "outputs": [str(out_dir / f"{name}_pha.mp4"), str(out_dir / f"{name}_fgr.mp4")]}
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-i", "--input", required=True, help="video file or folder of frames")
    parser.add_argument("-m", "--mask", required=True, help="segmentation mask of the subject in the first frame")
    parser.add_argument("-o", "--output", default="results", help="output folder (default results/)")
    parser.add_argument("--model", default=None, help="model folder (default work/<width>x<height>)")
    parser.add_argument("-w", "--warmup", type=int, default=10, help="first-frame warm-up iterations (default 10)")
    parser.add_argument("-e", "--erode-kernel", type=int, default=10, help="erosion of the input mask (default 10)")
    parser.add_argument("-d", "--dilate-kernel", type=int, default=10, help="dilation of the input mask (default 10)")
    parser.add_argument("--suffix", default="", help="appended to the output names")
    parser.add_argument("--save-frames", action="store_true", help="also write PNG frames")
    parser.add_argument("--codec", default="auto", help="auto, h264_nvenc, libx264, hevc_nvenc, ... (default auto)")
    parser.add_argument("--video-io", default="auto", choices=("auto", "gpu", "cpu"),
                        help="where video is decoded and encoded: on the GPU's own decoder and encoder without "
                             "leaving GPU memory, or on the CPU (default auto: on the GPU where possible)")
    parser.add_argument("--quality", type=int, default=16, help="x264 CRF; lower is better (default 16)")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--no-convert", action="store_true", help="fail instead of building missing engines")
    parser.add_argument("--timing", action="store_true", help="also print where the loop's time went")
    parser.add_argument("--no-lookahead", action="store_true",
                        help="do not encode the next frame while the current one is being finished: saves the GPU "
                             "memory of a second encoder (0.1 GB at 1280x720, 1.1 GB at 3840x2160), for a GPU that "
                             "is short of it; 1%% to 7%% slower")
    add_precision_arguments(parser)
    args = parser.parse_args()
    stats = run(args.input, args.mask, args.output, args.model, args.warmup, args.erode_kernel, args.dilate_kernel,
                args.suffix, args.save_frames, args.codec, args.quality, args.max_frames, not args.no_convert,
                lookahead=not args.no_lookahead, video_io=args.video_io, int8=precision_choice(args))
    print(f"{stats['frames']} frames at {stats['size']} in {stats['seconds']:.1f} s: {stats['fps_running']:.1f} FPS "
          f"once running, {stats['ms_per_frame']:.1f} ms per frame ({stats['decoded_on']} decode + matting + "
          f"{stats['codec']} encode from {stats['encoder_fed_from']} memory)")
    if args.timing:
        print("  the loop, per frame: " + ", ".join(f"{name} {ms:.2f} ms" for name, ms in stats["loop_ms"].items()))
    for path in stats["outputs"]:
        print(f"  {path}")


if __name__ == "__main__":
    main()
