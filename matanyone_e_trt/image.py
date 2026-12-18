"""Matte still images with the TensorRT engines.

    python -m matanyone_e_trt.image -i photo.jpg -m mask.png
    python -m matanyone_e_trt.image -i photos/ -m masks/      # masks matched by file name

Writes <name>_pha.png (the alpha matte) and <name>_rgba.png (the image with the matte as its
alpha channel) to `results/`.

A still image is matted the way the official script mattes the first frame of a clip: the given
mask is memorised and the image is predicted `warmup + 1` times. Engines are built for one frame
size. An image of exactly that size is matted as it is; any other is scaled down, if it has to
be, to fit into the frame of the closest model that exists, and its matte is scaled back
(`--exact` builds engines for the image's own size instead, which takes minutes per size).
"""
import argparse
import os
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from matanyone_e_trt.geometry import Geometry
from matanyone_e_trt import plugin
from matanyone_e_trt.pipeline import MattingPipeline
from matanyone_e_trt.project import add_precision_arguments, list_models, model_dir, precision_choice
from matanyone_e_trt.video_io import IMAGE_EXTENSIONS, load_mask

GREEN = (120, 255, 155)  # upstream's green-screen colour (RGB)
OUTPUTS = ("pha", "rgba", "fgr")


@dataclass(frozen=True)
class Fit:
    """Where an image of [height, width] goes in a model's frame: scaled to [h, w], with its top
    left corner at (top, left). The rest of the frame is black, and outside the mask."""
    height: int
    width: int
    h: int
    w: int
    top: int
    left: int

    @staticmethod
    def of(height: int, width: int, geo: Geometry) -> "Fit":
        scale = min(1.0, geo.height / height, geo.width / width)  # never enlarged
        h = min(geo.height, max(1, round(height * scale)))
        w = min(geo.width, max(1, round(width * scale)))
        return Fit(height, width, h, w, (geo.height - h) // 2, (geo.width - w) // 2)

    @property
    def scale(self) -> float:
        return min(self.h / self.height, self.w / self.width)

    @property
    def resized(self) -> bool:
        return (self.h, self.w) != (self.height, self.width)

    def describe(self, geo: Geometry) -> str:
        if not self.resized and (self.h, self.w) == (geo.height, geo.width):
            return "at its own size"
        how = f"scaled to {self.w}x{self.h}" if self.resized else "at its own size"
        return f"{how} in the {geo.width}x{geo.height} frame"


def align_mask(mask: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """A mask for an image of [height, width]. Upstream pads image and mask to multiples of 16
    separately, each centred, so a mask a few rows or columns off the image's size still lines
    up (its own example pairs a 1080-row mask with a 1088-row video); the same is done here."""
    if tuple(mask.shape) == (height, width):
        return mask
    if mask.dim() != 2:
        raise ValueError(f"expected a mask of shape [H, W], got {tuple(mask.shape)}")
    image, own = Geometry(height, width), Geometry(mask.shape[0], mask.shape[1])
    if (own.H, own.W) != (image.H, image.W):
        raise ValueError(f"the mask is {mask.shape[1]}x{mask.shape[0]}, the image {width}x{height}")
    padded = F.pad(mask, own.pad)  # [H16, W16], as upstream sees it
    left, _, top, _ = image.pad
    return padded[top:top + height, left:left + width]


def choose_model(height: int, width: int, models: Sequence[Tuple[Path, Geometry]]) -> Optional[Tuple[Path, Geometry]]:
    """The model to matte an image of this size with: the one for exactly this size, else the
    one that scales the image down least, else among those the one with the smallest frame."""
    def rank(entry):
        geo = entry[1]
        scale = min(1.0, geo.height / height, geo.width / width)
        return (geo.height, geo.width) != (height, width), -scale, geo.height * geo.width
    return min(models, key=rank) if models else None


class ImageMatter:
    """Mattes still images with the engines of one model, every stage on the GPU.

        matter = ImageMatter("work/1920x1080")
        alpha = matter(image, mask)      # uint8 RGB [H, W, 3] and a mask [H, W] -> float [H, W] on the GPU

    Images go through `load` (to the GPU), `matte` and `finish`; `__call__` chains the three.
    Between `matte` and `finish` of one image, `load` of the next may be called: its encoder then
    runs while the first image is still being predicted.
    """

    def __init__(self, model, n_warmup: int = 10, lookahead: bool = True, engine_dir=None, backend=None,
                 int8=None):
        from matanyone_e_trt.trt_runtime import TrtBackend
        if backend is None:  # the networks made for still images, where the model has them
            backend = TrtBackend(model, engine_dir, networks=TrtBackend.still_networks(model, engine_dir), int8=int8)
        self.backend = backend
        self.geo = self.backend.geo
        self.device = self.backend.device
        self.pipeline = MattingPipeline(self.backend, self.geo)
        self.n_warmup = n_warmup
        self.lookahead = False
        if lookahead:
            try:
                self.lookahead = self.pipeline.enable_lookahead()
            except RuntimeError:  # not enough GPU memory for a second encoder
                self.lookahead = False
        self._stream = torch.cuda.Stream(device=self.device)  # uploads
        self._busy = False  # an image is between `matte` and `finish`
        self._loaded = None
        self._in_flight = None  # see `matte`
        self._uploaded = None  # set when the previous image has left its page-locked buffer
        self._pinned: Dict[tuple, torch.Tensor] = {}

    def _host(self, key: str, shape: tuple, dtype) -> torch.Tensor:
        """A page-locked CPU buffer per kind and shape (reused by images of the same size)."""
        buffer = self._pinned.get((key, shape, dtype))
        if buffer is None:
            buffer = self._pinned[(key, shape, dtype)] = torch.empty(shape, dtype=dtype).pin_memory()
        return buffer

    def load(self, image, mask, bgr: bool = False) -> None:
        """Takes the next image: uint8 [H, W, 3] (RGB, or BGR with `bgr`) and its mask [H, W],
        non-zero on the subject, as NumPy arrays or tensors. Queues the upload, the scaling into
        the model's frame and, if another image is being matted, the encoder."""
        if self._loaded is not None:
            raise RuntimeError("an image is already loaded; call matte() first")
        geo, pipeline = self.geo, self.pipeline
        image, mask = torch.as_tensor(image), torch.as_tensor(mask)
        if image.dim() != 3 or image.shape[2] != 3 or image.dtype != torch.uint8:
            raise ValueError(f"expected a uint8 image of shape [H, W, 3], got {image.dtype} {tuple(image.shape)}")
        mask = align_mask(mask, image.shape[0], image.shape[1])
        fit = Fit.of(image.shape[0], image.shape[1], geo)
        ahead = self._busy and self.lookahead
        stream = pipeline.lookahead_stream if ahead else self.backend.stream
        target = pipeline.next_image if ahead else pipeline.image
        with torch.inference_mode(), torch.cuda.stream(stream):
            if image.device.type != "cuda":
                host = self._host("image", tuple(image.shape), torch.uint8)
                if self._uploaded is not None:
                    self._uploaded.synchronize()
                host.copy_(image)
                image = host.to(self.device, non_blocking=True)
                self._uploaded = torch.cuda.Event()
                self._uploaded.record()
            # The image as RGB planes [3, H, W], which the outputs are made from. An image of the
            # frame's own size goes straight into the engines' buffer.
            if (fit.height, fit.width) == (geo.height, geo.width):
                source = target[0]
                plugin.unpack(image, source, bgr)
            else:
                source = torch.empty((3, fit.height, fit.width), dtype=torch.uint8, device=self.device)
                plugin.unpack(image, source, bgr)
                planes = source
                if fit.resized:
                    planes = F.interpolate(source[None].float(), size=(fit.h, fit.w), mode="bilinear", antialias=True,
                                           align_corners=False)[0].add_(0.5).clamp_(0, 255).to(torch.uint8)
                target.zero_()
                target[0, :, fit.top:fit.top + fit.h, fit.left:fit.left + fit.w].copy_(planes)
            mask = (mask.to(self.device, non_blocking=True) != 0).float()
            if fit.resized:
                mask = F.interpolate(mask[None, None], size=(fit.h, fit.w), mode="nearest")[0, 0]
            placed = torch.zeros((geo.height, geo.width), device=self.device)
            placed[fit.top:fit.top + fit.h, fit.left:fit.left + fit.w] = mask
            if ahead:
                pipeline.prepare()
        self._loaded = (fit, source, placed, ahead)

    def matte(self) -> Tuple[Fit, torch.Tensor, torch.Tensor]:
        """Queues the matting of the loaded image. Returns its placement, its RGB planes
        [3, H, W] and its matte [H, W] at the image's own size, as tensors on the GPU that are
        ready after `finish()`; the matte is a float in [0, 1]. The planes may be the engines'
        own input buffer: use them (`outputs` does) before loading the image after the next."""
        if self._loaded is None:
            raise RuntimeError("no image is loaded; call load() first")
        fit, source, mask, ahead = self._loaded
        self._loaded = None
        # The image's planes and its mask may have been made on the other stream, and what is
        # queued here reads them later. Memory that is given back is handed out again at once
        # to the stream it came from, where the next image's `load` would overwrite it before
        # it has been read: so both are held until `finish`.
        self._in_flight = (source, mask)
        pipeline = self.pipeline
        with torch.inference_mode(), torch.cuda.stream(self.backend.stream):
            if not ahead:  # the upload ran on the engines' own stream, in order
                alpha = pipeline.matte_image(pipeline.image, mask, self.n_warmup)
            else:  # the mask was written on the other stream: its work is part of what `prepare` recorded
                alpha = pipeline.matte_image(None, mask, self.n_warmup)
            alpha = alpha[fit.top:fit.top + fit.h, fit.left:fit.left + fit.w]
            if fit.resized:
                alpha = F.interpolate(alpha[None, None].float(), size=(fit.height, fit.width), mode="bilinear",
                                      align_corners=False)[0, 0]
            alpha = alpha.float().clamp(0, 1)
        self._busy = True
        return fit, source, alpha

    def finish(self) -> None:
        """Waits for the image queued by `matte` (and for everything it reads)."""
        self.pipeline.sync()
        self._busy = False
        self._in_flight = None

    def __call__(self, image, mask, bgr: bool = False) -> torch.Tensor:
        self.load(image, mask, bgr)
        alpha = self.matte()[2]
        self.finish()
        return alpha

    def outputs(self, source: torch.Tensor, alpha: torch.Tensor, kinds: Sequence[str] = ("pha", "rgba"),
                alpha_bits: int = 8, background: Sequence[int] = GREEN) -> Dict[str, np.ndarray]:
        """Queues the output images of a matted image and their download; the arrays (page-locked
        buffers that the next image of this size reuses) are valid after `finish()`, in the
        channel order OpenCV writes: `pha` [H, W] (uint8 or uint16), `rgba` [H, W, 4] as BGRA,
        `fgr` [H, W, 3] as BGR (the subject on a flat background)."""
        out = {}
        channels = {"pha": 1, "rgba": 4, "fgr": 3}
        with torch.inference_mode(), torch.cuda.stream(self.backend.stream):
            for kind in kinds:
                if kind not in channels:
                    raise ValueError(f"unknown output '{kind}' (choose from {', '.join(OUTPUTS)})")
                if kind == "pha" and alpha_bits != 8:
                    image = (alpha * 65535.0 + 0.5).to(torch.int32).to(torch.uint16)
                else:  # one pass over the image per output
                    image = torch.empty((*alpha.shape, channels[kind]), dtype=torch.uint8, device=self.device)
                    plugin.show(source, alpha, image, background if kind == "fgr" else None, bgr=True)
                    if kind == "pha":
                        image = image[..., 0]
                host = self._host(kind, tuple(image.shape), image.dtype)
                host.copy_(image, non_blocking=True)
                out[kind] = host.numpy()
        return out


def find_images(path: str) -> List[Path]:
    path = Path(path)
    if path.is_dir():
        return sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not path.is_file():
        raise FileNotFoundError(path)
    return [path]


def find_mask(image: Path, masks: Path) -> Path:
    if masks.is_file():
        return masks
    for extension in (".png",) + tuple(e for e in IMAGE_EXTENSIONS if e != ".png"):
        candidate = masks / (image.stem + extension)
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"no mask for {image.name} in {masks} (expected {image.stem}.png)")


def image_size(path: Path) -> Tuple[int, int]:
    """(height, width) as OpenCV will load it, read from the file's header."""
    from PIL import Image, ImageOps
    with Image.open(path) as image:
        if image.getexif().get(0x0112, 1) in (5, 6, 7, 8):  # stored on its side
            return image.width, image.height
        return image.height, image.width


class _Loader:
    """Reads images and masks on background threads, in order, a few ahead of the GPU."""

    def __init__(self, items: Sequence[Tuple[Path, Path]], r_dilate: int, r_erode: int, workers: int = 3):
        self._items = list(items)
        self._results: Dict[int, tuple] = {}
        self._condition = threading.Condition()
        self._next = 0  # next item to hand to a worker
        self._taken = 0  # items the consumer has taken
        self._ahead = workers * 2
        self._kernels = (r_dilate, r_erode)
        self._threads = [threading.Thread(target=self._work, daemon=True) for _ in range(workers)]
        for thread in self._threads:
            thread.start()

    def _work(self) -> None:
        while True:
            with self._condition:
                while self._next < len(self._items) and self._next >= self._taken + self._ahead:
                    self._condition.wait()
                if self._next >= len(self._items):
                    return
                index = self._next
                self._next += 1
            path, mask_path = self._items[index]
            try:
                image = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError(f"cannot read {path}")
                result = (image, load_mask(str(mask_path), *self._kernels))
            except Exception as error:  # raised where the image is taken
                result = error
            with self._condition:
                self._results[index] = result
                self._condition.notify_all()

    def __iter__(self) -> Iterator[tuple]:
        for index in range(len(self._items)):
            with self._condition:
                while index not in self._results:
                    self._condition.wait()
                result = self._results.pop(index)
                self._taken = index + 1
                self._condition.notify_all()
            if isinstance(result, Exception):
                raise result
            yield result


class _Saver:
    """Writes PNG files on background threads (PNG compression is slow)."""

    def __init__(self, compression: int = 1, workers: int = 4):
        self._queue = queue.Queue(maxsize=workers * 2)
        self._params = [cv2.IMWRITE_PNG_COMPRESSION, int(compression)]
        self._error = None

        def work():
            while True:
                item = self._queue.get()
                if item is None:
                    return
                try:
                    if not cv2.imwrite(item[0], item[1], self._params):
                        raise OSError(f"cannot write {item[0]}")
                except Exception as error:
                    self._error = error

        self._threads = [threading.Thread(target=work, daemon=True) for _ in range(workers)]
        for thread in self._threads:
            thread.start()

    def write(self, path: Path, image: np.ndarray) -> None:
        self._queue.put((str(path), image.copy()))

    def close(self) -> None:
        for _ in self._threads:
            self._queue.put(None)
        for thread in self._threads:
            thread.join()
        if self._error is not None:
            raise self._error


def run(input_path: str, mask_path: str, output: str = "results", model: Optional[str] = None, n_warmup: int = 10,
        r_erode: int = 10, r_dilate: int = 10, outputs: Sequence[str] = ("pha", "rgba"), alpha_bits: int = 8,
        compression: int = 1, exact: bool = False, lookahead: bool = True, progress: bool = True,
        int8=None) -> dict:
    """Mattes one image or a folder of images; returns timings and the files written. `int8`:
    False for the FP16 engines throughout, "safe" for the FP16 frame encoder (`TrtBackend`)."""
    from matanyone_e_trt.project import load_geometry
    from matanyone_e_trt.run import ensure_model
    images = find_images(input_path)
    if not images:
        raise FileNotFoundError(f"no images in {input_path}")
    masks = Path(mask_path)
    items = [(path, find_mask(path, masks)) for path in images]
    # Which model each image goes to. Images that share one are matted together, since only
    # one model's engines are loaded at a time.
    if model:
        known = [(Path(model), load_geometry(model))]
    else:
        known = list_models(image=True)
    groups: Dict[Path, List[int]] = {}
    for index, (path, _) in enumerate(items):
        height, width = image_size(path)
        choice = None if exact and not model else choose_model(height, width, known)
        if choice is None or (exact and not model and (choice[1].height, choice[1].width) != (height, width)):
            folder = ensure_model(width, height, None, image=True)
            choice = (folder, load_geometry(folder))
            if all(choice[0] != k[0] for k in known):
                known.append(choice)
        groups.setdefault(choice[0], []).append(index)
    out_dir = Path(output)
    out_dir.mkdir(parents=True, exist_ok=True)
    saver = _Saver(compression)
    bar = None
    if progress:
        import tqdm
        bar = tqdm.tqdm(total=len(items), unit="image")
    written, gpu_ms, fits = [], [], {}
    t_start = time.perf_counter()
    try:
        for folder, indices in groups.items():
            matter = ImageMatter(folder, n_warmup, lookahead, int8=int8)
            geo = matter.geo
            # As the video tool does: which model, and which of its networks run in INT8.
            (bar.write if bar is not None else print)(f"Model: {folder} - {geo.describe()}{matter.backend.precision_note()}")
            loader = iter(_Loader([items[i] for i in indices], r_dilate, r_erode))
            current = next(loader, None)
            if current is not None:
                matter.load(*current, bgr=True)
            for position, index in enumerate(indices):
                t0 = time.perf_counter()
                fit, source, alpha = matter.matte()
                host = matter.outputs(source, alpha, outputs, alpha_bits)
                t1 = time.perf_counter()
                following = next(loader, None)  # usually waiting already; else this waits for the disk
                t2 = time.perf_counter()
                if following is not None:
                    matter.load(*following, bgr=True)
                matter.finish()
                t3 = time.perf_counter()
                gpu_ms.append((t3 - t0 - (t2 - t1)) * 1e3)
                fits[items[index][0].name] = fit.describe(geo)
                for kind, array in host.items():
                    target = out_dir / f"{items[index][0].stem}_{kind}.png"
                    saver.write(target, array)
                    written.append(str(target))
                if bar is not None:
                    bar.update(1)
            del matter, loader
            torch.cuda.empty_cache()
    finally:
        if bar is not None:
            bar.close()
        saver.close()
    seconds = time.perf_counter() - t_start
    # The first images include one-off work (the engines' launch sequences are recorded on first use).
    warm = gpu_ms[3:] if len(gpu_ms) > 6 else gpu_ms
    return {"images": len(items), "seconds": seconds, "images_per_second": len(items) / seconds if seconds else 0.0,
            "ms_per_image": float(np.median(warm)), "ms_first_image": float(gpu_ms[0]), "fits": fits,
            "warmed": len(gpu_ms) > 6,
            "models": [str(folder) for folder in groups], "outputs": written}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-i", "--input", required=True, help="image file or folder of images")
    parser.add_argument("-m", "--mask", required=True,
                        help="segmentation mask of the subject: one file, or a folder with a mask per image "
                             "under the image's name")
    parser.add_argument("-o", "--output", default="results", help="output folder (default results/)")
    parser.add_argument("--model", default=None, help="model folder (default: the closest in work/)")
    parser.add_argument("-w", "--warmup", type=int, default=10, help="warm-up iterations (default 10)")
    parser.add_argument("-e", "--erode-kernel", type=int, default=10, help="erosion of the input mask (default 10)")
    parser.add_argument("-d", "--dilate-kernel", type=int, default=10, help="dilation of the input mask (default 10)")
    parser.add_argument("--outputs", default="pha,rgba",
                        help="comma-separated: pha (the matte), rgba (the image with the matte as alpha channel), "
                             "fgr (the subject on a green screen); default pha,rgba")
    parser.add_argument("--alpha-bits", type=int, default=8, choices=(8, 16), help="bit depth of the pha output")
    parser.add_argument("--png-compression", type=int, default=1, help="0 (fastest) to 9 (smallest); default 1")
    parser.add_argument("--exact", action="store_true",
                        help="build engines for each image size that has none, instead of scaling the image "
                             "into the frame of an existing model")
    parser.add_argument("--no-lookahead", action="store_true",
                        help="do not start on the next image while the current one is being finished")
    add_precision_arguments(parser)
    args = parser.parse_args()
    kinds = [k for k in args.outputs.split(",") if k]
    for kind in kinds:
        if kind not in OUTPUTS:
            parser.error(f"unknown output '{kind}' (choose from {', '.join(OUTPUTS)})")
    stats = run(args.input, args.mask, args.output, args.model, args.warmup, args.erode_kernel, args.dilate_kernel,
                kinds, args.alpha_bits, args.png_compression, args.exact, not args.no_lookahead,
                int8=precision_choice(args))
    print(f"{stats['images']} image(s) in {stats['seconds']:.1f} s ({stats['images_per_second']:.2f} per second, "
          f"loading the engines included); matting takes {stats['ms_per_image']:.0f} ms per image "
          + ("once running" if stats["warmed"] else "here, the engines' first use included (less in a longer row)"))
    for name, how in list(stats["fits"].items())[:10]:
        print(f"  {name}: matted {how}")
    for path in stats["outputs"][:10]:
        print(f"  {path}")
    if len(stats["outputs"]) > 10:
        print(f"  ... and {len(stats['outputs']) - 10} more in {args.output}")


if __name__ == "__main__":
    main()
