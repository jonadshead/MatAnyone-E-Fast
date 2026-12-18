"""Checks the three tools against the plain frame-by-frame loop: the mattes have to be the same.

    python -m matanyone_e_trt.testclips                       # once: makes work/clips/
    python -m matanyone_e_trt.pipeline_test                   # every benchmark size that is converted
    python -m matanyone_e_trt.pipeline_test --sizes 1280x720 --parts live --rates 0 30 240

The tools take shortcuts that the plain loop (`MattingPipeline.start`, then `step` frame by
frame, waiting for each) does not. The video tool encodes the next frame on a second stream and
stays a frame ahead of the GPU; the image tool starts the next image's encoder while the
current image is still being predicted; the live tool starts a frame from the source's thread
with one recorded launch, keeps the GPU busy between frames, drops frames it has no time for
and starts over when asked. None of that may change a matte. So each tool runs on the test
clip, and then the plain loop mattes exactly the frames that tool matted, from the same starts.
Every matte has to be equal bit for bit.

The video tool also reads the file in its own way: it decodes on the GPU where it can and
converts the colours itself, where the official script lets FFmpeg do both on the CPU. Its frames
have to be the official script's to the bit, or its mattes would not be the ones the accuracy
figures are about. That is checked on the frames each run of the tool matted, and for the tool's
reader alone on the whole clip, decoded on the GPU and on the CPU.

The reader's conversion reproduces FFmpeg's for the frames videos have. FFmpeg 9.1 (PyAV 19.1)
converts frames narrower than 16 pixels with another rounding, and there the reader has to
notice and leave the conversion to FFmpeg: checked once, on a clip that is 12 pixels wide.

A file can ask players to show its picture turned, as a phone's upright video does. The tool
mattes the frames the way they are stored, like the official script, and passes the note on, so
its results play the way the source does: checked once, on a copy of the first clip that carries
such a note, with the video written from GPU memory and from CPU memory.

The live tool gets its frames from memory at each of `--rates` (0: every frame, as fast as it is
taken; a rate the GPU cannot keep up with makes it skip frames), with the GPU kept busy and left
idle between frames, with a new start in the middle, and once without the second encoder.

What the live tool does with a camera is checked on a device that is not there (`FakeCamera`):
one that reports no frame rate, answers a size it does not have with another, hands each
picture out twice, or stands still.

The pictures for the preview window are handed to the window's thread without a copy, so a run
with a reader in another thread checks that each picture it is handed is its frame's, and stays
that while it is held and later frames are made.

The engines share their working memory (`trt_runtime.Scratch`), which must not change a matte
either: the plain loop is run once more on engines that have a block each.

The image tool is checked on the engines it loads: the ones made for still images where the
model has them. Those are other graphs than the video ones, so against the video engines their
mattes can only be close, not equal; how close is printed (`validate` measures both against the
official model).

A model with INT8 engines is tested once for every set of engines the tools can load from it:
all its INT8 engines (`convert --int8 encoder`), the INT8 engines without the frame encoder's
(`convert --int8`, or `--fp16-encoder` on the tools) and the FP16 engines (`--fp16` on the
tools; here `--fp16` tests only those).

One check is of another kind: every command of the package has to print its `--help`. A help
text is a format string to argparse, so a single unescaped percent sign in one ends `--help` in
an error, and nothing else here would notice.
"""
import argparse
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch

from matanyone_e_trt.project import int8_sets, model_dir
from matanyone_e_trt.specs import NETWORKS
from matanyone_e_trt.testclips import SIZES, clip_paths
from matanyone_e_trt.video_io import iter_frames, load_mask


class Fingerprints:
    """Two sums over a matte's bits, kept on the GPU: equal mattes give equal sums, and a matte
    that differs anywhere all but certainly differs in them. (A copy of every matte would not
    fit at the larger sizes.)"""

    def __init__(self):
        self._weights = None

    def __call__(self, alpha: torch.Tensor) -> torch.Tensor:
        bits = alpha.contiguous().view(torch.int16 if alpha.dtype == torch.float16 else torch.int32).flatten().long()
        if self._weights is None:
            self._weights = torch.arange(bits.numel(), device=bits.device) % 65521 + 1
        return torch.stack([bits.sum(), (bits * self._weights).sum()])


def _to_gpu(frame: np.ndarray, device) -> torch.Tensor:
    return torch.from_numpy(frame).to(device).permute(2, 0, 1)[None].contiguous()


def check_video(backend, clip: str, mask: str, max_frames: int = 60, lookahead: bool = True) -> Tuple[int, int, int]:
    """The video tool on the first frames of `clip`, and the plain loop over the frames it read.
    Returns (frames compared, frames whose mattes differ, frames that are not, to the bit, what
    the official script reads from the file: PyAV's conversion to RGB, as `iter_frames` gives it).

    The last count is what makes the tool's mattes the official model's: the tool decodes on the
    GPU and converts the colours itself, and a frame that is one level off in places is enough to
    move a matte further than the official model's own mixed precision does. (The plain loop
    could not tell: it is given the frames the tool read.)"""
    from matanyone_e_trt import run as runner
    from matanyone_e_trt.pipeline import MattingPipeline
    fingerprint, seen = Fingerprints(), []

    def collect(index: int, image: torch.Tensor, alpha: torch.Tensor) -> None:
        seen.append((image.clone(), fingerprint(alpha)))

    with tempfile.TemporaryDirectory() as folder:
        runner.run(clip, mask, output=folder, max_frames=max_frames, progress=False, lookahead=lookahead,
                   on_frame=collect, backend=backend)
    pipeline = MattingPipeline(backend, backend.geo)
    mask_t = torch.from_numpy(load_mask(mask, 10, 10) / 255.0)
    differing = other_frames = 0
    official = iter_frames(clip, len(seen))
    for i, (image, expected) in enumerate(seen):
        other_frames += int(not torch.equal(image, _to_gpu(next(official), image.device)))
        with torch.cuda.stream(backend.stream):
            alpha = pipeline.start(image, mask_t) if i == 0 else pipeline.step(image)
            differing += int(not torch.equal(fingerprint(alpha), expected))
    return len(seen), differing, other_frames


def check_turn_note(backend, clip: str, mask: str, max_frames: int = 6) -> Tuple[int, int, int]:
    """The video tool on a copy of `clip` that asks to be shown turned by a quarter (the same
    pictures, not encoded again), with its videos written from GPU memory and from CPU memory.
    Returns (output files, those that do not carry the source's note, frames that are not to the
    bit what the official script reads from the turned file)."""
    import av
    from matanyone_e_trt import run as runner
    from matanyone_e_trt.video_io import probe_colors
    files = without = other = 0
    with tempfile.TemporaryDirectory() as folder:
        turned = str(Path(folder) / "turned.mp4")
        with av.open(clip) as source, av.open(turned, "w") as target:
            stream = source.streams.video[0]
            copy = target.add_stream_from_template(stream)
            copy.set_display_rotation(90)
            for packet in source.demux(stream):
                if packet.dts is not None:
                    packet.stream = copy
                    target.mux(packet)
        note = probe_colors(turned).display
        for video_io in ("auto", "cpu"):
            seen: List[torch.Tensor] = []
            out = Path(folder) / video_io
            runner.run(turned, mask, output=str(out), max_frames=max_frames, progress=False, video_io=video_io,
                       on_frame=lambda index, image, alpha: seen.append(image.clone()), backend=backend)
            for image, official in zip(seen, iter_frames(turned, len(seen))):
                other += int(not torch.equal(image, _to_gpu(official, image.device)))
            for path in sorted(out.glob("*.mp4")):
                files += 1
                without += int(not note or probe_colors(str(path)).display != note)
    return files, without, other


def check_reader(clip: str, device="cuda") -> List[Tuple[str, int, int]]:
    """The video tool's reader on the whole clip, asked for the GPU's decoder and for the CPU's:
    (where it was decoded, frames read, frames that are not to the bit what the official script
    reads) for each. Needs no model."""
    from matanyone_e_trt.video_io import FrameReader
    out = []
    for hardware in (True, False):
        reader = FrameReader(clip, device, hardware=hardware)
        target = torch.empty((3, reader.height, reader.width), dtype=torch.uint8, device=device)
        count = other = 0
        try:
            official = iter_frames(clip)
            for frame in reader:
                reader.to_rgb(frame, target)
                other += int(not torch.equal(target, torch.from_numpy(next(official)).to(device).permute(2, 0, 1)))
                count += 1
        finally:
            reader.close()
        out.append((reader.decoded_on, count, other))
    return out


def check_narrow(device="cuda", width: int = 12, height: int = 16, frames: int = 6) -> List[Tuple[str, int, int]]:
    """`check_reader` on a clip of noise that is only 12 pixels wide, made here. Which way the
    reader converts it depends on the installed FFmpeg (`video_io.matches_ffmpeg`): with 9.0 by
    its own arithmetic, with 9.1 it lets FFmpeg convert. Either way every frame has to be the
    official script's."""
    import av
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as folder:
        clip = str(Path(folder) / "narrow.mp4")
        with av.open(clip, "w") as target:
            stream = target.add_stream("libx264", rate=24)
            context = stream.codec_context
            context.width, context.height, context.pix_fmt = width, height, "yuv420p"
            context.options = {"crf": "4"}
            for _ in range(frames):
                image = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
                for packet in stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")):
                    target.mux(packet)
            for packet in stream.encode(None):
                target.mux(packet)
        return check_reader(clip, device)


def plain_fingerprints(backend, frames: Sequence[np.ndarray], mask: np.ndarray, count: int = 24) -> torch.Tensor:
    """Fingerprints of what the plain loop makes on this backend: the mattes of the first
    `count` frames as a clip (where the backend has the video networks), then of three frames as
    still images."""
    from matanyone_e_trt.pipeline import MattingPipeline
    pipeline = MattingPipeline(backend, backend.geo)
    fingerprint, mask_t, out = Fingerprints(), (torch.from_numpy(mask) != 0).float(), []
    with torch.cuda.stream(backend.stream):
        if all(backend.has(name) for name in ("read", "decode")):
            for i, frame in enumerate(frames[:count]):
                image = _to_gpu(frame, backend.device)
                out.append(fingerprint(pipeline.start(image, mask_t) if i == 0 else pipeline.step(image)))
        for frame in frames[:count:max(1, count // 3)][:3]:
            out.append(fingerprint(pipeline.matte_image(_to_gpu(frame, backend.device), mask_t)))
    pipeline.sync()
    return torch.stack(out).cpu()


def engines_of(model, networks, level):
    """What `TrtBackend` takes for `int8` to load `networks` at INT8 level `level` (False: FP16):
    the level, or False where the folder has no INT8 engine of that level among these networks."""
    return level if level and level in int8_sets(model, networks=networks or NETWORKS) else False


def check_working_memory(model, networks, frames: Sequence[np.ndarray], mask: np.ndarray, level=False) -> Tuple[int, int]:
    """The plain loop on engines that share their working memory and on engines with a block
    each (one set on the GPU at a time). Returns (mattes compared, mattes that differ)."""
    from matanyone_e_trt.trt_runtime import TrtBackend
    prints = []
    for share in (True, False):
        backend = TrtBackend(model, networks=networks, share_memory=share, int8=engines_of(model, networks, level))
        prints.append(plain_fingerprints(backend, frames, mask))
        del backend
        torch.cuda.empty_cache()
    return len(prints[0]), int((prints[0] != prints[1]).any(dim=1).sum())


def check_images(backend, frames: Sequence[np.ndarray], mask: np.ndarray, count: int = 6) -> Tuple[int, int]:
    """The image tool on `count` frames as still images, each with a mask of its own (the clip's
    mask moved sideways, so that a mask that reached the wrong image would show). At the model's
    size: one at a time and in a row (where the next image is loaded and its encoder started
    while the current one is still being predicted), against the pipeline's own still-image
    call. Then cut smaller, so that the tool has to place them in the frame: in a row against
    one at a time. Returns (mattes compared, mattes that differ)."""
    from matanyone_e_trt.image import ImageMatter
    from matanyone_e_trt.pipeline import MattingPipeline
    images = [frames[i * (len(frames) - 1) // max(1, count - 1)] for i in range(count)]
    masks = [np.ascontiguousarray(np.roll(mask, 16 * (i - count // 2), axis=1)) for i in range(count)]
    height, width = images[0].shape[:2]
    cut = (slice(height // 8, height - height // 16), slice(width // 16, width - width // 8))
    small = [np.ascontiguousarray(image[cut]) for image in images], [np.ascontiguousarray(m[cut]) for m in masks]

    def tool(images, masks, lookahead: bool, fingerprint) -> Optional[List[torch.Tensor]]:
        matter = ImageMatter(None, lookahead=lookahead, backend=backend)
        if lookahead and not matter.lookahead:
            return None
        got = []
        if lookahead:
            matter.load(images[0], masks[0])
            for i in range(1, len(images) + 1):
                _, source, alpha = matter.matte()
                with torch.cuda.stream(backend.stream):  # the image as the tool holds it counts as well
                    got.append(torch.cat([fingerprint(alpha), source.sum(dtype=torch.int64)[None]]))
                del source, alpha
                if i < len(images):
                    matter.load(images[i], masks[i])
                matter.finish()
        else:
            for image, mask in zip(images, masks):
                matter.load(image, mask)
                _, source, alpha = matter.matte()
                matter.finish()
                with torch.cuda.stream(backend.stream):
                    got.append(torch.cat([fingerprint(alpha), source.sum(dtype=torch.int64)[None]]))
        return got

    compared = differing = 0
    fingerprint = Fingerprints()
    pipeline = MattingPipeline(backend, backend.geo)
    expected = []
    for image, mask in zip(images, masks):
        with torch.cuda.stream(backend.stream):
            frame = _to_gpu(image, backend.device)
            alpha = pipeline.matte_image(frame, (torch.from_numpy(mask) != 0).float())
            expected.append(torch.cat([fingerprint(alpha.float().clamp(0, 1)), frame.sum(dtype=torch.int64)[None]]))
    for lookahead in (False, True):
        got = tool(images, masks, lookahead, fingerprint)
        if got is not None:
            compared += len(got)
            differing += sum(int(not torch.equal(a, b)) for a, b in zip(got, expected))
    fingerprint = Fingerprints()  # another size
    one_by_one, in_a_row = tool(*small, False, fingerprint), tool(*small, True, fingerprint)
    if in_a_row is not None:
        compared += len(in_a_row)
        differing += sum(int(not torch.equal(a, b)) for a, b in zip(in_a_row, one_by_one))
    return compared, differing


def check_still_networks(backend, frame: np.ndarray, mask: np.ndarray) -> torch.Tensor:
    """The matte of one still image on this backend, as a CPU tensor."""
    from matanyone_e_trt.pipeline import MattingPipeline
    pipeline = MattingPipeline(backend, backend.geo)
    with torch.cuda.stream(backend.stream):
        alpha = pipeline.matte_image(_to_gpu(frame, backend.device), (torch.from_numpy(mask) != 0).float())
    pipeline.sync()
    return alpha.float().cpu()


def check_live(backend, frames: Sequence[np.ndarray], mask: str, rate: float, keep_busy: bool, seconds: float = 3.0,
               restart: bool = True, overlap: bool = True, n_warmup: int = 10) -> Tuple[int, int, int, dict]:
    """One live run, with a new start a third of the way through, and the plain loop over the
    frames it matted. Returns (frames compared, frames whose mattes differ, starts, the live
    run's measurements)."""
    from matanyone_e_trt.live import LiveMatting, MemorySource
    from matanyone_e_trt.pipeline import MattingPipeline
    fingerprint, got = Fingerprints(), []
    live = LiveMatting(MemorySource(frames, rate or None), mask=mask, backend=backend, keep_busy=keep_busy,
                       overlap=overlap, n_warmup=n_warmup)
    restart_at = None if restart else float("inf")

    def collect(frame) -> None:
        nonlocal restart_at
        if frame.alpha is None:
            return
        with torch.cuda.stream(backend.stream):  # behind the matte's own work, ahead of the next frame's
            got.append((frame.index, frame.first, fingerprint(frame.alpha)))
        if restart_at is None:  # counted from the first matte: loading and the first start take a while
            restart_at = time.perf_counter() + seconds / 3
        elif time.perf_counter() > restart_at:
            restart_at = float("inf")
            live.restart()

    try:
        stats = live.run(on_frame=collect, max_seconds=seconds)
    finally:
        live.close()
    del live
    pipeline = MattingPipeline(backend, backend.geo)
    mask_t = torch.from_numpy(load_mask(mask, 10, 10) / 255.0)
    period = max(1, 2 * (len(frames) - 1))  # the source plays the clip forwards and backwards
    differing = 0
    for index, first, seen in got:
        at = index % period
        with torch.cuda.stream(backend.stream):
            image = _to_gpu(frames[min(at, period - at)], backend.device)
            alpha = pipeline.start(image, mask_t, n_warmup) if first else pipeline.step(image)
            differing += int(not torch.equal(fingerprint(alpha), seen))
    return len(got), differing, sum(first for _, first, _ in got), stats


def check_preview(backend, frames: Sequence[np.ndarray], mask: str, seconds: float = 2.0) -> Tuple[int, int, int]:
    """A live run that makes the picture for a preview window with every frame, and a reader in
    another thread that takes them as the window does, but slowly: it holds each one while two or
    three more frames are made. Returns (pictures taken, pictures that were not their frame's or
    changed while held, frames matted)."""
    from matanyone_e_trt.live import LiveMatting, MemorySource, _Latest
    live = LiveMatting(MemorySource(frames, 60.0), mask=mask, backend=backend,
                       preview_height=min(270, backend.geo.height))
    made, taken, done = {}, [], threading.Event()

    def collect(frame) -> None:
        made[frame.index] = frame.preview.copy()  # as it is when the frame is handed over

    def reader() -> None:
        while not done.is_set():
            item = live.previews.take(0.02)
            if item is None:
                break
            if item is not _Latest.PENDING:
                at_once = item[0].numpy().copy()
                time.sleep(0.04)  # later frames are made and handed over meanwhile
                taken.append((item[2], at_once, item[0].numpy().copy()))

    thread = threading.Thread(target=reader, name="preview-reader")
    thread.start()
    try:
        stats = live.run(on_frame=collect, max_seconds=seconds)
    finally:
        done.set()
        thread.join()
        live.close()
    wrong = sum(int(index not in made or not np.array_equal(at_once, made[index]) or not np.array_equal(later, made[index]))
                for index, at_once, later in taken)
    return len(taken), wrong, stats["frames"]


class FakeCamera:
    """In place of `cv2.VideoCapture`: a capture device as a phone used as a webcam presents
    itself. It reports no frame rate and has two sizes, 640x480 (its own) and 1280x720. Asked
    for another, it gives 1280x720 for anything wider and 640x480 otherwise, delivers one more
    frame and then nothing, for as long as that session lasts. It can be read `reads` times
    for each of its `pictures` per second (0: one picture that stands still). A picture
    carries its number in its first pixel. `asked`: the sizes it was asked for, by session."""

    def __init__(self, pictures: float = 50.0, reads: int = 2):
        self.pictures, self.reads, self.asked = pictures, reads, []

    def __call__(self, camera):  # cv2.VideoCapture(camera): a new session
        self.size, self._wanted, self._dead = (640, 480), [None, None], False
        self._count, self._start = 0, None
        self.asked.append(None)
        return self

    def isOpened(self) -> bool:
        return True

    def release(self) -> None:
        pass

    def get(self, prop) -> float:
        return -1.0

    def set(self, prop, value) -> bool:
        import cv2
        if prop not in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT):
            return False
        self._wanted[prop == cv2.CAP_PROP_FRAME_HEIGHT] = int(value)
        if None not in self._wanted:
            self.asked[-1] = wanted = tuple(self._wanted)
            self._dead = wanted not in ((640, 480), (1280, 720))
            self.size = wanted if not self._dead else (1280, 720) if wanted[0] > 1280 else (640, 480)
        return True

    def read(self, image=None):
        if self._dead and self._count:
            time.sleep(0.2)
            return False, None
        now = time.perf_counter()
        self._start = now if self._start is None else self._start
        every = 1.0 / (self.pictures * self.reads) if self.pictures else 0.005
        due = self._start + self._count * every  # reads return on a fixed beat, as the device's own clock gives
        if due > now:
            time.sleep(due - now)
        number = self._count // self.reads if self.pictures else 0
        self._count += 1
        width, height = self.size
        frame = image if image is not None and image.shape == (height, width, 3) else np.empty((height, width, 3), np.uint8)
        frame[:] = number % 251
        frame[0, 0] = (number & 255, (number >> 8) & 255, (number >> 16) & 255)
        return True, frame


def check_commands() -> Tuple[int, List[str]]:
    """Asks every command of the package for its help: (commands asked, those that did not print
    it). Needs neither a model nor the GPU."""
    package = Path(__file__).resolve().parent
    names = sorted(path.stem for path in package.glob("*.py")
                   if "argparse.ArgumentParser(" in path.read_text(encoding="utf-8"))
    broken = []
    for name in names:
        done = subprocess.run([sys.executable, "-m", f"{package.name}.{name}", "--help"], cwd=package.parent,
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        if done.returncode != 0 or b"usage:" not in done.stdout:
            broken.append(name)
    return len(names), broken


def check_camera() -> List[Tuple[str, bool]]:
    """The live tool's camera source and its recordings' frame times on `FakeCamera`:
    [(what was checked, whether it held)]. Needs neither a camera nor the GPU."""
    import cv2
    from matanyone_e_trt import live
    results, real = [], cv2.VideoCapture
    try:
        cv2.VideoCapture = fake = FakeCamera(pictures=50.0, reads=2)
        source = live.CameraSource(0, sizes=[(3840, 2160), (1280, 720)])
        try:
            # (Its own size has no engines; asked for the largest it answers with 1280x720 and
            # that session dies; so the one that is kept has to be a new one, asked for 1280x720.)
            results.append(("camera: without a size given it is asked for the sizes that engines exist for, and no "
                            "session is kept in which it was asked for one it does not have",
                            (source.width, source.height) == (1280, 720) and fake.asked == [None, (3840, 2160), (1280, 720)]))
            results.append((f"camera: its frame rate is measured ({source.fps:g} per second; the device reports none)",
                            source.reported_fps is None and source.fps == 50.0 and not source.still))
            numbers, until = [], time.perf_counter() + 1.5
            while time.perf_counter() < until:
                item = source.frames.take(0.2)
                if item is not None and item is not live._Latest.PENDING:
                    pixel = item[0].numpy()[0, 0]
                    numbers.append(int(pixel[0]) | int(pixel[1]) << 8 | int(pixel[2]) << 16)
            results.append((f"camera: a device that hands each picture out twice gives each once ({len(numbers)} frames, "
                            f"{source.repeats} repeats held back)",
                            len(numbers) > 40 and all(b > a for a, b in zip(numbers, numbers[1:]))
                            and source.repeats >= 0.8 * len(numbers)))
        finally:
            source.close()
        cv2.VideoCapture = fake = FakeCamera(pictures=50.0, reads=2)
        source = live.CameraSource(0, 1920, 1080)
        try:
            item = source.frames.take(0.5)
            results.append(("camera: asked for a size it does not have, it is opened again at the size it gave instead",
                            (source.width, source.height) == (1280, 720) and fake.asked == [(1920, 1080), (1280, 720)]
                            and not source.still and item is not None and item is not live._Latest.PENDING))
        finally:
            source.close()
        cv2.VideoCapture = FakeCamera(pictures=0.0)
        source = live.CameraSource(0, 1280, 720)
        try:
            first, second = source.frames.take(0.5), source.frames.take(0.3)
            results.append(("camera: a picture that stands still is delivered once, and the source says that it stands still",
                            source.still and first is not None and first is not live._Latest.PENDING
                            and second is live._Latest.PENDING))
        finally:
            source.close()
    finally:
        cv2.VideoCapture = real
    arrival, number = live._Stamps(True), live._Stamps(False)
    results.append(("recording: a camera's frames carry the time they arrived, a file's frames their numbers",
                    [arrival(0, 10.0), arrival(1, 10.5), arrival(2, 10.5)] == [0, 45000, 45001]
                    and [number(5, 0.0), number(6, 9.9), number(9, 9.9)] == [0, 1, 4]))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sizes", nargs="*", default=None,
                        help="e.g. 1280x720 1920x1080 (default: the benchmark sizes that are converted)")
    parser.add_argument("--parts", nargs="*", default=["video", "image", "live"], choices=["video", "image", "live"])
    parser.add_argument("--rates", nargs="*", type=float, default=[0.0, 30.0, 240.0],
                        help="live: frames per second the source delivers; 0 for every frame, as fast as it is taken")
    parser.add_argument("--seconds", type=float, default=3.0, help="live: length of each run (default 3)")
    parser.add_argument("--fp16", action="store_true",
                        help="of a model that has INT8 engines, test only the FP16 ones (default: every set of engines "
                             "the tools can load)")
    args = parser.parse_args()
    from matanyone_e_trt.timing import frames_on_gpu
    from matanyone_e_trt.trt_runtime import TrtBackend
    sizes = args.sizes
    if sizes is None:
        sizes = [f"{w}x{h}" for w, h in SIZES if (model_dir(w, h) / "engines").is_dir() and clip_paths(w, h)[0].is_file()]
    if not sizes:
        sys.exit("nothing to test: convert a model (python -m matanyone_e_trt.convert --width W --height H) and "
                 "make the test clips (python -m matanyone_e_trt.testclips)")
    failed = False

    def verdict(what: str, count: int, differing: int, other_frames: Optional[int] = None) -> None:
        nonlocal failed
        ok = differing == 0 and count > 0 and not other_frames
        failed |= not ok
        frames = "" if other_frames is None else f", {other_frames} frames are not the ones the official script reads"
        print(f"{what}, {differing} mattes differ from the plain loop's{frames} -> {'ok' if ok else 'FAILED'}", flush=True)

    count, broken = check_commands()
    failed |= bool(broken) or count == 0
    print(f"The help of {count} commands prints" + (f", but not that of: {', '.join(broken)}" if broken else "")
          + f" -> {'ok' if count and not broken else 'FAILED'}", flush=True)
    if "live" in args.parts:
        for what, held in check_camera():
            failed |= not held
            print(f"{what} -> {'ok' if held else 'FAILED'}", flush=True)
    jobs = []  # (size, how the lines are headed, the INT8 level of the engines to load or False for FP16)
    for size in sizes:
        width, height = (int(v) for v in size.split("x"))
        levels = int8_sets(model_dir(width, height))
        if not args.fp16:
            jobs += [(size, f"{size} (INT8, {level})", level) for level in levels]
        jobs.append((size, f"{size} (FP16)" if levels else size, False))
    read = set()  # the sizes whose clip the video tool's reader has been checked on
    turned = False  # whether the video tool has been run on a file that asks to be shown turned
    if "video" in args.parts:
        for asked, (decoded_on, count, other) in zip(("the GPU's decoder", "the CPU's decoder"), check_narrow()):
            ok = other == 0 and count == 6
            failed |= not ok
            print(f"video tool's reader on a clip 12 pixels wide, asked for {asked} (decoded on the {decoded_on}): "
                  f"{other} of its {count} frames are not the ones the official script reads -> "
                  f"{'ok' if ok else 'FAILED'}", flush=True)
    for size, title, level in jobs:
        width, height = (int(v) for v in size.split("x"))
        int8 = engines_of(model_dir(width, height), None, level)
        clip, mask = (str(p) for p in clip_paths(width, height))
        if "video" in args.parts and size not in read:
            read.add(size)
            for asked, (decoded_on, count, other) in zip(("the GPU's decoder", "the CPU's decoder"), check_reader(clip)):
                failed |= other != 0 or count == 0
                print(f"{size} video tool's reader, asked for {asked} (decoded on the {decoded_on}): {other} of the "
                      f"clip's {count} frames are not the ones the official script reads -> "
                      f"{'ok' if other == 0 and count > 0 else 'FAILED'}", flush=True)
        frames = list(iter_frames(clip, frames_on_gpu(height, width, 10**6)))
        # First of all, what everything below relies on: the engines give the same mattes
        # whether they share their working memory or not.
        sets = [(None, "video")] if "video" in args.parts or "live" in args.parts else []
        if "image" in args.parts and TrtBackend.still_networks(model_dir(width, height)):
            sets.append((TrtBackend.still_networks(model_dir(width, height)), "still images"))
        for networks, label in sets:
            count, differing = check_working_memory(model_dir(width, height), networks, frames, load_mask(mask), level)
            ok = differing == 0 and count > 0
            failed |= not ok
            print(f"{title} engines for {label}, working memory shared and a block each: {count} mattes, "
                  f"{differing} differ -> {'ok' if ok else 'FAILED'}", flush=True)
        backend = TrtBackend(model_dir(width, height), int8=int8)
        if "video" in args.parts:
            limit = min(60, frames_on_gpu(height, width, 2 * 2**30))  # the frames are kept for the plain loop
            for lookahead in (True, False):
                count, differing, other_frames = check_video(backend, clip, mask, limit, lookahead)
                verdict(f"{title} video tool{'' if lookahead else ', one encoder'}: {count} frames", count, differing,
                        other_frames)
            if not turned:
                turned = True
                files, without, other_frames = check_turn_note(backend, clip, mask)
                ok = files == 4 and without == 0 and other_frames == 0
                failed |= not ok
                print(f"{title} video tool on a copy of the clip that asks to be shown turned, as a phone's upright "
                      f"video does: {without} of its {files} output files do not carry that note, {other_frames} "
                      f"frames are not the ones the official script reads -> {'ok' if ok else 'FAILED'}", flush=True)
        if "image" in args.parts:
            mask_array = load_mask(mask)
            networks = TrtBackend.still_networks(model_dir(width, height))
            if networks:  # one set of engines at a time on the GPU, apart from the comparison of the two
                video_matte = check_still_networks(backend, frames[0], mask_array)
                del backend
                torch.cuda.empty_cache()
                backend = TrtBackend(model_dir(width, height), networks=networks,
                                     int8=engines_of(model_dir(width, height), networks, level))
                difference = (check_still_networks(backend, frames[0], mask_array) - video_matte).abs()
                print(f"{title} a still image through its own networks and through the video networks: mean "
                      f"difference x1000 {1000 * float(difference.mean()):.4f}, largest {float(difference.max()):.3f}",
                      flush=True)
                failed |= float(difference.mean()) > 1e-3
            count, differing = check_images(backend, frames, mask_array)
            verdict(f"{title} image tool{' (networks for still images)' if networks else ''}, one at a time and in a "
                    f"row, at the model's size and smaller: {count} mattes", count, differing)
            if networks and "live" in args.parts:
                del backend
                torch.cuda.empty_cache()
                backend = TrtBackend(model_dir(width, height), int8=int8)
        if "live" in args.parts:
            runs = [(rate, keep, True) for rate in args.rates for keep in (True, False)]
            runs.append((args.rates[-1], True, False))  # and once without the second encoder
            for rate, keep, overlap in runs:
                count, differing, starts, stats = check_live(backend, frames, mask, rate, keep, args.seconds,
                                                             overlap=overlap)
                kept = "kept busy" if stats["keep_busy"] else "left idle"
                verdict(f"{title} live tool {'with every frame' if not rate else f'at {rate:g} fps'}, GPU {kept}"
                        f"{'' if overlap else ', one encoder'}: {count} frames from {starts} starts "
                        f"({stats['dropped']} skipped)", count, differing)
            count, wrong, matted = check_preview(backend, frames, mask, min(args.seconds, 2.0))
            failed |= wrong != 0 or count == 0
            print(f"{title} live tool's preview pictures, taken by another thread as the window takes them: {count} "
                  f"taken while {matted} frames were matted, {wrong} not their frame's or changed while held -> "
                  f"{'ok' if wrong == 0 and count > 0 else 'FAILED'}", flush=True)
        del backend
        torch.cuda.empty_cache()
    print("pipeline test:", "FAILED" if failed else "passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
