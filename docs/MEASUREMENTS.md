# Measurements

Every figure behind the [README](../README.md)'s chart, and more: how fast each tool and each engine
is, how much GPU memory they take, and how far the mattes are from the official model's.

## In short

Milliseconds per frame for the networks alone, with frames already on the GPU: the official
model against the engines, and against the engines with each INT8 level. As in the README's
chart, a frame rate is the average of the runs' frame rates and a speed-up the ratio of two
frame rates.

<!-- BEGIN headline -->

| Frame size | Official PyTorch, mixed precision | These engines | Speed-up | With `--int8` | With `--int8 encoder` | A frame's matte is ready after |
|---|---|---|---|---|---|---|
| 1024x1024 | 47.4 ms (21.4 fps) | 7.1 ms (140.0 fps) | 6.5x | 6.9 ms (144.0 fps), 6.7x | 6.7 ms (149.2 fps), 7.0x | 6.2 ms |
| 1280x720 | 46.3 ms (21.8 fps) | 6.6 ms (152.1 fps) | 7.0x | 6.3 ms (158.4 fps), 7.3x | 6.1 ms (163.7 fps), 7.5x | 5.7 ms |
| 1920x1080 | 68.8 ms (14.6 fps) | 13.9 ms (71.7 fps) | 4.9x | 13.4 ms (74.5 fps), 5.1x | 13.0 ms (76.6 fps), 5.3x | 11.6 ms |
| 2560x1440 | 105.9 ms (9.5 fps) | 25.3 ms (39.6 fps) | 4.2x | 24.2 ms (41.3 fps), 4.4x | 23.4 ms (42.7 fps), 4.5x | 21.3 ms |
| 3840x2160 | 207.6 ms (4.8 fps) | 55.9 ms (17.9 fps) | 3.7x | 54.0 ms (18.5 fps), 3.8x | 51.5 ms (19.4 fps), 4.0x | 45.4 ms |

<!-- END headline -->

## How it was measured

<!-- BEGIN setup -->

Measured on an NVIDIA GeForce RTX 3080 under Windows 11 (driver 610.74), with TensorRT 10.16.1.11 and PyTorch 2.13.0+cu126, 5 timed runs per measurement. The engines were built at optimisation level 5 with every strategy, 2 rounds.

<!-- END setup -->

<!-- BEGIN conversion -->

What a conversion takes: minutes of `convert --width W --height H --fresh-timings --rounds 2 --int8 encoder` on this machine, step by step.

| Size | Export | Engines | Calibration | INT8 engines | In all |
|---|---|---|---|---|---|
| 1024x1024 | 0 | 55 | 4 | 4 | 62 |
| 1280x720 | 0 | 56 | 4 | 4 | 64 |
| 1920x1080 | 0 | 80 | 5 | 5 | 91 |
| 2560x1440 | 0 | 96 | 6 | 17 | 120 |
| 3840x2160 | 1 | 142 | 13 | 28 | 184 |

<!-- END conversion -->

<a name="quick-build"></a>

**The quick build.** `convert --opt-level 3 --strategies auto` builds every engine once, with
the one way of compiling a network that optimisation level 3 has, instead of three ways at
level 5 and twice over. Engines built that way in a fresh copy of the project, against the
engines of the tables here: the video loop in alternating measurements (5 warmed runs each,
twice), and the mattes against the official model in FP32.

| Size | The quick conversion took | Video loop: quick build | full build | Mean difference from the official FP32 model x1000: quick build | full build |
|---|---|---|---|---|---|
| 1280x720 | 4 minutes (ten networks, downloads included) | 6.53 ms | 6.52 ms | 0.017 | 0.017 |
| 1920x1080 | 4 minutes (the six for video) | 13.97 ms | 14.04 ms | 0.023 | 0.023 |
| 3840x2160 | 12 minutes (the six for video) | 56.06 ms | 55.85 ms | 0.039 | 0.038 |

On this GPU the long build is worth less than half a percent, which is about what two
measurements of one engine differ by, and no quick-build frame had a wrong patch either. The
same shows inside the long builds: over the six video engines, the engines they kept were
0.1% to 0.4% faster than their best candidates of the strategy that level 3 uses. Level 5 with
every strategy stays the default because it measures each candidate instead of trusting an
estimate, and another GPU or TensorRT version may reward it more; what it must not be combined
with is `--strategies auto`, since the builder's own choice among its level-5 candidates was up
to about 15% slower for some engines.

Every figure is a warmed one, not a cold start. Each measurement runs in a process of its own,
once untimed (so the engines are loaded, their launch sequences recorded and the GPU at speed)
and then several times. A run's time per frame is the mean over its frames once the memory
bank is full (every fifth frame also enters the memory bank and takes longer, which a median
would leave out), a run's latency the median over those frames. The tables give the average
of the runs, with the lowest and the highest run in brackets, and a frame rate is the average
of the runs' frame rates.

The official model runs in mixed precision, which is its default, both as it is and with the
speed settings of the official script, and the faster of the two is given, chosen for video
and for a still image separately. It is timed the way
the official script times it: the clip's frames stay in CPU memory, a frame is put on the GPU,
and the call of `processor.step` is what counts. The official script then prints the median
over the frames, which leaves the memory frames out; the tables here give the mean, for both
models, and `timing` records the median as well. Its `torch.compile` option
is left out: it needs Triton, which has no official Windows build, so on Linux the official
model can be faster than it is here. At 3840x2160 the official model takes
most of a 10 GB card: PyTorch reserves 7.9 GB for it as it is and 8.7 GB with the speed
settings, of the 8.9 GB that the desktop left free. In the measurements here both fitted.
Where it does not fit, Windows moves part of it to system memory instead of failing, and a
frame then takes anything from 300 to 800 ms instead of 210 (earlier runs on this machine,
with other programs open). `timing` asks Windows how much of the process sits in system
memory, gives the run that fitted, and marks the figure if neither did.

<a name="what-varies"></a>

## What varies

The engines' runs repeat to within half a percent. The official model's do not, at the smaller
sizes. At 1280x720 its speed switches between three levels, about 38, 48 and 66 ms a frame,
and stays on one for seconds at a time, also in the middle of a run. A run's time per frame
lies somewhere between those, and five runs give five different figures. The tables give their
average, with the fastest and the slowest run in brackets, and the chart in the README also
says what the comparison comes to against the official model's fastest run.

What was found out about it, at 1280x720 on the machine measured here:

- The GPU is not what changes. Its clock stays at the same frequency throughout (1905 MHz),
  the official model keeps it at half to two thirds of its capacity, and no other program
  uses it.
- In the slow stretches the official model's Python thread is blocked for some 26 ms of every
  frame inside `processor.step`, and when the step returns the GPU has nothing left to do. In
  the fast stretches the thread is busy for the whole frame and the GPU still has 5 ms of work.
- Giving PyTorch one CPU thread instead of sixteen, raising the process's priority and asking
  Windows for a finer timer change nothing.
- From 2560x1440 up, where the GPU is the limit, the official model's runs repeat to within a
  few percent.

What the thread waits for was not found. The official script, run as it is, prints figures in
the same range (see the notes under the chart in the README).

## Video

Milliseconds per frame for the networks alone, with the frames already on the GPU.
"One by one" takes a frame only when the previous one is finished, as a live source needs it,
and "its matte ready after" is how long after a frame is handed over its matte exists; the rest
of the frame's time prepares the next frame. "With look-ahead" lets the next frame's encoder
overlap, as `run` does. The last column is the whole `run` tool, from a video file to two video
files.

<!-- BEGIN video -->

| Size | Official PyTorch, ms per frame | Engines one by one | its matte ready after | Engines with look-ahead | Video tool, frames per second |
|---|---|---|---|---|---|
| 1024x1024 | 47.4 (40.9-55.0) | 7.52 (7.48-7.55) | 6.15 (6.12-6.19) | 7.14 (7.13-7.15) | 134.1 (134.0-134.2) |
| 1280x720 | 46.3 (41.4-53.8) | 7.02 (7.01-7.04) | 5.66 (5.65-5.69) | 6.57 (6.56-6.59) | 147.3 (147.2-147.6) |
| 1920x1080 | 68.8 (64.8-73.2) | 14.53 (14.51-14.54) | 11.64 (11.62-11.67) | 13.95 (13.94-13.97) | 69.7 (69.7-69.8) |
| 2560x1440 | 105.9 (103.3-109.2) | 26.23 (26.18-26.35) | 21.34 (21.27-21.41) | 25.26 (25.25-25.27) | 38.9 (38.8-38.9) |
| 3840x2160 | 207.6 (207.3-208.1) | 56.74 (56.58-56.84) | 45.37 (45.24-45.48) | 55.94 (55.90-55.97) | 17.5 (17.4-17.5) |

<!-- END video -->

## Still images

Milliseconds from an image in CPU memory to its matte on the GPU, through the
networks made for still images. An image costs what the first frame of a clip costs: the mask
is memorised and the image is predicted 11 times.

<!-- BEGIN image -->

| Size | Official PyTorch, ms per image | One image | Images in a row |
|---|---|---|---|
| 1024x1024 | 491 (427-629) | 54.1 (53.9-54.2) | 53.8 (53.7-54.0) |
| 1280x720 | 410 (395-431) | 50.1 (50.0-50.1) | 49.7 (49.6-49.8) |
| 1920x1080 | 699 (678-736) | 103.2 (103.1-103.3) | 101.5 (101.4-101.6) |
| 2560x1440 | 1153 (1077-1173) | 183.1 (182.8-183.3) | 180.5 (180.1-181.2) |
| 3840x2160 | 2276 (2275-2278) | 410.5 (410.1-411.0) | 404.4 (403.8-405.6) |

<!-- END image -->

## Live sources

Frames arrive at a camera's rate (from memory, so the source itself costs
nothing). "Matte after" is the time from a frame's arrival to its matte, "skipped" the share of
frames that were dropped because the previous one was still busy, and "fastest" the rate when a
frame is always waiting. "GPU left idle between frames" is the 30 fps measurement again with
`--no-keep-busy`.

<!-- BEGIN live -->

| Size | Matte after, at 30 fps | Skipped | The same, GPU left idle between frames | Matte after, at 60 fps | Skipped | Fastest, frames per second |
|---|---|---|---|---|---|---|
| 1024x1024 | 6.16 ms (6.15-6.16) | 0.0% | 10.65 ms (10.58-10.86) | 6.18 ms (6.18-6.19) | 0.0% | 133.5 (132.9-134.1) |
| 1280x720 | 5.64 ms (5.63-5.65) | 0.0% | 10.40 ms (10.27-10.55) | 5.65 ms (5.64-5.68) | 0.0% | 145.5 (144.7-146.4) |
| 1920x1080 | 11.66 ms (11.44-11.97) | 0.0% | 11.75 ms (11.57-12.05) | 12.05 ms (11.91-12.21) | 0.0% | 68.7 (68.6-68.8) |
| 2560x1440 | 21.33 ms (20.90-21.57) | 0.0% | 21.31 ms (21.00-21.45) | 34.31 ms (34.13-34.42) | 36.0% | 38.5 (38.5-38.5) |
| 3840x2160 | 74.21 ms (73.67-75.03) | 41.8% | 73.41 ms (72.64-73.92) | 65.94 ms (65.08-66.45) | 70.9% | 17.5 (17.5-17.5) |

<!-- END live -->

### A real camera

Not one of the controlled measurements above: the live tool on a phone used as a webcam (iVCam,
whose own window draws on the same GPU, about 6% of its 3D engine), with the desktop in use, in
single runs of 6 to 20 seconds on 2026-12-14. The camera delivered 1280x720 at 60 frames per
second, 58 to 60 of them actually arriving.

| Run | Frames matted | Matte after (median) | 90% within | Longest |
|---|---|---|---|---|
| 20 s, preview window and recording | 1,132, every new frame once running | 6.9 ms | 7.5 ms | 14.1 ms |
| 12 s, preview window and recording | 666, every new frame once running | 6.7 ms | 7.3 ms | 13.3 ms |
| six runs of 6 s, recording, no window | 313 to 324 each | 7.1 to 7.6 ms | 9.4 to 10.8 ms | 15.1 to 19.5 ms |

For comparison, frames from memory at 60 per second on the idle machine: 5.65 ms. The
20-second recording spans 20.01 s by its frames' times.

The runs without a window were not slower because of the window. A stand-in for this camera
(pictures from memory with its timing: new ones on a 64 Hz tick, every second read a repeat)
gave, on the same desktop, medians of 5.3 to 6.8 ms without a window and 6.1 to 7.2 ms with
one, 90% within 6.1 to 8.5 ms either way, over thirteen runs without and eight with, of 8 to
10 seconds each: what else uses the GPU at that moment moves a run by a millisecond, and the
camera's own program is one of those users.

Before the camera's repeated frames were held back, the same camera gave 2,316 "frames" in 20
seconds, half of them repeats: the median was the same (6.8 ms) and 90% were within 12.3 ms
instead of 7.5 ms, because a new picture often arrived while a repeat was being matted.

### From the matte to the preview window

What `--show` adds between a frame's matte and its picture being drawn in the window, at
960x540 and 60 pictures per second (single runs of 4 to 8 seconds on the same desktop; what
the desktop's compositor and the monitor add after that is not in these figures):

| The window | Waits to be taken | Made into an image and drawn | Together |
|---|---|---|---|
| asks every 5 ms, a new Tk image for each picture (as it was) | 7.5 ms (up to 16.3) | 9.0 ms | 16.5 ms |
| woken by the matte, pasted into one Tk image (now, where Windows' call is not available) | 0.06 ms | 5.6 ms | 5.7 ms |
| woken by the matte, drawn by Windows' own call (now, on Windows) | 0.06 ms | 0.5 ms | 0.6 ms |

With the stand-in camera, the whole way from a frame's arrival to its picture drawn in the
window took 6.8, 8.1 and 7.5 ms (medians of three runs), 0.6 to 0.8 ms more than the matte
alone.

## GPU memory

What a process needs on top of its CUDA context, without the frames of the clip that a
measurement keeps on the GPU. For the engines it is the most the process holds at any moment,
from before the engines are loaded until the loop has run for a while, read from the GPU's
free memory every millisecond in passes that are not timed (each pass three times, in a
process of its own, and the median kept, since other programs move the free memory too): with
the engines loaded, in the
video loop with look-ahead and without (`--no-lookahead`), in the live tool with its overlap
and without (`--no-overlap`), in the image tool (which loads the engines for still images
instead of the video ones), and in the whole video tool with the GPU's decoder and its two
encoders, again with look-ahead and without. For the official model: the peak of its
tensors as PyTorch counts them, while it mattes video frames and while it mattes a still
image, which is the figure the chart in the README gives; the most PyTorch reserved from the
GPU for them at any moment (with the official script's speed settings that includes what
cuDNN tries out in the first run and gives back afterwards); and what its process held of the
GPU at the end of the measurement. The last two are what decides whether the model fits on a
card.

The look-ahead costs the working memory of a second frame encoder: 0.12 GB at 1280x720 and
1.1 GB at 3840x2160, for 7% and 1% more frames per second (see [Video](#video)). On a card
that is short of memory, `run --no-lookahead` and `live --no-overlap` give that memory back.

<!-- BEGIN memory -->

| Size | Engines: loaded | video loop | without look-ahead | live tool | without overlap | image tool | whole video tool | without look-ahead | Official PyTorch, its tensors: video | still image | most reserved by PyTorch | held at the end |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1024x1024 | 0.39 GB | 0.62 GB | 0.47 GB | 0.61 GB | 0.47 GB | 0.55 GB | 0.70 GB | 0.57 GB | 0.89 GB | 0.86 GB | 1.94 GB | 1.39 GB |
| 1280x720 | 0.35 GB | 0.56 GB | 0.44 GB | 0.57 GB | 0.44 GB | 0.51 GB | 0.66 GB | 0.52 GB | 0.80 GB | 0.78 GB | 1.92 GB | 1.26 GB |
| 1920x1080 | 0.61 GB | 1.03 GB | 0.75 GB | 1.02 GB | 0.74 GB | 0.90 GB | 1.23 GB | 0.94 GB | 1.66 GB | 1.60 GB | 2.44 GB | 2.24 GB |
| 2560x1440 | 1.01 GB | 1.76 GB | 1.26 GB | 1.73 GB | 1.23 GB | 1.49 GB | 2.07 GB | 1.56 GB | 2.83 GB | 2.72 GB | 4.21 GB | 3.79 GB |
| 3840x2160 | 2.09 GB | 3.74 GB | 2.60 GB | 3.69 GB | 2.56 GB | 3.06 GB | 4.29 GB | 3.14 GB | 6.20 GB | 5.95 GB | 8.72 GB | 8.74 GB |

<!-- END memory -->

## Per engine

Milliseconds for each engine on its own, on recorded frames. `memorize` and
`deep_update` run on every 5th frame, so the sum counts a fifth of them; the whole loop is a
little less than the sum because consecutive engines overlap.

<!-- BEGIN engines -->

| Size | `encode` | `read` | `decode` | `mask_encode` | `memorize` | `deep_update` | Sum per frame | Whole loop |
|---|---|---|---|---|---|---|---|---|
| 1024x1024 | 2.76 | 0.29 | 3.02 | 1.29 | 0.13 | 0.31 | 7.46 | 7.50 |
| 1280x720 | 2.57 | 0.27 | 2.77 | 1.28 | 0.11 | 0.30 | 6.96 | 6.94 |
| 1920x1080 | 5.28 | 0.61 | 5.78 | 2.51 | 0.22 | 0.69 | 14.37 | 14.44 |
| 2560x1440 | 9.22 | 1.58 | 10.29 | 4.49 | 0.36 | 1.22 | 25.89 | 25.95 |
| 3840x2160 | 19.93 | 2.32 | 22.98 | 10.51 | 0.66 | 2.81 | 56.43 | 56.47 |

<!-- END engines -->

The networks for still images, on what the clip's first frame gives them when it is matted as
a still image, each next to the video network it stands in for (`still_start` runs once per
image and has no counterpart):

<!-- BEGIN still_engines -->

| Size | `still_start` | `decode` | `decode_still` | `mask_encode` | `mask_encode_still` | `memorize` | `summarize` |
|---|---|---|---|---|---|---|---|
| 1024x1024 | 1.49 | 3.02 | 2.82 | 1.29 | 1.27 | 0.13 | 0.10 |
| 1280x720 | 1.39 | 2.77 | 2.57 | 1.28 | 1.21 | 0.11 | 0.09 |
| 1920x1080 | 2.91 | 5.78 | 5.42 | 2.51 | 2.50 | 0.22 | 0.15 |
| 2560x1440 | 5.25 | 10.29 | 9.53 | 4.49 | 4.45 | 0.36 | 0.20 |
| 3840x2160 | 11.50 | 22.98 | 21.22 | 10.51 | 9.88 | 0.66 | 0.42 |

<!-- END still_engines -->

## Accuracy

Mean absolute difference of the alpha matte (0 to 1) from the official model in
full FP32 on the same 96-frame clip, times 1000, and the largest difference of any pixel in any
frame. "Frame to frame" compares how the matte changes from each frame to the next instead of
the matte itself (root mean square of the difference between the two changes, times 1000): a
matte that is off by the same amount in every frame scores zero there, one that flickers does
not. "Still image" is the clip's first frame matted as a still image, through the networks
made for still images, against the official model's first frame. The official model's own
mixed-precision mode, measured on the clip like the engines, is next to it. These are the FP16
engines; the INT8 ones follow below.

<!-- BEGIN accuracy -->

| Size | Engines: mean x1000 | largest | frame to frame x1000 | Still image: mean x1000 | largest | Official mixed precision: mean x1000 | largest | frame to frame x1000 |
|---|---|---|---|---|---|---|---|---|
| 1024x1024 | 0.034 | 0.27 | 0.56 | 0.030 | 0.06 | 0.239 | 0.55 | 2.67 |
| 1280x720 | 0.017 | 0.12 | 0.31 | 0.009 | 0.01 | 0.152 | 0.83 | 2.27 |
| 1920x1080 | 0.023 | 0.11 | 0.46 | 0.014 | 0.03 | 0.199 | 0.48 | 3.08 |
| 2560x1440 | 0.026 | 0.48 | 0.56 | 0.012 | 0.02 | 0.237 | 0.53 | 3.42 |
| 3840x2160 | 0.038 | 0.35 | 1.02 | 0.010 | 0.03 | 0.251 | 0.44 | 4.15 |

<!-- END accuracy -->

The engines are closer to FP32 than the official mixed-precision mode because the numerically
sensitive layers stay in FP32 (see [How it works](HOW_IT_WORKS.md)). What is left comes from FP16
in the convolutions, about half of it from the encoder. The matte is a chaotic function of that
arithmetic: two builds of the same graphs agree in the mean but not in which frame is the worst
or by how much (at 1280x720 a rebuilt encoder moved the largest difference from 0.12 to 0.26).
One set of engines gives the same matte bit for bit on every run.

### The frames have to be the official script's

The table compares engines and official model on the same frames. A tool that reads a video
file makes those frames itself, and how it turns the decoder's Y'CbCr into RGB turned out to
matter more than the precision of the networks. The official script reads through FFmpeg
(PyAV's `to_ndarray(format="rgb24")`), whose converter works in whole numbers and rounds down
at every step. The conversion as the colour standards define it, rounded to the nearest level,
gives other frames: at 1920x1080 7% of the values are equal, 62% are one level of 255 apart,
30% two and 1% three, about 1.25 levels on average. Nobody sees that in a picture. The matte
does change:

| 1920x1080: mattes against the official model in FP32 on the official script's frames | Mean x1000 | Frame to frame x1000 | Largest wrong patch, pixels | Frames with a wrong patch of 100 pixels or more |
|---|---|---|---|---|
| Official model in FP32, on frames of the standard's conversion | 0.279 | 5.31 | 589 | 10 of 96 |
| FP16 engines, on frames of the standard's conversion (the video tool before this was found) | 0.281 | 5.34 | 597 | 10 of 96 |
| Official mixed precision, on the official script's frames | 0.199 | 3.08 | 285 | 1 of 96 |
| FP16 engines, on the official script's frames (the video tool now) | 0.023 | 0.46 | 0 | 0 of 96 |

The first row is the official model against itself: the same weights, the same precision, and
frames that differ by one level. That moves the matte twelve times as far as FP16 does. So the
video tool does FFmpeg's arithmetic, on the GPU and bit for bit (see
[How it works](HOW_IT_WORKS.md#video-in-and-out-on-the-gpu)), and the tests compare its frames
with the official script's at every size. Run on the clip's file, decoding on the GPU and with
its mattes taken before the video encoders, the tool gives the figures of the table above and
of the [INT8 accuracy table](#int8) below to the last digit, at all five sizes and with all
three sets of engines.

A matte can only be compared with the official one on the official script's frames. Material
that reaches the model another way (a camera, frames from another program's decoder) gives a
matte that is neither better nor worse for it, but not the same one.

## INT8

What the INT8 engines of [`--int8` and `--int8 encoder`](USAGE.md#int8) change. They were
calibrated on the first example clip of the official repository; the measured clip is made
from the second. First engine by engine: milliseconds for one run in FP16 and in INT8, as the
build timed the two against each other. `encode` belongs to the encoder level, the others to
both.

<!-- BEGIN int8_engines -->

| Size | `encode` | `mask_encode` | `decode` | `still_start` | `mask_encode_still` | `decode_still` |
|---|---|---|---|---|---|---|
| 1024x1024 | 2.76 -> 2.38 (-14%) | 1.31 -> 1.25 (-4%) | 3.03 -> 2.83 (-7%) | 1.50 -> 1.42 (-5%) | 1.26 -> 1.18 (-6%) | 2.80 -> 2.61 (-7%) |
| 1280x720 | 2.55 -> 2.19 (-14%) | 1.29 -> 1.21 (-6%) | 2.77 -> 2.60 (-6%) | 1.42 -> 1.33 (-7%) | 1.21 -> 1.13 (-6%) | 2.57 -> 2.38 (-7%) |
| 1920x1080 | 5.32 -> 4.68 (-12%) | 2.52 -> 2.39 (-5%) | 5.84 -> 5.45 (-7%) | 2.92 -> 2.79 (-5%) | 2.47 -> 2.34 (-5%) | 5.33 -> 4.94 (-7%) |
| 2560x1440 | 9.32 -> 8.07 (-13%) | 4.45 -> 4.18 (-6%) | 10.28 -> 9.50 (-8%) | 5.13 -> 4.85 (-5%) | 4.42 -> 4.14 (-6%) | 9.36 -> 8.68 (-7%) |
| 3840x2160 | 20.14 -> 17.49 (-13%) | 10.46 -> 9.67 (-8%) | 23.15 -> 21.54 (-7%) | 11.39 -> 10.74 (-6%) | 9.89 -> 9.17 (-7%) | 21.04 -> 19.60 (-7%) |

<!-- END int8_engines -->

The measurements of the tables above again, with the INT8 engines of `--int8` in place of
their FP16 counterparts, and in brackets what that changes:

<!-- BEGIN int8 -->

| Size | Engines one by one, ms per frame | its matte ready after | Engines with look-ahead | Video tool, frames per second | One image, ms | Live at 30 fps, matte after |
|---|---|---|---|---|---|---|
| 1024x1024 | 7.33 (-2%) | 6.02 (-2%) | 6.94 (-3%) | 138.7 (+3%) | 51.4 (-5%) | 6.01 (-2%) |
| 1280x720 | 6.76 (-4%) | 5.48 (-3%) | 6.31 (-4%) | 153.1 (+4%) | 47.1 (-6%) | 5.48 (-3%) |
| 1920x1080 | 13.97 (-4%) | 11.24 (-3%) | 13.43 (-4%) | 72.0 (+3%) | 97.5 (-6%) | 11.39 (-2%) |
| 2560x1440 | 24.93 (-5%) | 20.42 (-4%) | 24.21 (-4%) | 40.3 (+4%) | 171.2 (-6%) | 20.49 (-4%) |
| 3840x2160 | 54.14 (-5%) | 43.57 (-4%) | 53.96 (-4%) | 18.1 (+3%) | 384.2 (-6%) | 70.86 (-5%) |

<!-- END int8 -->

And with the INT8 frame encoder as well (`--int8 encoder`):

> [!WARNING]
> `--int8 encoder` is not stable at high resolutions: in trial builds at 3840x2160 a few
> frames of the test clip had a wrongly matted patch, and which frames go wrong changes from
> one build to the next. The accuracy table below has what the engines measured here did, and
> [USAGE.md](USAGE.md#int8) says what goes wrong.

<!-- BEGIN int8_encoder -->

| Size | Engines one by one, ms per frame | its matte ready after | Engines with look-ahead | Video tool, frames per second | One image, ms | Live at 30 fps, matte after |
|---|---|---|---|---|---|---|
| 1024x1024 | 7.02 (-7%) | 5.69 (-8%) | 6.70 (-6%) | 144.8 (+8%) | 51.1 (-5%) | 5.70 (-8%) |
| 1280x720 | 6.46 (-8%) | 5.17 (-9%) | 6.11 (-7%) | 158.7 (+8%) | 46.8 (-7%) | 5.15 (-9%) |
| 1920x1080 | 13.42 (-8%) | 10.68 (-8%) | 13.05 (-6%) | 74.4 (+7%) | 97.1 (-6%) | 10.69 (-8%) |
| 2560x1440 | 23.96 (-9%) | 19.39 (-9%) | 23.41 (-7%) | 41.8 (+8%) | 170.3 (-7%) | 19.28 (-10%) |
| 3840x2160 | 51.66 (-9%) | 41.09 (-9%) | 51.52 (-8%) | 18.9 (+8%) | 381.9 (-7%) | 69.32 (-7%) |

<!-- END int8_encoder -->

What they cost: the mattes against the official FP32 ones, as in the accuracy table above,
next to the FP16 engines' and the official mixed precision's. "Off by more than a quarter"
counts the pixels whose alpha is plainly wrong (by more than 64 of 255), per million pixels of
the clip, and the "largest wrong patch" is the largest group of such pixels that touch in one
frame: it tells a patch that is wrong from the same number of pixels scattered along edges.

<!-- BEGIN int8_accuracy -->

| Size | Mattes of | Mean x1000 | Frame to frame x1000 | Pixels off by more than a quarter, per million | Largest wrong patch, pixels | Still image: mean x1000 |
|---|---|---|---|---|---|---|
| 1024x1024 | FP16 engines | 0.034 | 0.56 | 0.1 | 7 | 0.030 |
| 1024x1024 | `--int8` | 0.071 | 0.90 | 0.1 | 12 | 0.078 |
| 1024x1024 | `--int8 encoder` | 0.112 | 1.60 | 1.0 | 83 | 0.119 |
| 1024x1024 | official mixed precision | 0.239 | 2.67 | 1.1 | 63 | - |
| 1280x720 | FP16 engines | 0.017 | 0.31 | 0.0 | 0 | 0.009 |
| 1280x720 | `--int8` | 0.034 | 0.87 | 0.1 | 6 | 0.027 |
| 1280x720 | `--int8 encoder` | 0.062 | 1.16 | 0.5 | 14 | 0.042 |
| 1280x720 | official mixed precision | 0.152 | 2.27 | 2.1 | 33 | - |
| 1920x1080 | FP16 engines | 0.023 | 0.46 | 0.0 | 0 | 0.014 |
| 1920x1080 | `--int8` | 0.037 | 0.66 | 0.0 | 0 | 0.035 |
| 1920x1080 | `--int8 encoder` | 0.088 | 1.67 | 0.1 | 15 | 0.054 |
| 1920x1080 | official mixed precision | 0.199 | 3.08 | 2.2 | 285 | - |
| 2560x1440 | FP16 engines | 0.026 | 0.56 | 0.0 | 14 | 0.012 |
| 2560x1440 | `--int8` | 0.108 | 1.54 | 0.0 | 3 | 0.058 |
| 2560x1440 | `--int8 encoder` | 0.112 | 1.80 | 0.1 | 33 | 0.048 |
| 2560x1440 | official mixed precision | 0.237 | 3.42 | 0.6 | 83 | - |
| 3840x2160 | FP16 engines | 0.038 | 1.02 | 0.0 | 30 | 0.010 |
| 3840x2160 | `--int8` | 0.086 | 1.91 | 0.2 | 67 | 0.047 |
| 3840x2160 | `--int8 encoder` | 0.120 | 2.91 | 6.1 | 2586 | 0.054 |
| 3840x2160 | official mixed precision | 0.251 | 4.15 | 1.2 | 236 | - |

<!-- END int8_accuracy -->

## Reproducing

To reproduce on your machine:

```
python -m matanyone_e_trt.testclips
python -m matanyone_e_trt.convert --width 1920 --height 1080 --fresh-timings --rounds 2 --int8 encoder --calibration third_party/MatAnyone-E/inputs/video/test-sample1 --calibration-masks third_party/MatAnyone-E/inputs/mask/test-sample1.png
python tools/measure.py --sizes 1920x1080
```

`tools/measure.py` runs the official model on the test clip for reference, then `samples`,
`bench`, `validate` and `timing` (its first lines say what each writes where), with the FP16
engines and with each INT8 level the model has. Close other programs that use the GPU first (a
browser counts): `timing` prints the GPU's load before it starts, and the builder chooses its
kernels by timing them. `python tools/update_readme.py` writes the tables above from the
results. The comparison with and without the plugin library comes from a second model,
converted with `--plugin off --out work/1280x720-noplugin` and timed next to the default one
with `python tools/noplugin_timing.py`. The times of the two whole commands come from
`python tools/end_to_end.py`, and the speed the official script prints itself from
`python tools/official_script.py`. Those two run the official script as it is, so they need
`pip install imageio-ffmpeg`, and on its first run that script downloads the ImageNet weights
of two ResNets (149 MB, into PyTorch's cache), which this project's own loader skips.
