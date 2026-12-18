<div align="center">

<h1>MatAnyone-E-Fast</h1>

<h3>MatAnyone-E on TensorRT: the Same Model, Several Times Faster</h3>

<div>
    Jonathan Adshead&emsp;Claude Fable 5.2
</div>
<div>
    An optimised inference pipeline for
    <a href="https://github.com/Shuyun-Wang/MatAnyone-E" target="_blank">MatAnyone-E</a>, the video matting model of<br>
    <a href="https://shuyun-wang.github.io/" target="_blank">Shuyun Wang</a>,
    <a href="https://shangchenzhou.com/" target="_blank">Shangchen Zhou</a>,
    <a href="https://pq-yang.github.io/" target="_blank">Peiqing Yang</a>,
    <a href="https://ykdai.github.io/" target="_blank">Yuekun Dai</a>,
    <a href="https://xinyu-au.github.io/" target="_blank">Xin Yu</a> and
    <a href="https://www.mmlab-ntu.com/person/ccloy/" target="_blank">Chen Change Loy</a>
</div>

<h4>
    <a href="https://github.com/Shuyun-Wang/MatAnyone-E" target="_blank"><img src="https://img.shields.io/badge/Official%20repo-MatAnyone--E-blue?logo=github"></a>
    <a href="https://arxiv.org/abs/2610.35724" target="_blank"><img src="https://img.shields.io/badge/arXiv-2610.35724-b31b1b.svg"></a>
    <a href="https://shuyun-wang.github.io/projects/MatAnyone-E/" target="_blank"><img src="https://img.shields.io/badge/😈-Project%20Page-blue"></a>
    <img src="https://img.shields.io/badge/TensorRT-10.16-76B900?logo=nvidia&logoColor=white">
    <img src="https://img.shields.io/badge/License-S--Lab%201.0-lightgrey">
</h4>

<!-- BEGIN claim -->

<strong>MatAnyone-E-Fast</strong> runs MatAnyone-E <strong>3.6× to 8.8× faster</strong> than the official PyTorch model runs on the same GPU, with mattes that are closer to the model's full-precision output than its own default mixed precision is. On a single RTX 3080 it mattes <strong>1080p</strong> video at <strong>71.7 FPS</strong> in <strong>1.03 GB</strong> and <strong>native 4K</strong> video at <strong>17.9 FPS</strong> in <strong>3.74 GB</strong> of GPU memory.

<!-- END claim -->

<p>
<picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/speed_dark.svg">
    <img src="assets/speed.svg" width="100%" alt="Bar chart: video matting speed of MatAnyone-E and of MatAnyone-E-Fast at five resolutions on one RTX 3080. The numbers are in the table under Efficiency.">
</picture>
</p>

⚡ The full chart, with GPU memory, is under <a href="#efficiency">Efficiency</a>, and how close the mattes are to the official model's under <a href="#evaluation">Evaluation</a>.

---
</div>

## 🔎 Overview

MatAnyone-E-Fast takes the released [MatAnyone-E](https://github.com/Shuyun-Wang/MatAnyone-E) model as it is, with the official layers and weights, and makes it run faster. It converts the model to ONNX and then to TensorRT engines that are built for your GPU and your resolution, and runs them with a frame loop that never leaves the GPU. Nothing is retrained, pruned or distilled, and the mattes are checked against the official model's at every size (see [Evaluation](#evaluation)).

You run the conversion yourself. The pipeline downloads the official code and checkpoint, exports the ONNX graphs for your resolution and builds the engines. Nothing from the official repository is redistributed here.

Three tools share one core, and each is optimised for its own job:

| Tool | Input | Optimised for | How |
|:--|:--|:--|:--|
| `run` | video files | throughput | frames are decoded, matted, composed and encoded on the GPU, and the next frame's encoder runs alongside the current frame |
| `live` | a webcam or another live source | latency | only the newest frame is worked on, its matte is handed over the moment it exists, and what prepares the following frame is done while waiting for that frame |
| `image` | still images | time per image | four networks made for still images compute what depends on the image alone once, instead of in each of the model's 11 passes |

### How it improves on MatAnyone-E

MatAnyone-E made high-resolution video matting efficient with sparse memory propagation and a lightweight decoder. This project adds no new idea to the model. It is engineering on top of it, and all of it is about how the model is run:

- **The whole model is compiled ahead of time.** The official inference loop is re-implemented as six networks with fixed shapes (and four more for still images) around the official layers and weights. The memory bank becomes a set of fixed-size tables, so no tensor changes its shape and nothing waits for the CPU mid-way.
- **TensorRT in mixed precision, at optimisation level 5.** The engines run in FP16 where that is safe, and the layers that need FP32 are pinned by name. That is why their mattes are closer to the model's FP32 output than the official mixed-precision mode's are. Every engine is built with each of the builder's ways of compiling a network, and the fastest one, as measured, is kept.
- **Thirteen custom CUDA layers.** A TensorRT plugin replaces the parts that stock layers do badly, above all the sparse memory propagation itself: the coarse matching pass and the screening of the refined queries run on tensor cores, on exactly the locations the official code refines, and the result does not depend on thread timing. Other layers fold several passes over a full-resolution feature map into one.
- **Nothing waits for Python.** Each engine's kernel launches are recorded once and replayed as one CUDA graph, and the loop queues the next frame's work while the GPU is still busy with the current one.
- **Video in and out on the GPU.** Frames are decoded by the GPU's video decoder, and both output videos are composed and encoded by its video encoder without leaving GPU memory. The decoded frames are turned into RGB with FFmpeg's own arithmetic, so the networks are given exactly the frames the official script reads.
- **Shared working memory.** Engines that run one after the other share one block of working memory, and nothing is held that a fixed-shape loop does not need, which keeps the peak below what PyTorch takes for the model on the same machine.
- **A pipeline for each job**: throughput for files, latency for live sources, time per image for stills (the table above).
- **Optional INT8** for the parts of the networks that take it best (see [INT8](#int8), which comes with a warning for the faster of its two levels).

<p align="center">
<picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/pipeline_dark.svg">
    <img src="assets/pipeline.svg" width="100%" alt="Diagram: every frame goes through the networks encode, read, decode and mask_encode; read matches the frame against the memory bank, decode gives the alpha matte, mask_encode updates the sensory memory. Every fifth frame, memorize adds the frame to the memory bank and deep_update refreshes the sensory memory.">
</picture>
</p>

*The six networks for video. Every frame goes through four of them, and every fifth frame two more add it to the memory bank and refresh the sensory memory. Not drawn: `decode` also reads the object summaries that `memorize` keeps, and the next frame's `encode` already runs while the current frame is being decoded. Still images have four networks of their own.*

[docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md) explains each of these in detail.

## 🔧 Installation

### Requirements
- An NVIDIA RTX GPU with a CUDA 12 driver. Developed and measured on an RTX 3080 (10 GB). The custom layers use tensor cores, so they need compute capability 7.5 or newer; on an older card, convert with `--plugin off`.
- Windows or Linux, Python 3.10 or newer (developed on 3.13) and git. Only Windows 11 has been tested; Linux uses the same code paths, untested.
- To build the plugin library: a C++17 compiler (Visual Studio Build Tools with "Desktop development with C++", or g++), the CUDA Toolkit 12 (`nvcc`) and CMake 3.20 or newer. On Windows it can be downloaded instead, and then none of these is needed.
- TensorRT **10.16**, which `requirements.txt` installs. The engines are built as weakly typed networks (the FP16 flag plus per-layer precision constraints), which TensorRT 11 removed, so do not upgrade it.

### 1. Clone Repo and Install Dependencies
```bash
git clone https://github.com/jonadshead/MatAnyone-E-Fast
cd MatAnyone-E-Fast

# create a virtual environment and install the python dependencies
python -m venv .venv
.venv\Scripts\activate            # Linux: source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126
```

### 2. Build the Plugin Library, or Download It
```bash
python -m matanyone_e_trt.plugin         # a few minutes; writes plugin/build/mae_trt_plugin.dll (Linux: .so)
python -m matanyone_e_trt.plugin_test    # optional: checks every custom layer against a reference
```
On Windows, without a compiler:
```bash
python -m matanyone_e_trt.plugin --download    # the library of the release (19 MB), kept only if its SHA-256 is the recorded one
```
That is the library the figures below were measured with, built for the RTX 20 series and newer ([details](docs/USAGE.md#the-plugin-library)).

The build needs TensorRT's headers, which the pip wheels do not include. If it does not find them on your system it downloads the few header files it needs from [NVIDIA's open-source repository](https://github.com/NVIDIA/TensorRT). Without a compiler you can still convert with `--plugin off`: the networks are then exported with standard ONNX ops only, which is slower (see [the plugin library](docs/USAGE.md#the-plugin-library)).

### 3. Build the Engines for Your Resolution
```bash
python -m matanyone_e_trt.convert --width 1920 --height 1080
```
`convert` downloads the official code (a pinned commit) and checkpoint (SHA-256 checked) on first use, exports ten ONNX graphs for the size and builds ten TensorRT engines at optimisation level 5, each one three ways, keeping the fastest. Everything it makes goes to `work/<width>x<height>/`.

<!-- BEGIN convert_time -->

On the RTX 3080 the conversions behind the figures below took from 62 minutes (1024×1024) to 184 minutes (3840×2160) each, with `--rounds 2` and both INT8 levels; of that, building the ten engines 2 times over took 55 to 142 minutes, so expect about half of it with the default settings. `--opt-level 3 --strategies auto` took 4 minutes at 1280×720 and 12 minutes at 3840×2160 instead, for engines within half a percent of these in speed ([the quick build](docs/MEASUREMENTS.md#quick-build)), so start with that.

<!-- END convert_time -->

Engines are built for one frame size, and **any size works**: pass your own `--width` and `--height`. These five are the ones measured here:

| Resolution | Frame the networks work on | Sparse matching grids (coarse to fine) |
|:--|:--|:--|
| 1024×1024 | 1024×1024 | 32×32, 64×64 |
| 1280×720 | 1280×720 | 40×23, 80×45 |
| 1920×1080 | 1920×1088 | 60×34, 120×68 |
| 2560×1440 | 2560×1440 | 80×45, 160×90 |
| 3840×2160 | 3840×2160 | 60×34, 120×68, 240×135 |

(The model works on a grid 16 times coarser than the frame, so a 1080-row frame is padded to 1088 rows inside the engines, as the official code pads it, and the matte is cut back to 1080.)

The options that matter most:

| Option | What it does |
|:--|:--|
| `--opt-level 3 --strategies auto` | the quick build: minutes instead of hours. At the three sizes where the two were compared, its engines were within half a percent of the default build's speed, with the same accuracy ([Measurements](docs/MEASUREMENTS.md#quick-build)) |
| `--fresh-timings --rounds 2` | what the engines measured here were built with: the builder times every layer anew, twice, and the fastest engines of both rounds are kept. Close other programs that use the GPU first, a browser included: the builder chooses its kernels by timing them |
| `--pipelines video live` | leaves out the four networks that only still images use |
| `--int8` | also builds INT8 engines for parts of the networks (see [INT8](#int8)) |
| `--plugin off` | converts without the plugin library |

[docs/USAGE.md](docs/USAGE.md) has every option and command.

## 🔥 Inference

As with the official script, **each run takes a video and a segmentation mask of the subject in its first frame**. The mask can come from an interactive segmentation model such as the [SAM2 demo](https://huggingface.co/spaces/fffiloni/SAM2-Image-Predictor) that the official README suggests. `run`, `image` and `live` look for the engines that fit their input and build them on first use if they are missing.

### Quick Test
`convert` downloads the official repository's examples along with its code, so after converting for 1280×720 you can run the first of them:
```shell
# the quick build, about 4 minutes on an RTX 3080 (leave the last two options out for the full build)
python -m matanyone_e_trt.convert --width 1280 --height 720 --opt-level 3 --strategies auto
python -m matanyone_e_trt.run -i third_party/MatAnyone-E/inputs/video/test-sample1 -m third_party/MatAnyone-E/inputs/mask/test-sample1.png
```
- The results are saved in the `results` folder: the alpha matte as `test-sample1_pha.mp4` and the subject on a green screen as `test-sample1_fgr.mp4`.

### Video Files
```shell
# input format: mp4, mov, avi, ... or a folder containing all frames
python -m matanyone_e_trt.run -i clip.mp4 -m first_frame_mask.png
```
- `--save-frames` also writes the results as per-frame images, and `--timing` prints where the loop's time goes.
- `-w`, `-e` and `-d` are the official script's warm-up, erosion and dilation settings.
- `--video-io cpu` and `--codec libx264` switch from the GPU's video decoder and encoder to the CPU's.
- On a GPU that is short of memory, `--no-lookahead` (and `--no-overlap` for `live`) gives up a few percent of speed for less memory; [docs/USAGE.md](docs/USAGE.md#gpu-memory) has what each tool takes.

### Live Sources
```shell
# a webcam; the starting mask is found automatically
python -m matanyone_e_trt.live --camera 0 --mask auto --show

# no camera at hand: a video file played as a camera (an emulated webcam)
python -m matanyone_e_trt.live --camera clip.mp4 -m first_frame_mask.png --show

# a video file or stream played at its own frame rate, recorded to a folder
python -m matanyone_e_trt.live -i clip.mp4 -m first_frame_mask.png --record results
```
- `--mask auto` finds the people in the first frame with torchvision's DeepLabV3, whose weights (42 MB) are downloaded into `checkpoints/` on first use. A mask file works too.
- `--show` opens a window with the subject on a green screen (`q` closes it, `r` starts over from a new mask), and `--record` writes `live_pha.mp4` and `live_fgr.mp4`. The window has a frame's picture under a millisecond after its matte (on Windows), and a camera's recording keeps real time: every frame carries the moment it arrived.
- A camera is asked for a size that engines exist for, the largest first; `--width` and `--height` ask for a particular one. Its frame rate is measured, because drivers report rates they do not keep, and a frame that the device hands out twice (a phone used as a webcam does) is matted once.
- Only the newest frame is ever worked on: a frame that arrives while the previous one is busy replaces any that is waiting.
- Between frames the GPU is kept busy on purpose, because a GPU with nothing queued lowers its clocks within milliseconds and is slow to raise them again. It keeps a matte's latency the same at every frame rate and costs power; `--no-keep-busy` turns it off.
- On a real camera (a phone used as a webcam, 1280×720 at 60 frames per second, the desktop in use) a matte was ready 6.9 ms after its frame, 90% of them within 7.5 ms: a single 20-second run, not one of the controlled measurements below ([more](docs/MEASUREMENTS.md#a-real-camera)).

### Still Images
```shell
python -m matanyone_e_trt.image -i photo.jpg -m mask.png
python -m matanyone_e_trt.image -i photos/ -m masks/      # masks matched by file name
```
- Writes `<name>_pha.png` and `<name>_rgba.png` (`--outputs pha,rgba,fgr`, `--alpha-bits 16`).
- An image is matted the way the official script mattes the first frame of a clip: the mask is memorised and the image is predicted 11 times.
- An image of exactly a model's size is matted as it is. Any other is scaled to fit the closest model that exists, and its matte is scaled back; `--exact` builds engines for the image's own size instead.

### From Python
The tools are thin loops around `MattingPipeline`, which you can drive yourself. Frames and mattes stay on the GPU:
```python
from matanyone_e_trt.pipeline import MattingPipeline
from matanyone_e_trt.trt_runtime import TrtBackend

backend = TrtBackend("work/1920x1080")            # a folder written by `convert`
pipeline = MattingPipeline(backend, backend.geo)

# frame: uint8 CUDA tensor [1, 3, height, width] (RGB); mask: [height, width] in 0..1
alpha = pipeline.start(first_frame, first_frame_mask)   # float32 [height, width] on the GPU
for frame in frames:
    alpha = pipeline.step(frame)                  # a view that the next call overwrites
    pipeline.sync()                               # wait for the GPU before using it elsewhere
```
See [docs/USAGE.md](docs/USAGE.md) for the rest of the interface, for all commands and for troubleshooting.

<a name="evaluation"></a>

## 📊 Evaluation

The engines run the official model, so what has to be shown is that they give the official model's mattes. The reference is the official PyTorch model in full FP32 on the same clip at each size. As a yardstick, the official model's own default mode (mixed precision) is measured against that reference in the same way: it is how the official script runs the model.

<!-- BEGIN evaluation -->

<table>
<thead>
<tr><th align="left">Resolution</th><th align="left">Model</th><th>Mean difference ×1000</th><th>Frame to frame ×1000</th><th>Largest wrong patch (pixels)</th><th>Still image: mean difference ×1000</th></tr>
</thead>
<tbody>
<tr><td>1024×1024</td><td>MatAnyone-E, default mixed precision</td><td align="right">0.239</td><td align="right">2.67</td><td align="right">63</td><td align="right">-</td></tr>
<tr><td></td><td><b>MatAnyone-E-Fast</b></td><td align="right"><b>0.034</b></td><td align="right"><b>0.56</b></td><td align="right"><b>7</b></td><td align="right">0.030</td></tr>
<tr><td>1280×720</td><td>MatAnyone-E, default mixed precision</td><td align="right">0.152</td><td align="right">2.27</td><td align="right">33</td><td align="right">-</td></tr>
<tr><td></td><td><b>MatAnyone-E-Fast</b></td><td align="right"><b>0.017</b></td><td align="right"><b>0.31</b></td><td align="right"><b>0</b></td><td align="right">0.009</td></tr>
<tr><td>1920×1080</td><td>MatAnyone-E, default mixed precision</td><td align="right">0.199</td><td align="right">3.08</td><td align="right">285</td><td align="right">-</td></tr>
<tr><td></td><td><b>MatAnyone-E-Fast</b></td><td align="right"><b>0.023</b></td><td align="right"><b>0.46</b></td><td align="right"><b>0</b></td><td align="right">0.014</td></tr>
<tr><td>2560×1440</td><td>MatAnyone-E, default mixed precision</td><td align="right">0.237</td><td align="right">3.42</td><td align="right">83</td><td align="right">-</td></tr>
<tr><td></td><td><b>MatAnyone-E-Fast</b></td><td align="right"><b>0.026</b></td><td align="right"><b>0.56</b></td><td align="right"><b>14</b></td><td align="right">0.012</td></tr>
<tr><td>3840×2160</td><td>MatAnyone-E, default mixed precision</td><td align="right">0.251</td><td align="right">4.15</td><td align="right">236</td><td align="right">-</td></tr>
<tr><td></td><td><b>MatAnyone-E-Fast</b></td><td align="right"><b>0.038</b></td><td align="right"><b>1.02</b></td><td align="right"><b>30</b></td><td align="right">0.010</td></tr>
</tbody>
</table>

<!-- END evaluation -->

- **Mean difference ×1000**: the mean absolute difference of the alpha matte (0 to 1) from the reference, times 1000.
- **Frame to frame ×1000**: the same for how the matte *changes* from each frame to the next (root mean square, times 1000). A matte that is off by the same amount in every frame scores zero here, one that flickers does not.
- **Largest wrong patch**: the largest group of touching pixels in any frame whose alpha is off by more than a quarter (64 of 255). It tells a patch that is visibly wrong from the same number of pixels scattered along edges.
- **Still image**: the clip's first frame matted by the `image` tool, against the official model's first frame. It was measured for the engines only.

By every one of these measures the default engines are closer to the model's full-precision output than the official mixed precision is, because the numerically sensitive layers stay in FP32. One set of engines gives the same mattes bit for bit on every run. The figures hold for the video tool as you run it, not only for the engines: it reads a file into exactly the frames the official script reads, and its mattes are those of the measured loop; the project's tests check both bit for bit. The paper's benchmarks were not re-run with the engines. [docs/MEASUREMENTS.md](docs/MEASUREMENTS.md#accuracy) has the full tables, including the INT8 engines.

<a name="efficiency"></a>

## ⚡ Efficiency
Inference speed (FPS) and peak GPU memory usage on a single NVIDIA RTX 3080 GPU (10 GB): the official MatAnyone-E in PyTorch against MatAnyone-E-Fast, for video, for live sources and for still images.

<!-- BEGIN efficiency -->

<table>
<thead>
<tr><th align="left">Resolution</th><th align="left">Model</th><th>Video FPS</th><th>Live FPS</th><th>Image FPS</th><th>Video GB</th><th>Live GB</th><th>Image GB</th></tr>
</thead>
<tbody>
<tr><td>1024×1024</td><td>MatAnyone-E</td><td align="right">21.4</td><td align="right">21.4</td><td align="right">2.1</td><td align="right">0.89</td><td align="right">0.89</td><td align="right">0.86</td></tr>
<tr><td></td><td><b>MatAnyone-E-Fast</b></td><td align="right"><b>140.0</b></td><td align="right"><b>133.5</b></td><td align="right"><b>18.5</b></td><td align="right"><b>0.62</b></td><td align="right"><b>0.61</b></td><td align="right"><b>0.55</b></td></tr>
<tr><td></td><td><i>faster / smaller by</i></td><td align="right"><i>6.5×</i></td><td align="right"><i>6.2×</i></td><td align="right"><i>8.8×</i></td><td align="right"><i>1.4×</i></td><td align="right"><i>1.5×</i></td><td align="right"><i>1.6×</i></td></tr>
<tr><td>1280×720</td><td>MatAnyone-E</td><td align="right">21.8</td><td align="right">21.8</td><td align="right">2.4</td><td align="right">0.80</td><td align="right">0.80</td><td align="right">0.78</td></tr>
<tr><td></td><td><b>MatAnyone-E-Fast</b></td><td align="right"><b>152.1</b></td><td align="right"><b>145.5</b></td><td align="right"><b>20.0</b></td><td align="right"><b>0.56</b></td><td align="right"><b>0.57</b></td><td align="right"><b>0.51</b></td></tr>
<tr><td></td><td><i>faster / smaller by</i></td><td align="right"><i>7.0×</i></td><td align="right"><i>6.7×</i></td><td align="right"><i>8.2×</i></td><td align="right"><i>1.4×</i></td><td align="right"><i>1.4×</i></td><td align="right"><i>1.5×</i></td></tr>
<tr><td>1920×1080</td><td>MatAnyone-E</td><td align="right">14.6</td><td align="right">14.6</td><td align="right">1.4</td><td align="right">1.66</td><td align="right">1.66</td><td align="right">1.60</td></tr>
<tr><td></td><td><b>MatAnyone-E-Fast</b></td><td align="right"><b>71.7</b></td><td align="right"><b>68.7</b></td><td align="right"><b>9.7</b></td><td align="right"><b>1.03</b></td><td align="right"><b>1.02</b></td><td align="right"><b>0.90</b></td></tr>
<tr><td></td><td><i>faster / smaller by</i></td><td align="right"><i>4.9×</i></td><td align="right"><i>4.7×</i></td><td align="right"><i>6.8×</i></td><td align="right"><i>1.6×</i></td><td align="right"><i>1.6×</i></td><td align="right"><i>1.8×</i></td></tr>
<tr><td>2560×1440</td><td>MatAnyone-E</td><td align="right">9.5</td><td align="right">9.5</td><td align="right">0.9</td><td align="right">2.83</td><td align="right">2.83</td><td align="right">2.72</td></tr>
<tr><td></td><td><b>MatAnyone-E-Fast</b></td><td align="right"><b>39.6</b></td><td align="right"><b>38.5</b></td><td align="right"><b>5.5</b></td><td align="right"><b>1.76</b></td><td align="right"><b>1.73</b></td><td align="right"><b>1.49</b></td></tr>
<tr><td></td><td><i>faster / smaller by</i></td><td align="right"><i>4.2×</i></td><td align="right"><i>4.1×</i></td><td align="right"><i>6.3×</i></td><td align="right"><i>1.6×</i></td><td align="right"><i>1.6×</i></td><td align="right"><i>1.8×</i></td></tr>
<tr><td>3840×2160</td><td>MatAnyone-E</td><td align="right">4.8</td><td align="right">4.8</td><td align="right">0.4</td><td align="right">6.20</td><td align="right">6.20</td><td align="right">5.95</td></tr>
<tr><td></td><td><b>MatAnyone-E-Fast</b></td><td align="right"><b>17.9</b></td><td align="right"><b>17.5</b></td><td align="right"><b>2.4</b></td><td align="right"><b>3.74</b></td><td align="right"><b>3.69</b></td><td align="right"><b>3.06</b></td></tr>
<tr><td></td><td><i>faster / smaller by</i></td><td align="right"><i>3.7×</i></td><td align="right"><i>3.6×</i></td><td align="right"><i>5.5×</i></td><td align="right"><i>1.7×</i></td><td align="right"><i>1.7×</i></td><td align="right"><i>1.9×</i></td></tr>
</tbody>
</table>

Every speed is the average of 5 warmed runs, not a cold start: each measurement first runs once untimed, so the engines are loaded, the GPU is at speed and the memory bank is full before anything is counted. Memory is the highest of those runs for the official model and the median of 3 passes of their own for the engines. Measured on an NVIDIA GeForce RTX 3080 under Windows 11 (driver 610.74), with TensorRT 10.16.1.11 and PyTorch 2.13.0+cu126, 5 timed runs per measurement. The engines were built at optimisation level 5 with every strategy, 2 rounds.

The official model's runs differ from one another at the small sizes, and the chart gives their average. Against its fastest run of each measurement instead, the engines are 3.6× to 7.9× faster.

From a frame's arrival to its matte the live tool takes 6.2 ms at 1024×1024, 5.6 ms at 1280×720, 11.7 ms at 1920×1080 and 21.3 ms at 2560×1440 (a camera at 30 frames per second; the sizes at which it keeps up with every frame). The whole video tool, from a video file to two encoded output videos, runs at 134.1 FPS at 1024×1024, 147.3 FPS at 1280×720, 69.7 FPS at 1920×1080, 38.9 FPS at 2560×1440 and 17.5 FPS at 3840×2160.

<details>
<summary><b>More about the baseline</b>: how much its runs differ, what the official script itself prints on this machine, and the authors' published figures</summary>

The official model's runs differ more from one another than the engines' do, most of all at the small sizes: at 1024×1024 its 5 runs took 40.9 to 55.0 ms a frame, the engines' 7.13 to 7.15 ms. [Measurements](docs/MEASUREMENTS.md#what-varies) says what is known about why. The chart gives the average of the runs for both models.

A frame rate here is frames divided by the time they took. The official script prints the median time of a frame instead, which leaves out the one frame in five that also enters the memory bank and takes longer; counted that way the official model runs at 21.2 FPS at 1024×1024, 25.3 FPS at 1280×720, 14.8 FPS at 1920×1080, 9.5 FPS at 2560×1440 and 4.9 FPS at 3840×2160. The official script itself, run unchanged on this machine (`tools/official_script.py`), prints 22.9 FPS at 1024×1024, 24.0 FPS at 1280×720, 15.4 FPS at 1920×1080 and 9.5 FPS at 2560×1440.

For reference, [the authors' own chart](https://github.com/Shuyun-Wang/MatAnyone-E#-efficiency), for the model compiled with `torch.compile` on an H200 NVL, gives 131.2, 97.2, 62.2 and 33.9 FPS in 0.52, 1.09, 1.74 and 3.18 GB at 1024×1024, 1920×1080, 2560×1440 and 3840×2160. Those memory figures are well below what the uncompiled model takes on this machine (0.89, 1.66, 2.83 and 6.20 GB), and close to the engines' (0.62, 1.03, 1.76 and 3.74 GB for the video loop, 0.47, 0.75, 1.26 and 2.60 GB without its look-ahead). So the memory saved in this chart is against the model as it runs here, without `torch.compile`; against the compiled model there may be none.

</details>

<!-- END efficiency -->

<!-- BEGIN end_to_end -->

End to end, as a user starts them, the two whole commands take 25.5 s for the official script and 4.3 s for `run` on the 96-frame test clip at 1920×1080 (5.9×), and 58.5 s and 6.9 s on the same clip played back and forth to 288 frames (8.5×). That is everything: starting Python, loading the model or the engines, reading the clip, matting it and writing both output videos, the official script with `--no_compile` (average of 3 runs after one that is not counted). Much of `run`'s time on clips this short is loading: each further frame costs the official script 172 ms and `run` 13 ms.

<!-- END end_to_end -->

How to read it:

- **MatAnyone-E** is the official PyTorch model in its default mixed precision, with and without the speed settings of the official script, whichever is faster (chosen for video and for a still image separately), on the same clips and the same GPU. Its `torch.compile` option is left out: it needs Triton, which has no official Windows build. The authors' own figures, for the compiled model on an H200, are in [their README](https://github.com/Shuyun-Wang/MatAnyone-E#-efficiency).
- **Video** is the matting loop of the `run` tool, in which the next frame's encoder overlaps the current frame. **Live** is the `live` tool taking frames one at a time, as fast as it can matte them. The official model has one loop, frame by frame, so its video and live figures are the same. **Image** is one still image, in images per second: the mask is memorised and the image is predicted 11 times, which is what the official script does with the first frame of a clip.
- **Speed** is for the networks alone. A frame is already in GPU memory when its clock starts, for both models (the official script times its model the same way), except in the live tool, where frames arrive in CPU memory as a camera's do.
- **Peak GPU memory** is what a process needs on top of its CUDA context, without the frames of the clip. For the engines it is the most the process holds at any moment from before the engines are loaded, read from the GPU's free memory. For the official model it is the peak of its tensors as PyTorch counts them; PyTorch reserves more from the GPU than that.

[docs/MEASUREMENTS.md](docs/MEASUREMENTS.md) has the method, the whole tools' figures, each engine's time, and what a conversion takes.

<a name="int8"></a>

## 🧮 INT8 (optional)

`convert --int8` builds a second engine of some networks, in which TensorRT may run part of the layers in 8-bit integers. There are two levels:

<!-- BEGIN int8_levels -->

| Level | In INT8 | Video, over the five sizes | The mattes |
|:--|:--|:--|:--|
| `--int8` | the fusers of the mask encoder and of the decoder, and the object transformer's convolutions | 3% to 4% faster | no wrong patch at any of the 5 sizes, and still closer to the full-precision model than the official mixed precision is |
| `--int8 encoder` | the third stage of the frame encoder as well | 7% to 9% faster | **not stable at high resolution**: wrongly matted patches at 3840×2160 (see the warning) |

<!-- END int8_levels -->

> [!WARNING]
> **`--int8 encoder` is not stable at high resolutions.** At 3840×2160, four of the 96 frames of the test clip have a wrongly matted patch of 100 pixels or more, the largest of 2,600 pixels, with the engines measured here as with the trial builds before them. In those trial builds a half-transparent fold came out solid, a gap between an arm and the body stayed closed, and the blurred end of a moving part came out fainter. At the smaller sizes nothing of the kind was found, but that is one clip, and which frames go wrong changes from one build of the engines to the next. Use this level only where speed matters more than every detail, such as a live preview or a GPU that would otherwise be too slow, and look at the result on footage of your own first. The default engines and plain `--int8` do not show this.

What the INT8 engines built for the measurements here did:

<!-- BEGIN int8_summary -->

<table>
<thead>
<tr><th align="left">Resolution</th><th align="left">Engines</th><th>FPS</th><th>Largest wrong patch (pixels)</th><th>Frames with a wrong patch</th></tr>
</thead>
<tbody>
<tr><td>1024×1024</td><td>default</td><td align="right">140.0</td><td align="right">7</td><td align="right">0 of 96</td></tr>
<tr><td></td><td><code>--int8</code></td><td align="right">144.0 (+3%)</td><td align="right">12</td><td align="right">0 of 96</td></tr>
<tr><td></td><td><code>--int8 encoder</code></td><td align="right">149.2 (+7%)</td><td align="right">83</td><td align="right">0 of 96</td></tr>
<tr><td>1280×720</td><td>default</td><td align="right">152.1</td><td align="right">0</td><td align="right">0 of 96</td></tr>
<tr><td></td><td><code>--int8</code></td><td align="right">158.4 (+4%)</td><td align="right">6</td><td align="right">0 of 96</td></tr>
<tr><td></td><td><code>--int8 encoder</code></td><td align="right">163.7 (+8%)</td><td align="right">14</td><td align="right">0 of 96</td></tr>
<tr><td>1920×1080</td><td>default</td><td align="right">71.7</td><td align="right">0</td><td align="right">0 of 96</td></tr>
<tr><td></td><td><code>--int8</code></td><td align="right">74.5 (+4%)</td><td align="right">0</td><td align="right">0 of 96</td></tr>
<tr><td></td><td><code>--int8 encoder</code></td><td align="right">76.6 (+7%)</td><td align="right">15</td><td align="right">0 of 96</td></tr>
<tr><td>2560×1440</td><td>default</td><td align="right">39.6</td><td align="right">14</td><td align="right">0 of 96</td></tr>
<tr><td></td><td><code>--int8</code></td><td align="right">41.3 (+4%)</td><td align="right">3</td><td align="right">0 of 96</td></tr>
<tr><td></td><td><code>--int8 encoder</code></td><td align="right">42.7 (+8%)</td><td align="right">33</td><td align="right">0 of 96</td></tr>
<tr><td>3840×2160</td><td>default</td><td align="right">17.9</td><td align="right">30</td><td align="right">0 of 96</td></tr>
<tr><td></td><td><code>--int8</code></td><td align="right">18.5 (+4%)</td><td align="right">67</td><td align="right">0 of 96</td></tr>
<tr><td></td><td><code>--int8 encoder</code></td><td align="right">19.4 (+9%)</td><td align="right"><b>2586</b></td><td align="right"><b>4 of 96</b></td></tr>
</tbody>
</table>

FPS is the video loop, as in the chart, with the gain over the default engines. A wrong patch is a group of touching pixels whose alpha is off by more than a quarter against the official model in FP32; a frame counts as having one from 100 pixels up, and such patches and the frames that have them are bold.

<!-- END int8_summary -->

The chart above is for the default engines, without INT8. [docs/USAGE.md](docs/USAGE.md#int8) says what is in INT8 and how to calibrate on your own footage, and [docs/MEASUREMENTS.md](docs/MEASUREMENTS.md#int8) has the figures for both levels.

## 📑 Citation
This project is an inference pipeline, not a paper. If it is useful for your research, please cite the paper of the model it runs:

```bibtex
@article{wang2026matanyone,
  title={{MatAnyone-E}: Sparse Memory Propagation for Efficient High-Resolution Video Matting},
  author={Wang, Shuyun and Zhou, Shangchen and Yang, Peiqing and Dai, Yuekun and Yu, Xin and Loy, Chen Change},
  journal={arXiv preprint arXiv:2610.35724},
  year={2026}
}
```

MatAnyone-E builds on MatAnyone 2 and MatAnyone:

```bibtex
@InProceedings{yang2026matanyone2,
  title={{MatAnyone 2}: Scaling Video Matting via a Learned Quality Evaluator},
  author={Yang, Peiqing and Zhou, Shangchen and Hao, Kai and Tao, Qingyi},
  booktitle={CVPR},
  year={2026}
}

@InProceedings{yang2025matanyone,
  title={{MatAnyone}: Stable Video Matting with Consistent Memory Propagation},
  author={Yang, Peiqing and Zhou, Shangchen and Zhao, Jixin and Tao, Qingyi and Loy, Chen Change},
  booktitle={CVPR},
  year={2025}
}
```

## 📝 License
This project is licensed under <a rel="license" href="./LICENSE">NTU S-Lab License 1.0</a>, the licence of MatAnyone-E, which allows non-commercial use only. Parts of this code re-implement MatAnyone-E's inference logic, which is why it carries the same licence. Redistribution and use should follow this license.

The repository contains none of MatAnyone-E's source files, weights or examples. The conversion downloads them from the official repository, and they remain under that project's licence. For commercial use, contact the MatAnyone-E authors.

TensorRT, CUDA and the TensorRT headers downloaded for the plugin build are NVIDIA's and come under their own licences. A built plugin library holds NVIDIA's CUDA runtime, which the [CUDA Toolkit licence](https://docs.nvidia.com/cuda/eula/index.html) lists among the parts that may be redistributed inside an application.

## 🤝 Permission for the Authors of MatAnyone, MatAnyone 2 and MatAnyone-E
The authors of [MatAnyone](https://github.com/pq-yang/MatAnyone), [MatAnyone 2](https://github.com/pq-yang/MatAnyone2) and [MatAnyone-E](https://github.com/Shuyun-Wang/MatAnyone-E) are free to use everything in this repository that is ours to give, however they wish: the code, the custom CUDA layers, the optimisation techniques, the measurements and the documentation. They may use, copy, change, merge, publish, distribute and relicense any of it, in their own projects or anywhere else, for any purpose, without asking and without having to credit us. [PERMISSION.md](PERMISSION.md) says so formally.

## 👏 Acknowledgement
This project exists because of the work of others, and all credit for the model goes to them:

- **[MatAnyone-E](https://github.com/Shuyun-Wang/MatAnyone-E)** ([paper](https://arxiv.org/abs/2610.35724), [project page](https://shuyun-wang.github.io/projects/MatAnyone-E/)) by [Shuyun Wang](https://shuyun-wang.github.io/), [Shangchen Zhou](https://shangchenzhou.com/), [Peiqing Yang](https://pq-yang.github.io/), [Yuekun Dai](https://ykdai.github.io/), [Xin Yu](https://xinyu-au.github.io/) and [Chen Change Loy](https://www.mmlab-ntu.com/person/ccloy/): the model this project runs.
- **[MatAnyone 2](https://github.com/pq-yang/MatAnyone2)** ([paper](https://arxiv.org/abs/2512.11782), [project page](https://pq-yang.github.io/projects/MatAnyone2/)) by [Peiqing Yang](https://pq-yang.github.io/), [Shangchen Zhou](https://shangchenzhou.com/), [Kai Hao](https://www.linkedin.com/in/kai-hao-794321382/) and [Qingyi Tao](https://scholar.google.com.sg/citations?user=fMXnSGMAAAAJ&hl=en), which MatAnyone-E builds upon.
- **[MatAnyone](https://github.com/pq-yang/MatAnyone)** ([paper](https://arxiv.org/abs/2501.14677), [project page](https://pq-yang.github.io/projects/MatAnyone/)) by [Peiqing Yang](https://pq-yang.github.io/), [Shangchen Zhou](https://shangchenzhou.com/), [Jixin Zhao](https://zjx0101.github.io/), [Qingyi Tao](https://scholar.google.com.sg/citations?user=fMXnSGMAAAAJ&hl=en) and [Chen Change Loy](https://www.mmlab-ntu.com/person/ccloy/), where this line of work began.

Thanks to all of them for their excellent work, and for releasing it. Thanks also to the projects this pipeline is built with: [TensorRT](https://github.com/NVIDIA/TensorRT), [ONNX](https://github.com/onnx/onnx), [PyTorch](https://github.com/pytorch/pytorch) and [PyAV](https://github.com/PyAV-Org/PyAV).

## 🧑‍🤝‍🧑 About This Project
This project is a collaboration between **Jonathan Adshead** and **Claude Fable 5.2**.

Jonathan gave the initial tips and the outline of the goals (ONNX first and then TensorRT at optimisation level 5 in mixed precision; custom plugins wherever a stock layer falls short; separate pipelines for video, live sources and still images; and never leaving an optimisation out because the result is "probably fast enough"), and gave oversight and guidance throughout the work. Fable 5.2 has done a vast amount of the work on this project: the re-implementation as fixed-shape networks, the ONNX export, the CUDA layers, the three tools, the measurements and this documentation.

**If you find any issue with the models, the engines or the mattes they give, please reach out** (see [Contact](#contact)).

<a name="contact"></a>

## 📧 Contact
If you have any questions or find a problem, please [open an issue](https://github.com/jonadshead/MatAnyone-E-Fast/issues) in this repository. Questions about the model itself, its training or its licence are best put to the [MatAnyone-E authors](https://github.com/Shuyun-Wang/MatAnyone-E#-contact).
