# How it works

What was changed to make MatAnyone-E run faster, part by part. The [README](../README.md) has the
short version and [MEASUREMENTS.md](MEASUREMENTS.md) the figures.

## Six networks with fixed shapes

The official inference loop is re-implemented as six networks
(`matanyone_e_trt/modules.py`) and a small loop that hands GPU buffers from one to the next
(`pipeline.py`):

| Network | Runs | What it does |
|---|---|---|
| `encode` | every frame | image features, matching keys, and everything else that depends on the frame alone |
| `read` | every frame | memory readout: dense matching on a coarse grid, then sparse refinement of the uncertain cells |
| `decode` | every frame | fuses readout and sensory memory, object transformer, decoder, alpha matte |
| `mask_encode` | every frame | features of the new matte, update of the sensory memory |
| `memorize` | every 5th frame | adds the frame to the memory bank and to the object summaries |
| `deep_update` | every 5th frame | the deep update of the sensory memory |

They reuse the official layers and weights; only the glue between them is rewritten so that every
tensor has a fixed shape and nothing depends on the CPU mid-way. The memory bank is a set of
fixed-size tables (the first frame plus the four most recent memory frames, as in the official
configuration); unused slots are flagged instead of changing a shape. The same loop runs the
networks in PyTorch (`validate --backend torch`), which separates errors of the re-implementation
from errors of the conversion.

## Four more for still images

A still image is predicted 11 times, and between those passes
only the matte and the memory made from it change. What the decoder and the mask encoder
compute from the image alone is the same in every pass. For a video frame that work is needed
once wherever it is done; for a still image it is taken out of the pass:

| Network | Runs | What it does |
|---|---|---|
| `still_start` | once per image | the work on the image alone: for the decoder, the image's share of each block's shortcut convolution and the skip connection into the last block; for the mask encoder, the image's share of its first convolution. Also the features of the mask you gave, which the passes start from |
| `decode_still` | 11 times per image | the decoder with those as inputs; each is added by a kernel that reads and writes that map anyway. It hands the mask encoder the matte alone, not image and matte |
| `mask_encode_still` | 10 times per image | the mask encoder with a first convolution that reads the matte alone and adds the image's share to the result; without the averages that only `read` uses |
| `summarize` | 11 times per image | `memorize` without the rows for the memory bank, which a still image never reads |

`read` is not needed at all, because a still image has no other frame to be matched against. The
image tool loads `encode`, `deep_update` and these four.

## Mixed precision by weak typing

Engines are built with the FP16 flag, so TensorRT picks FP16
or FP32 per layer by speed, and the layers that need FP32 are pinned by name with precision
constraints that the builder must obey: what the official code runs with autocast off, and the
object transformer's mask prediction. That last one matters: its logits pass a hard threshold,
and in FP16 a few cells flip, which changed the output a hundred times more than everything else
together. TensorRT chose FP16 for it at optimisation level 5 and FP32 at level 1, so it is
pinned. The custom layers compute in FP32 where it matters and read and write the FP16 tensors
around them directly; with the plugin, those predictions and the alpha head are layers of its
own, and nothing in the decoder needs a pin.

## Custom layers (the plugin)

Thirteen TensorRT layers written in CUDA:

| Layer | Replaces |
|---|---|
| `MaeCoarseAffinity` | the low-resolution matching pass: every cell of the coarse grid against every memory location (2040 x 10200 at 1920x1080), on tensor cores. Returns each row as FP16 weights and one FP32 factor, which keeps FP16 precise for numbers that sum to one over thousands of locations |
| `MaeUncertainty` | the head that says where a level's readout cannot be trusted: three kernels on tensor cores instead of a dozen layers |
| `MaeSparseRefine` | one coarse-to-fine step of sparse memory propagation, on exactly the cells the official code refines (plain ONNX needs a fixed budget of cells and a top-k over all of memory) |
| `MaeBlend` | the final blend of the readout with the previous frame's value |
| `MaeFrameEntry` | cast, normalisation and regrouping of the frame in front of the first convolution: reads the frame's bytes, writes the convolution's own layout |
| `MaeSkipUp` | upsample + add + ReLU at the entry of a decoder block, with the averaged copy the sensory update needs as a by-product; without the ReLU, also the sum of a block's two shortcut halves in the still-image decoder |
| `MaeAlphaHead` | the FP32 alpha head on the FP16 feature map, in one pass that also adds the last block's shortcut and writes the mask encoder's input (for a still image only the matte's part of it), the pooled features and the pooled matte |
| `MaeGates` | the gate arithmetic of the two sensory-memory updates, FP32 state with an FP16 copy for the convolutions |
| `MaeChannelGate` | channel attention of the residual blocks, with the object transformer's next mask prediction as a by-product |
| `MaeTokenMap` | ReLU and rearranging of transformer tokens into the map the next convolution reads |
| `MaeTokenLogits` | the object transformer's first mask prediction: FP32 sums read straight from the FP16 tokens, instead of converting all tokens to FP32 for one matrix product |
| `MaeMemoryRows` | a frame's entry for the memory bank: every table (keys and values per matching level) written once in the bank's layout, instead of nineteen layers of pooling, transposing and converting |
| `MaeSummaryPool` | the object summaries: FP32 sums over the frame read straight from the FP16 maps of the summarizer's convolutions, added to the running sums |

Several of them exist to avoid passes over a full-resolution feature map: what a stock engine
does as a cast, an addition and a copy becomes one read and one write.

## The memory readout is custom end to end

`read` works on small maps (2040 to 32400 cells),
where a stock engine spends its time launching layers and handing tensors from one to the next
rather than computing. At 1920x1080 it is now six layers: `MaeCoarseAffinity`, one FP16 matrix
product of TensorRT's own (weights times memory values), `MaeUncertainty`, `MaeSparseRefine`,
`MaeUncertainty` again for the full grid, and `MaeBlend`. The first plain-ONNX version had 46
layers and took 2.1 ms; this one takes 0.6 ms.

## The matching kernels

`MaeSparseRefine` spends most of its time comparing every refined
query with every kept memory location (at 1920x1080 typically 600 to 1100 queries against 3700
to 6100 locations, 64 channels each) and keeping each query's best 30. It does that in two steps:

- *Screening on tensor cores.* The similarity is a weighted squared distance, which multiplies
  out into a matrix product with 128 terms per pair. Tensor cores compute it from FP16 operands,
  16 queries by 8 candidates at a time, and each query keeps a pool of the best contenders it has
  seen. The operands are laid out once per frame so that what a warp loads at a time lies side by
  side in memory.
- *Exact scores for the survivors.* FP16 operands leave the screen's similarities off by up to
  about 0.01, so it hands on 40 or more contenders per query instead of 30, and a last kernel
  works out their similarities in FP32, as the official code does, and keeps the best 30. The
  result is that of a full FP32 comparison unless more than ten candidates lie within the
  screen's rounding of a query's 30th best. The tests compare the layer with a plain PyTorch
  implementation for every grid and storage type it is built with.

How that work is laid out on the GPU:

- a screening block has an SM to itself. An SM has four tensor units that each do one product at
  a time, so more warps in a block help only until those are busy. How many warps a block gets,
  and into how many ranges the candidates are cut for separate blocks, is chosen for every frame
  on the GPU by a cost model fitted to measurements;
- which memory rows take part is decided by one block with a radix selection on their scores,
  ties in row order, and each query's 30 matches are put in an order of their own before they are
  summed. So the layer's output does not depend on how the work was cut or on which thread came
  first: the same frames give the same mattes bit for bit, run after run;
- the kernels read their work sizes from GPU memory, so nothing waits for the CPU.

## By-products instead of passes

The alpha head, which reads every pixel anyway, also writes
the mask encoder's input and the 1/16 averages the memory needs; the decoder's entry kernels
write the averaged features of the sensory update; the encoder computes the two per-frame terms
of the uncertainty head next to the pixel features, so `read` handles 64 channels instead of 256.

## CUDA graphs

Shapes are static and buffers stay at fixed addresses, so each engine's kernel
launches are recorded once and replayed as one CUDA graph per call, which removes most of the
launch overhead (a kernel costs 5 to 7 microseconds to launch on its own and about half a
microsecond inside a graph). For a live frame the upload from CPU memory and the conversion
into the engines' input are recorded together with the encoder: one call starts all three.

## Overlap

A frame's encoder depends on nothing but the frame. For files and for images in a
row it runs on a second stream while the previous frame is still being decoded; for a live source
the work that follows a matte (mask encoder, memory) is done while waiting for the next frame.
On a memory frame the deep update of the sensory memory runs on a second stream next to the
frame's entry into the memory bank.

## A frame ahead of the GPU

Queueing a frame's work costs Python about 1.5 ms (launching the
engines, taking the next frame from the decoder, queueing the composition of the outputs). The
video loop does that for frame N+1 while the GPU is still working on frame N, and waits for the
frame before: the GPU always has the next frame's work queued when it finishes one. At 1280x720
that made the video tool 6% faster, at 1920x1080 2%.

## One block of working memory

An engine needs GPU memory for the tensors between its layers
and uses it only while it runs. TensorRT gives every engine a block of its own, so a set of
engines holds the sum of their blocks although one or two are in use at a time. Here the engines
that run one after the other work in the same block, which is as large as the largest of them
needs (the decoder's). The two encoders of the look-ahead share a second block, and the memory
entry, which runs next to the deep update, keeps its own. For video with look-ahead that is
0.42 GB of working memory instead of 0.77 GB at 1920x1080 and 1.7 GB instead of 3.0 GB at
3840x2160, with the same mattes bit for bit and at the same speed.

## INT8 where it was measured to be safe

With `--int8` some of the networks get a second
engine in which part of the layers may run in 8-bit integers. Which part was decided by
building each candidate on its own and comparing the mattes with the official FP32 ones at
five frame sizes, by their mean, by their change from frame to frame and by the share of
pixels that are plainly wrong and the largest patch of them. The fusers of the mask encoder
and the decoder and the convolutions of the object transformer pass on every count. The mask
encoder's trunk, the decoder's upsampling blocks and the frame encoder's first two stages do
not, and stay in FP16 by name. The frame encoder's third stage passes up to 2560x1440 and
fails at 3840x2160, so it is a level of its own that has to be asked for.
The tensors' value ranges come from TensorRT's entropy calibration on recorded inputs: frames
for the encoder, and for the other networks what the official model's own networks hand each
other while it mattes a clip. [MEASUREMENTS.md](MEASUREMENTS.md#int8) has what the INT8 engines
gain and what they change.

## Video in and out on the GPU

`run` decodes with NVDEC and encodes with NVENC through
PyAV, in PyTorch's CUDA context: decoded frames are converted to the RGB planes the engines read
by a kernel of the plugin library, and the two output videos are composed and handed to the
encoder without leaving GPU memory. The encoder is told to hand out each packet as soon as it
has it (`delay` 0), so that it holds no more of those frames than its B-frames need, and its
calls are kept out of the moments in which an engine's launches are being recorded
(`gate.py`), since the two share the CUDA context. `live` records through the same encoder.

The frames have to be the ones the official script reads, to the last bit. The official script
lets FFmpeg decode on the CPU and convert to RGB, and FFmpeg's conversion is whole-number
arithmetic that rounds each of its terms down. The same conversion as the standards define it,
rounded to the nearest level, gives frames that differ from FFmpeg's by one level in most
values. No eye sees that, and it was enough to move the mattes further from the official
model's than its own mixed precision moves them
([MEASUREMENTS.md](MEASUREMENTS.md#the-frames-have-to-be-the-official-scripts) has the
figures). So the kernel computes in FFmpeg's whole numbers, for every colour description FFmpeg
converts. When a file is opened, two small test frames are converted both ways, one with every
value a component can take and one as wide as the video; should FFmpeg's result ever be another
one (a build of FFmpeg for another kind of processor computes differently, and FFmpeg 9.1 does
so for frames narrower than 16 pixels), FFmpeg converts on the CPU.

A file that asks to be shown turned, as a phone's upright video does, is matted the way it is
stored, which is how the official script reads it, and the note goes into the output files.

The GPU's decoder takes H.264, HEVC, VP8, VP9 and AV1 in 8-bit 4:2:0. Their standards fix every
decoded value, so the GPU's frames are FFmpeg's. MPEG-1, MPEG-2, MPEG-4 and JPEG video leave
decoders some freedom, and the GPU's frames then lie a few levels from FFmpeg's: such files are
decoded on the CPU, like everything that is not 8-bit 4:2:0. For AV1, FFmpeg prefers a decoder
that only runs on the CPU, so the reader asks for the one that can use the GPU.

A live source's frames arrive in CPU memory, a camera's through OpenCV, and are uploaded as
part of the frame's recorded launch. A camera is not a clean source: it may report no frame
rate, hand a frame out twice, stop delivering when it is asked for a size it does not have, or
stand still. What the live tool does about each is in [USAGE.md](USAGE.md#cameras), and its
recordings carry the moment each frame arrived, so that they play in real time.

The picture for the preview window is composed on the GPU by one kernel at the window's size,
downloaded into one of a few page-locked buffers and handed to the window's thread without a
copy; that thread is woken by it and, on Windows, draws it straight into the window.
