"""Static-shape replacements for the ops upstream uses that do not export cleanly.

Each one reproduces the PyTorch semantics exactly (up to float rounding) with plain ONNX ops.
"""
import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from matanyone_e_trt.geometry import ceil_div


def adaptive_matrix(n_in: int, n_out: int) -> torch.Tensor:
    """Row-stochastic (n_out, n_in) matrix equal to 1-D adaptive average pooling."""
    m = torch.zeros(n_out, n_in, dtype=torch.float64)
    for i in range(n_out):
        start, end = (i * n_in) // n_out, ceil_div((i + 1) * n_in, n_out)
        m[i, start:end] = 1.0 / (end - start)
    return m.float()


class AreaPool(nn.Module):
    """F.interpolate(x, size=out_hw, mode='area'), i.e. adaptive average pooling, for a fixed input size."""

    def __init__(self, in_hw: Tuple[int, int], out_hw: Tuple[int, int]):
        super().__init__()
        (H, W), (h, w) = in_hw, out_hw
        self.identity = (H, W) == (h, w)
        self.kernel = (H // h, W // w) if (H % h == 0 and W % w == 0) else None
        if not self.identity and self.kernel is None:
            # Windows of unequal size: two small constant matrices, rows then columns.
            self.register_buffer("rows", adaptive_matrix(H, h), persistent=False)
            self.register_buffer("cols", adaptive_matrix(W, w).t().contiguous(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.identity:
            return x
        if self.kernel is not None:
            return F.avg_pool2d(x, self.kernel, self.kernel)
        return torch.matmul(self.rows, torch.matmul(x, self.cols))


class CeilAvgPool(nn.Module):
    """F.avg_pool2d(x, s, s, ceil_mode=True): edge windows average only the cells that exist.

    Exporters and runtimes disagree on the divisor of clipped windows, so this pads with zeros,
    pools without ceil mode and rescales the clipped cells by a constant.

    With `reduce` the windows are averaged as a mean over two axes of the reshaped map instead
    of a pooling layer. The numbers are the same; in an engine a pooling layer stands alone
    between the layers around it, each handing its tensor over (see the note on `read` in
    `specs`), while the mean becomes part of the layers that use it.
    """

    def __init__(self, in_hw: Tuple[int, int], s: int, reduce: bool = False):
        super().__init__()
        h, w = in_hw
        self.s = s
        self.reduce = reduce
        hc, wc = ceil_div(h, s), ceil_div(w, s)
        self.pad = (0, wc * s - w, 0, hc * s - h)
        self.clipped = any(self.pad)
        if self.clipped:
            rows = torch.full((hc,), float(s))
            cols = torch.full((wc,), float(s))
            rows[-1], cols[-1] = h - (hc - 1) * s, w - (wc - 1) * s
            self.register_buffer("gain", (s * s) / (rows[:, None] * cols[None, :]), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.s == 1:
            return x
        if self.clipped:
            x = F.pad(x, self.pad)
        if self.reduce:
            n, c, h, w = x.shape
            x = x.reshape(n, c, h // self.s, self.s, w // self.s, self.s).mean(dim=(3, 5))
        else:
            x = F.avg_pool2d(x, self.s, self.s)
        return x * self.gain if self.clipped else x


def upsample_nearest(x: torch.Tensor, r: int, out_hw: Tuple[int, int]) -> torch.Tensor:
    """x.repeat_interleave(r, -2).repeat_interleave(r, -1)[..., :h, :w] for a 4-D tensor."""
    h, w = out_hw
    x = F.interpolate(x, scale_factor=r, mode="nearest")
    if x.shape[-2] != h or x.shape[-1] != w:
        x = x[..., :h, :w]
    return x


def children_table(parent_hw: Tuple[int, int], child_hw: Tuple[int, int], r: int,
                   frames: int = 1) -> Tuple[torch.Tensor, torch.Tensor]:
    """For every cell of a coarse grid, the flat indices of its r*r children on the finer grid.

    Returns (index [frames*P, r*r] int64, exists [frames*P, r*r] bool). Children that fall outside
    the finer grid (odd sizes) get index 0 and exists=False. With `frames` > 1 the grids are stacked
    frame after frame, as in the memory bank.
    """
    (hp, wp), (hc, wc) = parent_hw, child_hw
    py, px = torch.meshgrid(torch.arange(hp), torch.arange(wp), indexing="ij")
    dy, dx = torch.meshgrid(torch.arange(r), torch.arange(r), indexing="ij")
    cy = py.reshape(-1, 1) * r + dy.reshape(1, -1)
    cx = px.reshape(-1, 1) * r + dx.reshape(1, -1)
    exists = (cy < hc) & (cx < wc)
    index = torch.where(exists, cy * wc + cx, torch.zeros_like(cy))
    if frames > 1:
        offsets = (torch.arange(frames) * (hc * wc)).view(-1, 1, 1)
        index = (index.unsqueeze(0) + offsets).reshape(-1, r * r)
        index = torch.where(exists.repeat(frames, 1), index, torch.zeros_like(index))
        exists = exists.repeat(frames, 1)
    return index.long(), exists


def space_to_depth(x: torch.Tensor) -> torch.Tensor:
    """[N, C, H, W] -> [N, 4C, H/2, W/2]: the four pixels of every 2x2 block side by side along the
    channels. Pixel (py, px) of a block has its C values in channels (2 py + px) C onwards (the
    order of ONNX's SpaceToDepth)."""
    n, c, h, w = x.shape
    return x.reshape(n, c, h // 2, 2, w // 2, 2).permute(0, 3, 5, 1, 2, 4).reshape(n, 4 * c, h // 2, w // 2)


def first_frame_blocks(image: torch.Tensor, mask: torch.Tensor, norm, pad, dtype, rows: int = 128) -> torch.Tensor:
    """The mask encoder's input for a given mask: the 2x2 blocks (`space_to_depth`) of the
    normalised frame and the mask, [1, 16, H/2, W/2] in `dtype`.

    image: uint8 [1, 3, height, width]; mask: [1, 1, H, W], padded already; norm: (scale, bias)
    of `frame_normalisation`; pad: (left, right, top, bottom) zeros around the frame, which
    brings it to H x W. The result is, bit for bit,

        space_to_depth(cat([F.pad(image.float(), pad) * scale + bias, mask.float()], 1)).to(dtype)

    made a strip of rows at a time. Written out like that, the expression holds four
    full-size float32 maps at once (0.37 GB for a 3840x2160 frame), and what PyTorch has once
    taken from the GPU stays reserved for the process: this one step at the start of a clip
    would decide the most memory the whole run takes."""
    left, _, top, _ = pad
    (height, width), (H, W) = image.shape[-2:], mask.shape[-2:]
    rows += rows % 2
    out = torch.empty((1, 16, H // 2, W // 2), dtype=dtype, device=image.device)
    for y0 in range(0, H, rows):
        y1 = min(y0 + rows, H)
        strip = torch.zeros((1, 4, y1 - y0, W), dtype=torch.float32, device=image.device)
        a, b = max(y0 - top, 0), min(y1 - top, height)  # the frame's rows that lie in this strip
        if b > a:
            strip[:, :3, a + top - y0:b + top - y0, left:left + width] = image[:, :, a:b]
        strip[:, :3].mul_(norm[0]).add_(norm[1])
        strip[:, 3:] = mask[:, :, y0:y1]
        out[:, :, y0 // 2:y1 // 2] = space_to_depth(strip)
    return out


class StemConv(nn.Module):
    """A ResNet stem convolution (7x7, stride 2, padding 3) on the 2x2 blocks of its input
    (`space_to_depth`), where it is a 4x4 convolution with stride 1.

    The arithmetic is the same. With a row and a column of zeros in front the kernel is 8x8 and
    covers 4x4 whole blocks, two before the output's own block and one after it; its 64 taps per
    input channel become 16 taps for each of the block's four pixels. What changes is how the
    data lies in memory. TensorRT's FP16 convolutions read channels-last with the channels padded
    to a multiple of 8, so the image costs 8 values per pixel, 5 of them padding, and every
    output reads 7x7x8 of them. As blocks it is 16 values per four pixels and 4x4x16 per output.
    Measured at 1920x1088 on an RTX 3080, convolution with ReLU and the pooling that follows:
    0.51 -> 0.40 ms for the frame encoder (3 channels) and 0.50 -> 0.41 ms for the mask encoder (4).
    """

    def __init__(self, conv: nn.Conv2d):
        super().__init__()
        if (conv.kernel_size, conv.stride, conv.padding, conv.dilation, conv.groups) != ((7, 7), (2, 2), (3, 3), (1, 1), 1):
            raise ValueError(f"not a 7x7 stride-2 stem convolution: {conv}")
        out, c = conv.out_channels, conv.in_channels
        kernel = torch.zeros(out, c, 8, 8)
        kernel[:, :, 1:, 1:] = conv.weight.detach().float().cpu()
        self.conv = nn.Conv2d(4 * c, out, kernel_size=4, bias=conv.bias is not None)
        with torch.no_grad():
            # [out, c, block row, py, block column, px] -> [out, (py, px, c), block row, block column]
            self.conv.weight.copy_(kernel.reshape(out, c, 4, 2, 4, 2).permute(0, 3, 5, 1, 2, 4).reshape(out, 4 * c, 4, 4))
            if conv.bias is not None:
                self.conv.bias.copy_(conv.bias.detach().float().cpu())

    def forward(self, blocks: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(blocks, (2, 1, 2, 1)))


def frame_normalisation(mean, std) -> Tuple[torch.Tensor, torch.Tensor]:
    """(scale, bias), each [1, 3, 1, 1], with which `frame * scale + bias` is the usual
    (frame / 255 - mean) / std of an RGB frame with values 0..255."""
    mean = torch.as_tensor(mean, dtype=torch.float32).reshape(1, 3, 1, 1)
    std = torch.as_tensor(std, dtype=torch.float32).reshape(1, 3, 1, 1)
    return 1.0 / (255.0 * std), -mean / std


class _MatMulT(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, trans_a, trans_b):
        return (a.t() if trans_a else a) @ (b.t() if trans_b else b)

    @staticmethod
    def symbolic(g, a, b, trans_a, trans_b):
        return g.op("Gemm", a, b, transA_i=int(trans_a), transB_i=int(trans_b))


def matmul_t(a: torch.Tensor, b: torch.Tensor, trans_a: bool = False, trans_b: bool = False) -> torch.Tensor:
    """A product of two matrices, either of them transposed, exported as one node (ONNX `Gemm`).

    Written as a product and a transposition, it reaches TensorRT as two layers. When the
    precision of that part of the graph is set by hand the transposition then stays a layer of
    its own, which copies the matrix: measured at 1920x1088, 0.14 ms for the low-resolution
    affinity, and the layers around it no longer merged either.
    """
    return _MatMulT.apply(a, b, trans_a, trans_b)


def conv_forward(conv: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
    """Run a (possibly grouped-object `GConv2d`) convolution on a plain 4-D tensor."""
    return nn.Conv2d.forward(conv, x)


# Additive penalty that removes a memory row from matching. Finite and small enough for FP16,
# so that 0 * penalty never produces a NaN.
INVALID_PENALTY = 2.0e4


def memory_features(key: torch.Tensor, shrinkage: torch.Tensor) -> torch.Tensor:
    """Memory-side factor of the anisotropic-L2 similarity. key [N, CK], shrinkage [N, 1] -> [N, 2CK+2].

    similarity(n, q) = memory_features(n) . query_features(q)
                     = (-sum_c e_qc m_nc^2 + 2 sum_c m_nc k_qc e_qc - sum_c e_qc k_qc^2) * s_n / sqrt(CK)
    which is upstream's `get_similarity` written as a single matrix product. The last column flags
    rows that must never match (unused memory slots); it is 0 for real memory.
    """
    scale = shrinkage / math.sqrt(key.shape[1])
    return torch.cat([key * key * scale, key * scale, scale, torch.zeros_like(scale)], dim=1)


def query_features(key: torch.Tensor, selection: torch.Tensor) -> torch.Tensor:
    """Query-side factor. key, selection [Q, CK] -> [Q, 2CK+2]; feature maps [1, CK, h, w] work
    as well and give [1, 2CK+2, h, w]."""
    b_sq = (selection * key * key).sum(dim=1, keepdim=True)
    return torch.cat([-selection, 2 * key * selection, -b_sq, torch.full_like(b_sq, -INVALID_PENALTY)], dim=1)
