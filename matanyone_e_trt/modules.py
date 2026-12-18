"""The six static-shape networks that together replace upstream's `InferenceCore.step`.

    encode       frame                                  -> image features (depends on the frame only)
    read         features + memory bank + last-frame state -> memory readout (sparse memory propagation)
    decode       features + readout + sensory memory    -> alpha matte
    mask_encode  frame + alpha                          -> value features of the alpha matte, updated sensory memory
    memorize     value features                         -> memory-bank entry, object summaries
    deep_update  value features + sensory memory        -> sensory memory after its deep update

The last two run only on the frames that enter the memory bank (every `mem_every`-th).

They reuse upstream's layers and weights; only the glue between them is rewritten so that every
tensor has a fixed shape, a single object and no data-dependent control flow. Sub-modules whose
name starts with `fp32_` hold what the engine builder keeps in FP32 inside a mixed-precision
network (`specs.network_precision` has the whole list and the exceptions).

Tensor layouts: feature maps are [1, C, h, w]; memory tables are [locations, C], so that
gathering memory locations is a gather of rows, except those of the coarsest matching level
(`Geometry.channel_major`).
"""
import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from matanyone_e_trt import ops
from matanyone_e_trt.geometry import Geometry
from matanyone_e_trt.plugin import AlphaHead as AlphaHeadOp
from matanyone_e_trt.plugin import Blend as BlendOp
from matanyone_e_trt.plugin import ChannelGate as ChannelGateOp
from matanyone_e_trt.plugin import CoarseAffinity as CoarseAffinityOp
from matanyone_e_trt.plugin import Gates as GatesOp
from matanyone_e_trt.plugin import MemoryRows as MemoryRowsOp
from matanyone_e_trt.plugin import SummaryPool as SummaryPoolOp
from matanyone_e_trt.plugin import TokenLogits as TokenLogitsOp
from matanyone_e_trt.plugin import FrameEntry, Placement, RefineParams, SkipUp, SparseRefine, TokenMap
from matanyone_e_trt.plugin import Uncertainty as UncertaintyOp
from matanyone_e_trt.plugin import UncertaintyWeights
from matanyone_e_trt.specs import (COARSE_EXACT, DECODER_FEATURES, averaged_features, coarse_masks_from_matte,
                                   engine_dtype, network_precision, packed_exchange)


def refine_params(geo: Geometry, s_prev: int, s: int) -> RefineParams:
    """Attributes of the plugin node that refines level `s_prev` to level `s`."""
    s0 = geo.scales[0]
    (hp, wp), (hs, ws), (h0, w0) = geo.grid(s_prev), geo.grid(s), geo.grid(s0)

    def half(name: str) -> int:
        return int(engine_dtype(name, geo) == torch.float16)

    # What TensorRT's own layers of `read` hand to the op crosses in FP16 when the network has
    # the FP16 flag (see the note on `read` in `specs`), so the op reads that: the low-resolution
    # readout and queries pooled for a level below the finest. The readouts it hands on are FP16
    # too: `MaeUncertainty` and `MaeBlend` read them as that. The uncertainty map comes from
    # `MaeUncertainty` in FP32.
    crossing = int(network_precision("read", geo).fp16)
    return RefineParams(
        hp=hp, wp=wp, hs=hs, ws=ws, h0=h0, w0=w0, r=s_prev // s, rq=s0 // s_prev, frames=geo.max_mem_frames,
        ck=geo.key_dim, cv=geo.value_dim, top_k=geo.top_k, max_keep=geo.mem_keep_max, tau=geo.smp_tau,
        # At the finest level the query comes straight from `encode`.
        q_half=half("key") if s == 1 else crossing, mem_half=half(f"mem_key_lv{s}"),
        value_half=half(f"mem_value_lv{s}"), coarse_half=crossing, fine_half=crossing, uncert_half=0,
        feat0_half=half(f"mem_key0_lv{s0}"),
        # The last step returns the readout minus the previous frame's value (see `Read.forward`),
        # which arrives in the layout the engines exchange it in.
        subtract=int(s == geo.scales[-1]), last_half=half("last_msk_value"),
        last_packed=int(s == geo.scales[-1] and packed_exchange("last_msk_value", geo)),
        sel_logits=int(s == 1),  # as `encode` hands the selection over; below the finest level `read` has pooled it
        # The low-resolution pass stores its weights in FP16 (`plugin.CoarseAffinity`), and the
        # first step takes that pass's readout before the rows' factors.
        affinity_half=1, coarse_scaled=int(s_prev == s0))


def rows(x: torch.Tensor) -> torch.Tensor:
    """[1, C, h, w] -> [h*w, C]"""
    return x.squeeze(0).flatten(1).t()


def unrows(x: torch.Tensor, hw: Tuple[int, int]) -> torch.Tensor:
    """[h*w, C] -> [1, C, h, w]"""
    return x.t().reshape(1, x.shape[1], hw[0], hw[1])


# Decoder blocks whose shortcut is computed from the block's two inputs (see `UpBlock`): the two at
# the highest resolutions. Measured at 1920x1088 on an RTX 3080 without the plugin, that takes the
# decode engine from 8.8 to 8.4 ms; doing the same to the two lower-resolution blocks as well makes
# it slower again (8.5 ms).
SPLIT_SHORTCUTS: Tuple[str, ...] = ("up_2_1", "up_4_2")

# With the plugin: decoder blocks below full resolution whose input, relu(skip + upsampled g), is
# one `MaeSkipUp` kernel instead of a resize, an addition and an activation (such a block has a
# split shortcut, too).
ENTRY_KERNELS: Tuple[str, ...] = ("up_16_8", "up_8_4")


def placement(geo: Geometry) -> Placement:
    """Where the image lies in the padded frame, for the plugin's layers that read its bytes."""
    left, _, top, _ = geo.pad
    return Placement(geo.H, geo.W, geo.height, geo.width, top=top, left=left)


class Normalize(nn.Module):
    """The frame as the networks take it, in two steps: `frame` makes the uint8 RGB image
    [B, 3, height, width] floating point and pads it with zeros to a multiple of 16 (values stay
    0..255); calling the module normalises such a frame with the ImageNet statistics. Upstream
    pads the [0, 1] image before normalising in the same way."""

    def __init__(self, net, geo: Geometry):
        super().__init__()
        scale, bias = ops.frame_normalisation(geo.pixel_mean, geo.pixel_std)
        theirs = ops.frame_normalisation(net.pixel_mean.detach().cpu().flatten(), net.pixel_std.detach().cpu().flatten())
        if not (torch.allclose(scale, theirs[0], rtol=1e-6) and torch.allclose(bias, theirs[1], rtol=1e-6, atol=1e-7)):
            raise ValueError("the model's pixel mean and standard deviation differ from the geometry's "
                             f"({geo.pixel_mean}, {geo.pixel_std}); make the geometry with Geometry.from_cfg")
        self.register_buffer("scale", scale, persistent=False)
        self.register_buffer("bias", bias, persistent=False)
        self.pad = geo.pad

    def frame(self, image: torch.Tensor) -> torch.Tensor:
        x = image.float()
        return F.pad(x, self.pad) if any(self.pad) else x

    def forward(self, frame: torch.Tensor) -> torch.Tensor:
        return frame * self.scale + self.bias


class Encode(nn.Module):
    """Everything that depends on the frame alone.

    The encoder's first convolution runs on the 2x2 blocks of the normalised frame
    (`ops.StemConv`). With the plugin one kernel makes them from the frame's bytes, in the
    convolution's own layout (`plugin.FrameEntry`); with stock layers that is a cast, the
    normalisation, a regrouping and a change of layout, each of which writes the frame out again.
    """
    input_names = ["image"]

    def __init__(self, net, geo: Geometry):
        super().__init__()
        self.plugin = geo.plugin
        self.normalize = norm = Normalize(net, geo)
        self.pixel_encoder = net.pixel_encoder
        self.stem = ops.StemConv(net.pixel_encoder.conv1)
        if geo.plugin:
            self.entry = FrameEntry(placement(geo), (norm.scale, norm.bias), network_precision("encode", geo).fp16)
        self.frame_features = FrameFeatures(net.pix_feat_proj, net.temp_sparity, _fusion_parts(net.pixel_fuser.fuser)[0],
                                            _fusion_parts(net.mask_encoder.fuser)[0], geo)
        # Upstream's KeyProjection: a 1x1 convolution of the encoder's output (its own, not
        # `pix_feat`), then three 3x3 convolutions of the result, for the key, the selection
        # (before its sigmoid) and the shrinkage (before "squared, plus one"). The three are
        # one convolution here, and what follows them is
        # left to whoever reads the result (`specs.BLOCKS`): the sigmoid to `read`, whose kernels
        # take it as they load the selection, and the square to `memorize`, which is the only
        # reader of the shrinkage and runs on every fifth frame. Layer times at 1920x1080 on an
        # RTX 3080: three convolutions and three copies into the outputs' layout 0.12 ms, one of
        # each 0.09 ms (the convolution for the shrinkage's single channel cost as much as one
        # for the key's 64).
        self.key_feat = net.key_proj.pix_feat_proj
        self.key_block = _merged_conv([net.key_proj.key_proj, net.key_proj.e_proj, net.key_proj.d_proj])
        # The decoder's 1x1 projections of the skip features only depend on the frame, so they
        # run here; this also halves the size of the tensors handed to the decoder. The
        # half-resolution features (`stem`, the first layer's output) go over as they are: their
        # projection keeps the channel count, and in the decoder it merges with the layers that
        # use it (see `UpBlock`). The decoder's full-resolution layers read the frame itself:
        # with the plugin its bytes, like the kernel here; otherwise the floating-point frame
        # that this network has made anyway (`frame`), so that it is converted once.
        self.skip8, self.skip4 = list(net.mask_decoder.decoder_feat_proc.transforms)[:2]
        self.output_names = ["pix_decode", "pix_mask", "uncert_block", "key_block", "f8", "f4", "stem"]
        if not geo.plugin:
            self.output_names.append("frame")

    def forward(self, image):
        if self.plugin:
            blocks = self.entry(image)
        else:
            frame = self.normalize.frame(image)
            blocks = ops.space_to_depth(self.normalize(frame))
        enc = self.pixel_encoder  # upstream's PixelEncoder.forward from here on
        f2 = enc.relu(enc.bn1(self.stem(blocks)))
        f4 = enc.res2(enc.maxpool(f2))
        f8 = enc.layer2(f4)
        f16 = enc.layer3(f8)
        out = (*self.frame_features(f16), self.key_block(self.key_feat(f16)), self.skip8(f8), self.skip4(f4), f2)
        return out if self.plugin else out + (frame,)


def uncertainty_first_layer(uncert_pred, geo: Geometry):
    """The first layer of upstream's UncertPred (1x1 convolution + batch norm), split by input.

    Upstream concatenates [last frame's features, this frame's features, last mask, value
    difference] and applies one 1x1 convolution. That is a sum of four 1x1 convolutions, one per
    input, plus the batch norm's constant. Returns the four weight matrices [uncert_dim, C] (batch
    norm scale folded in) and the constant [uncert_dim].
    """
    conv, bn = uncert_pred.conv1x1_v2, uncert_pred.bn1
    C, CV, U = geo.value_dim, geo.value_dim, geo.uncert_dim
    if tuple(conv.weight.shape) != (U, 2 * C + 1 + CV, 1, 1) or conv.bias is not None:
        raise RuntimeError(f"unexpected uncertainty head: first layer {tuple(conv.weight.shape)}")
    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    weight = (conv.weight[:, :, 0, 0] * scale[:, None]).detach()
    shift = (bn.bias - bn.running_mean * scale).detach()
    last, cur, mask, diff = torch.split(weight, [C, C, 1, CV], dim=1)
    return last, cur, mask, diff, shift


def uncertainty_weights(uncert_pred, geo: Geometry) -> UncertaintyWeights:
    """The numbers of upstream's UncertPred as the plugin's `MaeUncertainty` takes them: the
    first layer's rows for the value and the previous matte and its constant (the two terms
    that depend on a frame's features come from `FrameFeatures`), and the two 3x3 convolutions
    with the batch norm between them folded into the first."""
    _, _, mask, diff, shift = uncertainty_first_layer(uncert_pred, geo)
    conv, bn, out = uncert_pred.conv3x3, uncert_pred.bn2, uncert_pred.conv3x3_out
    plain = all((c.kernel_size, c.stride, c.padding, c.dilation, c.groups) == ((3, 3), (1, 1), (1, 1), (1, 1), 1)
                for c in (conv, out))
    if (not plain or conv.bias is not None or conv.in_channels != geo.uncert_dim
            or (out.in_channels, out.out_channels) != (conv.out_channels, 1)):
        raise RuntimeError(f"unexpected uncertainty head: {conv}, {out}")
    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    w2 = (conv.weight * scale[:, None, None, None]).detach()
    b2 = (bn.bias - bn.running_mean * scale).detach()
    b3 = out.bias.detach().reshape(()) if out.bias is not None else w2.new_zeros(())
    return UncertaintyWeights(diff, shift, mask[:, 0], w2, b2, out.weight.detach()[0], b3)


def _conv1x1(weight: torch.Tensor, bias: Optional[torch.Tensor] = None) -> nn.Conv2d:
    conv = nn.Conv2d(weight.shape[1], weight.shape[0], kernel_size=1, bias=bias is not None)
    conv.weight.data.copy_(weight[:, :, None, None])
    if bias is not None:
        conv.bias.data.copy_(bias)
    return conv


def _plain1x1(conv: nn.Conv2d, what: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """Matrix and constant of a 1x1 convolution, in double precision."""
    if (conv.kernel_size, conv.stride, conv.padding, conv.dilation, conv.groups) != ((1, 1), (1, 1), (0, 0), (1, 1), 1):
        raise RuntimeError(f"unexpected {what}: {conv}")
    weight = conv.weight.detach()[:, :, 0, 0].double()
    return weight, conv.bias.detach().double() if conv.bias is not None else weight.new_zeros(weight.shape[0])


def _merged_conv(convs: Sequence[nn.Conv2d]) -> nn.Conv2d:
    """One convolution for several of the same input and shape: its output channels are theirs,
    one convolution after the other."""
    first = convs[0]
    shape = lambda c: (c.in_channels, c.kernel_size, c.stride, c.padding, c.dilation, c.groups, c.bias is not None)
    if any(shape(c) != (first.in_channels, first.kernel_size, (1, 1), first.padding, (1, 1), 1, True) for c in convs):
        raise RuntimeError(f"convolutions that cannot be merged: {list(convs)}")
    merged = nn.Conv2d(first.in_channels, sum(c.out_channels for c in convs), first.kernel_size, padding=first.padding)
    merged.weight.data.copy_(torch.cat([c.weight.detach() for c in convs]))
    merged.bias.data.copy_(torch.cat([c.bias.detach() for c in convs]))
    return merged


class FrameFeatures(nn.Module):
    """Upstream's `pix_feat` (a 1x1 projection of the encoder's output, `pix_feat_proj`) and
    everything the model computes from it with a 1x1 convolution; nothing else reads it:

      * `pix_decode` and `pix_mask`, the frame's term in the two feature fusers: the decoder's
        (`PixelFuser`) and the mask encoder's (`FeatureFuser`). Each fuser adds a projection of
        `pix_feat` to projections of its other inputs. Computed there, the projection is a layer
        that reads and writes a feature map, on an input that arrives from another engine;
        computed here, the fuser only has a sum left, which merges into the convolution next
        to it. Measured at 1920x1080 on an RTX 3080: in the two networks a convolution and a
        copy that rearranged its input, 0.05 ms each; here two convolutions of 0.02 ms.
      * `uncert_block` (see `specs.BLOCKS`), the two terms of the uncertainty head's first layer
        that depend on one frame's features: `uncert_cur` (this frame's term) and `uncert_next`
        (the term this frame contributes when it is the previous one). `read` then takes two
        maps of `uncert_dim` channels instead of two feature maps four times as wide, and pools
        their sum once for the low-resolution pass (average pooling and a 1x1 convolution
        commute). Measured at 1920x1088 on an RTX 3080: `read` 2.11 -> 1.99 ms, `encode` +0.04 ms.

    They are three convolutions, because they leave the engine in different layouts
    (`specs.PACKED_EXCHANGE`), and they read `pix_feat` rather than the encoder's output with the
    projection multiplied in: that map has four times the channels, and reading it three times
    costs more than the projection's layer and three readings of `pix_feat` (0.14 ms against
    0.10 ms of layer time at 1920x1080).
    """

    def __init__(self, pix_feat_proj: nn.Conv2d, uncert_pred, decode_x: nn.Conv2d, mask_x: nn.Conv2d, geo: Geometry):
        super().__init__()
        if pix_feat_proj.out_channels != geo.value_dim:
            raise RuntimeError(f"unexpected pix_feat_proj: {pix_feat_proj}")
        self.proj = pix_feat_proj
        last, cur, _, _, _ = uncertainty_first_layer(uncert_pred, geo)
        self.terms = _conv1x1(torch.cat([cur, last]).float())
        for name, conv in (("decode", decode_x), ("mask", mask_x)):
            weight, constant = _plain1x1(conv, f"projection of the frame's features in the {name} fuser")
            setattr(self, name, _conv1x1(weight.float(), constant.float()))

    def forward(self, f16):
        pix_feat = self.proj(f16)
        return self.decode(pix_feat), self.mask(pix_feat), self.terms(pix_feat)


class UncertaintyHead(nn.Module):
    """Upstream's UncertPred + sigmoid, on the terms of its first layer.

    `frame_terms`: the sum of the two per-frame terms (see `FrameFeatures`), at this level's
    resolution; `last_mask`: the previous matte, area-pooled to it; `value_diff`: readout minus
    the previous frame's value.
    """

    def __init__(self, uncert_pred, geo: Geometry):
        super().__init__()
        _, _, mask, diff, shift = uncertainty_first_layer(uncert_pred, geo)
        self.diff = _conv1x1(diff, shift)
        self.register_buffer("mask_weight", mask.reshape(1, -1, 1, 1).clone(), persistent=False)
        self.conv3x3, self.bn2 = uncert_pred.conv3x3, uncert_pred.bn2
        self.conv3x3_out = uncert_pred.conv3x3_out

    def forward(self, frame_terms, last_mask, value_diff):
        x = F.relu(self.diff(value_diff) + (frame_terms + last_mask * self.mask_weight))
        x = F.relu(self.bn2(self.conv3x3(x)))
        return torch.sigmoid(self.conv3x3_out(x))


class CoarseReadout(nn.Module):
    """The low-resolution readout: every query's affinity-weighted average of the memory values.
    value [CV, memory locations], affinity [queries, memory locations] -> [CV, queries].

    A module of its own so that the engine builder can address it by name: it runs in FP16, on
    the FP16 values of the memory bank (see `specs.network_precision`). Both matrices have the
    memory locations along their rows, which is how an FP16 matrix product reads them.

    With the plugin the second matrix holds the affinity's rows before their factors
    (`plugin.CoarseAffinity`), and so does the result: every query's column is still to be
    multiplied by its factor."""

    def forward(self, value: torch.Tensor, affinity: torch.Tensor) -> torch.Tensor:
        return ops.matmul_t(value, affinity, trans_b=True)


class Read(nn.Module):
    """Memory readout: upstream's `MemoryManager.read` up to (and including) the uncertainty blend.

    With sparse memory propagation, the coarse-to-fine steps are data dependent upstream (how many
    cells get refined, which memory locations survive pruning). Two static formulations:

    Plugin (`geo.plugin`): the low-resolution pass is one `MaeCoarseAffinity` node, which takes
    the frame's key and selection and the coarsest memory table (keys, not features) as they are
    stored and returns the affinity as FP16 weights and a factor per query cell; the readout of
    that pass is TensorRT's FP16 matrix product of the weights with the memory values, which
    still lacks the factors. Every level's uncertainty map is one `MaeUncertainty` node and every
    coarse-to-fine step one `MaeSparseRefine` node, which does exactly what upstream does, on
    however many cells are selected. The nodes of the coarsest level take the readout as the
    product left it and apply the factors themselves, in FP32. The last step returns the readout
    minus the previous frame's value, and the final blend of the two is one `MaeBlend` node: both
    read that value in the FP16 it is stored in, so this network never converts it. The queries
    of the levels in between are pooled as part of the layers that use them (`ops.CeilAvgPool`).
    That leaves the matrix product as the only layer of TensorRT's own at two levels.

    Plain ONNX:
      * query pruning  - a top-k over the uncertainty map picks a fixed number of coarse cells;
                         cells below the threshold are computed but written to a scratch row;
      * memory pruning - a top-k over the coarse-affinity scores with a rank cut-off (`mem_keep`,
                         which depends on how many frames the memory bank holds);
      * unused memory slots hold rows flagged as invalid, which can never be matched.
    """

    def __init__(self, net, geo: Geometry):
        super().__init__()
        self.geo = geo
        scales, hw = geo.scales, (geo.h, geo.w)
        if geo.use_plugin:
            half = lambda name: engine_dtype(name, geo) == torch.float16
            last = refine_params(geo, *scales[-2:])
            self.blend = BlendOp(geo.value_dim, hw, half("last_msk_value"), half("visual"),
                                 delta_half=bool(last.fine_half), weight_half=False,
                                 base_packed=packed_exchange("last_msk_value", geo),
                                 out_packed=packed_exchange("visual", geo))
            s0 = scales[0]
            self.coarse_match = CoarseAffinityOp(hw, s0, geo.max_mem_frames, geo.key_dim, geo.mem_rows(s0),
                                                 exact=COARSE_EXACT, q_half=half("key"), sel_logits=True)
            # The uncertainty head, one node per level. The coarsest takes the readout before its
            # factors; every level but the finest subtracts the previous frame's value itself
            # (at the finest the last refinement step has done that).
            head = uncertainty_weights(net.temp_sparity, geo)
            self.uncertainty_ops = nn.ModuleDict({str(s): UncertaintyOp(head, hw, s, scaled=s == s0, subtract=s != 1)
                                                  for s in scales})
        else:
            self.uncertainty = UncertaintyHead(net.temp_sparity, geo)
        self.input_names = ["key", "selection_logits", "uncert_cur", "last_uncert", "last_msk_value", "last_mask16"]
        self.input_names += [f"last_mask_lv{s}" for s in geo.coarse_scales]
        self.input_names += [f"last_msk_value_lv{s}" for s in geo.coarse_scales]
        self.input_names += [f"mem_{name}" for name in geo.memory_tables()]
        self.output_names = ["visual"]
        if geo.use_smp:
            self.input_names.append("mem_keep")
            self.output_names.append("refine_count")
            self.pools = nn.ModuleDict({str(s): ops.CeilAvgPool(hw, s, reduce=geo.plugin) for s in geo.coarse_scales})
            T, s0 = geo.max_mem_frames, scales[0]
            self.coarse_readout = CoarseReadout()
            if not geo.plugin:
                self.coarse_affinity = nn.Softmax(dim=1)
                self.feat_dim = 2 * geo.key_dim + 2  # of the matching features (see `ops.query_features`)
            steps = list(zip(scales, scales[1:]))
            if geo.plugin:
                self.refine_ops = nn.ModuleDict({str(s): SparseRefine(refine_params(geo, s_prev, s))
                                                 for s_prev, s in steps})
                steps = []
            else:
                self.register_buffer("rank", torch.arange(geo.mem_keep_max, dtype=torch.int32), persistent=False)
            for s_prev, s in steps:  # constant index tables of the plain-ONNX formulation
                q_idx, q_ok = ops.children_table(geo.grid(s_prev), geo.grid(s), s_prev // s)
                self.register_buffer(f"q_idx_{s}", q_idx, persistent=False)
                self.register_buffer(f"q_ok_{s}", q_ok, persistent=False)
                # Memory children: the null locations of the coarse table are parents without children.
                m_idx, m_ok = ops.children_table(geo.grid(s0), geo.grid(s), s0 // s, frames=T)
                null = torch.zeros(geo.mem_rows(s0) - m_idx.shape[0], m_idx.shape[1], dtype=m_idx.dtype)
                self.register_buffer(f"m_idx_{s}", torch.cat([m_idx, null]), persistent=False)
                self.register_buffer(f"m_ok_{s}", torch.cat([m_ok, null.bool()]), persistent=False)

    def _pool(self, x, s):
        return x if s == 1 else self.pools[str(s)](x)

    def _frame_terms(self, uncert_cur, last_uncert, s):
        """The sum of the two per-frame terms of the uncertainty head's first layer, on the grid
        of level `s` (with the plugin its `MaeUncertainty` nodes pool them themselves)."""
        return self._pool(uncert_cur + last_uncert, s)

    def _refine(self, uncert, readout, key, selection, affinity0, mem_feat0, mem_feat, mem_value, mem_keep,
                s_prev: int, s: int):
        """One coarse-to-fine step: re-match the children of uncertain cells against the pruned memory."""
        geo = self.geo
        s0, tau = geo.scales[0], geo.smp_tau
        n_fine = geo.cells(s)
        null_row = geo.max_mem_frames * n_fine  # last row of this level's memory tables

        # ---- query pruning ----------------------------------------------------------------
        top_u, cells = torch.topk(uncert.flatten(), geo.refine_k(s_prev))
        q_ok = ((top_u > tau).unsqueeze(1) & getattr(self, f"q_ok_{s}")[cells]).flatten()
        q_idx = getattr(self, f"q_idx_{s}")[cells].flatten()
        q_feat = ops.query_features(rows(self._pool(key, s))[q_idx], rows(self._pool(selection, s))[q_idx])

        # ---- memory pruning ---------------------------------------------------------------
        # Score every coarse memory location by its largest affinity to a refined coarse query cell.
        selected = (uncert > tau).float()
        if s_prev != s0:
            r = s0 // s_prev
            gh, gw = geo.grid(s_prev)
            selected = F.max_pool2d(F.pad(selected, (0, -gw % r, 0, -gh % r)), r, r)
        score = (affinity0 * selected.reshape(-1, 1)).amax(dim=0) - mem_feat0[-1]
        kept = torch.topk(score, geo.mem_keep_max).indices
        m_ok = (self.rank < mem_keep).unsqueeze(1) & getattr(self, f"m_ok_{s}")[kept]
        m_idx = torch.where(m_ok, getattr(self, f"m_idx_{s}")[kept],
                            torch.full_like(kept, null_row).unsqueeze(1)).flatten()

        # ---- matching: top-k softmax over the pruned memory -------------------------------
        similarity = q_feat @ mem_feat[m_idx].t()  # [Q, M]
        top_sim, top_idx = torch.topk(similarity, geo.top_k, dim=1)
        weights = torch.softmax(top_sim, dim=1)
        refined = (weights.unsqueeze(-1) * mem_value[m_idx[top_idx]]).sum(dim=1)  # [Q, CV]

        # ---- write the refined rows back; rejected queries land in a scratch row ----------
        table = torch.cat([rows(readout), torch.zeros_like(refined[:1])], dim=0)
        table[torch.where(q_ok, q_idx, torch.full_like(q_idx, n_fine))] = refined
        return unrows(table[:n_fine], geo.grid(s))

    def forward(self, key, selection_logits, uncert_cur, last_uncert, last_msk_value, last_mask16, *rest):
        geo = self.geo
        rest = list(rest)
        # The selection arrives before its sigmoid (see `Encode`). The plugin's layers that read
        # the frame's own map apply it as they load it; what TensorRT's layers read (all of it
        # without the plugin, the pooled maps of the middle levels with it) is one layer here.
        if not geo.use_plugin or len(geo.scales) > 2:
            selection = torch.sigmoid(selection_logits)
        coarse_masks = {s: rest.pop(0) for s in geo.coarse_scales}
        coarse_last = {s: rest.pop(0) for s in geo.coarse_scales}  # last_msk_value, pooled by `mask_encode`
        memory = {s: (rest.pop(0), rest.pop(0)) for s in geo.scales}

        if not geo.use_smp:
            # Dense matching (MatAnyone 2): top-k softmax over the whole memory bank.
            mem_feat, mem_value = memory[1]
            similarity = ops.query_features(rows(key), rows(selection)) @ mem_feat.t()
            top_sim, top_idx = torch.topk(similarity, geo.top_k, dim=1)
            readout = (torch.softmax(top_sim, dim=1).unsqueeze(-1) * mem_value[top_idx]).sum(dim=1)
            readout = unrows(readout, (geo.h, geo.w))
            counts = None
        else:
            mem_keep = rest.pop(0)
            s0 = geo.scales[0]
            # Low-resolution pass: dense matching with a plain softmax on the coarsest grid, whose
            # tables are stored [channels, memory locations] (`Geometry.channel_major`).
            # The query features are channel-major too, so nothing here needs a transposition.
            table0, mem_value0 = memory[s0]
            if geo.plugin:
                # A row of the affinity is its row of weights times its factor, so the readout is
                # the product of the weights with the values, a column per query, times the
                # factors. The two layers that read it multiply by them, in FP32, and take it as
                # the product leaves it: [channels, cells].
                affinity0, factors0 = self.coarse_match(key, selection_logits, table0)
                readout = self.coarse_readout(mem_value0, affinity0)
            else:
                mem_feat0 = table0
                q_feat0 = ops.query_features(self._pool(key, s0), self._pool(selection, s0)).reshape(self.feat_dim, -1)
                affinity0 = self.coarse_affinity(ops.matmul_t(q_feat0, mem_feat0, trans_a=True))  # [queries, locations]
                readout = self.coarse_readout(mem_value0, affinity0).reshape(1, -1, *geo.grid(s0))
            counts = []
            for s_prev, s in zip(geo.scales, geo.scales[1:]):
                if geo.plugin:  # the op reads the flags of the coarsest table, and counts the cells it refines
                    uncert = self.uncertainty_ops[str(s_prev)](readout, uncert_cur, last_uncert, coarse_masks[s_prev],
                                                               factors=factors0 if s_prev == s0 else None,
                                                               last=coarse_last[s_prev])
                    last = (last_msk_value,) if s == geo.scales[-1] else ()
                    q_sel = selection_logits if s == 1 else self._pool(selection, s)
                    readout, count = self.refine_ops[str(s)](uncert, readout, self._pool(key, s),
                                                             q_sel, affinity0, factors0, table0,
                                                             *memory[s], mem_keep, *last)
                    counts.append(count)
                else:
                    uncert = self.uncertainty(self._frame_terms(uncert_cur, last_uncert, s_prev), coarse_masks[s_prev],
                                              readout - coarse_last[s_prev])
                    counts.append((uncert > geo.smp_tau).float().sum().reshape(1))
                    readout = ops.upsample_nearest(readout, s_prev // s, geo.grid(s))
                    readout = self._refine(uncert, readout, key, selection, affinity0, mem_feat0, *memory[s],
                                           mem_keep, s_prev, s)

        # Upstream: visual = readout * uncert + last * (1 - uncert), with uncert computed from
        # readout - last. Here: last + (readout - last) * uncert.
        if geo.use_plugin:
            change = readout  # the last refinement step has subtracted the previous value
            uncert = self.uncertainty_ops["1"](change, uncert_cur, last_uncert, last_mask16)
            visual = self.blend(last_msk_value, change, uncert)
        else:
            change = readout - last_msk_value
            uncert = self.uncertainty(self._frame_terms(uncert_cur, last_uncert, 1), last_mask16, change)
            visual = last_msk_value + change * uncert
        if counts is None:
            return visual
        return visual, counts[0] if len(counts) == 1 else torch.cat(counts)


class FusionBlocks(nn.Module):
    """The two residual blocks with channel attention that end upstream's `GroupFeatureFusionBlock`,
    on a plain [1, C, h, w] map.

    With `kernel` = whether the engine keeps the maps in FP16, everything after a block's two
    convolutions is the plugin's `MaeChannelGate` layer (see plugin/src/channel_gate_kernels.h
    for what that saves), and the first block's layer also hands over its result after the ReLU
    that the second block starts with. `tokens` then asks for the result as tokens, [1, h*w, C],
    which is what an object transformer behind it reads."""

    def __init__(self, fusion, hw: Tuple[int, int], kernel: Optional[bool] = None, tokens: bool = False):
        super().__init__()
        self.block1, self.block2 = fusion.block1, fusion.block2
        if kernel is not None:
            if not (self.block1.residual and self.block2.residual):
                raise ValueError("only residual channel-attention blocks are supported")
            channels = self.block1.conv2.out_channels
            self.gate1 = ChannelGateOp(self.block1.conv, channels, hw, kernel, relu=True)
            self.gate2 = ChannelGateOp(self.block2.conv, self.block2.conv2.out_channels, hw, kernel, out_tokens=tokens)
        elif tokens:
            raise ValueError("tokens are an option of the plugin's layer")

    def forward(self, g: torch.Tensor) -> torch.Tensor:
        b1, b2 = self.block1, self.block2
        if not hasattr(self, "gate1"):
            return b2(b1(g))
        y = b1.conv2(F.relu(b1.conv1(F.relu(g))))
        g, g_relu = self.gate1(y, b1.downsample(g))
        y = b2.conv2(F.relu(b2.conv1(g_relu)))
        return self.gate2(y, b2.downsample(g))


def _fusion_parts(fusion):
    """The two 1x1 convolutions whose sum enters upstream's `GroupFeatureFusionBlock`: the one
    of the frame's features (which runs in the encoder, see `FrameFeatures`) and the other."""
    distributor = fusion.distributor
    if distributor.method != "add" or distributor.x_transform is None or distributor.g_transform is None:
        raise ValueError("expected a feature fusion block that adds its two projected inputs")
    return distributor.x_transform, distributor.g_transform


class FeatureFuser(nn.Module):
    """Upstream's `GroupFeatureFusionBlock` for one object, on plain [1, C, h, w] maps: without
    the object dimension there are no reshapes between its layers, so TensorRT merges the
    addition into one of the two convolutions in front of it instead of running it as a layer
    of its own on copies of both. `kernel` as for `FusionBlocks`."""

    def __init__(self, fusion, hw: Tuple[int, int], kernel: Optional[bool] = None):
        super().__init__()
        _, self.g_transform = _fusion_parts(fusion)
        self.blocks = FusionBlocks(fusion, hw, kernel)

    def forward(self, pix_term: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        """`pix_term`: the projected features of the frame, from the encoder (`FrameFeatures`)."""
        return self.blocks(ops.conv_forward(self.g_transform, g) + pix_term)


class PixelFuser(nn.Module):
    """Upstream's `PixelFeatureFuser` for one object: fuses the frame's features, the memory
    readout, the sensory memory and the last mask.

    Upstream computes

        g = x_transform(pix_feat) + g_transform(visual + sensory_compress(cat([sensory, mask])))

    with three 1x1 convolutions. A 1x1 convolution is a matrix applied to every pixel, so the
    same `g` is a sum of four of them, one per input, with `g_transform` multiplied into the
    weights for the sensory memory and the mask:

        g = X pix_feat + G visual + (G S) sensory + (G m) mask + biases.

    Nothing is concatenated or added as a layer of its own that way (TensorRT merges each
    addition into a convolution), and every input is read in the layout it arrives in: the
    engine has 0.13 ms less to do at 1920x1088 on an RTX 3080. The first of the four terms
    only depends on the frame and comes from the encoder (`pix_term`, see `FrameFeatures`).

    `kernel` and `tokens` as for `FusionBlocks`."""

    def __init__(self, fuser, hw: Tuple[int, int], kernel: Optional[bool] = None, tokens: bool = False):
        super().__init__()
        if not fuser.single_object:
            raise ValueError("only the single-object model (the released one) is supported")
        _, g_transform = _fusion_parts(fuser.fuser)
        compress = fuser.sensory_compress
        g_w, g_b = g_transform.weight.detach().double().cpu()[:, :, 0, 0], g_transform.bias.detach().double().cpu()
        s_w, s_b = compress.weight.detach().double().cpu()[:, :, 0, 0], compress.bias.detach().double().cpu()
        sensory_dim = s_w.shape[1] - 1  # the last input channel of `sensory_compress` is the mask
        self.visual_conv = nn.Conv2d(g_w.shape[1], g_w.shape[0], kernel_size=1, bias=False)
        self.sensory_conv = nn.Conv2d(sensory_dim, g_w.shape[0], kernel_size=1, bias=False)
        self.mask_conv = nn.Conv2d(1, g_w.shape[0], kernel_size=1)
        with torch.no_grad():
            self.visual_conv.weight.copy_(g_w[:, :, None, None].float())
            self.sensory_conv.weight.copy_((g_w @ s_w[:, :sensory_dim])[:, :, None, None].float())
            self.mask_conv.weight.copy_((g_w @ s_w[:, sensory_dim:])[:, :, None, None].float())
            self.mask_conv.bias.copy_((g_w @ s_b + g_b).float())
        self.blocks = FusionBlocks(fuser.fuser, hw, kernel, tokens)

    def forward(self, pix_term, visual, sensory, last_mask16):
        g = self.mask_conv(last_mask16) + pix_term
        g = self.sensory_conv(sensory) + g
        return self.blocks(self.visual_conv(visual) + g)


class TokenLinear(nn.Module):
    """A 1x1 convolution applied to tokens [1, h*w, C] instead of a map: its weights as a matrix."""

    def __init__(self, conv: nn.Conv2d):
        super().__init__()
        if conv.kernel_size != (1, 1) or conv.groups != 1 or conv.stride != (1, 1):
            raise ValueError("expected a plain 1x1 convolution")
        self.conv = conv

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return F.linear(tokens, self.conv.weight.flatten(1), self.conv.bias)


class ConstantPositionalEncoding(nn.Module):
    """Upstream recomputes the sine encoding on every call; it only depends on the feature size."""

    def __init__(self, pe: torch.Tensor):
        super().__init__()
        self.register_buffer("pe", pe.detach().clone(), persistent=False)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.pe


def patch_object_transformer(transformer, geo: Geometry) -> None:
    """Make the query transformer traceable. Results are unchanged for a single object."""
    if not isinstance(transformer.spatial_pe, ConstantPositionalEncoding):
        device = transformer.query_init.weight.device
        dummy = torch.zeros(1, geo.embed_dim, geo.h, geo.w, device=device)
        transformer.spatial_pe = ConstantPositionalEncoding(transformer.spatial_pe(dummy))
    num_heads, half, hw = transformer.num_heads, transformer.num_queries // 2, geo.h * geo.w

    def _get_aux_mask(logits, selector=None, seg_pass=False):
        # Upstream compares log-odds of (1 - p, p); for one object that is `logit >= 0`.
        # A query that would be masked everywhere attends everywhere instead (as upstream).
        foreground = (logits >= 0).flatten(start_dim=2)  # [B, 1, HW]
        # "any" and "all" as max and min, which are exact in any precision (a count of thousands
        # of cells is not in FP16).
        value = foreground.float()
        some = value.amax(dim=-1, keepdim=True) > 0.5
        every = value.amin(dim=-1, keepdim=True) > 0.5
        fg_queries = (~foreground) & some  # first half of the queries read the foreground
        bg_queries = foreground & ~every  # second half reads the background
        mask = torch.cat([fg_queries.expand(-1, half, -1), bg_queries.expand(-1, half, -1)], dim=1)
        return mask.unsqueeze(1).expand(-1, num_heads, -1, -1).flatten(0, 1)

    transformer._get_aux_mask = _get_aux_mask


class ObjectTransformer(nn.Module):
    """Upstream's `QueryTransformer.forward` for one object, with the same layers in the same
    order, taking the object summaries already averaged.

    Upstream hands the transformer running sums over all memory frames together with the running
    sum of their weights, and divides here. The sums grow with the length of the video; in a
    mixed-precision engine they would leave the range of FP16 after a few hundred frames (the
    matte then degrades and finally turns into a constant). So the division is done where the
    sums are made, in `memorize`, in FP32, and what arrives here is bounded.

    With `kernel` = whether the engine keeps the feature maps in FP16, the pixel features stay
    tokens, [1, h*w, C], from the fuser in front to the last block (`_forward_tokens`). Upstream
    keeps them as a map and turns that into tokens for every attention layer and back for every
    convolution; in an engine each turn is a rearranging copy of the map, since TensorRT's
    convolutions keep it channel-last and its attention layers read it channel-first. Tokens,
    however, are the channel-last layout in memory. So here the 1x1 convolutions are applied to
    the tokens as matrices, and the 3x3 convolutions of each block's feed-forward part get their
    input from a `MaeTokenMap` layer (the ReLU in front of them, which was a pass over the map
    anyway) and hand their result back as tokens through the block's `MaeChannelGate` layer.
    That layer also makes the mask prediction that follows the block, which needs FP32 sums of
    the tokens it has just computed (see plugin/src/channel_gate_kernels.h); the prediction in
    front of the first block is a `MaeTokenLogits` layer, for the same reason.
    """

    def __init__(self, transformer, geo: Geometry, kernel: Optional[bool] = None):
        super().__init__()
        patch_object_transformer(transformer, geo)
        self.transformer = transformer
        self.tokens = kernel is not None
        if self.tokens:
            t, hw, last = transformer, (geo.h, geo.w), len(transformer.blocks) - 1
            self.init_proj, self.emb_proj = TokenLinear(t.pixel_init_proj), TokenLinear(t.pixel_emb_proj)
            # The prediction in front of the first block; the later ones come from the gates.
            self.first_pred = TokenLogitsOp(t.mask_pred[0][1], geo.h * geo.w, kernel)
            self.to_map, self.gates = nn.ModuleList(), nn.ModuleList()
            for i, block in enumerate(t.blocks):
                ffn = block.pixel_ffn.conv
                if not (ffn.residual and isinstance(ffn.downsample, nn.Identity)):
                    raise ValueError("expected the transformer's feed-forward blocks to keep their width")
                channels = ffn.conv2.out_channels
                self.to_map.append(TokenMap(channels, hw, kernel, relu=True))
                self.gates.append(ChannelGateOp(ffn.conv, channels, hw, kernel, r_tokens=True, out_tokens=i < last,
                                                pred=t.mask_pred[i + 1][1] if i < last else None))

    def forward(self, pixel: torch.Tensor, obj_values: torch.Tensor) -> torch.Tensor:
        """pixel [1, C, h, w] (as tokens [1, h*w, C] with the plugin), obj_values [1, Q, C];
        returns the refined features [1, C, h, w]."""
        if self.tokens:
            return self._forward_tokens(pixel, obj_values)
        t = self.transformer
        pixel = pixel.unsqueeze(1)  # upstream's layers take [B, objects, C, h, w]
        query = t.query_init.weight.unsqueeze(0) + t.summary_to_query_init(obj_values)
        query_emb = t.query_emb.weight.unsqueeze(0) + t.summary_to_query_emb(obj_values)
        pixel_emb = t.pixel_emb_proj(pixel).flatten(3, 4).flatten(0, 1).transpose(1, 2)
        pixel_pe = t.spatial_pe(pixel.flatten(0, 1)).flatten(1, 2) + pixel_emb
        pixel = t.pixel_init_proj(pixel)
        attn_mask = t._get_aux_mask(t.mask_pred[0](pixel).squeeze(2))
        last = len(t.blocks) - 1
        for i, block in enumerate(t.blocks):
            query, pixel, _, _ = block(query, pixel, query_emb, pixel_pe, attn_mask)
            if i < last:  # (upstream also predicts a mask after the last block, which nothing uses)
                attn_mask = t._get_aux_mask(t.mask_pred[i + 1](pixel).squeeze(2))
        return pixel[:, 0]

    def _forward_tokens(self, tokens: torch.Tensor, obj_values: torch.Tensor) -> torch.Tensor:
        t = self.transformer
        query = t.query_init.weight.unsqueeze(0) + t.summary_to_query_init(obj_values)
        query_emb = t.query_emb.weight.unsqueeze(0) + t.summary_to_query_emb(obj_values)
        pixel_pe = t.spatial_pe(tokens).flatten(1, 2) + self.emb_proj(tokens)
        tokens = self.init_proj(tokens)
        attn_mask = t._get_aux_mask(self.first_pred(tokens))  # logits [1, 1, h*w]
        last = len(t.blocks) - 1
        for i, block in enumerate(t.blocks):
            # upstream's `QueryTransformerBlock.forward` ...
            query, _ = block.read_from_pixel(query, tokens, query_emb, pixel_pe, attn_mask=attn_mask)
            query = block.ffn(block.self_attn(query, query_emb))
            tokens, _ = block.read_from_query(tokens, query, pixel_pe, query_emb)
            # ... and its `PixelFFN`, a residual block with channel attention on the map
            ffn = block.pixel_ffn.conv
            y = ffn.conv2(F.relu(ffn.conv1(self.to_map[i](tokens))))
            if i < last:  # (upstream also predicts a mask after the last block, which nothing uses)
                tokens, logits = self.gates[i](y, tokens)
                attn_mask = t._get_aux_mask(logits)
            else:
                tokens = self.gates[i](y, tokens)  # the map
        return tokens


class AlphaHead(nn.Module):
    def __init__(self, pred_mat):
        super().__init__()
        self.pred_mat = pred_mat

    def forward(self, p1):
        return self.pred_mat(F.relu(p1.float()))


class SensoryFeatures(nn.Module):
    """What the sensory update is given: upstream's sum of five 1x1 convolutions, one per
    resolution of the decoder's features (`specs.DECODER_FEATURES`), each averaged down to 1/16
    first. The full-resolution features arrive averaged, from the alpha head. The four
    half-precision maps go through one convolution: side by side they are one map, and the four
    weight matrices side by side are the matrix that gives the same sum. `averaged` names the
    maps that arrive averaged already (`specs.averaged_features`)."""

    def __init__(self, updater, averaged: Tuple[str, ...] = ()):
        super().__init__()
        self.windows = [1] + [1 if name in averaged else window for name, window in (("g8", 2), ("g4", 4), ("g2", 8))]
        convs = [updater.g16_conv, updater.g8_conv, updater.g4_conv, updater.g2_conv]
        self.conv = nn.Conv2d(sum(c.in_channels for c in convs), convs[0].out_channels, kernel_size=1)
        with torch.no_grad():
            self.conv.weight.copy_(torch.cat([c.weight.detach().float().cpu() for c in convs], dim=1))
            self.conv.bias.copy_(sum(c.bias.detach().double().cpu() for c in convs).float())
        self.g1_conv = updater.g1_conv

    def forward(self, g16, g8, g4, g2, g1):
        pooled = torch.cat([g if window == 1 else F.avg_pool2d(g, window)
                            for g, window in zip((g16, g8, g4, g2), self.windows)], dim=1)
        return self.conv(pooled) + ops.conv_forward(self.g1_conv, g1)


def conv4d(module: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Upstream's per-object convolutions (`GConv2d`, `DWConv`, or no-op) on a plain [1, C, h, w] tensor."""
    if isinstance(module, nn.Identity):
        return x
    if hasattr(module, "dw"):  # depth-wise separable in MatAnyone-E's lightweight decoder
        return ops.conv_forward(module.pw, ops.conv_forward(module.dw, x))
    return ops.conv_forward(module, x)


class UpBlock(nn.Module):
    """Upstream's `MaskUpsampleBlock` for one object, on [1, C, h, w] tensors.

    Same layers and arithmetic. Without the object dimension the graph has no reshapes between
    the convolutions and the additions, so TensorRT fuses them instead of copying feature maps.


    With `split`, the block's shortcut is computed from the two things that are added up to make
    the block's input instead of from their sum: a 1x1 convolution commutes with the addition and
    with bilinear upsampling, so

        downsample(skip + up(g)) = downsample(skip) + up(downsample_without_bias(g)).

    The sum itself is then only needed after its ReLU, which TensorRT merges into the layer that
    produces it, and the shortcut of `g` is computed at a quarter of the pixels. When the skip
    features are themselves a 1x1 convolution of something (`skip_conv`, applied to `skip_input`),
    the two convolutions on that side collapse into one.

    With `entry_kernel` = (size of the block's feature maps, whether the engine stores them in
    FP16), the block's input after its ReLU, relu(skip + up(g)), is one `MaeSkipUp` kernel of the
    plugin. That needs `split`, which is what makes the sum itself unnecessary. With `pool` on
    top of that the kernel also averages `g` over windows of that size, and the block returns
    a pair: its result, and those averages.

    With `short_kernel` (the same pair) the two terms of the shortcut are added up by that kernel
    too, without its ReLU: for a shortcut term that arrives as a feature map (`forward`'s
    `short`), where there is no convolution for TensorRT to merge the addition into, and the
    stock layers would write the upsampled map only to add it to the other.
    """

    def __init__(self, block, split: bool = False, skip_conv: Optional[nn.Conv2d] = None,
                 entry_kernel: Optional[Tuple[Tuple[int, int], bool]] = None, pool: int = 0,
                 short_kernel: Optional[Tuple[Tuple[int, int], bool]] = None):
        super().__init__()
        self.entry, self.pool, self.short_sum = None, pool, None
        self.conv1, self.conv2, self.downsample = block.out_conv.conv1, block.out_conv.conv2, block.out_conv.downsample
        down = self.downsample
        self.split = split and isinstance(down, nn.Conv2d) and down.kernel_size == (1, 1) and down.groups == 1
        self.short_of_input = skip_conv is not None
        if self.split:
            weight, bias = down.weight.detach().float().cpu(), down.bias.detach().float().cpu()
            self.short_g = nn.Conv2d(weight.shape[1], weight.shape[0], kernel_size=1, bias=False)
            if skip_conv is not None:
                inner_w, inner_b = skip_conv.weight.detach().float().cpu(), skip_conv.bias.detach().float().cpu()
                self.short_skip = nn.Conv2d(inner_w.shape[1], weight.shape[0], kernel_size=1)
                skip_w, skip_b = weight[:, :, 0, 0] @ inner_w[:, :, 0, 0], weight[:, :, 0, 0] @ inner_b + bias
            else:
                self.short_skip = nn.Conv2d(weight.shape[1], weight.shape[0], kernel_size=1)
                skip_w, skip_b = weight[:, :, 0, 0], bias
            with torch.no_grad():
                self.short_g.weight.copy_(weight)
                self.short_skip.weight.copy_(skip_w[:, :, None, None])
                self.short_skip.bias.copy_(skip_b)
            if entry_kernel is not None:
                self.entry = SkipUp(None, entry_kernel[0], entry_kernel[1], channels=weight.shape[1], pool=pool)
            if short_kernel is not None:
                self.short_sum = SkipUp(None, short_kernel[0], short_kernel[1], channels=weight.shape[0], linear=True)
        elif entry_kernel is not None or short_kernel is not None:
            raise ValueError("a block with an entry kernel needs a 1x1 shortcut that can be split")
        if pool and self.entry is None:
            raise ValueError("the averages of a block's input come from its entry kernel")

    def forward(self, g: torch.Tensor, skip: torch.Tensor, skip_input: Optional[torch.Tensor] = None,
                short: Optional[torch.Tensor] = None) -> torch.Tensor:
        """`short`: the shortcut's term from the skip side, where it has been computed already
        (`StillStart`); needs `split`."""
        averaged = None
        if self.entry is not None:
            entered = self.entry(skip, g)
            if self.pool:
                entered, averaged = entered
        else:
            x = skip + F.interpolate(g, scale_factor=2, mode="bilinear", align_corners=False)
            entered = F.relu(x)
        out = conv4d(self.conv2, F.relu(conv4d(self.conv1, entered)))
        if not self.split:
            return out + conv4d(self.downsample, x)
        if short is None:
            short = self.short_skip(skip_input if self.short_of_input else skip)
        if self.short_sum is not None:
            out = out + self.short_sum(short, self.short_g(g))
        else:
            out = out + (short + F.interpolate(self.short_g(g), scale_factor=2, mode="bilinear", align_corners=False))
        return (out, averaged) if self.pool else out


class Gates(nn.Module):
    """The arithmetic of a recurrent update on the sensory memory `h`, from the three groups of
    channels its convolution produced."""

    def forward(self, values: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        values, h = values.float(), h.float()
        dim = h.shape[1]
        forget_gate = torch.sigmoid(values[:, :dim])
        update_gate = torch.sigmoid(values[:, dim:dim * 2])
        new_value = torch.tanh(values[:, dim * 2:])
        return forget_gate * h * (1 - update_gate) + update_gate * new_value


def split_conv(conv: nn.Conv2d, at: int) -> Tuple[nn.Conv2d, nn.Conv2d]:
    """Two convolutions that together are `conv` on cat([a, b]) for an `a` of `at` channels,
    without the concatenation. A convolution is linear in its input, so its weights are simply
    dealt out: conv(cat([a, b])) = first(a) + second(b), the bias going with the first. A
    depth-wise convolution treats every channel on its own; it falls apart into two whose
    results belong side by side, cat([first(a), second(b)])."""
    depthwise = conv.groups == conv.in_channels and conv.out_channels == conv.in_channels
    if not depthwise and conv.groups != 1:
        raise ValueError("expected a plain or a depth-wise convolution")
    weight = conv.weight.detach()
    parts = []
    for part, has_bias in ((slice(0, at), conv.bias is not None), (slice(at, conv.in_channels), False)):
        n = part.stop - part.start
        new = nn.Conv2d(n, n if depthwise else conv.out_channels, conv.kernel_size, conv.stride, conv.padding,
                        conv.dilation, groups=n if depthwise else 1, bias=has_bias or (depthwise and conv.bias is not None))
        with torch.no_grad():
            new.weight.copy_(weight[part] if depthwise else weight[:, part])
            if new.bias is not None:
                new.bias.copy_(conv.bias.detach()[part] if depthwise else conv.bias.detach())
        parts.append(new.to(weight.device))
    return parts[0], parts[1]


class RecurrentUpdate(nn.Module):
    """GRU-style sensory memory update (upstream's `_recurrent_update`).

    Upstream runs all of it with autocast disabled. Here the state and the arithmetic on it are
    FP32 (`fp32_gates`) and the convolution in front is FP16; `specs.network_precision` has the
    reasons and the measurements.

    Upstream's convolution reads the new features and the state as one concatenated tensor. Here
    it is two convolutions, one per input, whose results are added (`split_conv`): in an engine
    the concatenation is a copy of both maps, and the state would be converted to FP16 on the
    way, while TensorRT merges the addition into the second convolution.

    With `kernel` (the size of the maps, and whether the engine keeps the convolution's output
    in FP16) the arithmetic is the plugin's `MaeGates` layer, and the module returns the new
    state twice: for the memory, and as the FP16 copy that the convolutions read (see
    `plugin.Gates`) - the one here, which then takes that copy as `h_half`, and the decoder's.
    """

    def __init__(self, transform, kernel=None):
        super().__init__()
        last = transform.pw if hasattr(transform, "dw") else transform
        channels = last.out_channels // 3  # of the state
        first = transform.dw if hasattr(transform, "dw") else transform
        at = first.in_channels - channels  # channels of the new features
        if hasattr(transform, "dw"):  # depth-wise separable in MatAnyone-E's decoder
            (dw_g, dw_h), (pw_g, pw_h) = split_conv(transform.dw, at), split_conv(transform.pw, at)
            self.conv_g, self.conv_h = nn.Sequential(dw_g, pw_g), nn.Sequential(dw_h, pw_h)
        else:
            self.conv_g, self.conv_h = split_conv(transform, at)
        if kernel is None:
            self.fp32_gates = Gates()
        else:
            hw, half = kernel
            self.gates_op = GatesOp(channels, hw, half)

    def forward(self, g, h, h_half=None):
        values = self.conv_g(g) + self.conv_h(h if h_half is None else h_half)
        if hasattr(self, "gates_op"):
            return self.gates_op(values, h)
        return (self.fp32_gates(values, h),)


def update_kernel(network: str, geo: Geometry):
    """`RecurrentUpdate`'s `kernel` argument for a network of this model."""
    return ((geo.h, geo.w), network_precision(network, geo).fp16) if geo.plugin else None


def update_outputs(geo: Geometry) -> List[str]:
    """Names of what a `RecurrentUpdate` returns."""
    return ["sensory_out", "sensory_half_out"] if geo.plugin else ["sensory_out"]


def update_inputs(geo: Geometry) -> List[str]:
    """Names of the sensory memory as a `RecurrentUpdate` reads it."""
    return ["sensory", "sensory_half"] if geo.plugin else ["sensory"]


class Fuse(nn.Module):
    """The part of upstream's decoding that works at 1/16 resolution: fuses the memory readout
    with the sensory memory, then lets the object queries refine it. Part of `Decode`: as an
    engine of its own it took as long as it saves there (2.79 + 3.98 ms against 6.73 ms at
    1920x1088 on an RTX 3080)."""

    def __init__(self, net, geo: Geometry):
        super().__init__()
        kernel = network_precision("decode", geo).fp16 if geo.plugin else None
        self.pixel_fuser = PixelFuser(net.pixel_fuser, (geo.h, geo.w), kernel, tokens=geo.plugin)
        self.object_transformer = ObjectTransformer(net.object_transformer, geo, kernel)

    def forward(self, pix_decode, visual, sensory, last_mask16, obj_values):
        return self.object_transformer(self.pixel_fuser(pix_decode, visual, sensory, last_mask16), obj_values)


class Decode(nn.Module):
    """Alpha matte from the frame's features and the memory readout. Its second output is what
    `mask_encode` reads next, the normalised frame with the matte as a fourth channel, as 2x2
    blocks (see `MaskEncode`): the last layer here has both at hand.

    Upstream's decoder ends with the update of the sensory memory from the features of all its
    resolutions. Nothing in the matte depends on it, so here it is the mask encoder's work, which
    runs once the matte has been handed over; this network only passes those features on
    (`specs.DECODER_FEATURES`). On an RTX 3080 at 1920x1088 the matte is ready almost half a
    millisecond sooner for it. The update takes all of them averaged down to 1/16 of the frame;
    with the plugin the kernels that read a map here average it on the way
    (`specs.averaged_features`), which spares the mask encoder a pass over it.

    `mask16` is the matte averaged to 1/16, which the memory keeps of it: with the plugin a
    by-product of the kernel that makes the matte.

    The frame comes as `encode` passes it on (`frame`), or with the plugin as the image's bytes
    (`image`), which the kernels of the full-resolution block read themselves. With the plugin
    the sensory memory comes as the FP16 copy that its last update wrote (`sensory_half`):
    all that reads it here is an FP16 convolution."""

    def __init__(self, net, geo: Geometry, still: bool = False):
        super().__init__()
        self.geo, self.still = geo, still
        if still and not geo.plugin:
            raise ValueError("the decoder for still images needs the plugin")
        averaged = averaged_features(geo)
        self.input_names = ["image" if geo.plugin else "frame", "pix_decode", "visual",
                            "sensory_half" if geo.plugin else "sensory", "last_mask16", "obj_values", "f8", "f4",
                            *(StillStart.decoder_terms if still else ["stem"])]
        # For still images the mask encoder has the frame's share of its first convolution
        # already (`MaskEncode`), and what it gets from here is the matte's blocks alone.
        self.output_names = ["mask", "matte_blocks" if still else "frame_alpha", "mask16", *DECODER_FEATURES]
        self.fuse = Fuse(net, geo)
        decoder = net.mask_decoder
        # Full-resolution skip: a 1x1 convolution of the normalised frame. The normalisation folds
        # into its weights exactly, so the layers here read the frame as `encode` passes it on.
        self.normalize = norm = Normalize(net, geo)
        proj = decoder.decoder_feat_proc.transforms[3]
        self.skip1 = nn.Conv2d(3, proj.out_channels, kernel_size=1)
        with torch.no_grad():
            weight = proj.weight.detach().float().cpu()
            self.skip1.weight.copy_(weight * norm.scale)
            self.skip1.bias.copy_(proj.bias.detach().float().cpu() + weight[:, :, 0, 0] @ norm.bias.view(3))
        split = SPLIT_SHORTCUTS
        half = network_precision("decode", geo).fp16

        def low_block(name: str, scale: int) -> UpBlock:  # a block that makes features at 1/scale
            block = getattr(decoder, name)
            if not (geo.plugin and name in ENTRY_KERNELS):
                return UpBlock(block, name in split)
            # The block reads the map of twice its scale: 1/16 of the frame is 16 / (2 * scale) of those pixels.
            pool = 16 // (2 * scale) if f"g{2 * scale}" in averaged else 0
            kernel = ((geo.H // scale, geo.W // scale), half)
            return UpBlock(block, True, entry_kernel=kernel, pool=pool, short_kernel=kernel if still else None)

        self.up_16_8, self.up_8_4 = low_block("up_16_8", 8), low_block("up_8_4", 4)
        # The half-resolution skip arrives unprojected (see `Encode`), so that its projection and
        # the block's shortcut are two 1x1 convolutions of the same tensor.
        if still:  # the projected skip arrives; the block's input is one kernel, as in the blocks below it
            kernel = ((geo.H // 2, geo.W // 2), half)
            self.up_4_2 = UpBlock(decoder.up_4_2, True, entry_kernel=kernel, short_kernel=kernel)
        else:
            self.skip2 = decoder.decoder_feat_proc.transforms[2]
            self.up_4_2 = UpBlock(decoder.up_4_2, "up_4_2" in split, skip_conv=self.skip2)
        self.up_2_1 = UpBlock(decoder.up_2_1, geo.plugin or "up_2_1" in split, skip_conv=self.skip1)
        if geo.plugin:
            # The full-resolution block keeps its two 3x3 convolutions; everything around them is
            # two kernels, so that no feature map of that size is written only to be added to
            # another or converted. `skip_up` makes the block's input, relu(skip + upsampled p2),
            # straight from the frame. `alpha_op` adds the block's shortcut (again a 1x1
            # convolution of the frame plus an upsampled half-resolution map) while it reads the
            # second convolution's output, and computes the matte and the pooled features in FP32.
            # It also writes the mask encoder's input.
            if not self.up_2_1.split:
                raise ValueError("the plugin's decoder kernels need a 1x1 shortcut in the last block")
            place = placement(geo)
            self.skip_up = SkipUp(self.skip1, (geo.H, geo.W), half, place=place, pool=8 if "g2" in averaged else 0)
            self.alpha_op = AlphaHeadOp(decoder.pred_mat, (geo.H, geo.W), 16, x_half=half,
                                        shortcut=self.up_2_1.short_skip,
                                        encoder_norm=None if still else (norm.scale, norm.bias), matte_blocks=still,
                                        place=place, pooled_matte=True,
                                        matte_half=engine_dtype("mask16", geo) == torch.float16)
        else:
            self.fp32_alpha_head = AlphaHead(decoder.pred_mat)
            self.fp32_pool16 = ops.AreaPool((geo.H, geo.W), (geo.h, geo.w))

    def forward(self, frame, pix_decode, visual, sensory, last_mask16, obj_values, f8, f4, *frame_terms):
        geo = self.geo
        if self.still:
            short8, short4, skip2, short2 = frame_terms
        else:
            (stem,), short8, short4 = frame_terms, None, None
        p16 = self.fuse(pix_decode, visual, sensory, last_mask16, obj_values)

        p8 = self.up_16_8(p16, f8, short=short8)
        g8, p4 = p8, self.up_8_4(p8, f4, short=short4)
        if self.up_8_4.pool:
            p4, g8 = p4  # (the block's result, p8 averaged to 1/16)
        g2 = p2 = self.up_4_2(p4, skip2, short=short2) if self.still else self.up_4_2(p4, self.skip2(stem), stem)
        # Alpha at the padded size, and what the sensory update sees of the full resolution:
        # upstream's area-downsampled cat([p1, logits]).
        if geo.plugin:
            up = self.up_2_1
            entered = self.skip_up(frame, p2)
            if self.skip_up.pool:
                entered, g2 = entered  # (the block's input, p2 averaged to 1/16)
            out = conv4d(up.conv2, F.relu(conv4d(up.conv1, entered)))
            alpha, pooled, frame_alpha, mask16 = self.alpha_op(out, frame, up.short_g(p2))
        else:
            p1 = self.up_2_1(p2, self.skip1(frame), frame)
            logits = self.fp32_alpha_head(p1)
            alpha = logits.clamp(0.0, 1.0)
            pooled = torch.cat([F.avg_pool2d(p1, 16), F.avg_pool2d(logits, 16)], dim=1)
            frame_alpha = ops.space_to_depth(torch.cat([self.normalize(frame), alpha], dim=1))
            mask16 = self.fp32_pool16(alpha)

        return alpha, frame_alpha, mask16, p16, g8, p4, g2, pooled


class StillStart(nn.Module):
    """What a still image needs once, before its passes through decoder and mask encoder.

    What the decoder computes from the frame's features alone: the term of each block's shortcut
    that comes from the skip side (see `UpBlock`), and the projection of the half-resolution skip.
    For video they are part of the decoder, where TensorRT merges each into the addition that
    follows it. A still image goes through the decoder eleven times with the same frame, so there
    they are computed once, here, and `Decode(still=True)` takes them as inputs.

    The mask encoder has work of that kind too: its first convolution reads the frame with the
    matte as a fourth channel, and a convolution is a sum over its input channels. The frame's
    three make `stem_share` here, once (with the layer's batch norm, see `split_mask_stem`), from
    the image's bytes like the frame encoder's own first convolution; `MaskEncode(still=True)`
    adds the matte's share to it in every pass.

    And the value features of the given mask (`matte_blocks`: the mask's blocks), which the passes
    start from: the mask encoder without the sensory update, for which there is nothing yet."""
    input_names = ["image", "f8", "f4", "stem", "matte_blocks", "pix_mask"]
    decoder_terms = ["short8", "short4", "skip2", "short2"]
    output_names = [*decoder_terms, "stem_share", "msk_value"]

    def __init__(self, net, geo: Geometry):
        super().__init__()
        if not geo.plugin:
            raise ValueError("the networks for still images need the plugin")
        norm = Normalize(net, geo)
        self.entry = FrameEntry(placement(geo), (norm.scale, norm.bias), network_precision("still_start", geo).fp16)
        self.share = split_mask_stem(net.mask_encoder)[0]
        self.given = MaskEncode(net, geo, still=True, update=False)
        decoder = net.mask_decoder
        self.short8 = UpBlock(decoder.up_16_8, True).short_skip
        self.short4 = UpBlock(decoder.up_8_4, True).short_skip
        self.skip2 = decoder.decoder_feat_proc.transforms[2]
        self.short2 = UpBlock(decoder.up_4_2, True, skip_conv=self.skip2).short_skip

    def forward(self, image, f8, f4, stem, matte_blocks, pix_mask):
        share = self.share(self.entry(image))
        return (self.short8(f8), self.short4(f4), self.skip2(stem), self.short2(stem), share,
                self.given(matte_blocks, share, pix_mask))


def split_mask_stem(encoder) -> Tuple[nn.Module, nn.Module]:
    """The mask encoder's first convolution with its batch norm, as two convolutions on 2x2
    blocks (`ops.StemConv`) whose sum it is: one of the normalised frame's blocks, which carries
    the batch norm's constant, and one of the matte's blocks."""
    conv, bn = encoder.conv1, encoder.bn1
    if conv.in_channels != 4:
        raise ValueError(f"expected a mask encoder that reads frame and matte, 4 channels, not {conv.in_channels}")
    with torch.no_grad():
        scale = (bn.weight / torch.sqrt(bn.running_var + bn.eps)).detach().float().cpu()
        shift = (bn.bias.detach().float().cpu() - bn.running_mean.detach().float().cpu() * scale)
        if conv.bias is not None:
            shift = shift + conv.bias.detach().float().cpu() * scale
        weight = conv.weight.detach().float().cpu() * scale.view(-1, 1, 1, 1)
        frame = nn.Conv2d(3, conv.out_channels, 7, 2, 3)
        frame.weight.copy_(weight[:, :3])
        frame.bias.copy_(shift)
        matte = nn.Conv2d(1, conv.out_channels, 7, 2, 3, bias=False)
        matte.weight.copy_(weight[:, 3:])
    return ops.StemConv(frame), ops.StemConv(matte)


class MaskEncode(nn.Module):
    """Value features of (frame, alpha), plus what `read` needs of them at its lower resolutions:
    the alpha area-pooled to every grid, and the value averaged over the cells of the coarse ones.
    `frame_alpha` is the normalised frame with the matte as fourth channel, as `decode` writes it:
    in 2x2 blocks (`ops.space_to_depth`), which is what the first convolution here runs on
    (`ops.StemConv`; four pixels of four channels are exactly the 16 values of one block).
    `mask16` is the matte averaged to 1/16, which `decode` makes; the averages for the coarser
    grids are made here from it, or, where a grid's cells are not whole cells of that one, from
    the matte itself (`mask`, an input only then; see `specs.coarse_masks_from_matte`).

    Also the update of the sensory memory that upstream's decoder ends with, from the decoder's
    features (see `Decode`).

    With `still` (still images, where the frame is the same in every pass) the first convolution
    is split by its input channels: the frame's share arrives ready-made (`stem_share`, from
    `StillStart`), and what is computed here is the matte's, from the matte's blocks alone
    (`matte_blocks`). At 1920x1080 on an RTX 3080, convolution, ReLU and pooling take 0.35 ms
    that way and 0.39 ms from frame and matte together. What `read` needs is left out there: a
    still image is never matched against anything. `update=False` (still images only) leaves the
    sensory update out as well: the value features of a given mask, which no decoder preceded
    (`StillStart`)."""

    def __init__(self, net, geo: Geometry, still: bool = False, update: bool = True):
        super().__init__()
        if not (still or update):
            raise ValueError("only the mask encoder for still images comes without the sensory update")
        self.mask_encoder = net.mask_encoder
        self.still, self.update = still, update
        if still:
            self.matte_stem = split_mask_stem(net.mask_encoder)[1]
        else:
            self.stem = ops.StemConv(net.mask_encoder.conv1)
        if not net.mask_encoder.single_object:
            raise ValueError("only the single-object model (the released one) is supported")
        self.fuser = FeatureFuser(net.mask_encoder.fuser, (geo.h, geo.w),
                                  network_precision("mask_encode", geo).fp16 if geo.plugin else None)
        self.from_matte = coarse_masks_from_matte(geo)
        if not still:
            source = (geo.H, geo.W) if self.from_matte else (geo.h, geo.w)
            pools = nn.ModuleList(ops.AreaPool(source, geo.grid(s)) for s in geo.coarse_scales)
            # Averages of the matte itself are FP32 like the matte. Those of its 1/16 averages, which
            # arrive and leave in FP16, are left to the builder with the plugin (whose networks hand
            # nothing else to an FP32 layer here, see `specs.network_precision`).
            self._pools = "fp32_coarse_pools" if self.from_matte or not geo.plugin else "coarse_pools"
            setattr(self, self._pools, pools)
            self.value_pools = nn.ModuleList(ops.CeilAvgPool((geo.h, geo.w), s) for s in geo.coarse_scales)
        if update:
            self.sensory_features = SensoryFeatures(net.mask_decoder.sensory_update, averaged_features(geo))
            self.sensory_update = RecurrentUpdate(net.mask_decoder.sensory_update.transform,
                                                  update_kernel("mask_encode", geo))
        updating = [*DECODER_FEATURES, *update_inputs(geo)] if update else []
        if still:
            self.input_names = ["matte_blocks", "stem_share", "pix_mask", *updating]
            self.output_names = ["msk_value"] + (update_outputs(geo) if update else [])
        else:
            self.input_names = ["frame_alpha", "mask" if self.from_matte else "mask16", "pix_mask", *updating]
            self.output_names = (["msk_value"] + [f"mask_lv{s}" for s in geo.coarse_scales]
                                 + [f"msk_value_lv{s}" for s in geo.coarse_scales] + update_outputs(geo))

    def forward(self, blocks, second, pix_mask, *updating):
        """`blocks`, `second`: `frame_alpha` and the matte, or the matte averaged to 1/16 (see the
        class); for still images `matte_blocks` and `stem_share`. `updating`: the decoder's
        features and the sensory memory, with the update."""
        enc = self.mask_encoder
        # Upstream's `MaskEncoder.forward` for one object and without the deep update, which is
        # `deep_update`. It pools before the ReLU; the two commute exactly (both are monotonic),
        # and in this order TensorRT merges the ReLU into the convolution.
        if self.still:
            x = enc.maxpool(F.relu(self.matte_stem(blocks) + second))
        else:
            x = enc.maxpool(enc.relu(enc.bn1(self.stem(blocks))))
        x = enc.layer3(enc.layer2(enc.layer1(x)))
        value = self.fuser(pix_mask, x)
        if not self.update:
            return value
        g16, g8, g4, g2, g1, sensory = updating[:6]
        updated = self.sensory_update(self.sensory_features(g16, g8, g4, g2, g1), sensory,
                                      updating[6] if len(updating) > 6 else None)
        if self.still:
            return (value, *updated)
        return (value, *[pool(second) for pool in getattr(self, self._pools)],
                *[pool(value) for pool in self.value_pools], *updated)


class AddMap(nn.Module):
    """Adds a constant map (a module of its own so that the engine builder can name the layer)."""

    def __init__(self, constant: torch.Tensor):
        super().__init__()
        self.register_buffer("constant", constant, persistent=False)

    def forward(self, x):
        return x + self.constant


def _linear_conv(linear: nn.Linear) -> nn.Conv2d:
    """A linear layer on a map's channels as the 1x1 convolution it is."""
    return _conv1x1(linear.weight.detach(), None if linear.bias is None else linear.bias.detach())


def _mlp_conv(mlp: nn.Sequential) -> nn.Sequential:
    layers = []
    for layer in mlp:
        if not isinstance(layer, (nn.Linear, nn.ReLU)):
            raise RuntimeError(f"unexpected layer in the object summarizer: {layer}")
        layers.append(_linear_conv(layer) if isinstance(layer, nn.Linear) else nn.ReLU())
    return nn.Sequential(*layers)


class Summarizer(nn.Module):
    """Upstream's ObjectSummarizer for one object, taking the mask already pooled to 1/16, and
    the streaming average of the object memory: returns the new running sums and the averages.

    Upstream applies its linear layers to the value features laid out as rows, one per pixel.
    They are 1x1 convolutions on the map here: the same arithmetic on the layout the value
    features arrive in, where the other needs them converted and transposed first. With the
    plugin (see `specs.network_precision`) they run in FP16 like the rest of the model's
    convolutions, and what is summed over the frame is summed in FP32, by one of its layers
    (`plugin.SummaryPool`), which reads the convolutions' results as they lie: at 1920x1080 on an
    RTX 3080 `memorize` takes 0.22 ms instead of 0.47 ms, and the largest difference to the official model's
    matte stays where it was."""

    def __init__(self, summarizer, geo: Geometry):
        super().__init__()
        self.input_proj = _linear_conv(summarizer.input_proj)
        self.feature_pred, self.weights_pred = _mlp_conv(summarizer.feature_pred), _mlp_conv(summarizer.weights_pred)
        self.half = summarizer.num_summaries // 2
        self.pool = SummaryPoolOp((geo.h, geo.w), summarizer.num_summaries, summarizer.embed_dim) if geo.use_plugin else None
        if summarizer.add_pe:
            device = summarizer.input_proj.weight.device
            pe = summarizer.pos_enc(torch.zeros(1, geo.h, geo.w, summarizer.embed_dim, device=device))  # [1, h, w, C]
            self.embed = AddMap(pe.detach().permute(0, 3, 1, 2).clone())
        else:
            self.embed = nn.Identity()

    def forward(self, mask16, msk_value, obj_mem):
        value = self.embed(self.input_proj(msk_value))
        feature, logits = self.feature_pred(value), self.weights_pred(value)
        if self.pool is not None:
            return self.pool(feature, logits, mask16, obj_mem)
        flat = lambda x: x.float().flatten(2)[0]  # [1, C, h, w] -> [C, HW]; upstream leaves autocast here
        mask = flat(mask16)
        masks = torch.cat([mask.expand(self.half, -1), (1 - mask).expand(self.half, -1)])  # [Q, HW]
        weights = torch.sigmoid(flat(logits)) * masks
        sums = ops.matmul_t(weights, flat(feature), trans_b=True)  # [Q, C]
        area = weights.sum(dim=1, keepdim=True)  # [Q, 1]
        total = obj_mem + torch.cat([sums, area], dim=1).unsqueeze(0)  # [1, Q, C + 1]
        return total, total[..., :-1] / (total[..., -1:] + 1e-4)


class Memorize(nn.Module):
    """Turns a frame's features into a memory-bank entry and adds the frame to the object
    summaries: `obj_mem` holds their running sums and, as last channel, the running sum of their
    weights (upstream's streaming average); `obj_values` is the average, which is what the object
    transformer takes (see `ObjectTransformer`). The summaries are FP32.

    The entry is a table of keys and one of values per matching level, in the bank's layout
    (`Geometry.memory_tables`). Where `read` matches with the plugin's layers one layer writes
    them (`plugin.MemoryRows`); otherwise they are poolings and transpositions in FP32."""

    def __init__(self, net, geo: Geometry):
        super().__init__()
        self.geo = geo
        self.summarizer = Summarizer(net.object_summarizer, geo)
        self.pools = nn.ModuleDict({str(s): ops.CeilAvgPool((geo.h, geo.w), s) for s in geo.coarse_scales})
        self.rows_op = None
        if geo.use_plugin:
            names, levels = geo.memory_tables(), []
            for key_name, value_name in zip(names[::2], names[1::2]):
                kind, s = key_name.split("_lv")
                if kind not in ("key", "key0") or value_name != f"value_lv{s}":
                    raise RuntimeError(f"unexpected memory tables: {names}")
                levels.append((int(s), geo.channel_major(int(s)), kind == "key0"))
            self.rows_op = MemoryRowsOp((geo.h, geo.w), geo.key_dim, geo.value_dim, levels,
                                        packed_exchange("msk_value", geo))
        self.input_names = ["msk_value", "mask16", "obj_mem", "key", "shrink_root"]
        self.output_names = ["obj_mem_out", "obj_values"] + geo.memory_tables()

    def forward(self, msk_value, mask16, obj_mem, key, shrink_root):
        shrinkage = shrink_root.float() ** 2 + 1  # the end of upstream's KeyProjection.forward (see `Encode`)
        outputs = list(self.summarizer(mask16, msk_value, obj_mem))
        if self.rows_op is not None:
            return (*outputs, *self.rows_op(msk_value, key, shrink_root))
        for name in self.geo.memory_tables():
            kind, s = name.split("_lv")
            pool = (lambda t: t) if s == "1" else self.pools[s]
            if kind == "value":
                table = rows(pool(msk_value))
            elif kind == "key":  # raw key and shrinkage, for the plugin
                table = torch.cat([rows(pool(key)), rows(pool(shrinkage))], dim=1)
            elif kind == "key0":  # the same and a flag, which is 0 for locations that hold data
                pooled = rows(pool(shrinkage))
                table = torch.cat([rows(pool(key)), pooled, torch.zeros_like(pooled)], dim=1)
            else:
                table = ops.memory_features(rows(pool(key)), rows(pool(shrinkage)))
            outputs.append(table.t() if self.geo.channel_major(int(s)) else table)
        return tuple(outputs)


class Summarize(nn.Module):
    """`Memorize` without the memory-bank entry: the object summaries alone. A still image never
    reads the bank (its eleven predictions take the previous one's value features as readout),
    so this is all it needs of that network."""
    input_names = ["msk_value", "mask16", "obj_mem"]
    output_names = ["obj_mem_out", "obj_values"]

    def __init__(self, net, geo: Geometry):
        super().__init__()
        self.summarizer = Summarizer(net.object_summarizer, geo)

    def forward(self, msk_value, mask16, obj_mem):
        return tuple(self.summarizer(mask16, msk_value, obj_mem))


class DeepUpdate(nn.Module):
    """The deep update of the sensory memory on frames that enter the memory bank (upstream does
    it inside the mask encoder). A network of its own because its convolution is by far the
    largest of the frame and runs in FP16, while everything in `memorize` is FP32: a network
    that is FP32 throughout builds into a tighter engine than one with a single FP16 layer."""

    def __init__(self, net, geo: Geometry):
        super().__init__()
        self.sensory_update = RecurrentUpdate(net.mask_encoder.sensory_update.transform,
                                              update_kernel("deep_update", geo))
        self.input_names = ["msk_value", *update_inputs(geo)]
        self.output_names = update_outputs(geo)

    def forward(self, msk_value, sensory, sensory_half=None):
        return self.sensory_update(msk_value, sensory, sensory_half)


MODULES = {"encode": Encode, "read": Read, "decode": Decode,
           "mask_encode": MaskEncode, "memorize": Memorize, "deep_update": DeepUpdate}
STILL_MODULES = {"still_start": StillStart, "decode_still": lambda net, geo: Decode(net, geo, still=True),
                 "mask_encode_still": lambda net, geo: MaskEncode(net, geo, still=True), "summarize": Summarize}


def build_modules(net, geo: Geometry, still: bool = False) -> Dict[str, nn.Module]:
    """Wraps an upstream model (patched in place) into the networks, in eval mode; with `still`
    also the ones for still images (`specs.STILL_NETWORKS`)."""
    device = net.pixel_mean.device
    classes = dict(MODULES, **STILL_MODULES) if still else MODULES
    return {name: cls(net, geo).to(device).eval() for name, cls in classes.items()}
