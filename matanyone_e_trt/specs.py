"""Shapes and dtypes of every tensor that crosses a network boundary."""
from typing import Dict, Iterable, NamedTuple, Optional, Tuple

import torch

from matanyone_e_trt.geometry import Geometry

Spec = Tuple[Tuple[int, ...], torch.dtype]

# Version of the networks' inputs and outputs and of the plugin's nodes in their graphs. A model
# folder exported under another version does not fit this code and has to be converted again
# (`project.is_current`).
INTERFACE = 9

# How `MaeCoarseAffinity` forms the similarity of the low-resolution pass (see
# plugin/src/coarse_affinity_kernels.h): from the FP16 operands of its matrix products alone
# (False), or with the products of their rounding remainders added, which gives the similarity
# to FP32 accuracy for more of the layer's time (True). The matte does not tell them apart:
# over 96 frames at 1920x1088 against upstream in FP32 its mean absolute difference x1000 was
# 0.0208 with False and 0.0211 with True (0.0209 with TensorRT's own FP32 layers in the place of
# this one), while `read` took 0.95 ms and 1.16 ms on an RTX 3080 (1.48 ms with those layers).
COARSE_EXACT = False


def tensor_specs(geo: Geometry) -> Dict[str, Spec]:
    f, i32, u8 = torch.float32, torch.int32, torch.uint8
    h, w, H, W = geo.h, geo.w, geo.H, geo.W
    feat = (1, geo.value_dim, h, w)
    uncert = (1, geo.uncert_dim, h, w)
    feat_dim = 2 * geo.key_dim + 2
    specs: Dict[str, Spec] = {
        "image": ((1, 3, geo.height, geo.width), u8),
        "frame": ((1, 3, H, W), f),  # without the plugin, the frame as `encode` passes it on: padded, 0..255
        # What the mask encoder reads: normalised frame, then the matte, as 2x2 blocks (`ops.space_to_depth`).
        "frame_alpha": ((1, 16, H // 2, W // 2), f),
        "mask": ((1, 1, H, W), f),
        # What depends on the frame's features alone (see `modules.FrameFeatures`): their term in
        # the decoder's feature fuser and in the mask encoder's, and the uncertainty head's first
        # layer applied to them, as the current frame and as the previous frame of the next one.
        "pix_decode": (feat, f), "pix_mask": (feat, f),
        "uncert_cur": (uncert, f), "uncert_next": (uncert, f), "last_uncert": (uncert, f),
        # What upstream's KeyProjection computes, as its convolutions leave it: the selection
        # before its sigmoid, and the root of the shrinkage (which is its square plus one).
        "key": ((1, geo.key_dim, h, w), f), "selection_logits": ((1, geo.key_dim, h, w), f),
        "shrink_root": ((1, 1, h, w), f),
        "f8": ((1, 256, H // 8, W // 8), f), "f4": ((1, 128, H // 4, W // 4), f), "stem": ((1, 64, H // 2, W // 2), f),
        # For still images, what the decoder makes of those three alone (`modules.StillStart`): the
        # shortcuts of its blocks at 1/8, 1/4 and 1/2 of the frame and the projected skip at 1/2.
        "short8": ((1, geo.up_dims[1], H // 8, W // 8), f), "short4": ((1, geo.up_dims[2], H // 4, W // 4), f),
        "skip2": ((1, geo.up_dims[2], H // 2, W // 2), f), "short2": ((1, geo.up_dims[3], H // 2, W // 2), f),
        # For still images, the mask encoder's input in two parts (`modules.MaskEncode`): the matte
        # alone as 2x2 blocks, which the decoder writes, and the frame's share of the mask
        # encoder's first convolution, which is the same in every pass over the image.
        "matte_blocks": ((1, 4, H // 2, W // 2), f), "stem_share": ((1, 64, H // 2, W // 2), f),
        "visual": (feat, f), "sensory": (feat, f), "sensory_out": (feat, f),
        # With the plugin, the FP16 copy of the sensory memory that every update leaves next to
        # it: what the convolutions read, the decoder's and the next update's (`modules.RecurrentUpdate`).
        "sensory_half": (feat, f), "sensory_half_out": (feat, f),
        # What the sensory update sees of the decoder, which `decode` hands to `mask_encode`
        # (`modules.SensoryFeatures`): its features at 1/16, 1/8, 1/4 and 1/2 as they are or
        # averaged down to 1/16 already (`averaged_features`), and the full-resolution ones (with
        # the matte's logits) averaged down to 1/16.
        **{name: ((1, channels, H // s, W // s), f)
           for name, channels, s in zip(DECODER_FEATURES, (*geo.up_dims[:4], geo.up_dims[4] + 1),
                                        [16 if name in averaged_features(geo) else s
                                         for name, s in zip(DECODER_FEATURES, (16, 8, 4, 2, 16))])},
        "msk_value": (feat, f), "last_msk_value": (feat, f),
        "mask16": ((1, 1, h, w), f), "last_mask16": ((1, 1, h, w), f),
        "obj_mem": ((1, geo.num_queries, geo.embed_dim + 1), f),
        "obj_mem_out": ((1, geo.num_queries, geo.embed_dim + 1), f),
        "obj_values": ((1, geo.num_queries, geo.embed_dim), f),
        "mem_keep": ((1,), i32),
        "refine_count": ((max(len(geo.scales) - 1, 1),), f),
    }
    widths = {"feat": feat_dim, "key": geo.key_dim + 1, "key0": geo.key_dim + 2, "value": geo.value_dim}
    for name in geo.memory_tables():  # one row per memory location (see `Geometry.mem_rows` and `channel_major`)
        kind, s = name.split("_lv")
        bank, entry = (geo.mem_rows(int(s)), widths[kind]), (geo.cells(int(s)), widths[kind])
        major = geo.channel_major(int(s))
        specs[f"mem_{name}"] = (bank[::-1] if major else bank, f)
        specs[name] = (entry[::-1] if major else entry, f)
    for s in geo.coarse_scales:  # what `read` needs at the lower resolutions, from `mask_encode`
        specs[f"mask_lv{s}"] = ((1, 1, *geo.grid(s)), f)
        specs[f"last_mask_lv{s}"] = ((1, 1, *geo.grid(s)), f)
        specs[f"msk_value_lv{s}"] = ((1, geo.value_dim, *geo.grid(s)), f)
        specs[f"last_msk_value_lv{s}"] = ((1, geo.value_dim, *geo.grid(s)), f)
    for block, members in BLOCKS.items():
        (n, _, *size), dtype = specs[members[0]]
        specs[block] = ((n, sum(specs[m][0][1] for m in members), *size), dtype)
    return specs


# The decoder's features for the sensory update, from the 1/16 map to the full-resolution one.
DECODER_FEATURES: Tuple[str, ...] = ("g16", "g8", "g4", "g2", "g1")


def averaged_features(geo: Geometry) -> Tuple[str, ...]:
    """The decoder features that `decode` hands over averaged down to 1/16 of the frame, which is
    how the sensory update takes all of them: with the plugin those that one of its kernels reads
    in the decoder (`MaeSkipUp`), which then averages them on the way. The others are averaged by
    `mask_encode`."""
    return ("g8", "g2") if geo.plugin else ()


def coarse_masks_from_matte(geo: Geometry) -> bool:
    """Whether the matte's averages on the coarser matching grids have to be made from the matte
    itself: that is when a grid's cells are not whole cells of the 1/16 grid (720 rows are 45
    cells of 16, and the next grid has 23 rows of unequal height). Otherwise they are averages
    of the matte's 1/16 averages."""
    return any(geo.h % gh or geo.w % gw for gh, gw in map(geo.grid, geo.coarse_scales))

# Feature maps that one layer computes side by side. The network outputs them as a single tensor,
# stacked along the channels, and the runtime hands out its channel ranges under their own names:
# in the [N, C, H, W] layout a range of channels is one contiguous piece of the buffer, so the
# engines that read a member bind it like any other tensor and nothing is copied.
BLOCKS: Dict[str, Tuple[str, ...]] = {"uncert_block": ("uncert_cur", "uncert_next"),
                                      "key_block": ("key", "selection_logits", "shrink_root")}


def split_blocks(tensors: Dict[str, torch.Tensor], geo: Geometry) -> Dict[str, torch.Tensor]:
    """`tensors` plus, for every block among them, its members as views of it."""
    out = dict(tensors)
    specs = tensor_specs(geo)
    for block in (name for name in tensors if name in BLOCKS):
        first = 0
        for member in BLOCKS[block]:
            channels = specs[member][0][1]
            out[member] = tensors[block][:, first:first + channels]
            first += channels
    return out


def example_input(name: str, geo: Geometry, device="cpu", seed: int = 0) -> torch.Tensor:
    """A plausible value for tracing and smoke tests (real recordings are used for accuracy checks)."""
    shape, dtype = tensor_specs(geo)[name]
    gen = torch.Generator().manual_seed(seed + sum(map(ord, name)))
    if dtype == torch.uint8:
        x = torch.randint(0, 256, shape, generator=gen, dtype=torch.uint8)
    elif name == "mem_keep":
        x = torch.tensor([geo.mem_keep(geo.max_mem_frames)], dtype=torch.int32)
    elif "mask" in name:
        x = torch.rand(shape, generator=gen)
    elif name.startswith("mem_feat"):
        from matanyone_e_trt.ops import memory_features
        s = int(name.rsplit("_lv", 1)[1])
        n = geo.max_mem_frames * geo.cells(s)
        x = memory_features(torch.randn(n, geo.key_dim, generator=gen), torch.rand(n, 1, generator=gen) + 1)
        null = torch.zeros(geo.mem_rows(s) - n, x.shape[1])
        null[:, -1] = 1.0
        x = torch.cat([x, null])
        if geo.channel_major(s):
            x = x.t().contiguous()
    elif name.startswith("mem_key0"):  # key, shrinkage, flag of the locations without data (channel-major)
        s = int(name.rsplit("_lv", 1)[1])
        n = geo.max_mem_frames * geo.cells(s)
        x = torch.cat([torch.randn(n, geo.key_dim, generator=gen), torch.rand(n, 1, generator=gen) + 1,
                       torch.zeros(n, 1)], dim=1)
        null = torch.zeros(geo.mem_rows(s) - n, x.shape[1])
        null[:, -1] = 1.0
        x = torch.cat([x, null]).t().contiguous()
    elif name.startswith("mem_key"):
        n = shape[0] - 1
        x = torch.cat([torch.randn(n, geo.key_dim, generator=gen), torch.rand(n, 1, generator=gen) + 1], dim=1)
        x = torch.cat([x, torch.zeros(1, shape[1])])
    elif name == "selection_logits":
        x = torch.logit(0.02 + 0.96 * torch.rand(shape, generator=gen))
    elif name == "shrink_root":
        x = torch.rand(shape, generator=gen)
    elif name.startswith("obj_mem"):
        x = torch.rand(shape, generator=gen)
    else:
        x = torch.randn(shape, generator=gen)
    return x.to(device)


# ---- engine-side precision ------------------------------------------------------------------
NETWORKS = ("encode", "read", "decode", "mask_encode", "memorize", "deep_update")
MEMORY_NETWORKS = ("memorize", "deep_update")  # these run only on frames that enter the memory bank
# Networks for still images (with the plugin): a still image is predicted eleven times, and what
# the decoder and the mask encoder compute from the frame alone is the same every time.
# `still_start` computes it once, with the value features of the given mask; `decode_still` and
# `mask_encode_still` are the decoder and the mask encoder that take it as inputs, and the latter
# leaves out what only `read` would use. `summarize` is `memorize` without the memory-bank entry,
# which a still image never reads.
STILL_NETWORKS = ("still_start", "decode_still", "mask_encode_still", "summarize")
# What a still image runs through when those four are there: no matching, and no memory bank.
IMAGE_NETWORKS = ("encode", "still_start", "decode_still", "mask_encode_still", "summarize", "deep_update")
ALL_NETWORKS = NETWORKS + STILL_NETWORKS
# The tools a model can be converted for.
PIPELINES = ("video", "image", "live")


def networks_for(pipelines: Iterable[str], geo: Geometry) -> Tuple[str, ...]:
    """The networks a model needs for these tools (`PIPELINES`). Video files and live sources run
    through the same six. Still images have four of their own, which need the plugin; where
    those are left out (no plugin, or `image` not asked for) the image tool runs on the video
    networks. Asked for alone, `image` leaves out what only video needs."""
    wanted = set(pipelines)
    if not wanted or wanted - set(PIPELINES):
        raise ValueError(f"pipelines must be some of {', '.join(PIPELINES)}; got {sorted(wanted)}")
    still = "image" in wanted and geo.plugin
    if still and wanted == {"image"}:
        return IMAGE_NETWORKS
    return ALL_NETWORKS if still else NETWORKS


class Precision(NamedTuple):
    """How one network is built. Layers are named by substrings of their names ('' means all),
    or by a whole name with "=" in front."""
    fp16: bool                           # build with the FP16 flag (else the whole network is FP32)
    fp32: Tuple[str, ...] = ()           # layers pinned to FP32
    half: Tuple[str, ...] = ()           # layers pinned to FP16 (they win over `fp32`)
    half_outputs: Tuple[str, ...] = ()   # FP32 layers that hand their result on in FP16
    int8: bool = False                   # layers that are not pinned may be INT8 (needs calibrated ranges)


# Layers that stay FP32 inside the mixed-precision networks:
#  * `fp32_`: sub-modules upstream runs with autocast disabled (alpha head, the gates of the
#    recurrent updates, area pooling of the mask);
#  * the object transformer's mask prediction: its logits go through a hard threshold (the
#    attention mask), so FP16 rounding flips cells near zero and the flips spread to every pixel.
#    Left alone TensorRT may or may not pick FP16 for it (it did at optimisation level 5, not at
#    level 1), which changed the output by 100x more than everything else together.
#
# And the layers that are FP16 although upstream has them in such a region:
#  * the convolution of the two recurrent updates of the sensory memory. Its result only feeds two
#    sigmoids and a tanh, the state itself and the arithmetic on it stay FP32, and half of its
#    input is FP16 data already. The one in `deep_update` (512 -> 768 channels, 3x3) takes 2.0 ms
#    in FP32 at 1920x1088 on an RTX 3080 and 0.55 ms in FP16; TensorRT's TF32 did not speed it up.
#    Measured over 96 frames against upstream in FP32 the matte is as close as with FP32 here, and
#    over 960 frames the two variants do not drift apart.
#  * with the plugin, the low-resolution readout of `read`: a weighted average of FP16 memory
#    values, weighted with the affinity that the plugin's `MaeCoarseAffinity` hands over as FP16
#    weights with a factor per query (upstream with autocast does this product in FP16 as well).
#    It is the only layer of TensorRT's own in `read`, apart from the averages of the queries
#    for levels between the coarsest and the finest (resolutions with three levels), which are
#    FP32: similarities are differences of large products. The plugin's layers read the FP16
#    tables of the memory bank directly, which is why this network has the FP16 flag at all.
#
# A network with the FP16 flag hands tensors from one group of its layers to the next in FP16,
# whatever the precision of the layers on either side: an FP32 result that crosses such a border
# is rounded to FP16 and converted back, by two layers that do nothing else. `read` is therefore
# arranged so that only data that is FP16 anyway crosses one: the plugin's layers take FP16 where
# TensorRT's own layers hand it over, and what they need in FP32 they compute themselves, from
# the FP16 tensors of the engine's inputs (see `modules.Read`). (What one of the plugin's layers
# hands to another keeps its type, which is how the factors of the low-resolution affinity and
# the uncertainty maps travel in FP32.)
_MASK_PRED = "/mask_pred"
_UPDATE_CONV = "/sensory_update/conv_"

# The networks that can have an INT8 engine as well (`convert --int8`), and the layers of each
# that stay FP16 in it (name parts as in `Precision`). An INT8 layer takes its input rounded to
# 255 steps of a range that calibration chooses per tensor (`calibrate`), which is lossy in a
# way FP16 is not here. So it is an option, and the FP16 engines are always built. What may be
# INT8 was measured part by part at five frame sizes:
#  * `mask_encode`: the fuser only. Any stage of the trunk in INT8, its first convolution
#    alone included, moves the mattes fifty times further than FP16 does: what it computes is
#    kept in the memory bank and read back for every later frame. The recurrent update stays
#    as it is as well; its gates' inputs span a range of several hundred.
#  * `decode`: the fuser and the convolutions of the object transformer. The upsampling
#    blocks, which draw the matte, cost fifteen times the accuracy for less time.
#  * the networks for still images: the same parts of each as of its counterpart for video.
#  * `encode`: its third stage and the heads behind it. With the second stage in INT8 too it
#    is another tenth faster, and from 1920x1080 up the mattes then have wrong patches of 900
#    to 2700 pixels in a few frames (the official mixed precision's largest: 80 to 290); with
#    the first stage as well they are on average further from the official FP32 ones than
#    the official model's own mixed precision is.
INT8_KEEP_FP16: Dict[str, Tuple[str, ...]] = {
    "encode": ("/res2/", "/layer2/"),
    "mask_encode": ("/sensory_", "/stem/", "/relu/", "/maxpool/", "/layer1/", "/layer2/", "/layer3/"),
    "decode": ("/up_", "/skip2/", "/short_g/", "=/Conv", "=/Conv_1", "=/Relu"),
    "still_start": ("/short8/", "/short4/", "/skip2/", "/short2/", "=stem_share", "/given/matte_stem/", "=/given/Add",
                    "=/given/Relu", "/given/maxpool/", "/given/layer1/", "/given/layer2/", "/given/layer3/"),
    "mask_encode_still": ("/sensory_", "/matte_stem/", "=/Add", "=/Relu", "/maxpool/", "/layer1/", "/layer2/", "/layer3/"),
    "decode_still": ("/up_", "/short_g/", "=/Conv", "=/Conv_1", "=/Relu"),
}
INT8_NETWORKS: Tuple[str, ...] = tuple(INT8_KEEP_FP16)
# Two levels, because the two groups of networks are not alike:
#  * "safe": everything but the frame encoder. The mattes stay less than half as far from the
#    official FP32 ones as the official mixed precision's are, by every measure and at every
#    size measured, and no part of a matte changes visibly. A frame takes about 3% less time.
#  * "encoder": the frame encoder as well, for about 8% in all. Up to 2560x1440 the mattes
#    were still closer to FP32 than the official mixed precision's by every measure. At
#    3840x2160 they were on average, but a few frames had a wrong patch (a gap between an arm
#    and the body that stays closed), which neither FP16 nor the official mixed precision
#    produced on the same clip: the encoder's features decide what belongs to the subject.
INT8_LEVELS: Dict[str, Tuple[str, ...]] = {
    "safe": tuple(name for name in INT8_NETWORKS if name != "encode"),
    "encoder": INT8_NETWORKS,
}


def int8_level(value) -> Optional[str]:
    """A level of `INT8_LEVELS` from what a caller passed for `int8`: a level's name, True (the
    safe one) or nothing."""
    if value in (None, False, "", "off"):
        return None
    if value is True:
        return "safe"
    if value not in INT8_LEVELS:
        raise ValueError(f"unknown INT8 level {value!r}; there are {', '.join(INT8_LEVELS)}")
    return value


def network_precision(name: str, geo: Geometry, int8: bool = False) -> Precision:
    """How network `name` is built; with `int8`, how its INT8 engine is (`INT8_NETWORKS`)."""
    precision = _network_precision(name, geo)
    if int8:
        if name not in INT8_NETWORKS or not (geo.plugin and precision.fp16):
            raise ValueError(f"there is no INT8 engine of {name}" + ("" if geo.plugin else " without the plugin"))
        precision = precision._replace(int8=True, half=precision.half + INT8_KEEP_FP16[name])
    return precision


def _network_precision(name: str, geo: Geometry) -> Precision:
    if name in ("encode", "still_start"):
        return Precision(True)
    if name in ("decode", "decode_still"):
        # With the plugin both are layers of its own, which are FP32 inside: the alpha head and
        # the mask predictions (`MaeTokenLogits`, `MaeChannelGate`).
        return Precision(True, () if geo.plugin else ("fp32_", _MASK_PRED))
    if name == "mask_encode":
        # Without the plugin the gates of the sensory update; with it only the matte's averages
        # for the coarse grids where they are made from the matte itself (`modules.MaskEncode`).
        pinned = not geo.plugin or (bool(geo.coarse_scales) and coarse_masks_from_matte(geo))
        return Precision(True, ("fp32_",) if pinned else (), (_UPDATE_CONV,))
    if name == "mask_encode_still":  # needs the plugin, and makes no averages of the matte
        return Precision(True, (), (_UPDATE_CONV,))
    if name == "deep_update" and geo.plugin:  # the arithmetic is the plugin's layer, FP32 inside
        return Precision(True, (), (_UPDATE_CONV,))
    if name == "deep_update":
        return Precision(True, ("fp32_",), (_UPDATE_CONV,))
    if name == "read" and geo.use_plugin:
        # With two levels the readout product is the only layer of TensorRT's own.
        return Precision(True, ("",) if len(geo.scales) > 2 else (), ("/coarse_readout/",))
    if name in ("memorize", "summarize") and geo.use_plugin:
        # The object summaries are sums over the frame that accumulate over the video: one of the
        # plugin's layers sums them in FP32, from features that the summarizer's convolutions
        # compute in FP16 (see `modules.Summarizer`). The bank's tables are another, which reads
        # and writes FP16. Nothing else is left in the network.
        return Precision(True, (), ("/summarizer/",))
    return Precision(False)  # memorize, and `read` in plain ONNX: small and numerically delicate


# Tensors exchanged in half precision. Everything else that is floating point stays FP32:
# alpha, sensory memory (recurrent), object summaries (sums in the thousands) and matching features
# (their products cancel, so they need the mantissa; the plugin path keeps none: its coarsest
# table `key0` holds key and shrinkage, and `MaeCoarseAffinity` forms the products from them).
_FP16_PREFIXES = ("pix_decode", "pix_mask", "uncert_", "last_uncert", "key", "selection", "shrink_root", "f8", "f4", "stem",
                  "short8", "short4", "skip2", "short2", "matte_blocks",
                  "visual", "msk_value", "last_msk_value", "mem_value_lv", "value_lv", "mem_key_lv", "mem_key0_lv",
                  "frame", "g16", "g8", "g4", "g2",  # not g1: the alpha head computes it in FP32
                  "sensory_half")
# With the plugin also the matte's averages on the matching grids: there every layer that reads
# them takes them in FP16 (see the note on `read` above). Without it `read` is an FP32 network,
# which takes them as they are made.
_FP16_PLUGIN_PREFIXES = ("mask16", "last_mask16", "mask_lv", "last_mask_lv")


# State that a network takes and returns and that must not pass through FP16 on the way: the
# running sums of the object summaries, which outgrow it (FP16 ends at 65504; at 3840x2160 a sum of
# weights passes that after 60 frames), and the sensory memory, whose updates are small against
# what is there. Declaring them FP32 at the boundary is not enough: in a network with the FP16
# flag TensorRT is free to convert a tensor wherever no layer with a precision constraint stands
# in the way, and casts carry none. `build` therefore looks at every finished engine that hands
# such state back (a network that only reads it may read it in FP16).
FP32_STATE: Tuple[str, ...] = ("obj_mem", "obj_mem_out", "sensory", "sensory_out")


def engine_dtype(name: str, geo: Geometry) -> torch.dtype:
    """dtype of a tensor at an engine boundary."""
    dtype = tensor_specs(geo)[name][1]
    if dtype == torch.float32 and name.startswith(_FP16_PREFIXES + (_FP16_PLUGIN_PREFIXES if geo.plugin else ())):
        return torch.float16
    return dtype


# Engines exchange feature maps in the ordinary [N, C, H, W] layout, except those named here: they
# go from one engine straight into another, both of which compute them channels-last (TensorRT's
# HWC8 format, the layout of its FP16 convolutions, with the channels padded to a multiple of 8).
# In the ordinary layout the first engine ends with a copy that transposes the map and the second
# starts with one that transposes it back.
#
# Doing this for every exchanged feature map measured slower: with all of its outputs forced
# channels-last TensorRT fuses the encoder into more, smaller layers (63 -> 90 at 1920x1088; encode
# 6.4 -> 6.7 ms, decode 8.8 -> 9.0 ms on an RTX 3080).
PACKED_EXCHANGE: Tuple[str, ...] = ("f8", "f4", "stem", "frame_alpha", "g16", "g8", "g4", "g2",
                                    "sensory_half", "sensory_half_out", "pix_decode", "pix_mask",
                                    "short8", "short4", "skip2", "short2", "matte_blocks", "stem_share")


# The value features and the memory readout (which is the previous frame's value features on the
# first frame: the same buffer), where the plugin's layers of `read` take and write that layout
# (`MaeSparseRefine`, `MaeBlend`): convolutions make and read them everywhere else.
READOUT_EXCHANGE: Tuple[str, ...] = ("msk_value", "last_msk_value", "visual")


def packed_exchange(name: str, geo: Geometry) -> bool:
    """Whether engines hand over `name` channels-last (see above); only FP16 maps qualify."""
    if engine_dtype(name, geo) != torch.float16:
        return False
    return name in PACKED_EXCHANGE or (geo.use_plugin and name in READOUT_EXCHANGE)


# With the plugin, the layers that read the frame take its bytes: the engines declare `image` as
# the int32 words those bytes form (see `plugin.as_words`) and the runtime binds the uint8 buffer.
BYTE_INPUTS: Tuple[str, ...] = ("image",)


def read_as_bytes(name: str, geo: Geometry) -> bool:
    return geo.plugin and name in BYTE_INPUTS


def packed_shape(shape) -> Tuple[int, ...]:
    """[N, C, H, W] -> the shape of the same map in TensorRT's HWC8 layout, [N, H, W, C8]."""
    n, c, h, w = shape
    return (n, h, w, (c + 7) // 8 * 8)
