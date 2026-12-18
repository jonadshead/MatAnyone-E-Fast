"""Everything that depends on the input resolution: padding, feature grids and sparse-matching sizes.

TensorRT engines are built with static shapes, so one `Geometry` describes one set of engines.
"""
from dataclasses import asdict, dataclass, fields
from functools import cached_property
from typing import Dict, List, Tuple

# TensorRT's TopK layer accepts K up to 3840.
TRT_MAX_TOPK = 3840


def ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def smp_levels(h: int, w: int, spatial_budget: int = 4096) -> List[int]:
    """Same as upstream: strides (relative to the 1/16 grid) from coarsest to finest, e.g. [2, 1]."""
    s = 2
    while ceil_div(h, s) * ceil_div(w, s) > spatial_budget:
        s *= 2
    return [s >> i for i in range(s.bit_length())]


@dataclass(frozen=True)
class Geometry:
    height: int  # input frame size
    width: int
    # Values below mirror upstream's eval config (see `from_cfg`).
    max_mem_frames: int = 5  # 1 permanent first frame + 4 most recent memory frames
    mem_every: int = 5
    top_k: int = 30
    smp_enabled: bool = True
    smp_tau: float = 0.15  # query pruning: refine where low-res uncertainty > tau
    smp_rho: float = 0.15  # memory pruning: keep this fraction of coarse memory locations
    smp_budget: int = 4096
    smp_min_short_side: int = 720
    num_queries: int = 16
    embed_dim: int = 256
    key_dim: int = 64
    value_dim: int = 256
    uncert_dim: int = 64  # width of the uncertainty head's first layer (fixed in upstream's UncertPred)
    up_dims: Tuple[int, ...] = (256, 128, 64, 32, 16)  # channels of the decoder's features at 1/16 ... 1/1
    pixel_mean: Tuple[float, ...] = (0.485, 0.456, 0.406)  # normalisation of the frame (RGB in [0, 1])
    pixel_std: Tuple[float, ...] = (0.229, 0.224, 0.225)
    # Sparse matching runs in the MaeSparseRefine TensorRT plugin (True) or in plain ONNX ops (False).
    plugin: bool = False
    # Plain-ONNX sparse matching refines at most this fraction of coarse cells per level (the most
    # uncertain ones first). Upstream has no cap; the plugin does not need one either.
    refine_cap: float = 0.5

    @classmethod
    def from_cfg(cls, cfg, height: int, width: int, **overrides) -> "Geometry":
        smp = cfg.get("sparse_memory_propagation", None) or {}
        model = cfg.model
        values = dict(
            height=height, width=width, max_mem_frames=cfg.max_mem_frames, mem_every=cfg.mem_every,
            top_k=cfg.top_k, smp_enabled=smp.get("enabled", False),
            smp_tau=smp.get("uncertainty_threshold", 0.15), smp_rho=smp.get("memory_keep_ratio", 0.15),
            smp_budget=smp.get("spatial_budget", 4096), smp_min_short_side=smp.get("min_short_side", 720),
            num_queries=model.object_transformer.num_queries, embed_dim=model.embed_dim,
            key_dim=model.key_dim, value_dim=model.value_dim,
            up_dims=tuple(int(v) for v in model.mask_decoder.up_dims),
            pixel_mean=tuple(float(v) for v in model.pixel_mean), pixel_std=tuple(float(v) for v in model.pixel_std))
        values.update(overrides)
        return cls(**values)

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: Dict) -> "Geometry":
        names = {f.name for f in fields(cls)}
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in values.items() if k in names})

    # ---- padding to a multiple of 16 (upstream's pad_divide_by) -----------------------------
    @cached_property
    def pad(self) -> Tuple[int, int, int, int]:
        """(left, right, top, bottom), the argument order of F.pad."""
        new_h, new_w = ceil_div(self.height, 16) * 16, ceil_div(self.width, 16) * 16
        lh, lw = (new_h - self.height) // 2, (new_w - self.width) // 2
        return lw, new_w - self.width - lw, lh, new_h - self.height - lh

    @property
    def H(self) -> int:
        return self.height + self.pad[2] + self.pad[3]

    @property
    def W(self) -> int:
        return self.width + self.pad[0] + self.pad[1]

    @property
    def h(self) -> int:  # 1/16 feature grid
        return self.H // 16

    @property
    def w(self) -> int:
        return self.W // 16

    # ---- sparse memory propagation --------------------------------------------------------
    @property
    def use_smp(self) -> bool:
        return self.smp_enabled and min(self.h, self.w) * 16 >= self.smp_min_short_side

    @cached_property
    def scales(self) -> List[int]:
        """Matching levels from coarsest to finest. [1] means dense matching (no SMP)."""
        return smp_levels(self.h, self.w, self.smp_budget) if self.use_smp else [1]

    def grid(self, s: int) -> Tuple[int, int]:
        return ceil_div(self.h, s), ceil_div(self.w, s)

    def cells(self, s: int) -> int:
        gh, gw = self.grid(s)
        return gh * gw

    @property
    def coarse_scales(self) -> List[int]:
        return [s for s in self.scales if s > 1]

    @property
    def use_plugin(self) -> bool:
        return self.plugin and self.use_smp

    def memory_tables(self) -> List[str]:
        """Tables of the memory bank, coarsest level first, e.g. ['key0_lv2', 'value_lv2', 'key_lv1', 'value_lv1'].

        `feat` tables hold matching features for the matrix-product form of the similarity, `key`
        tables hold the raw key and shrinkage (what the plugin matches on), `value` tables the values.
        With the plugin the coarsest level has a `key0` table: key, shrinkage and a flag for
        locations without data, which is what that level's matching layer reads (see `modules.Read`).
        """
        names = []
        for s in self.scales:
            kind = "feat" if not self.use_plugin else "key0" if s == self.scales[0] else "key"
            names += [f"{kind}_lv{s}", f"value_lv{s}"]
        return names

    def channel_major(self, s: int) -> bool:
        """Whether the memory tables of level `s` are stored [channels, locations] instead of
        [locations, channels].

        That is the coarsest level of sparse matching: its tables are only ever read whole, as
        the right-hand side of two matrix products, which take them in this orientation. (The
        other tables are gathered from, one row per memory location.)
        """
        return self.use_smp and s == self.scales[0]

    def mem_rows(self, s: int) -> int:
        """Memory locations in the bank's tables of level `s`: those of every frame, then 'null'
        locations that can never be matched. Gathers use one null location as a target for
        entries they have to drop; a channel-major table has as many as it takes to make the
        count a multiple of 8, which is what an FP16 matrix product would otherwise pad it to
        with a copy."""
        n = self.max_mem_frames * self.cells(s) + 1
        return ceil_div(n, 8) * 8 if self.channel_major(s) else n

    def refine_k(self, s_prev: int) -> int:
        """How many cells of level `s_prev` the plain-ONNX path can refine per frame."""
        n = self.cells(s_prev)
        return max(1, min(n, ceil_div(int(round(self.refine_cap * n * 1000)), 1000), TRT_MAX_TOPK - 1))

    @property
    def mem_keep_max(self) -> int:
        """Most coarse memory cells that pruning can keep (a single memory frame is never pruned)."""
        return max(self.mem_keep(t) for t in range(1, self.max_mem_frames + 1))

    def mem_keep(self, num_frames: int) -> int:
        """Coarse memory cells kept by memory pruning with `num_frames` frames in the bank."""
        n0 = self.cells(self.scales[0])
        if num_frames <= 1 or self.smp_rho >= 1:
            return n0 * max(num_frames, 1)
        return max(1, round(num_frames * n0 * self.smp_rho))

    def describe(self) -> str:
        text = f"{self.width}x{self.height} (padded {self.W}x{self.H}, 1/16 grid {self.w}x{self.h})"
        if self.use_smp:
            grids = ", ".join("{1}x{0}".format(*self.grid(s)) for s in self.scales)
            how = "plugin" if self.plugin else f"plain ONNX, refine cap {self.refine_cap:g}"
            return f"{text}, sparse matching levels {self.scales} -> grids {grids} ({how})"
        return f"{text}, dense matching" + (" (plugin)" if self.plugin else "")
