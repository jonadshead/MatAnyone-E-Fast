"""Export the networks to ONNX for one resolution.

    python -m matanyone_e_trt.export --width 1920 --height 1080

Most people want `python -m matanyone_e_trt.convert`, which exports and then builds the engines.
"""
import argparse
import warnings
from pathlib import Path
from typing import Iterable, Optional

import torch

from matanyone_e_trt import plugin, upstream
from matanyone_e_trt.geometry import TRT_MAX_TOPK, Geometry
from matanyone_e_trt.modules import ENTRY_KERNELS, build_modules
from matanyone_e_trt.project import drop_derived, model_dir, model_networks, update_meta
from matanyone_e_trt.specs import (ALL_NETWORKS, INTERFACE, PIPELINES, STILL_NETWORKS, example_input, networks_for,
                                   read_as_bytes)

# The TorchScript-based exporter tops out at opset 20. It is used (rather than the dynamo exporter)
# because it names every node after the module that produced it, which the engine builder relies
# on to keep selected layers in FP32.
OPSET = 20


def resolve_plugin(choice: str) -> bool:
    """'on' / 'off' / 'auto' -> whether the graphs use the ops of the TensorRT plugin library."""
    if choice == "auto":
        return plugin.available()
    if choice == "on" and not plugin.available():
        raise FileNotFoundError(f"The plugin library {plugin.library_path()} does not exist. Build it with "
                                "`python -m matanyone_e_trt.plugin` (on Windows `--download` fetches the "
                                "release's), or use `--plugin off`.")
    return choice == "on"


def make_geometry(width: int, height: int, use_plugin: str = "auto", refine_cap: Optional[float] = None) -> Geometry:
    overrides = {"plugin": resolve_plugin(use_plugin)}
    if refine_cap is not None:
        overrides["refine_cap"] = refine_cap
    geo = Geometry.from_cfg(upstream.load_config(), height, width, **overrides)
    if geo.use_smp and not geo.plugin and geo.mem_keep_max >= TRT_MAX_TOPK:
        raise ValueError(f"{width}x{height} needs a top-k of {geo.mem_keep_max} in the plain-ONNX sparse matching, "
                         f"more than TensorRT's limit of {TRT_MAX_TOPK}. Use the plugin (`--plugin on`).")
    return geo


def export_module(name: str, module: torch.nn.Module, geo: Geometry, out_dir: Path, slim: bool = True) -> Path:
    path = out_dir / f"{name}.onnx"
    args = tuple(plugin.as_words(example_input(n, geo)) if read_as_bytes(n, geo) else example_input(n, geo)
                 for n in module.input_names)
    # Nodes the plugin library implements: op type -> how many this network must contain.
    plugin_ops = {}
    if name in ("encode", "still_start") and geo.plugin:
        plugin_ops[plugin.FRAME_ENTRY_OP_NAME] = 1
    if name == "read" and geo.use_plugin:
        plugin_ops[plugin.COARSE_OP_NAME] = 1
        plugin_ops[plugin.OP_NAME] = len(geo.scales) - 1
        plugin_ops[plugin.UNCERTAINTY_OP_NAME] = len(geo.scales)
    if name in ("mask_encode", "mask_encode_still", "deep_update") and geo.plugin:
        plugin_ops[plugin.GATES_OP_NAME] = 1
    # The residual blocks with channel attention (two per feature fuser, one per block of the
    # object transformer) and the layers that hand the transformer's tokens to its convolutions.
    for op_name, kind in ((plugin.CHANNEL_GATE_OP_NAME, plugin.ChannelGate), (plugin.TOKEN_MAP_OP_NAME, plugin.TokenMap)):
        count = sum(isinstance(m, kind) for m in module.modules())
        if count:
            plugin_ops[op_name] = count
    if name == "memorize" and geo.use_plugin:
        plugin_ops[plugin.MEMORY_ROWS_OP_NAME] = 1
    if name in ("memorize", "summarize") and geo.use_plugin:
        plugin_ops[plugin.SUMMARY_POOL_OP_NAME] = 1
    if name in ("decode", "decode_still") and geo.plugin:
        plugin_ops[plugin.TOKEN_LOGITS_OP_NAME] = 1
        plugin_ops[plugin.ALPHA_OP_NAME] = 1
        entries = sum(1 for block in ("up_16_8", "up_8_4") if block in ENTRY_KERNELS)
        # For still images one more block has an entry kernel, and each of those adds up its shortcut with one.
        plugin_ops[plugin.SKIP_UP_OP_NAME] = 1 + (2 * (entries + 1) if name == "decode_still" else entries)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(module, args, str(path), input_names=list(module.input_names),
                          output_names=list(module.output_names), opset_version=OPSET, dynamo=False,
                          do_constant_folding=True, custom_opsets={plugin.OP_DOMAIN: 1} if plugin_ops else None)
    import onnx
    if slim:
        # Fold the shape arithmetic left over from tracing into constants.
        import onnxslim
        onnx.save(onnxslim.slim(str(path)), str(path))
    if plugin_ops:
        nodes = [n.op_type for n in onnx.load(str(path), load_external_data=False).graph.node]
        for op, expected in plugin_ops.items():
            if nodes.count(op) != expected:
                raise RuntimeError(f"expected {expected} {op} node(s) in {path}, found {nodes.count(op)}")
    return path


def export_all(geo: Geometry, model: Path = None, only: Iterable[str] = None,
               pipelines: Iterable[str] = PIPELINES) -> Path:
    """Writes <model>/onnx/*.onnx for the networks that `pipelines` need (`specs.networks_for`)
    and records them and the geometry in <model>/model.json. Returns the model folder. With
    `only`, just those of them, added to what the folder was exported with before. Engines and
    calibration that the folder has of an exported network are removed: they were made from
    its graph so far (`project.drop_derived`)."""
    model = Path(model) if model else model_dir(geo.width, geo.height)
    onnx_dir = model / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    names = networks_for(pipelines, geo)
    if only:
        unknown = sorted(set(only) - set(names))
        if unknown:
            raise ValueError(f"{', '.join(unknown)}: not among the networks of these pipelines ({', '.join(names)})")
    net = upstream.load_model(device="cpu")
    modules = build_modules(net, geo, still=any(name in STILL_NETWORKS for name in names))
    # What the folder holds from earlier graphs goes: the engines and the calibration of the networks
    # exported now and, when the folder is exported as a whole, everything of networks it no longer has.
    gone = [] if only or not (model / "model.json").is_file() else [n for n in model_networks(model) if n not in names]
    drop_derived(model, [name for name in names if not only or name in only] + gone)
    for name in gone:
        (onnx_dir / f"{name}.onnx").unlink(missing_ok=True)
    with torch.inference_mode():
        for name in names:
            if only and name not in only:
                continue
            path = export_module(name, modules[name], geo, onnx_dir)
            print(f"  {name:17s} -> {path} ({path.stat().st_size / 2**20:.1f} MB)", flush=True)
    if only and (model / "model.json").is_file():
        names = tuple(name for name in ALL_NETWORKS if name in set(only) | set(model_networks(model)))
    update_meta(model, geometry=geo.to_dict(),
                export={"opset": OPSET, "interface": INTERFACE, "torch": torch.__version__,
                        "upstream_commit": upstream.UPSTREAM_COMMIT,
                        "checkpoint_sha256": upstream.CHECKPOINT_SHA256, "networks": list(names)})
    return model


def add_geometry_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--width", type=int, required=True, help="frame width in pixels")
    parser.add_argument("--height", type=int, required=True, help="frame height in pixels")
    parser.add_argument("--plugin", choices=["auto", "on", "off"], default="auto",
                        help="use the custom TensorRT layers of the plugin library (faster), or plain ONNX ops only "
                             "(auto: the plugin if its library has been built)")
    parser.add_argument("--refine-cap", type=float, default=None,
                        help="without the plugin: largest fraction of coarse cells refined per frame")
    parser.add_argument("--out", default=None, help="model folder (default work/<width>x<height>)")
    parser.add_argument("--pipelines", nargs="+", default=list(PIPELINES), choices=PIPELINES,
                        help="the tools the model is for (default: all three). Still images have four networks "
                             "of their own, which makes them about 5%% faster; without `image` those are left out "
                             "and the image tool runs on the video networks. `image` alone leaves out what only "
                             "video and live sources need")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_geometry_arguments(parser)
    parser.add_argument("--only", nargs="*", default=None)
    args = parser.parse_args()
    upstream.ensure_upstream()
    upstream.ensure_checkpoint()
    geo = make_geometry(args.width, args.height, args.plugin, args.refine_cap)
    print(geo.describe())
    export_all(geo, args.out, args.only, args.pipelines)


if __name__ == "__main__":
    main()
