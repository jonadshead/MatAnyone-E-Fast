"""Convert MatAnyone-E to TensorRT engines for one resolution: download, export to ONNX, build.

    python -m matanyone_e_trt.convert --width 1920 --height 1080
    python -m matanyone_e_trt.convert --width 1920 --height 1080 --pipelines video live   # no networks for still images
    python -m matanyone_e_trt.convert --width 1920 --height 1080 --complete               # only what the folder lacks
    python -m matanyone_e_trt.convert --width 1920 --height 1080 --int8                   # and the safe INT8 engines
    python -m matanyone_e_trt.convert --width 1920 --height 1080 --int8 encoder           # and the frame encoder's
    python -m matanyone_e_trt.convert --width 1920 --height 1080 --int8 encoder --calibration clip.mp4 --calibration-masks mask.png

Engines are tied to the resolution, to the GPU model and to the TensorRT version they were built
with, which is why they are built on your machine rather than shipped.
"""
import argparse
import time
from pathlib import Path

from matanyone_e_trt import upstream
from matanyone_e_trt.build import add_build_arguments, build_all, build_options
from matanyone_e_trt.calibrate import calibrate
from matanyone_e_trt.export import add_geometry_arguments, export_all, make_geometry
from matanyone_e_trt.project import META_NAME, has_engines, int8_settled, is_current, load_geometry, model_dir, update_meta
from matanyone_e_trt.specs import INT8_LEVELS, PIPELINES, int8_level, networks_for


def convert(width: int, height: int, use_plugin: str = "auto", refine_cap: float = None, out: Path = None,
            pipelines=PIPELINES, complete: bool = False, calibration=None, calibration_frames: int = 64,
            calibration_masks=None, **options) -> Path:
    """Returns the model folder holding the ONNX files and the engines. `pipelines`: the tools
    the model is for (`specs.networks_for`). With `complete`, a folder that already holds some of
    the networks, converted by this version with the same settings, keeps them, and only the
    missing ones are exported and built (a model made for still images that a video now needs).

    With the build option `int8` (a level of `specs.INT8_LEVELS`), the networks of that level
    get an INT8 engine next to their FP16 one, calibrated on `calibration` (videos or image
    folders, with `calibration_masks` the mask of the subject in the first frame of each;
    default the official examples, see `calibrate`). `complete` then adds the INT8 engines a
    model lacks (not those that were built before and were not kept, being no faster than the
    FP16 engine on this GPU)."""
    level = int8_level(options.pop("int8", None))
    upstream.ensure_upstream()
    upstream.ensure_checkpoint()
    geo = make_geometry(width, height, use_plugin, refine_cap)
    print(geo.describe())
    if geo.use_smp and not geo.plugin:
        print("Sparse matching will use plain ONNX ops. The plugin is faster; build it with "
              "`python -m matanyone_e_trt.plugin` (on Windows `--download` fetches it) and convert again to use it.")
    if level and not geo.plugin:
        raise SystemExit("--int8 needs the plugin; build it with `python -m matanyone_e_trt.plugin` first "
                         "(on Windows `--download` fetches it).")
    model = Path(out) if out else model_dir(width, height)
    wanted = networks_for(pipelines, geo)
    quantized = [name for name in wanted if level and name in INT8_LEVELS[level]]
    missing, plain = None, True  # the networks to export and build (None: all of them), and whether there are any
    if complete and (model / META_NAME).is_file() and is_current(model) and load_geometry(model) == geo:
        missing = [name for name in wanted if not has_engines(model, [name])]
        quantized = [name for name in quantized if name not in int8_settled(model)]
        if not missing and not quantized:
            return model
        plain = bool(missing)
        if len(missing) == len(wanted):
            missing = None
        elif missing:
            print(f"{model} has {', '.join(name for name in wanted if name not in missing)}; adding {', '.join(missing)}.")
    t0 = time.time()
    minutes = {}  # how long each step took, for the record

    def step(name: str, work, *arguments, **keywords) -> None:
        started = time.time()
        work(*arguments, **keywords)
        minutes[name] = round((time.time() - started) / 60, 1)

    if plain:
        print("Exporting to ONNX ...", flush=True)
        step("export", export_all, geo, model, only=missing, pipelines=pipelines)
        opt_level = options.get("opt_level", 5)  # (`level` is the INT8 level)
        print(f"Building TensorRT engines at optimisation level {opt_level}"
              + (" (this takes a while; later builds reuse the timing cache)" if opt_level >= 4 else "") + " ...", flush=True)
        step("build", build_all, model, only=missing, **options)
    if quantized:
        step("calibration", calibrate, model, calibration, calibration_frames, networks=quantized, masks=calibration_masks)
        # The layer timings of the build above are as fresh as asked for: they are kept.
        step("int8_build", build_all, model, only=quantized, int8=level,
             **dict(options, fresh_timings=options.get("fresh_timings", False) and not plain))
    # A whole conversion is on record with its times; one that only added networks to a folder keeps the
    # earlier record, which says how long the whole takes.
    if missing is None:
        update_meta(model, conversion={"minutes": minutes, "int8": level, "networks": len(wanted), "int8_networks": len(quantized),
                                       "options": {k: str(options[k]) for k in ("opt_level", "strategies", "rounds", "fresh_timings")
                                                   if k in options}})
    print(f"Done in {(time.time() - t0) / 60:.1f} min -> {model}")
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_geometry_arguments(parser)
    add_build_arguments(parser)
    parser.add_argument("--complete", action="store_true",
                        help="keep the engines the model folder already has and convert only the networks that are "
                             "missing (for a model that was converted for some of the tools, or to add --int8 to one)")
    parser.add_argument("--calibration", nargs="*", default=None,
                        help="with --int8: videos or image folders to calibrate on, best footage like the one you "
                             "will matte (default: the two examples of the official repository)")
    parser.add_argument("--calibration-masks", nargs="*", default=None,
                        help="with --calibration: the mask of the subject in the first frame of each source, in the "
                             "same order. The networks behind the frame encoder are calibrated on what they are given "
                             "while a clip is matted, which takes the mask; without masks they are calibrated on the "
                             "official examples, and only the frame encoder on your footage")
    parser.add_argument("--calibration-frames", type=int, default=64,
                        help="with --int8: the frames, or recorded calls, each network is calibrated on at most (default 64)")
    args = parser.parse_args()
    convert(args.width, args.height, args.plugin, args.refine_cap, args.out, args.pipelines, args.complete,
            args.calibration or None, args.calibration_frames, args.calibration_masks, **build_options(args))


if __name__ == "__main__":
    main()
