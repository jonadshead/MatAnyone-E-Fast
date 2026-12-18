"""Where a converted model lives on disk.

    work/<width>x<height>[-<variant>]/
        model.json      resolution and matching settings (`Geometry`), versions, build options
        onnx/           the exported graphs
        engines/        the TensorRT engines (specific to this GPU model and TensorRT version);
                        <network>.int8.engine next to <network>.engine where `convert --int8` made one
        calibration/    the value ranges the INT8 engines were built with
"""
import json
from pathlib import Path
from typing import Dict, Tuple

from matanyone_e_trt.geometry import Geometry
from matanyone_e_trt.upstream import REPO_ROOT

WORK_ROOT = REPO_ROOT / "work"
META_NAME = "model.json"


def model_dir(width: int, height: int, variant: str = "") -> Path:
    return WORK_ROOT / (f"{width}x{height}" + (f"-{variant}" if variant else ""))


def read_meta(model: Path) -> Dict:
    path = Path(model) / META_NAME
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Convert the model for this resolution first: "
                                "python -m matanyone_e_trt.convert --width W --height H")
    return json.loads(path.read_text())


def update_meta(model: Path, **sections) -> Dict:
    """Merges top-level sections into model.json (creating it if needed)."""
    path = Path(model) / META_NAME
    meta = json.loads(path.read_text()) if path.is_file() else {}
    meta.update(sections)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, indent=2))
    return meta


def drop_derived(model: Path, networks) -> None:
    """Removes what was made from the graphs these networks had so far, for when they are exported
    anew: their engines (in every engine folder the model has a build record of), their
    calibration, and the records of both. An INT8 engine of an earlier conversion would
    otherwise stay in the folder and be used, also after a conversion that asked for none."""
    model = Path(model)
    if not (model / META_NAME).is_file():
        return
    meta = read_meta(model)
    builds = meta.get("builds", {})
    for folder in {"engines", *builds}:
        record = builds.get(folder, {})
        for name in networks:
            for quantized in (False, True):
                (model / folder / engine_file(name, quantized)).unlink(missing_ok=True)
                record.get("int8" if quantized else "engines", {}).pop(name, None)
    for name in networks:
        (model / "calibration" / f"{name}.cache").unlink(missing_ok=True)
        meta.get("calibration", {}).pop(name, None)
    (model / META_NAME).write_text(json.dumps(meta, indent=2))


def load_geometry(model: Path) -> Geometry:
    return Geometry.from_dict(read_meta(model)["geometry"])


def is_current(model: Path) -> bool:
    """Whether the folder was exported by this version of the networks (`specs.INTERFACE`)."""
    from matanyone_e_trt.specs import INTERFACE
    return read_meta(model).get("export", {}).get("interface") == INTERFACE


def model_networks(model: Path) -> Tuple[str, ...]:
    """The networks the folder was exported with (`specs.networks_for`), in their usual order."""
    from matanyone_e_trt.specs import ALL_NETWORKS, NETWORKS
    recorded = read_meta(model).get("export", {}).get("networks")
    return tuple(name for name in ALL_NETWORKS if name in recorded) if recorded else NETWORKS


def has_engines(model: Path, networks, engine_dir: Path = None) -> bool:
    """Whether the folder was exported with these networks and holds an engine of each."""
    engine_dir = Path(engine_dir) if engine_dir else Path(model) / "engines"
    exported = model_networks(model)
    return all(name in exported and (engine_dir / f"{name}.engine").is_file() for name in networks)


def engine_file(name: str, int8: bool = False) -> str:
    """File name of network `name`'s engine, or of its INT8 engine."""
    return f"{name}.int8.engine" if int8 else f"{name}.engine"


def int8_engines(model: Path, engine_dir: Path = None, networks=None) -> Tuple[str, ...]:
    """The networks (of `networks`, default all) that have an INT8 engine in the folder."""
    from matanyone_e_trt.specs import INT8_NETWORKS
    engine_dir = Path(engine_dir) if engine_dir else Path(model) / "engines"
    return tuple(name for name in INT8_NETWORKS
                 if (networks is None or name in networks) and (engine_dir / engine_file(name, True)).is_file())


def add_precision_arguments(parser) -> None:
    """The options of the tools that choose between a model's FP16 and INT8 engines."""
    parser.add_argument("--fp16", action="store_true",
                        help="use the FP16 engines throughout, also where the model has INT8 engines (from convert --int8), "
                             "which are used otherwise")
    parser.add_argument("--fp16-encoder", action="store_true",
                        help="use the FP16 frame encoder also where the model has an INT8 one (from convert --int8 encoder), "
                             "and the model's other INT8 engines as usual")


def precision_choice(args):
    """What `add_precision_arguments` chose, as `TrtBackend` takes it for `int8`."""
    return False if args.fp16 else "safe" if args.fp16_encoder else None


def int8_sets(model: Path, engine_dir: Path = None, networks=None) -> Dict[str, Tuple[str, ...]]:
    """The INT8 levels (`specs.INT8_LEVELS`) a model folder can run at, each with the networks
    (of `networks`, default all) that then run in INT8."""
    from matanyone_e_trt.specs import INT8_LEVELS
    there = int8_engines(model, engine_dir, networks)
    sets = {}
    safe = tuple(name for name in there if name in INT8_LEVELS["safe"])
    if safe:
        sets["safe"] = safe
    if "encode" in there:
        sets["encoder"] = there
    return sets


def int8_settled(model: Path) -> Tuple[str, ...]:
    """The networks whose INT8 engine is in the model folder, or was built there and not kept
    because it was no faster than the FP16 engine."""
    from matanyone_e_trt.specs import INT8_NETWORKS
    record = read_meta(model).get("builds", {}).get("engines", {}).get("int8", {})
    there = int8_engines(model)
    return tuple(name for name in INT8_NETWORKS if name in there or record.get(name, {}).get("kept") is False)


def list_models(root: Path = None, image: bool = False):
    """The converted models under `work/` that have all their engines: [(folder, Geometry)].
    With `image`, also the models that were converted for still images only."""
    from matanyone_e_trt.specs import IMAGE_NETWORKS, NETWORKS
    models = []
    for meta in sorted((Path(root) if root else WORK_ROOT).glob(f"*/{META_NAME}")):
        folder = meta.parent
        try:
            complete = has_engines(folder, NETWORKS) or (image and has_engines(folder, IMAGE_NETWORKS))
        except (KeyError, ValueError, TypeError):
            continue  # not a model folder of this version
        if complete:
            try:
                if not is_current(folder):
                    continue  # converted by an older version
                models.append((folder, load_geometry(folder)))
            except (KeyError, ValueError, TypeError):
                pass  # not a model folder of this version
    return models
