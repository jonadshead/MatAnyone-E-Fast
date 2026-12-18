"""Writes the measured figures into README.md and the pages under docs/.

The figures sit between `<!-- BEGIN name -->` and `<!-- END name -->` lines. This script fills
those blocks, in whichever of the pages has them, from what the measuring tools left under
work/:

    work/timing/<size>.json                  python -m matanyone_e_trt.timing
    work/bench/<size>.json                   python -m matanyone_e_trt.bench --model work/<size> -i ... -m ... --json ...
    work/accuracy/<size>_engines.json        python -m matanyone_e_trt.validate ... --fp16 --json ...
    work/accuracy/<size>_int8.json           the same with --fp16-encoder, for a model with INT8 engines
    work/accuracy/<size>_int8_encoder.json   the same with neither, for a model with an INT8 frame encoder
    work/accuracy/<size>_official_amp.json   the same with --recorded <a mixed-precision run of the official model>
    work/accuracy/<size>_noplugin.json       the same for a model converted with --plugin off
    work/<size>/model.json                   the build records

    python tools/update_readme.py [--note "what a reader should know about these figures"]

A block for which nothing has been measured is left as it is. `--results` reads the timing,
bench and accuracy results from another folder than work/ (the build records always come from
the models under work/).
"""
import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matanyone_e_trt import timing  # noqa: E402
from matanyone_e_trt.specs import INT8_NETWORKS, MEMORY_NETWORKS, NETWORKS, STILL_NETWORKS  # noqa: E402
from matanyone_e_trt.testclips import SIZES  # noqa: E402

WORK = ROOT / "work"
RESULTS = WORK  # where timing/, bench/ and accuracy/ are read from
PAGES = [ROOT / "README.md", ROOT / "docs" / "MEASUREMENTS.md", ROOT / "docs" / "USAGE.md"]
OFFICIAL, OURS = "MatAnyone-E", "MatAnyone-E-Fast"
OFFICIAL_REPO = "https://github.com/Shuyun-Wang/MatAnyone-E"


def load(path: Path) -> Optional[Dict]:
    return json.loads(path.read_text()) if path.is_file() else None


def median(entry: Optional[Dict]) -> Optional[float]:
    """The figure a measurement is reported by: the average of its warmed runs (`timing.centre`)."""
    return timing.centre(entry)


def build_options(size: str) -> Optional[Dict]:
    """How the engines of a size were built: the options of its build record, and None where its
    engines were not all built the same way."""
    meta = load(WORK / size / "model.json")
    record = (meta or {}).get("builds", {}).get("engines")
    if not record:
        return None
    options = [entry.get("options", record["options"]) for entry in record["engines"].values()]
    keys = ("opt_level", "strategies", "rounds")
    if not options:  # a model that is being built
        return None
    if any(tuple(o.get(k) for k in keys) != tuple(options[0].get(k) for k in keys) for o in options):
        return None
    return dict({k: options[0].get(k) for k in keys}, tensorrt=record.get("tensorrt"),
                torch=meta.get("export", {}).get("torch"))


def headline(results: Dict[str, Dict]) -> str:
    """The first table: the official model against the engines, and against the engines with
    the INT8 options where those were measured."""
    levels = [(key, title) for key, title in (("engines_int8", "With `--int8`"), ("engines_int8_encoder", "With `--int8 encoder`"))
              if any(key in r for r in results.values())]
    lines = ["| Frame size | Official PyTorch, mixed precision | These engines | Speed-up | "
             + "".join(f"{title} | " for _, title in levels) + "A frame's matte is ready after |",
             "|---" * (5 + len(levels)) + "|"]
    # As in the README's chart: a frame rate is the average of the runs' frame rates, and a
    # speed-up the ratio of two frame rates.
    rate = timing.frame_rate
    cell = lambda entry: f"{median(entry):.1f} ms ({rate(entry):.1f} fps)" if median(entry) else "-"
    for size, r in results.items():
        official = r.get("official", {}).get("video_ms_per_frame")
        video = r.get("engines", {}).get("video", {})
        engines = video.get("with_lookahead", {}).get("ms_per_frame")
        matte = median(video.get("one_by_one", {}).get("matte_ms"))
        over = " [1]" if r.get("official", {}).get("over_gpu_memory") else ""
        faster = lambda entry: f"{rate(entry) / rate(official):.1f}x" if rate(entry) and rate(official) else "-"
        cells = [f"{cell(official)}{over}", cell(engines), faster(engines)]
        for key, _ in levels:
            quantized = r.get(key, {}).get("video", {}).get("with_lookahead", {}).get("ms_per_frame")
            cells.append(f"{cell(quantized)}, {faster(quantized)}" if rate(official) and rate(quantized) else cell(quantized))
        lines.append(f"| {size} | " + " | ".join(cells) + f" | {f'{matte:.1f} ms' if matte else '-'} |")
    return "\n".join(lines)


def chart_figures(r: Dict) -> Dict[str, Dict[str, tuple]]:
    """One size's figures for the chart: for each mode, (official, ours) in frames or images per
    second and in GB of GPU memory. A frame rate is the average of the runs' frame rates."""
    official, engines = r.get("official", {}), r.get("engines", {})
    video, live = engines.get("video", {}), engines.get("live", {})
    official_fps = timing.frame_rate(official.get("video_ms_per_frame"))
    live_fps = timing.centre(live.get("fastest", {}).get("fps")) or timing.frame_rate(video.get("one_by_one", {}).get("ms_per_frame"))
    theirs, ours = timing.official_memory(official), timing.engines_memory(engines)
    return {"fps": {"video": (official_fps, timing.frame_rate(video.get("with_lookahead", {}).get("ms_per_frame"))),
                    "live": (official_fps, live_fps),
                    "image": (timing.frame_rate(official.get("image_ms")),
                              timing.frame_rate(engines.get("image", {}).get("single_ms")))},
            "gb": {"video": (theirs["video"], ours["video"]), "live": (theirs["video"], ours["live"]),
                   "image": (theirs["image"], ours["image"])}}


# The authors' own chart in the official README: MatAnyone-E compiled with torch.compile on an
# H200 NVL, (frames per second, GB of peak GPU memory) at each size they give.
PUBLISHED = {"1024x1024": (131.2, 0.52), "1920x1080": (97.2, 1.09), "2560x1440": (62.2, 1.74), "3840x2160": (33.9, 3.18)}


def published(results: Dict[str, Dict]) -> str:
    """A note that sets the authors' published figures next to what was measured here: their
    memory figures are for the compiled model, which could not be measured on this machine."""
    sizes = [size for size in results if size in PUBLISHED]
    rows = []
    for size in sizes:
        figures = chart_figures(results[size])["gb"]["video"]
        plain = timing.engines_memory(results[size].get("engines", {})).get("one_by_one")
        if None in figures or plain is None:
            return ""
        rows.append((size, PUBLISHED[size], figures[0], figures[1], plain))
    if not rows:
        return ""
    series = lambda values, digits=2: ", ".join(f"{v:.{digits}f}" for v in values[:-1]) + f" and {values[-1]:.{digits}f}"
    names = ", ".join(_size_name(r[0]) for r in rows[:-1]) + f" and {_size_name(rows[-1][0])}"
    return (f"For reference, [the authors' own chart]({OFFICIAL_REPO}#-efficiency), for the model compiled with `torch.compile` on "
            f"an H200 NVL, gives {series([r[1][0] for r in rows], 1)} FPS in {series([r[1][1] for r in rows])} GB at {names}. "
            f"Those memory figures are well below what the uncompiled model takes on this machine ({series([r[2] for r in rows])} GB), "
            f"and close to the engines' ({series([r[3] for r in rows])} GB for the video loop, {series([r[4] for r in rows])} GB "
            "without its look-ahead). So the memory saved in this chart is against the model as it runs here, without "
            "`torch.compile`; against the compiled model there may be none.")


def usage_memory(results: Dict[str, Dict]) -> str:
    """The usage page's table of what each tool takes on the GPU at its peak, with and without
    the second frame encoder."""
    columns = (("`run`", "tool"), ("`run --no-lookahead`", "tool_one_by_one"), ("`live`", "live"),
               ("`live --no-overlap`", "live_no_overlap"), ("`image`", "image"))
    memory = {size: timing.engines_memory(r.get("engines", {})) for size, r in results.items()}
    columns = [(title, key) for title, key in columns if any(m.get(key) is not None for m in memory.values())]
    if not columns:
        return ""
    gb = lambda value: f"{value:.2f} GB" if value is not None else "-"
    lines = ["| Resolution | " + " | ".join(title for title, _ in columns) + " |", "|:--|" + "--:|" * len(columns)]
    for size, m in memory.items():
        lines.append(f"| {_size_name(size)} | " + " | ".join(gb(m.get(key)) for _, key in columns) + " |")
    return "\n".join(lines)


def official_fastest(r: Dict, key: str) -> Optional[float]:
    """The official model's fastest single run of a measurement (milliseconds), over its runs with
    and without the speed settings that stayed within the GPU's memory."""
    variants = [v for v in (r.get("official_plain"), r.get("official_fast")) if v and key in v]
    variants = [v for v in variants if not v.get("over_gpu_memory")] or variants
    values = [x for v in variants for x in v[key].get("values", [])]
    return min(values) if values else None


def official_spread(results: Dict[str, Dict]) -> Tuple[str, str]:
    """How much the official model's runs differ: a sentence with what the comparison comes to
    against its fastest run instead of its average, and the detail behind it. Two empty
    strings where the runs agree."""
    factors, widest = [], None
    for size, r in results.items():
        figures = chart_figures(r)["fps"]
        for mode, key in (("video", "video_ms_per_frame"), ("live", "video_ms_per_frame"), ("image", "image_ms")):
            fastest, ours = official_fastest(r, key), figures[mode][1]
            if fastest and ours:
                factors.append(ours * fastest / 1000.0)
        runs = r.get("official", {}).get("video_ms_per_frame", {}).get("values")
        mine = r.get("engines", {}).get("video", {}).get("with_lookahead", {}).get("ms_per_frame", {}).get("values")
        if runs and mine and (widest is None or max(runs) / min(runs) > widest[1]):
            widest = (size, max(runs) / min(runs), min(runs), max(runs), min(mine), max(mine))
    if not factors or widest is None or widest[1] < 1.1:
        return "", ""
    size, _, low, high, mine_low, mine_high = widest
    return (f"The official model's runs differ from one another at the small sizes, and the chart gives their average. "
            f"Against its fastest run of each measurement instead, the engines are {min(factors):.1f}\u00d7 to "
            f"{max(factors):.1f}\u00d7 faster.",
            f"The official model's runs differ more from one another than the engines' do, most of all at the small sizes: at "
            f"{_size_name(size)} its {results[size].get('repeats', '')} runs took {low:.1f} to {high:.1f} ms a frame, the engines' "
            f"{mine_low:.2f} to {mine_high:.2f} ms. [Measurements](docs/MEASUREMENTS.md#what-varies) says what is known about "
            f"why. The chart gives the average of the runs for both models.")


def _size_name(size: str) -> str:
    return size.replace("x", "\u00d7")


def efficiency(results: Dict[str, Dict]) -> str:
    """The chart: inference speed and peak GPU memory of the official model and of the engines,
    for video, live sources and still images at each size. The better figure of each pair is
    bold, and a third row gives the factor between the two.

    No cell of it is merged with another (one header row, and the resolution in the first of
    its three rows): a Markdown viewer that drops `rowspan` and `colspan` shows a table with
    merged cells with its columns shifted and its header short of the table's width."""
    modes = ("video", "live", "image")
    first = next(iter(results.values()))
    over = any(r.get("official", {}).get("over_gpu_memory") for r in results.values())
    lines = ["<table>", "<thead>",
             '<tr><th align="left">Resolution</th><th align="left">Model</th>'
             + "".join(f"<th>{mode.capitalize()} {unit}</th>" for unit in ("FPS", "GB") for mode in modes) + "</tr>",
             "</thead>", "<tbody>"]
    cell = lambda text: f'<td align="right">{text}</td>'
    for size, r in results.items():
        figures = chart_figures(r)
        mark = " *" if r.get("official", {}).get("over_gpu_memory") else ""
        rows = {OFFICIAL: [], OURS: [], "gain": []}
        for kind, digits, higher_is_better in (("fps", 1, True), ("gb", 2, False)):
            for mode in modes:
                theirs, ours = figures[kind][mode]
                texts = [f"{v:.{digits}f}" if v is not None else "-" for v in (theirs, ours)]
                if theirs is not None and ours is not None:
                    best = (ours > theirs) == higher_is_better
                    texts[best] = f"<b>{texts[best]}</b>"
                    factor = ours / theirs if higher_is_better else theirs / ours
                    rows["gain"].append(cell(f"<i>{factor:.1f}\u00d7</i>"))
                else:
                    rows["gain"].append(cell("-"))
                rows[OFFICIAL].append(cell(texts[0] + (mark if kind == "fps" else "")))
                rows[OURS].append(cell(texts[1]))
        lines += [f"<tr><td>{_size_name(size)}</td><td>{OFFICIAL}</td>" + "".join(rows[OFFICIAL]) + "</tr>",
                  f"<tr><td></td><td><b>{OURS}</b></td>" + "".join(rows[OURS]) + "</tr>",
                  "<tr><td></td><td><i>faster / smaller by</i></td>" + "".join(rows["gain"]) + "</tr>"]
    lines += ["</tbody>", "</table>"]
    repeats = first.get("repeats", "?")
    passes = max((len(v) for r in results.values()
                  for v in r.get("engines", {}).get("peak_gpu_memory_samples_gb", {}).values()), default=0)
    notes = [f"Every speed is the average of {repeats} warmed runs, not a cold start: each measurement first runs once "
             "untimed, so the engines are loaded, the GPU is at speed and the memory bank is full before anything is "
             "counted. Memory is the highest of those runs for the official model"
             + (f" and the median of {passes} passes of their own for the engines" if passes > 1 else "")
             + f". {setup(results)}"]
    # What is to be said about the baseline goes into a block that opens on a click, so that the
    # chart's notes stay short: how much its runs differ, the official script's own figures, and
    # the authors' published ones.
    baseline = []
    spread, spread_detail = official_spread(results)
    if spread:
        notes.append(spread)
        baseline.append(spread_detail)
    # Two things the chart has no column for: the live tool's latency and the whole video tool.
    named = lambda size: _size_name(size)
    latency = [(size, timing.centre(r.get("engines", {}).get("live", {}).get("30fps", {}).get("latency_ms")),
                timing.centre(r.get("engines", {}).get("live", {}).get("30fps", {}).get("skipped")))
               for size, r in results.items()]
    latency = [f"{ms:.1f} ms at {named(size)}" for size, ms, skipped in latency if ms is not None and not (skipped or 0) > 0.001]
    tool = [(size, timing.centre(r.get("engines", {}).get("video", {}).get("tool", {}).get("fps"))) for size, r in results.items()]
    tool = [f"{fps:.1f} FPS at {named(size)}" for size, fps in tool if fps is not None]
    join = lambda parts: ", ".join(parts[:-1]) + (" and " if len(parts) > 1 else "") + parts[-1]
    medians = [(size, timing.frame_rate(r.get("official", {}).get("video_median_ms_per_frame"))) for size, r in results.items()]
    medians = [f"{fps:.1f} FPS at {named(size)}" for size, fps in medians if fps is not None]
    extra = []
    script = load(RESULTS / "official_script.json") or {}
    said = [f"{script[size]['mean_fps']:.1f} FPS at {named(size)}" for size in results if "mean_fps" in script.get(size, {})]
    if medians:
        baseline.append("A frame rate here is frames divided by the time they took. The official script prints the median time "
                     "of a frame instead, which leaves out the one frame in five that also enters the memory bank and "
                     f"takes longer; counted that way the official model runs at {join(medians)}."
                     + (f" The official script itself, run unchanged on this machine (`tools/official_script.py`), prints "
                        f"{join(said)}." if said else ""))
    if latency:
        extra.append("From a frame's arrival to its matte the live tool takes "
                     + ", ".join(latency[:-1]) + (" and " if len(latency) > 1 else "") + latency[-1]
                     + " (a camera at 30 frames per second; the sizes at which it keeps up with every frame).")
    if tool:
        extra.append("The whole video tool, from a video file to two encoded output videos, runs at "
                     + ", ".join(tool[:-1]) + (" and " if len(tool) > 1 else "") + tool[-1] + ".")
    if extra:
        notes.append(" ".join(extra))
    reference = published(results)
    if reference:
        baseline.append(reference)
    if over:
        notes.append("\\* The official model needed more GPU memory than was free at this size, so part of it ran from "
                     "shared system memory: that figure says more about the memory than about the model.")
    if baseline:
        notes.append("<details>\n<summary><b>More about the baseline</b>: how much its runs differ, what the official script "
                     "itself prints on this machine, and the authors' published figures</summary>\n\n"
                     + "\n\n".join(baseline) + "\n\n</details>")
    return "\n".join(lines) + "\n\n" + "\n\n".join(notes)


def claim(results: Dict[str, Dict]) -> str:
    """The sentence under the title: the range of the speed-up and of the memory saved, and the
    frame rates at 1920x1080 and 3840x2160."""
    figures = {size: chart_figures(r) for size, r in results.items()}
    pairs = lambda kind: [f[kind][mode] for f in figures.values() for mode in ("video", "live", "image")
                          if None not in f[kind][mode]]
    speed = [ours / theirs for theirs, ours in pairs("fps")]
    memory = [theirs / ours for theirs, ours in pairs("gb")]
    if not speed or not memory:
        return ""
    gpu = next(iter(results.values())).get("gpu", "GPU").replace("NVIDIA GeForce ", "")
    # (The memory saved is left to the chart and its notes: it is measured against the model without
    # torch.compile, and the authors' own figures for the compiled model are lower.)
    text = (f"<strong>{OURS}</strong> runs {OFFICIAL} <strong>{min(speed):.1f}\u00d7 to {max(speed):.1f}\u00d7 faster</strong> "
            f"than the official PyTorch model runs on the same GPU")
    text += (", with mattes that are closer to the model's full-precision output than its own default mixed precision is."
             if closer_than_mixed_precision(list(results)) else ".")
    rates = []
    for size, name in (("1920x1080", "1080p"), ("3840x2160", "native 4K")):
        if size in figures and None not in (figures[size]["fps"]["video"][1], figures[size]["gb"]["video"][1]):
            rates.append(f"<strong>{name}</strong> video at <strong>{figures[size]['fps']['video'][1]:.1f} FPS</strong> "
                         f"in <strong>{figures[size]['gb']['video'][1]:.2f} GB</strong>")
    if rates:
        text += f" On a single {gpu} it mattes " + " and ".join(rates) + " of GPU memory."
    return text


def closer_than_mixed_precision(sizes) -> bool:
    """Whether the engines' mattes are closer to the official FP32 ones than the official mixed
    precision's are, at every size that has both measurements and by each of the three measures."""
    compared = False
    for size in sizes:
        ours, amp = (load(RESULTS / "accuracy" / f"{size}_{kind}.json") for kind in ("engines", "official_amp"))
        if not ours or not amp:
            continue
        compared = True
        for key in ("mad_x1000", "dtssd_x1000", "largest_wrong_patch_pixels"):
            if ours.get(key) is None or amp.get(key) is None or ours[key] > amp[key]:
                return False
    return compared


def evaluation(sizes) -> str:
    """How far the mattes are from the official model's in full FP32: of the engines, of still
    images, and of the official model's own default mixed precision as the yardstick."""
    head = ["<table>", "<thead>",
            '<tr><th align="left">Resolution</th><th align="left">Model</th><th>Mean difference \u00d71000</th>'
            "<th>Frame to frame \u00d71000</th><th>Largest wrong patch (pixels)</th>"
            "<th>Still image: mean difference \u00d71000</th></tr>",
            "</thead>", "<tbody>"]
    cell = lambda text: f'<td align="right">{text}</td>'
    number = lambda entry, key, digits: (f"{entry[key]:.{digits}f}" if entry and entry.get(key) is not None else "-")
    patch = lambda entry: (str(entry["largest_wrong_patch_pixels"]) if entry and entry.get("largest_wrong_patch_pixels") is not None else "-")
    rows = []
    for size in sizes:
        ours, amp = (load(RESULTS / "accuracy" / f"{size}_{kind}.json") for kind in ("engines", "official_amp"))
        if not ours:
            continue
        pairs = [(number(ours, "mad_x1000", 3), number(amp, "mad_x1000", 3)), (number(ours, "dtssd_x1000", 2), number(amp, "dtssd_x1000", 2)),
                 (patch(ours), patch(amp))]
        mine, theirs = [], []
        for a, b in pairs:
            better = a != "-" and b != "-" and float(a) < float(b)
            mine.append(cell(f"<b>{a}</b>" if better else a))
            theirs.append(cell(b))
        still = number(ours.get("still_image"), "mad_x1000", 3)
        rows += [f"<tr><td>{_size_name(size)}</td><td>{OFFICIAL}, default mixed precision</td>" + "".join(theirs) + cell("-") + "</tr>",
                 f"<tr><td></td><td><b>{OURS}</b></td>" + "".join(mine) + cell(still) + "</tr>"]
    return "\n".join(head + rows + ["</tbody>", "</table>"]) if rows else ""


def _int8_speeds(results: Dict[str, Dict]) -> Dict[str, Dict[str, tuple]]:
    """For each size and INT8 level: (frames per second of the video loop, its gain over the
    FP16 engines as a fraction), with the FP16 engines' frame rate under "fp16"."""
    out = {}
    for size, r in results.items():
        loop = lambda key: timing.frame_rate(r.get(key, {}).get("video", {}).get("with_lookahead", {}).get("ms_per_frame"))
        base = loop("engines")
        if base is None:
            continue
        out[size] = {"fp16": (base, 0.0)}
        for level, key in timing.INT8_KEYS.items():
            fps = loop(key)
            if fps is not None:
                out[size][level] = (fps, fps / base - 1.0)
    return out


def int8_levels(results: Dict[str, Dict]) -> str:
    """The README's table of the two INT8 levels, with the measured range of each one's gain."""
    speeds = _int8_speeds(results)

    def gain(level: str) -> str:
        gains = [100.0 * s[level][1] for s in speeds.values() if level in s]
        if not gains:
            return "not measured"
        return (f"{min(gains):.0f}% to {max(gains):.0f}% faster" if round(min(gains)) != round(max(gains))
                else f"about {max(gains):.0f}% faster")

    def mattes(kind: str) -> str:
        """What the accuracy checks say about a level's mattes: whether any frame has a wrong patch,
        and whether the mattes are closer to FP32 than the official mixed precision's."""
        measured = {size: a for size in results if (a := load(RESULTS / "accuracy" / f"{size}_{kind}.json"))}
        if not measured:
            return "not measured"
        bad = [size for size, a in measured.items() if a.get("frames_with_wrong_patch")]
        count = f"the {len(measured)} sizes" if len(measured) > 1 else "the size measured"
        if bad:
            return (f"**not stable at high resolution**: wrongly matted patches at {', '.join(_size_name(b) for b in bad)} "
                    "(see the warning)")
        amp = {size: load(RESULTS / "accuracy" / f"{size}_official_amp.json") for size in measured}
        closer = all(amp[size] and a["mad_x1000"] < amp[size]["mad_x1000"] for size, a in measured.items())
        return (f"no wrong patch at any of {count}" + (", and still closer to the full-precision model than the official "
                                                         "mixed precision is" if closer else ""))
    return "\n".join([
        "| Level | In INT8 | Video, over the five sizes | The mattes |",
        "|:--|:--|:--|:--|",
        f"| `--int8` | the fusers of the mask encoder and of the decoder, and the object transformer's convolutions | {gain('safe')} "
        f"| {mattes('int8')} |",
        f"| `--int8 encoder` | the third stage of the frame encoder as well | {gain('encoder')} "
        f"| {mattes('int8_encoder')} |"])


def int8_summary(results: Dict[str, Dict], sizes) -> str:
    """What the INT8 engines measured here did at each size: speed, and the largest wrong patch
    of the mattes against the official model in FP32, next to the default engines'."""
    speeds = _int8_speeds(results)
    kinds = (("fp16", "engines"), ("safe", "int8"), ("encoder", "int8_encoder"))
    head = ["<table>", "<thead>",
            '<tr><th align="left">Resolution</th><th align="left">Engines</th><th>FPS</th>'
            "<th>Largest wrong patch (pixels)</th><th>Frames with a wrong patch</th></tr>",
            "</thead>", "<tbody>"]
    cell = lambda text: f'<td align="right">{text}</td>'
    names = {"fp16": "default", "safe": "<code>--int8</code>", "encoder": "<code>--int8 encoder</code>"}
    rows = []
    for size in sizes:
        if size not in speeds or not any(level in speeds[size] for level in ("safe", "encoder")):
            continue
        for level, kind in kinds:
            accuracy = load(RESULTS / "accuracy" / f"{size}_{kind}.json") or {}
            speed = speeds[size].get(level)
            if speed is None:
                continue
            fps = f"{speed[0]:.1f}" + (f" ({100.0 * speed[1]:+.0f}%)" if level != "fp16" else "")
            patch = accuracy.get("largest_wrong_patch_pixels")
            wrong = accuracy.get("frames_with_wrong_patch")
            rows.append(f"<tr><td>{_size_name(size) if level == 'fp16' else ''}</td><td>{names[level]}</td>" + cell(fps)
                        + cell("-" if patch is None else (f"<b>{patch}</b>" if patch >= 100 else str(patch)))
                        + cell("-" if wrong is None else (f"<b>{wrong} of {accuracy.get('frames', '?')}</b>" if wrong
                                                          else f"{wrong} of {accuracy.get('frames', '?')}")) + "</tr>")
    if not rows:
        return ""
    return ("\n".join(head + rows + ["</tbody>", "</table>"]) + "\n\n"
            "FPS is the video loop, as in the chart, with the gain over the default engines. A wrong patch is a group of "
            "touching pixels whose alpha is off by more than a quarter against the official model in FP32; a frame "
            "counts as having one from 100 pixels up, and such patches and the frames that have them are bold.")


# The picture under the title: video frame rates as bars. One accent colour for the engines and a
# neutral grey for the official model (blue and grey stay apart for every kind of colour vision:
# checked with a palette validator against both page colours), every bar with its value.
# Each picture brings its own surface, the colour of GitHub's page in that theme: a viewer that
# shows the light picture on a dark page (it ignores the README's <picture>, or reports another
# colour scheme than it draws in) then shows a light card, and not dark text on a dark page.
CHART_COLOURS = {False: {"ours": "#257de0", "official": "#8c8c8c", "text": "#1f2328", "quiet": "#666666", "axis": "#c2c2c2",
                         "surface": "#ffffff"},
                 True: {"ours": "#338ced", "official": "#8c8c8c", "text": "#f0f0f0", "quiet": "#9c9c9c", "axis": "#474747",
                        "surface": "#0d1117"}}
CHART_PADDING = 18  # between the surface's edge and the drawing


def speed_chart(results: Dict[str, Dict], dark: bool = False, preliminary: bool = False) -> str:
    """An SVG of the video frame rates at each size, the official model above the engines."""
    rows = []
    for size, r in results.items():
        theirs, ours = chart_figures(r)["fps"]["video"]
        if theirs is not None and ours is not None:
            rows.append((size, theirs, ours))
    if not rows:
        return ""
    c = CHART_COLOURS[dark]
    width, left, right, top, bar, gap, pitch = 830, 132, 64, 104, 16, 2, 58
    height = top + pitch * len(rows) + 14
    top_value = max(max(theirs, ours) for _, theirs, ours in rows)
    scale = (width - left - right) / top_value
    font = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
    gpu = next(iter(results.values())).get("gpu", "one GPU").replace("NVIDIA GeForce ", "an ")
    repeats = next(iter(results.values())).get("repeats", "several")

    def bar_path(x: float, y: float, length: float) -> str:  # square at the baseline, rounded at the data end
        radius = min(4.0, length / 2)
        return (f"M{x:.1f},{y:.1f} h{length - radius:.1f} a{radius:.1f},{radius:.1f} 0 0 1 {radius:.1f},{radius:.1f} "
                f"v{bar - 2 * radius:.1f} a{radius:.1f},{radius:.1f} 0 0 1 -{radius:.1f},{radius:.1f} H{x:.1f} z")

    pad = CHART_PADDING
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width + 2 * pad} {height + 2 * pad}" '
           f'width="{width + 2 * pad}" height="{height + 2 * pad}" font-family="{font}" role="img" aria-labelledby="t d">',
           f'<title id="t">Video matting speed of {OFFICIAL} and {OURS} on {gpu}</title>',
           '<desc id="d">' + "; ".join(f"{_size_name(size)}: {OFFICIAL} {theirs:.1f} FPS, {OURS} {ours:.1f} FPS"
                                       for size, theirs, ours in rows) + "</desc>",
           f'<rect width="{width + 2 * pad}" height="{height + 2 * pad}" rx="10" fill="{c["surface"]}"/>',
           f'<g transform="translate({pad},{pad})">',
           f'<text x="0" y="20" font-size="17" font-weight="600" fill="{c["text"]}">Video matting speed on {gpu}</text>',
           f'<text x="0" y="42" font-size="13" fill="{c["quiet"]}">{"Preliminary figures. " if preliminary else ""}'
           f'Frames per second of the matting loop, frames already on the GPU; average of {repeats} warmed runs. '
           'Longer is better.</text>',
           f'<rect x="0" y="62" width="12" height="12" rx="2" fill="{c["official"]}"/>',
           f'<text x="18" y="72.5" font-size="13" fill="{c["text"]}">{OFFICIAL}, official PyTorch</text>',
           f'<rect x="212" y="62" width="12" height="12" rx="2" fill="{c["ours"]}"/>',
           f'<text x="230" y="72.5" font-size="13" fill="{c["text"]}">{OURS}, TensorRT</text>']
    for index, (size, theirs, ours) in enumerate(rows):
        y = top + index * pitch
        out += [f'<text x="{left - 14}" y="{y + bar + 1 - 3:.1f}" font-size="14" font-weight="600" text-anchor="end" '
                f'fill="{c["text"]}">{_size_name(size)}</text>',
                f'<text x="{left - 14}" y="{y + bar + 1 + 15:.1f}" font-size="12" text-anchor="end" '
                f'fill="{c["quiet"]}">{ours / theirs:.1f}\u00d7 faster</text>']
        for offset, value, colour, weight in ((0, theirs, c["official"], "400"), (bar + gap, ours, c["ours"], "600")):
            length = max(2.0, value * scale)
            out += [f'<path d="{bar_path(left, y + offset, length)}" fill="{colour}"/>',
                    f'<text x="{left + length + 7:.1f}" y="{y + offset + bar - 4:.1f}" font-size="13" font-weight="{weight}" '
                    f'fill="{c["text"]}">{value:.1f}</text>']
    out += [f'<line x1="{left}" y1="{top - 10}" x2="{left}" y2="{top + pitch * len(rows) - 14}" stroke="{c["axis"]}" stroke-width="1"/>',
            "</g>", "</svg>"]
    return "\n".join(out) + "\n"


def end_to_end() -> str:
    """The two whole commands, from start to finish (tools/end_to_end.py): on the test clip, and
    where it was measured on a longer one too, with what each further frame costs."""
    measured = load(RESULTS / "end_to_end.json") or {}
    sizes = {}
    for key, r in measured.items():
        sizes.setdefault(key.partition(":")[0], []).append(r)
    parts, further = [], []
    for size, runs in sizes.items():
        runs.sort(key=lambda r: r["frames"])
        for index, r in enumerate(runs):
            theirs, ours = r["official_mean_seconds"], r["ours_mean_seconds"]
            if index == 0:
                parts.append(f"{theirs:.1f} s for the official script and {ours:.1f} s for `run` on the {r['frames']}-frame test "
                             f"clip at {_size_name(size)} ({theirs / ours:.1f}\u00d7)")
            else:
                parts.append(f"{theirs:.1f} s and {ours:.1f} s on the same clip played back and forth to {r['frames']} frames "
                             f"({theirs / ours:.1f}\u00d7)")
        if len(runs) > 1 and runs[-1]["frames"] > runs[0]["frames"]:
            frames = runs[-1]["frames"] - runs[0]["frames"]
            per = [1000.0 * (runs[-1][key] - runs[0][key]) / frames for key in ("official_mean_seconds", "ours_mean_seconds")]
            further.append(f"each further frame costs the official script {per[0]:.0f} ms and `run` {per[1]:.0f} ms"
                           + (f" at {_size_name(size)}" if len(sizes) > 1 else ""))
    if not parts:
        return ""
    repeats = next(iter(measured.values()))["repeats"]
    text = ("End to end, as a user starts them, the two whole commands take " + ", and ".join(parts) + ". That is everything: "
            "starting Python, loading the model or the engines, reading the clip, matting it and writing both output videos, "
            f"the official script with `--no_compile` (average of {repeats} runs after one that is not counted). ")
    if further:
        return text + ("Much of `run`'s time on clips this short is loading: " + "; ".join(further) + ".")
    return text + "On a clip this short most of `run`'s time is loading; once running it works at the whole tool's frame rate given above."


def convert_time(sizes) -> str:
    """A sentence on how long the conversions behind the measurements took, from their records."""
    records = {size: record for size in sizes if (record := (load(WORK / size / "model.json") or {}).get("conversion"))}
    if not records:
        return ""
    totals = {size: sum(record["minutes"].values()) for size, record in records.items()}
    engines = {size: record["minutes"].get("build") for size, record in records.items()}
    low, high = min(totals, key=totals.get), max(totals, key=totals.get)
    text = (f"On the RTX 3080 the conversions behind the figures below took from {totals[low]:.0f} minutes "
            f"({_size_name(low)}) to {totals[high]:.0f} minutes ({_size_name(high)}) each")
    options = next(iter(records.values())).get("options", {})
    rounds = str(options.get("rounds", 1))
    if rounds != "1" and all(engines.values()):
        text += (f", with `--rounds {rounds}`" + (" and both INT8 levels" if next(iter(records.values())).get("int8") else "")
                 + f"; of that, building the ten engines {rounds} times over took {engines[low]:.0f} to {engines[high]:.0f} "
                 "minutes, so expect about half of it with the default settings")
    return (text + ". `--opt-level 3 --strategies auto` took 4 minutes at 1280\u00d7720 and 12 minutes at 3840\u00d72160 instead, "
            "for engines within half a percent of these in speed ([the quick build](docs/MEASUREMENTS.md#quick-build)), so "
            "start with that.")


def setup(results: Dict[str, Dict]) -> str:
    first = next(iter(results.values()))
    built = {size: build_options(size) for size in results}
    kinds = {json.dumps(b, sort_keys=True) for b in built.values()}
    text = f"Measured on an {first.get('gpu', 'unknown GPU')}"
    if first.get("system"):
        text += f" under {first['system']}"
    if first.get("driver"):
        text += f" (driver {first['driver']})"
    some = next(iter(built.values()))
    if some:
        text += f", with TensorRT {some['tensorrt']} and PyTorch {some['torch']}"
    text += f", {first.get('repeats', '?')} timed runs per measurement."
    if len(kinds) == 1 and some:
        strategies = "every strategy" if some["strategies"] == "all" else "the builder's own choice of strategy"
        rounds = f", {some['rounds']} rounds" if str(some["rounds"]) != "1" else ""
        text += f" The engines were built at optimisation level {some['opt_level']} with {strategies}{rounds}."
    else:
        text += " The engines of the sizes were not all built with the same options (see each `model.json`)."
    return text


def conversion_table(sizes) -> str:
    """How long `convert` took for each size, from the record a whole conversion leaves in model.json."""
    steps = (("export", "Export"), ("build", "Engines"), ("calibration", "Calibration"), ("int8_build", "INT8 engines"))
    rows, commands = [], set()
    for size in sizes:
        record = (load(WORK / size / "model.json") or {}).get("conversion")
        if not record:
            continue
        minutes, options = record["minutes"], record.get("options", {})
        rows.append(f"| {size} | " + " | ".join(f"{minutes[key]:.0f}" if key in minutes else "-" for key, _ in steps)
                    + f" | {sum(minutes.values()):.0f} |")
        flags = [f"--opt-level {options['opt_level']}"] if str(options.get("opt_level", 5)) != "5" else []
        flags += [f"--strategies {options['strategies']}"] if options.get("strategies", "all") != "all" else []
        flags += ["--fresh-timings"] if options.get("fresh_timings") == "True" else []
        flags += [f"--rounds {options['rounds']}"] if str(options.get("rounds", 1)) != "1" else []
        flags += [f"--int8{'' if record['int8'] == 'safe' else ' ' + record['int8']}"] if record.get("int8") else []
        commands.add(" ".join(["convert --width W --height H"] + flags))
    if not rows:
        return ""
    how = f"`{commands.pop()}`" if len(commands) == 1 else "`convert`, with options that differ between the sizes (see each `model.json`)"
    return (f"What a conversion takes: minutes of {how} on this machine, step by step.\n\n"
            "| Size | " + " | ".join(title for _, title in steps) + " | In all |\n|---" * 1 + "|---" * (len(steps) + 1) + "|\n"
            + "\n".join(rows))


def engines_table(sizes) -> str:
    lines = ["| Size | " + " | ".join(f"`{name}`" for name in NETWORKS) + " | Sum per frame | Whole loop |",
             "|---|" + "---|" * (len(NETWORKS) + 2)]
    for size in sizes:
        bench = load(RESULTS / "bench" / f"{size}.json")
        if not bench or not bench.get("engines"):
            continue
        ms = {name: bench["engines"][name]["ms_median"] for name in NETWORKS if name in bench["engines"]}
        every = ((load(WORK / size / "model.json") or {}).get("geometry") or bench.get("geometry") or {}).get("mem_every", 5)
        total = sum(v / (every if name in MEMORY_NETWORKS else 1) for name, v in ms.items())
        loop = bench.get("pipeline", {}).get("ms_mean")
        lines.append(f"| {size} | " + " | ".join(f"{ms[name]:.2f}" if name in ms else "-" for name in NETWORKS)
                     + f" | {total:.2f} | {f'{loop:.2f}' if loop else '-'} |")
    return "\n".join(lines) if len(lines) > 2 else ""


# The video network each network for still images stands in for.
STILL_COUNTERPARTS = {"decode_still": "decode", "mask_encode_still": "mask_encode", "summarize": "memorize"}


def still_engines_table(sizes) -> str:
    names = [name for still in STILL_NETWORKS
             for name in ((STILL_COUNTERPARTS[still], still) if still in STILL_COUNTERPARTS else (still,))]
    lines = ["| Size | " + " | ".join(f"`{name}`" for name in names) + " |", "|---|" + "---|" * len(names)]
    for size in sizes:
        bench = load(RESULTS / "bench" / f"{size}.json") or {}
        ms = {name: r["ms_median"] for name, r in {**bench.get("engines", {}), **bench.get("still", {})}.items()}
        if bench.get("still"):
            lines.append(f"| {size} | " + " | ".join(f"{ms[name]:.2f}" if name in ms else "-" for name in names) + " |")
    return "\n".join(lines) if len(lines) > 2 else ""


def _three(entry: Optional[Dict]) -> list:
    """Mean difference, largest difference and the temporal measure of a `validate` result."""
    if not entry:
        return ["-", "-", "-"]
    temporal = entry.get("dtssd_x1000")
    return [f"{entry['mad_x1000']:.3f}", f"{entry['max_abs']:.2f}", f"{temporal:.2f}" if temporal is not None else "-"]


def accuracy_table(sizes) -> str:
    lines = ["| Size | Engines: mean x1000 | largest | frame to frame x1000 | Still image: mean x1000 | largest "
             "| Official mixed precision: mean x1000 | largest | frame to frame x1000 |", "|---" * 9 + "|"]
    for size in sizes:
        ours, amp = (load(RESULTS / "accuracy" / f"{size}_{kind}.json") for kind in ("engines", "official_amp"))
        if not ours:
            continue
        still = ours.get("still_image")
        cells = _three(ours) + ([f"{still['mad_x1000']:.3f}", f"{still['max_abs']:.2f}"] if still else ["-", "-"])
        lines.append(f"| {size} | " + " | ".join(cells + _three(amp)) + " |")
    return "\n".join(lines) if len(lines) > 2 else ""


def int8_accuracy_table(sizes) -> str:
    """The mattes with the INT8 engines of each level, between those of the FP16 engines and of
    the official mixed precision: all against the official FP32 mattes."""
    rows = (("engines", "FP16 engines"), ("int8", "`--int8`"), ("int8_encoder", "`--int8 encoder`"),
            ("official_amp", "official mixed precision"))
    lines = ["| Size | Mattes of | Mean x1000 | Frame to frame x1000 | Pixels off by more than a quarter, per million "
             "| Largest wrong patch, pixels | Still image: mean x1000 |", "|---" * 7 + "|"]
    for size in sizes:
        results = {kind: load(RESULTS / "accuracy" / f"{size}_{kind}.json") for kind, _ in rows}
        if not (results["int8"] or results["int8_encoder"]):
            continue
        for kind, title in rows:
            r = results[kind]
            if not r:
                continue
            mean, _, temporal = _three(r)
            quarter, patch, still = (r.get(key) for key in ("pixels_off_by_more_than_64_of_255", "largest_wrong_patch_pixels",
                                                            "still_image"))
            lines.append(f"| {size} | {title} | {mean} | {temporal} | {f'{1e6 * quarter:.1f}' if quarter is not None else '-'} "
                         f"| {patch if patch is not None else '-'} | {f'{still['mad_x1000']:.3f}' if still else '-'} |")
    return "\n".join(lines) if len(lines) > 2 else ""


def int8_engines_table(sizes) -> str:
    """Engine by engine: one run in FP16 and in INT8, as the build timed the two against each
    other (from the build records)."""
    lines = ["| Size | " + " | ".join(f"`{name}`" for name in INT8_NETWORKS) + " |", "|---" * (len(INT8_NETWORKS) + 1) + "|"]
    for size in sizes:
        record = (load(WORK / size / "model.json") or {}).get("builds", {}).get("engines", {}).get("int8", {})
        cells = []
        for name in INT8_NETWORKS:
            entry = record.get(name, {})
            old, new = entry.get("fp16_ms"), entry.get("ms")
            if not old or not new:
                cells.append("-")
            elif entry.get("kept") is False:
                cells.append(f"{old:.2f} -> {new:.2f}, not kept")
            else:
                cells.append(f"{old:.2f} -> {new:.2f} ({100 * (new / old - 1):+.0f}%)")
        if any(cell != "-" for cell in cells):
            lines.append(f"| {size} | " + " | ".join(cells) + " |")
    return "\n".join(lines) if len(lines) > 2 else ""


def noplugin(sizes) -> str:
    """What the plugin library is worth: the video loop of a model converted without it next to
    the default model's (`tools/noplugin_timing.py`; from results without that, the loop as the
    accuracy check ran it), and the accuracy of both."""
    for size in sizes:
        plain, ours = (load(RESULTS / "accuracy" / f"{size}_{kind}.json") for kind in ("noplugin", "engines"))
        timed = load(RESULTS / "timing" / f"{size}_noplugin.json")
        accuracy = (f"mean difference from the official FP32 model x1000: {plain['mad_x1000']:.3f} without and "
                    f"{ours['mad_x1000']:.3f} with" if plain and ours else "")
        if timed and "noplugin" in timed and "plugin" in timed:
            ms = lambda name, loop: timing.centre(timed[name].get(loop, {}).get("ms_per_frame"))
            without, with_it = ms("noplugin", "with_lookahead"), ms("plugin", "with_lookahead")
            single = ms("noplugin", "one_by_one"), ms("plugin", "one_by_one")
            if without and with_it:
                text = (f"At {size} the video loop takes {without:.2f} ms per frame without the library and {with_it:.2f} ms "
                        f"with it ({100 * (without / with_it - 1):.0f}% more")
                if all(single):
                    text += f"; one frame at a time, {single[0]:.2f} and {single[1]:.2f} ms"
                text += f"; average of {timed.get('repeats', '?')} warmed runs)"
                return text + (f". The {accuracy}." if accuracy else ".")
        if plain and ours and "ms_per_frame" in plain and "ms_per_frame" in ours:
            return (f"At {size} the matting loop took {plain['ms_per_frame']:.1f} ms per frame without the library "
                    f"and {ours['ms_per_frame']:.1f} ms with it ({accuracy}).")
    return ""


def fill(pages: Dict[Path, str], name: str, body: str) -> None:
    """Puts `body` into the block `name` of every page that has one."""
    pattern = re.compile(rf"(<!-- BEGIN {name} -->\n).*?(<!-- END {name} -->)", re.S)
    found = False
    for path, text in pages.items():
        if pattern.search(text):
            found = True
            if body:
                pages[path] = pattern.sub(lambda m: m.group(1) + "\n" + body.strip("\n") + "\n\n" + m.group(2), text)
    if not found:
        raise SystemExit(f"no page has a block '{name}'")


def main() -> None:
    global RESULTS
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--note", default="", help="a sentence put in front of the figures, for instance that they are preliminary")
    parser.add_argument("--results", default=None, help="read timing/, bench/ and accuracy/ from this folder instead of work/")
    args = parser.parse_args()
    if args.results:
        RESULTS = Path(args.results)
    sizes = [f"{w}x{h}" for w, h in SIZES]
    results = {size: r for size in sizes if (r := load(RESULTS / "timing" / f"{size}.json"))}
    pages = {path: path.read_text(encoding="utf-8") for path in PAGES if path.is_file()}
    before = dict(pages)
    note = f"*{args.note}*\n\n" if args.note else ""
    if results:
        tables = timing.tables(results)
        footnote = f"\n\n{tables['note']}" if tables["note"] else ""
        fill(pages, "claim", claim(results))
        fill(pages, "efficiency", note + efficiency(results))
        fill(pages, "end_to_end", end_to_end())
        fill(pages, "headline", note + headline(results) + footnote)
        fill(pages, "setup", note + setup(results))
        for name in ("video", "image", "live", "memory"):
            fill(pages, name, tables[name] + (footnote if name in ("video", "memory") else ""))
        for name in ("int8", "int8_encoder"):
            if tables.get(name):
                fill(pages, name, note + tables[name])
        for dark, name in ((False, "speed.svg"), (True, "speed_dark.svg")):
            picture = speed_chart(results, dark, preliminary=bool(args.note))
            if picture:
                (ROOT / "assets").mkdir(exist_ok=True)
                (ROOT / "assets" / name).write_text(picture, encoding="utf-8")
        fill(pages, "usage_memory", usage_memory(results))
        fill(pages, "int8_levels", int8_levels(results))
        fill(pages, "int8_summary", int8_summary(results, sizes))
    fill(pages, "evaluation", evaluation(sizes))
    fill(pages, "convert_time", convert_time(sizes))
    fill(pages, "conversion", conversion_table(sizes))
    fill(pages, "engines", engines_table(sizes))
    fill(pages, "still_engines", still_engines_table(sizes))
    fill(pages, "accuracy", accuracy_table(sizes))
    fill(pages, "int8_engines", int8_engines_table(sizes))
    fill(pages, "int8_accuracy", int8_accuracy_table(sizes))
    fill(pages, "noplugin", noplugin(sizes))
    for path, text in pages.items():
        if text != before[path]:
            path.write_text(text, encoding="utf-8")
    changed = [path.name for path, text in pages.items() if text != before[path]]
    print(f"{', '.join(changed) or 'nothing'} updated from {len(results)} timing results")


if __name__ == "__main__":
    main()
