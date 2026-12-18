"""Draws the README's overview of the six video networks (assets/pipeline.svg and
assets/pipeline_dark.svg):  python tools/pipeline_diagram.py"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Each picture brings its own surface, the colour of GitHub's page in that theme, so that a viewer
# which shows the light picture on a dark page shows a light card and not dark text on dark.
COLOURS = {False: {"net": "#eaf3fd", "net_edge": "#257de0", "store": "#f4f4f4", "store_edge": "#c2c2c2", "text": "#1f2328",
                   "quiet": "#666666", "line": "#666666", "surface": "#ffffff"},
           True: {"net": "#12304f", "net_edge": "#338ced", "store": "#21262d", "store_edge": "#474747", "text": "#f0f0f0",
                  "quiet": "#9c9c9c", "line": "#9c9c9c", "surface": "#0d1117"}}
PADDING = 18  # between the surface's edge and the drawing
FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Consolas, 'Liberation Mono', Menlo, monospace"
BOX = 44  # height of a network or a store


def diagram(dark: bool) -> str:
    c = COLOURS[dark]
    width, height = 830 + 2 * PADDING, 400 + 2 * PADDING
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
           f'font-family="{FONT}" role="img" aria-labelledby="t d">',
           '<title id="t">How a video frame goes through the six networks</title>',
           '<desc id="d">Every frame goes through encode, read, decode and mask_encode. read matches the frame against the '
           'memory bank, decode gives the alpha matte, and mask_encode updates the sensory memory. Every fifth frame, '
           'memorize adds the frame to the memory bank and deep_update refreshes the sensory memory.</desc>',
           '<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
           f'<path d="M0,0.8 L9.2,5 L0,9.2 z" fill="{c["line"]}"/></marker></defs>',
           f'<rect width="{width}" height="{height}" rx="10" fill="{c["surface"]}"/>',
           f'<g transform="translate({PADDING},{PADDING})">']

    def network(x, y, w, name, note):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{BOX}" rx="6" fill="{c["net"]}" stroke="{c["net_edge"]}" stroke-width="1.5"/>')
        out.append(f'<text x="{x + w / 2}" y="{y + 19}" font-family="{MONO}" font-size="14" font-weight="600" text-anchor="middle" '
                   f'fill="{c["text"]}">{name}</text>')
        out.append(f'<text x="{x + w / 2}" y="{y + 35}" font-size="11" text-anchor="middle" fill="{c["quiet"]}">{note}</text>')

    def store(x, y, w, name, note):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{BOX}" rx="22" fill="{c["store"]}" stroke="{c["store_edge"]}" stroke-width="1"/>')
        out.append(f'<text x="{x + w / 2}" y="{y + 19}" font-size="13" font-weight="600" text-anchor="middle" fill="{c["text"]}">{name}</text>')
        out.append(f'<text x="{x + w / 2}" y="{y + 35}" font-size="11" text-anchor="middle" fill="{c["quiet"]}">{note}</text>')

    def arrow(points, dashed=False):
        path = "M" + " L".join(f"{x},{y}" for x, y in points)
        dash = ' stroke-dasharray="5 4"' if dashed else ""
        out.append(f'<path d="{path}" fill="none" stroke="{c["line"]}" stroke-width="1.5" stroke-linejoin="round"{dash} marker-end="url(#a)"/>')

    def label(x, y, text, anchor="start", size=11, weight="400", colour="quiet"):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{c[colour]}">{text}</text>')

    top, mid, low = 96, 206, 316  # the rows: every frame, what is kept, every fifth frame
    # the rows' names
    label(0, top - 14, "EVERY FRAME", size=11, weight="600")
    label(0, mid + 26, "KEPT ON", size=11, weight="600")
    label(0, mid + 40, "THE GPU", size=11, weight="600")
    label(0, low + 19, "EVERY 5TH", size=11, weight="600")
    label(0, low + 33, "FRAME", size=11, weight="600")
    # every frame
    label(8, top + 27, "Frame", size=13, weight="600", colour="text")
    arrow([(54, top + 22), (108, top + 22)])
    network(110, top, 124, "encode", "features and keys")
    arrow([(234, top + 22), (270, top + 22)])
    network(272, top, 124, "read", "matches the memory")
    arrow([(396, top + 22), (432, top + 22)])
    network(434, top, 124, "decode", "makes the matte")
    arrow([(558, top + 22), (594, top + 22)])
    network(596, top, 124, "mask_encode", "the matte's features")
    arrow([(496, top), (496, top - 34)])
    label(496, top - 42, "Alpha matte", anchor="middle", size=13, weight="600", colour="text")
    # what is kept
    store(248, mid, 172, "Memory bank", "first frame + 4 latest entries")
    store(456, mid, 264, "Sensory memory", "what the model carries from frame to frame")
    arrow([(334, mid), (334, top + BOX + 2)])
    arrow([(496, mid), (496, top + BOX + 2)])
    arrow([(658, top + BOX), (658, mid - 2)])
    label(342, mid - 26, "read")
    label(504, mid - 26, "read")
    label(666, mid - 26, "updated")
    # every fifth frame
    network(272, low, 124, "memorize", "a new memory entry")
    network(526, low, 124, "deep_update", "a deeper refresh")
    arrow([(334, low), (334, mid + BOX + 2)])
    arrow([(588, low), (588, mid + BOX + 2)])
    arrow([(720, top + 22), (770, top + 22), (770, low + 22), (652, low + 22)], dashed=True)
    arrow([(770, low + 22), (770, low + 66), (334, low + 66), (334, low + BOX + 2)], dashed=True)
    label(778, mid + 26, "the", size=11)
    label(778, mid + 40, "matte's", size=11)
    label(778, mid + 54, "features", size=11)
    out += ["</g>", "</svg>"]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    (ROOT / "assets").mkdir(exist_ok=True)
    for dark, name in ((False, "pipeline.svg"), (True, "pipeline_dark.svg")):
        (ROOT / "assets" / name).write_text(diagram(dark), encoding="utf-8")
        print("written", ROOT / "assets" / name)
