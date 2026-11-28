"""Shared helpers: palette, the geometric logo master, headless-Chromium rasteriser."""
import math
import json, os, subprocess, tempfile
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)
G = json.load(open(os.path.join(HERE, "logo_geometry.json")))   # written by fit_logo_geometry.py
SIZE = G["size"]

LIME = "#86C232"       # sampled from the logo (agent-runbooks/atlas-brand.md)
LIME_ALT = "#82C232"
GREEN_DARK = "#446E19"
CHARCOAL = "#222629"
CHARCOAL_DEEP = "#181C1F"
CHARCOAL_LIFT = "#2C3237"
STEEL = "#556D79"
GREY = "#686868"
OFFWHITE = "#F3F5F4"
MUTED_ON_DARK = "#9FAAB0"
FONT = "system-ui,-apple-system,'Segoe UI',Roboto,'Liberation Sans',Arial,sans-serif"

def _f(v):
    return ("%.3f" % v).rstrip("0").rstrip(".")


def _circle(cx, cy, r, clockwise=True):
    s = 1 if clockwise else 0
    return f"M{_f(cx-r)},{_f(cy)}a{_f(r)},{_f(r)} 0 1,{s} {_f(2*r)},0a{_f(r)},{_f(r)} 0 1,{s} {_f(-2*r)},0Z"


def logo_path(inset=0.0):
    """The whole logo as one path for fill-rule nonzero: ring (outer circle clockwise, inner circle
    counter-clockwise), node discs and strut rectangles, each drawn clockwise so they union.
    `inset` moves every edge inward by that many logo pixels."""
    ring, w, r = G["ring"], G["line_width"], G["node_radius"]
    d = _circle(ring["cx"], ring["cy"], ring["r"] + w / 2 - inset) + _circle(ring["cx"], ring["cy"], ring["r"] - w / 2 + inset, False)
    for x, y in G["nodes"]:
        d += _circle(x, y, r - inset)
    hw = w / 2 - inset
    for ax, ay, bx, by in G["struts"]:
        dx, dy = bx - ax, by - ay
        L = math.hypot(dx, dy)
        nx, ny = -dy / L * hw, dx / L * hw
        pts = [(ax + nx, ay + ny), (bx + nx, by + ny), (bx - nx, by - ny), (ax - nx, ay - ny)]
        area = sum(pts[i][0] * pts[(i + 1) % 4][1] - pts[(i + 1) % 4][0] * pts[i][1] for i in range(4))
        if area < 0:                       # keep the same winding as the clockwise circles (y down)
            pts.reverse()
        d += "M" + "L".join(f"{_f(x)},{_f(y)}" for x, y in pts) + "Z"
    return d


LOGO_D = logo_path()


def _gain(hexcol, g):
    return "#%02x%02x%02x" % tuple(min(255, round(int(hexcol[i:i + 2], 16) * g)) for i in (1, 3, 5))


def logo_defs():
    stops = "".join(f'<stop offset="{o}" stop-color="{c}"/>' for o, c in G["fill_stops"])
    hi = "".join(f'<stop offset="{o}" stop-color="{_gain(c, G["highlight"]["gain"])}"/>' for o, c in G["fill_stops"])
    grad = 'gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="0" y2="%d"' % SIZE
    return (f'<linearGradient id="atlasGrad" {grad}>{stops}</linearGradient>'
            f'<linearGradient id="atlasGradHi" {grad}>{hi}</linearGradient>'
            f'<path id="atlasLogoPath" d="{LOGO_D}"/>'
            # Shaded mark: near-black edge line, lighter inner line, then the fill, as in the original.
            f'<g id="atlasLogo"><use href="#atlasLogoPath" fill="{G["rim"]["color"]}"/>'
            f'<path d="{logo_path(G["rim"]["depth"])}" fill="url(#atlasGradHi)"/>'
            f'<path d="{logo_path(G["highlight"]["depth"])}" fill="url(#atlasGrad)"/></g>')


def logo_use(x, y, size, fill=None, extra=""):
    """Place the logo with its top-left at (x, y), scaled uniformly to `size`.
    With `fill` set, draw a flat single-colour silhouette instead of the shaded original."""
    s = size / SIZE
    tr = f'transform="translate({_f(x)},{_f(y)}) scale({_f(s)})"'
    if fill:
        return f'<use href="#atlasLogoPath" {tr} fill="{fill}" {extra}/>'
    return f'<use href="#atlasLogo" {tr} {extra}/>'


def svg(w, h, body, defs=""):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">'
            f'<defs>{logo_defs()}{defs}</defs>{body}</svg>')

CHROME = os.path.expanduser(os.environ.get("ATLAS_CHROME",
    "~/.cache/ms-playwright/chromium_headless_shell-1248/chrome-headless-shell-linux64/chrome-headless-shell"))

def render(svg_text, out_png, w, h, scale=1.0, opaque=False):
    """Rasterise an SVG to PNG at (w*scale, h*scale). Transparent unless opaque.
    Draws at an integer device scale of at least 2x the target and downsamples with Lanczos;
    the headless shell ignores device scale factors below 1."""
    import math
    f = max(2, math.ceil(scale * 2))
    with tempfile.TemporaryDirectory() as td:
        html = os.path.join(td, "a.html")
        open(html, "w").write(
            "<!doctype html><meta charset=utf-8><style>html,body{margin:0;background:transparent}"
            f"svg{{display:block;width:{w}px;height:{h}px}}</style>" + svg_text)
        tmp = os.path.join(td, "o.png")
        subprocess.run([CHROME, "--no-sandbox", "--hide-scrollbars", "--default-background-color=00000000",
                        f"--force-device-scale-factor={f}", f"--window-size={w},{h}",
                        f"--screenshot={tmp}", "file://" + html], capture_output=True, check=True)
        im = Image.open(tmp).convert("RGBA")
        assert im.size == (w * f, h * f), (im.size, w, h, f)
        tw, th = round(w * scale), round(h * scale)
        # Premultiply before resampling so transparent pixels do not darken the edges.
        im = im.convert("RGBa").resize((tw, th), Image.LANCZOS).convert("RGBA")
        if opaque:
            im = im.convert("RGB")
        os.makedirs(os.path.dirname(out_png), exist_ok=True)
        im.save(out_png, optimize=True)
    return im

def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").write(text)
