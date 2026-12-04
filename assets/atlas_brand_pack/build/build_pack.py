"""Build the Atlas brand pack for the Inkling app and Companion Host.

Run fit_logo_geometry.py first (writes logo_geometry.json), then this script. Needs Pillow, numpy and a
headless Chromium (path in ATLAS_CHROME, see common.py). Every asset is drawn from the supplied
Atlas logo and background artwork in brand/atlas/; colours follow agent-runbooks/atlas-brand.md.
"""
import base64, io, math, os, random, sys
import numpy as np
from PIL import Image, ImageFilter, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

BRAND = os.environ.get("ATLAS_BRAND_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
out = lambda *p: os.path.join(PACK, *p)
RFONT = "'Liberation Sans',Arial,Helvetica,sans-serif"   # metric-compatible system sans used for PNG renders


def text(x, y, s, size=28, fill=OFFWHITE, weight=700, anchor="middle", spacing=0, caps=False, font=FONT):
    st = f'letter-spacing:{spacing}em;' + ('text-transform:uppercase;' if caps else '')
    return (f'<text x="{x}" y="{y}" font-family="{font}" font-size="{size}" font-weight="{weight}" '
            f'fill="{fill}" text-anchor="{anchor}" style="{st}">{s}</text>')


# ----------------------------------------------------------------------------- logo
def build_logo():
    shaded = svg(300, 300, logo_use(0, 0, 300))
    write(out("logo", "atlas_logo.svg"), shaded)
    mono = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 300 300" width="300" height="300">'
            f'<path d="{LOGO_D}" fill="currentColor"/></svg>')
    write(out("logo", "atlas_logo_mono.svg"), mono)
    for n in (512, 1024):
        render(shaded, out("logo", f"atlas_logo_{n}.png"), 300, 300, scale=n / 300)


# ----------------------------------------------------------------------------- launcher
DENS = {"mdpi": 1, "hdpi": 1.5, "xhdpi": 2, "xxhdpi": 3, "xxxhdpi": 4}
LOGO_FRAC = 252 / 432          # logo diameter inside the 264/432 (66 dp of 108 dp) safe zone

BG_DEFS = (f'<radialGradient id="bg" cx="50%" cy="42%" r="75%"><stop offset="0" stop-color="{CHARCOAL_LIFT}"/>'
           f'<stop offset="0.6" stop-color="{CHARCOAL}"/><stop offset="1" stop-color="{CHARCOAL_DEEP}"/></radialGradient>'
           f'<radialGradient id="halo" cx="50%" cy="50%" r="50%"><stop offset="0" stop-color="{LIME}" stop-opacity=".16"/>'
           f'<stop offset="1" stop-color="{LIME}" stop-opacity="0"/></radialGradient>'
           '<filter id="soft" x="-20%" y="-20%" width="140%" height="140%"><feGaussianBlur stdDeviation="5"/></filter>')


def launcher_layers(n=432):
    size = n * LOGO_FRAC
    o = (n - size) / 2
    bg = f'<rect width="{n}" height="{n}" fill="url(#bg)"/><circle cx="{n/2}" cy="{n/2}" r="{n*0.36}" fill="url(#halo)"/>'
    shadow = logo_use(o, o + n * 0.012, size, fill="#000", extra='opacity=".45" filter="url(#soft)"')
    fg = shadow + logo_use(o, o, size)
    mono = logo_use(o, o, size, fill="#FFFFFF")
    return bg, fg, mono


def build_android():
    bg, fg, mono = launcher_layers()
    res = out("android", "res")
    for d, k in DENS.items():
        s = k / 4
        base = os.path.join(res, f"mipmap-{d}")
        render(svg(432, 432, bg, BG_DEFS), os.path.join(base, "ic_launcher_background.png"), 432, 432, s, opaque=True)
        render(svg(432, 432, fg, BG_DEFS), os.path.join(base, "ic_launcher_foreground.png"), 432, 432, s)
        render(svg(432, 432, mono, BG_DEFS), os.path.join(base, "ic_launcher_monochrome.png"), 432, 432, s)
        # Legacy (pre-API 26) icons: 48 dp, cropped from the 72 dp visible area of the adaptive layers.
        lw = 288
        inner = f'<g transform="translate(-72,-72)">{bg}{fg}</g>'
        sq = f'<clipPath id="m"><rect x="12" y="12" width="264" height="264" rx="58"/></clipPath><g clip-path="url(#m)">{inner}</g>'
        rd = f'<clipPath id="m"><circle cx="144" cy="144" r="138"/></clipPath><g clip-path="url(#m)">{inner}</g>'
        render(svg(lw, lw, sq, BG_DEFS), os.path.join(base, "ic_launcher.png"), lw, lw, 48 * k / lw)
        render(svg(lw, lw, rd, BG_DEFS), os.path.join(base, "ic_launcher_round.png"), lw, lw, 48 * k / lw)
    adaptive = ('<?xml version="1.0" encoding="utf-8"?>\n'
                '<adaptive-icon xmlns:android="http://schemas.android.com/apk/res/android">\n'
                '    <background android:drawable="@mipmap/ic_launcher_background" />\n'
                '    <foreground android:drawable="@mipmap/ic_launcher_foreground" />\n'
                '    <monochrome android:drawable="@mipmap/ic_launcher_monochrome" />\n'
                '</adaptive-icon>\n')
    write(os.path.join(res, "mipmap-anydpi-v26", "ic_launcher.xml"), adaptive)
    write(os.path.join(res, "mipmap-anydpi-v26", "ic_launcher_round.xml"), adaptive)
    # The three 432 px masters, flat, as the brief names them.
    for name in ("foreground", "background", "monochrome"):
        Image.open(os.path.join(res, "mipmap-xxxhdpi", f"ic_launcher_{name}.png")).save(
            out("android", f"ic_launcher_{name}_432.png"), optimize=True)
    # Play Store icon: 512 px, full bleed, no alpha (Play applies its own mask).
    inner = f'<g transform="translate(-72,-72)">{bg}{fg}</g>'
    render(svg(288, 288, inner, BG_DEFS), out("android", "play", "play_store_icon_512.png"), 288, 288, 512 / 288, opaque=True)
    build_feature_graphic()
    build_launcher_preview(bg, fg, mono)


def background_data_uri(w):
    im = Image.open(os.path.join(BRAND, "atlas-background.png")).convert("RGB")
    im = im.resize((w, round(im.size[1] * w / im.size[0])), Image.LANCZOS)
    b = io.BytesIO(); im.save(b, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode(), im.size


def build_feature_graphic():
    uri, (bw, bh) = background_data_uri(1024)
    defs = (BG_DEFS + f'<linearGradient id="veil" x1="0" x2="1" y1="0" y2="0"><stop offset="0" stop-color="{CHARCOAL_DEEP}" stop-opacity=".93"/>'
            f'<stop offset=".62" stop-color="{CHARCOAL_DEEP}" stop-opacity=".86"/><stop offset="1" stop-color="{CHARCOAL_DEEP}" stop-opacity=".62"/></linearGradient>'
            '<filter id="glow" x="-40%" y="-40%" width="180%" height="180%"><feGaussianBlur stdDeviation="16"/></filter>')
    L, lx, ly = 268, 96, 116
    body = (f'<image href="{uri}" x="0" y="{(500-bh)/2}" width="{bw}" height="{bh}"/>'
            f'<rect width="1024" height="500" fill="url(#veil)"/>'
            + logo_use(lx, ly, L, fill=LIME, extra='opacity=".42" filter="url(#glow)"')
            + logo_use(lx, ly, L)
            + text(430, 196, "ATLAS 3DSS", 22, LIME, 700, "start", 0.14, font=RFONT)
            + text(426, 282, "Atlas Inkling", 92, "#FFFFFF", 700, "start", -0.01, font=RFONT)
            + f'<rect x="430" y="312" width="150" height="8" fill="{LIME}"/>')
    render(svg(1024, 500, body, defs), out("android", "play", "play_feature_graphic_1024x500.png"), 1024, 500, opaque=True)


def build_launcher_preview(bg, fg, mono):
    """Contact sheet: the adaptive layers under circle, squircle and rounded-square masks, plus themed."""
    cells = []
    masks = [("circle", '<circle cx="144" cy="144" r="144"/>'),
             ("squircle", '<rect width="288" height="288" rx="96"/>'),
             ("rounded square", '<rect width="288" height="288" rx="48"/>')]
    x = 60
    for i, (name, m) in enumerate(masks):
        cells.append(f'<clipPath id="c{i}">{m}</clipPath><g transform="translate({x},60)"><g clip-path="url(#c{i})">'
                     f'<g transform="translate(-72,-72)">{bg}{fg}</g></g></g>' + text(x + 144, 396, name, 22, MUTED_ON_DARK, 400, font=RFONT))
        x += 340
    for j, (bgc, fgc, name) in enumerate([("#DCE8C9", "#2F4A12", "themed, light"), ("#2B3A1C", "#CFE8A6", "themed, dark")]):
        cells.append(f'<clipPath id="t{j}"><circle cx="144" cy="144" r="144"/></clipPath><g transform="translate({x},60)"><g clip-path="url(#t{j})">'
                     f'<rect width="288" height="288" fill="{bgc}"/><g transform="translate(-72,-72)">'
                     + mono.replace('fill="#FFFFFF"', f'fill="{fgc}"') + '</g></g></g>' + text(x + 144, 396, name, 22, MUTED_ON_DARK, 400, font=RFONT))
        x += 340
    w = x - 52 + 60
    body = f'<rect width="{w}" height="440" fill="#111416"/>' + "".join(cells)
    render(svg(w, 440, body, BG_DEFS), out("previews", "launcher_masks_preview.png"), w, 440)


# ----------------------------------------------------------------------------- desktop companion host
def host_icon(n=256, badge=True):
    L = n * (0.60 if badge else 0.66)
    o = (n - L) / 2
    oy = o - (n * 0.03 if badge else 0)
    r = n * 0.215
    b = (f'<clipPath id="hc"><rect width="{n}" height="{n}" rx="{r}"/></clipPath><g clip-path="url(#hc)">'
         f'<rect width="{n}" height="{n}" fill="url(#bg)"/><circle cx="{n/2}" cy="{n/2}" r="{n*0.40}" fill="url(#halo)"/></g>'
         f'<rect x="{n*0.006}" y="{n*0.006}" width="{n*0.988}" height="{n*0.988}" rx="{r}" fill="none" stroke="#FFFFFF" stroke-opacity=".08" stroke-width="{n*0.012}"/>'
         + logo_use(o, oy, L))
    if badge:
        # "Host" mark: three stacked array bars on a lime tab, bottom right.
        bw, bh = n * 0.30, n * 0.215
        bx, by = n - bw - n * 0.085, n - bh - n * 0.085
        bars = "".join(f'<rect x="{bx+bw*0.16}" y="{by+bh*(0.17+0.25*i)}" width="{bw*0.68}" height="{bh*0.15}" rx="{bh*0.05}" fill="{CHARCOAL}"/>'
                       f'<circle cx="{bx+bw*0.74}" cy="{by+bh*(0.245+0.25*i)}" r="{bh*0.04}" fill="{LIME}"/>' for i in range(3))
        b += (f'<rect x="{bx-n*0.014}" y="{by-n*0.014}" width="{bw+n*0.028}" height="{bh+n*0.028}" rx="{n*0.052}" fill="{CHARCOAL_DEEP}"/>'
              f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="{n*0.04}" fill="{LIME}"/>' + bars)
    return svg(n, n, b, BG_DEFS)


# ----------------------------------------------------------------------------- thinking spinner
def build_spinner():
    d = out("spinner")
    logo = render(svg(300, 300, logo_use(0, 0, 300)), os.path.join(d, "atlas_logo_512.png"), 300, 300, 512 / 300)
    C = 768                                   # layer canvas: 512 px logo centred with room for blur
    pad = (C - 512) // 2
    alpha = Image.new("L", (C, C), 0); alpha.paste(logo.split()[3], (pad, pad))
    # Outer glow, Atlas green #86C232: a tight and a wide blur, centred (no offset).
    tight = np.asarray(alpha.filter(ImageFilter.GaussianBlur(10))).astype(float) / 255
    wide = np.asarray(alpha.filter(ImageFilter.GaussianBlur(30))).astype(float) / 255
    ga = np.clip(0.45 * tight + 0.85 * wide, 0, 1) * 0.70
    glow = np.zeros((C, C, 4), "uint8"); glow[..., 0], glow[..., 1], glow[..., 2] = 0x86, 0xC2, 0x32
    glow[..., 3] = (ga * 255).round()
    glow = Image.fromarray(glow, "RGBA"); glow.save(os.path.join(d, "atlas_spinner_glow_768.png"), optimize=True)
    # Drop shadow: black at 50 % opacity, slightly blurred, centred. The offset is applied in the app.
    sa = np.asarray(alpha.filter(ImageFilter.GaussianBlur(7))).astype(float) / 255 * 0.5
    sh = np.zeros((C, C, 4), "uint8"); sh[..., 3] = (sa * 255).round()
    sh = Image.fromarray(sh, "RGBA"); sh.save(os.path.join(d, "atlas_spinner_shadow_768.png"), optimize=True)
    full = Image.new("RGBA", (C, C), (0, 0, 0, 0)); full.paste(logo, (pad, pad))

    def frame(angle, bgc, n=320):
        rot = lambda im: im.rotate(-angle, resample=Image.BICUBIC)
        f = Image.new("RGBA", (C, C), bgc)
        s = Image.new("RGBA", (C, C), (0, 0, 0, 0)); s.alpha_composite(rot(sh), (0, 0))
        f.alpha_composite(Image.new("RGBA", (C, C), (0, 0, 0, 0)))
        shifted = Image.new("RGBA", (C, C), (0, 0, 0, 0)); shifted.paste(s, (0, 14), s)
        f.alpha_composite(rot(glow)); f.alpha_composite(shifted); f.alpha_composite(rot(full))
        return f.resize((n, n), Image.LANCZOS)

    for name, bgc in (("dark", (34, 38, 41, 255)), ("light", (243, 245, 244, 255))):
        frame(0, bgc, 512).convert("RGB").save(out("previews", f"spinner_composite_{name}.png"), optimize=True)
    rgb = [frame(ang, (34, 38, 41, 255), 256).convert("RGB") for ang in range(0, 360, 6)]
    # One palette for all frames, taken from a strip of evenly spaced frames. Per-frame palettes
    # are not written reliably for later frames, which corrupts their colours.
    strip = Image.new("RGB", (256 * 6, 256))
    for k in range(6):
        strip.paste(rgb[k * 10], (256 * k, 0))
    pal = strip.quantize(colors=255, method=Image.MEDIANCUT, dither=Image.NONE)
    frames = [f.quantize(palette=pal, dither=Image.FLOYDSTEINBERG) for f in rgb]
    frames[0].save(out("previews", "spinner_slow_spin.gif"), save_all=True, append_images=frames[1:],
                   duration=100, loop=0, optimize=False, disposal=1)
    rgb[0].save(out("previews", "spinner_slow_spin.webp"), save_all=True, append_images=rgb[1:], duration=100, loop=0, lossless=True)


# ----------------------------------------------------------------------------- illustrations
SW = 7                                       # line weight, matched to the logo's link thickness at scene scale
LINE = f'fill="none" stroke="{OFFWHITE}" stroke-width="{SW}" stroke-linecap="round" stroke-linejoin="round"'
LIMEL = f'fill="none" stroke="{LIME}" stroke-width="{SW}" stroke-linecap="round" stroke-linejoin="round"'
STEELL = f'fill="none" stroke="{STEEL}" stroke-width="{SW}" stroke-linecap="round" stroke-linejoin="round"'
node = lambda x, y, r=11, c=LIME: f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>'

SCENE_DEFS = (f'<linearGradient id="panel" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#282E32"/><stop offset="1" stop-color="{CHARCOAL_DEEP}"/></linearGradient>'
              f'<radialGradient id="halo" cx="50%" cy="50%" r="50%"><stop offset="0" stop-color="{LIME}" stop-opacity=".20"/><stop offset="1" stop-color="{LIME}" stop-opacity="0"/></radialGradient>'
              '<filter id="glow" x="-40%" y="-40%" width="180%" height="180%"><feGaussianBlur stdDeviation="14"/></filter>')


def mesh(w, h, seed, n=26):
    """Faint node-and-link field, an interpretation of the Atlas network background."""
    rnd = random.Random(seed)
    pts = [(rnd.uniform(0, w), rnd.uniform(0, h)) for _ in range(n)]
    s = ""
    for i, (x, y) in enumerate(pts):
        near = sorted(range(n), key=lambda j: (pts[j][0] - x) ** 2 + (pts[j][1] - y) ** 2)[1:3]
        for j in near:
            s += f'<line x1="{x:.0f}" y1="{y:.0f}" x2="{pts[j][0]:.0f}" y2="{pts[j][1]:.0f}" stroke="{STEEL}" stroke-width="2" opacity=".22"/>'
    s += "".join(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="5" fill="{STEEL}" opacity=".30"/>' for x, y in pts)
    return s


def panel(w, h, seed):
    return (f'<clipPath id="pc"><rect width="{w}" height="{h}" rx="44"/></clipPath><g clip-path="url(#pc)">'
            f'<rect width="{w}" height="{h}" fill="url(#panel)"/>{mesh(w, h, seed)}</g>'
            f'<rect x="1.5" y="1.5" width="{w-3}" height="{h-3}" rx="43" fill="none" stroke="{STEEL}" stroke-opacity=".55" stroke-width="3"/>')


def phone(x, y, w=210, h=400, logo=True):
    s = (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="34" fill="{CHARCOAL_DEEP}" stroke="{OFFWHITE}" stroke-width="{SW}"/>'
         f'<line x1="{x+w*0.38}" y1="{y+24}" x2="{x+w*0.62}" y2="{y+24}" stroke="{OFFWHITE}" stroke-width="{SW}" stroke-linecap="round"/>')
    if logo:
        L = w * 0.56
        s += f'<circle cx="{x+w/2}" cy="{y+h*0.44}" r="{L*0.85}" fill="url(#halo)"/>' + logo_use(x + (w - L) / 2, y + h * 0.44 - L / 2, L)
    return s


def mic(cx, cy, k=1.0, col=LIME):
    st = f'fill="none" stroke="{col}" stroke-width="{SW}" stroke-linecap="round" stroke-linejoin="round"'
    return (f'<rect x="{cx-13*k}" y="{cy-34*k}" width="{26*k}" height="{46*k}" rx="{13*k}" {st}/>'
            f'<path d="M{cx-26*k},{cy-4*k} a{26*k},{26*k} 0 0 0 {52*k},0" {st}/>'
            f'<line x1="{cx}" y1="{cy+22*k}" x2="{cx}" y2="{cy+38*k}" {st}/>')


def waves(cx, cy, r0, n, a0, a1, col=LIME, step=22):
    s = ""
    for i in range(n):
        r = r0 + i * step
        x0, y0 = cx + r * math.cos(math.radians(a0)), cy + r * math.sin(math.radians(a0))
        x1, y1 = cx + r * math.cos(math.radians(a1)), cy + r * math.sin(math.radians(a1))
        s += (f'<path d="M{x0:.1f},{y0:.1f} A{r},{r} 0 0 1 {x1:.1f},{y1:.1f}" fill="none" stroke="{col}" stroke-width="{SW}" '
              f'stroke-linecap="round" opacity="{1 - i * 0.28:.2f}"/>')
    return s


def gpu_card(x, y, w=250, h=52):
    s = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{CHARCOAL_DEEP}" stroke="{STEEL}" stroke-width="5"/>'
    for i in range(2):
        cx = x + 34 + i * 54
        s += f'<circle cx="{cx}" cy="{y+h/2}" r="15" fill="none" stroke="{OFFWHITE}" stroke-width="4" opacity=".85"/><circle cx="{cx}" cy="{y+h/2}" r="4" fill="{OFFWHITE}" opacity=".85"/>'
    s += "".join(f'<rect x="{x+136+i*16}" y="{y+16}" width="8" height="{h-32}" rx="3" fill="{STEEL}"/>' for i in range(4))
    s += node(x + w - 24, y + h / 2, 8)
    return s


def house_array(x, y, w=380, h=400):
    roof = h * 0.30
    s = (f'<path d="M{x},{y+roof} L{x+w/2},{y} L{x+w},{y+roof} V{y+h} H{x} Z" fill="{CHARCOAL_DEEP}" fill-opacity=".72" {LINE.replace("fill=\"none\" ", "")}/>')
    cw = w - 130
    for i in range(4):
        s += gpu_card(x + 65, y + roof + 22 + i * 62, cw, 50)
    return s


def padlock(cx, cy, k=1.0, col=LIME):
    st = f'stroke="{col}" stroke-width="{SW*0.9}" stroke-linecap="round" stroke-linejoin="round"'
    return (f'<path d="M{cx-15*k},{cy-4*k} v{-12*k} a{15*k},{15*k} 0 0 1 {30*k},0 v{12*k}" fill="none" {st}/>'
            f'<rect x="{cx-23*k}" y="{cy-4*k}" width="{46*k}" height="{34*k}" rx="{7*k}" fill="{col}"/>'
            f'<circle cx="{cx}" cy="{cy+12*k}" r="{5*k}" fill="{CHARCOAL_DEEP}"/>')


def shield_path(cx, cy, k=1.0):
    return (f'M{cx},{cy-150*k} L{cx+120*k},{cy-104*k} V{cy+6*k} C{cx+120*k},{cy+86*k} {cx+62*k},{cy+132*k} {cx},{cy+160*k} '
            f'C{cx-62*k},{cy+132*k} {cx-120*k},{cy+86*k} {cx-120*k},{cy+6*k} V{cy-104*k} Z')


def cloud(cx, cy, k=1.0, col=STEEL):
    return (f'<path d="M{cx-52*k},{cy+26*k} a{28*k},{28*k} 0 0 1 {4*k},{-55*k} a{38*k},{38*k} 0 0 1 {72*k},{-8*k} '
            f'a{30*k},{30*k} 0 0 1 {26*k},{63*k} Z" fill="none" stroke="{col}" stroke-width="{SW}" stroke-linejoin="round"/>')


def plug(x, y, col=LIME):
    """Two-pin plug pointing right, cable entering from the left at (x, y)."""
    return (f'<rect x="{x}" y="{y-24}" width="46" height="48" rx="10" fill="{col}"/>'
            f'<rect x="{x+46}" y="{y-15}" width="24" height="9" rx="3" fill="{OFFWHITE}"/><rect x="{x+46}" y="{y+6}" width="24" height="9" rx="3" fill="{OFFWHITE}"/>')


def tile(x, y, w=250, h=190):
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="26" fill="{CHARCOAL_DEEP}" stroke="{OFFWHITE}" stroke-width="{SW}"/>'
            f'<rect x="{x-9}" y="{y+h/2-34}" width="18" height="68" rx="6" fill="{CHARCOAL_DEEP}" stroke="{OFFWHITE}" stroke-width="5"/>')


def anvil(cx, cy, k=1.0, style=None):
    style = style or LINE
    P = [(-124, -34), (72, -34), (72, -8), (46, -4), (32, 12), (32, 34), (58, 58), (58, 78), (-58, 78), (-58, 58), (-32, 34), (-32, 12), (-52, -6), (-88, -12)]
    return '<path d="M' + "L".join(f"{cx+x*k:.1f},{cy+y*k:.1f}" for x, y in P) + f'Z" {style}/>'


def ledger_crystal(cx, cy, k=1.0, col=LIME, solid=True):
    """The portable ledger: a faceted block with a verified tick."""
    st = f'stroke="{col}" stroke-width="{SW}" stroke-linecap="round" stroke-linejoin="round"'
    hexp = [(0, -52), (45, -26), (45, 26), (0, 52), (-45, 26), (-45, -26)]
    pts = " ".join(f"{cx+x*k:.1f},{cy+y*k:.1f}" for x, y in hexp)
    s = f'<polygon points="{pts}" fill="{CHARCOAL_DEEP if solid else "none"}" {st}/>'
    s += f'<path d="M{cx-45*k:.1f},{cy-26*k:.1f} L{cx:.1f},{cy:.1f} L{cx+45*k:.1f},{cy-26*k:.1f} M{cx:.1f},{cy:.1f} V{cy+52*k:.1f}" fill="none" {st} opacity=".55"/>'
    s += f'<path d="M{cx-17*k:.1f},{cy-27*k:.1f} l{11*k:.1f},{11*k:.1f} l{21*k:.1f},{-22*k:.1f}" fill="none" stroke="{OFFWHITE}" stroke-width="{SW}" stroke-linecap="round" stroke-linejoin="round"/>'
    return s


def sparks(cx, cy, k=1.0):
    s = ""
    for ang, r0, r1 in ((200, 78, 108), (228, 84, 122), (312, 84, 122), (340, 78, 108), (270, 92, 128)):
        c, sn = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        s += f'<line x1="{cx+r0*k*c:.1f}" y1="{cy+r0*k*sn:.1f}" x2="{cx+r1*k*c:.1f}" y2="{cy+r1*k*sn:.1f}" {LIMEL} opacity=".8"/>'
    return s


def container_box(x, y, w=150, h=96):
    s = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" {LINE}/>'
    return s + "".join(f'<line x1="{x+w*(i+1)/6:.1f}" y1="{y+18}" x2="{x+w*(i+1)/6:.1f}" y2="{y+h-18}" {STEELL}/>' for i in range(5))


def laptop(x, y, w=150, h=96):
    return (f'<rect x="{x+16}" y="{y}" width="{w-32}" height="{h-18}" rx="9" {LINE}/>'
            f'<line x1="{x}" y1="{y+h}" x2="{x+w}" y2="{y+h}" {LINE}/>')


def scene_ledger_forge(labels):
    W, H = 1200, 900
    b = panel(W, H, 51)
    ax, ay = 330, 480                                      # anvil
    px, py = 830, 210                                      # phone
    b += f'<circle cx="{ax}" cy="{ay-130}" r="210" fill="url(#halo)"/>'
    b += sparks(ax, ay - 132) + ledger_crystal(ax, ay - 132, 1.25) + anvil(ax, ay, 1.15)
    # where it is forged: your machine, or your own container
    b += laptop(ax - 190, ay + 130) + container_box(ax + 40, ay + 130)
    b += f'<line x1="{ax-115}" y1="{ay+130}" x2="{ax-40}" y2="{ay+96}" {STEELL}/><line x1="{ax+115}" y1="{ay+130}" x2="{ax+40}" y2="{ay+96}" {STEELL}/>'
    # carried to the phone
    y = ay - 132
    b += f'<line x1="{ax+86}" y1="{y}" x2="{px-26}" y2="{y}" stroke="{LIME}" stroke-width="{SW}" stroke-dasharray="2 20" stroke-linecap="round"/>'
    b += "".join(node(x, y, 9) for x in (ax + 150, ax + 250, ax + 350))
    b += f'<path d="M{px-52},{y-20} l22,20 l-22,20" {LIMEL}/>'
    b += phone(px, py, logo=False) + f'<circle cx="{px+105}" cy="{y}" r="110" fill="url(#halo)"/>' + ledger_crystal(px + 105, y, 0.95)
    b += logo_use(px + 105 - 27, py + 296, 54)
    # no cloud
    b += cloud(1082, 112, 0.85) + f'<line x1="1034" y1="158" x2="1126" y2="66" stroke="{LIME}" stroke-width="{SW+2}" stroke-linecap="round"/>'
    if labels:
        b += text(ax, 132, "LEDGER FORGE", 26, LIME, 700, spacing=0.12, font=RFONT)
        b += text(ax - 115, ay + 272, "your machine", 26, OFFWHITE, 400, font=RFONT) + text(ax + 115, ay + 272, "your container", 26, OFFWHITE, 400, font=RFONT)
        b += text(px + 105, py + 446, "verified_ledger.sqlite", 26, MUTED_ON_DARK, 400, font=RFONT)
        b += text(600, 846, "Make your own ledger. Forged on hardware you own, carried on your phone.", 30, OFFWHITE, 400, font=RFONT)
    return svg(W, H, b, SCENE_DEFS)


def scene_welcome(labels):
    W, H = 1200, 900
    cx, cy, L = 600, 380, 320
    sats = [(250, 215, "phone", "Phone"), (950, 215, "array", "Home array"), (250, 560, "plug", "Plugs"), (950, 560, "shield", "Private")]
    b = panel(W, H, 3) + f'<circle cx="{cx}" cy="{cy}" r="330" fill="url(#halo)"/>'
    for x, y, kind, lab in sats:
        b += f'<line x1="{cx}" y1="{cy}" x2="{x}" y2="{y}" stroke="{LIME}" stroke-width="{SW}" stroke-linecap="round" opacity=".55"/>'
    b += f'<circle cx="{cx}" cy="{cy}" r="{L*0.56}" fill="{CHARCOAL_DEEP}"/>'
    b += logo_use(cx - L / 2, cy - L / 2, L, fill=LIME, extra='opacity=".35" filter="url(#glow)"') + logo_use(cx - L / 2, cy - L / 2, L)
    for x, y, kind, lab in sats:
        b += f'<circle cx="{x}" cy="{y}" r="92" fill="{CHARCOAL_DEEP}" stroke="{LIME}" stroke-width="{SW}"/>'
        if kind == "phone":
            b += f'<rect x="{x-30}" y="{y-52}" width="60" height="104" rx="13" {LINE}/><line x1="{x-9}" y1="{y+36}" x2="{x+9}" y2="{y+36}" {LINE}/>'
        elif kind == "array":
            b += "".join(f'<rect x="{x-48}" y="{y-44+i*32}" width="96" height="22" rx="6" {LINE}/>' + node(x + 32, y - 33 + i * 32, 5) for i in range(3))
        elif kind == "plug":
            b += (f'<rect x="{x-28}" y="{y-22}" width="56" height="44" rx="10" {LINE}/><line x1="{x-13}" y1="{y-22}" x2="{x-13}" y2="{y-48}" {LINE}/>'
                  f'<line x1="{x+13}" y1="{y-22}" x2="{x+13}" y2="{y-48}" {LINE}/><line x1="{x}" y1="{y+22}" x2="{x}" y2="{y+50}" {LINE}/>')
        else:
            b += f'<path d="{shield_path(x, y, 0.36)}" {LINE}/><path d="M{x-18},{y+2} l13,14 l25,-30" {LIMEL}/>'
        if labels:
            b += text(x, y + 138, lab, 30, OFFWHITE, 700, font=RFONT)
    if labels:
        b += text(600, 836, "Atlas Inkling", 56, "#FFFFFF", 700, font=RFONT)
    return svg(W, H, b, SCENE_DEFS)


def scene_bridge(labels):
    W, H = 1200, 900
    b = panel(W, H, 11)
    px, py = 120, 290
    hx, hy = 720, 280
    y = 500
    # the link
    xs = [px + 210 + 40 + i * (hx - px - 210 - 80) / 6 for i in range(7)]
    b += f'<line x1="{px+210}" y1="{y}" x2="{hx}" y2="{y}" stroke="{LIME}" stroke-width="{SW}" stroke-dasharray="2 20" stroke-linecap="round"/>'
    b += "".join(node(x, y, 9) for i, x in enumerate(xs) if i not in (2, 3, 4))
    mx = (px + 210 + hx) / 2
    b += f'<circle cx="{mx}" cy="{y}" r="104" fill="url(#halo)"/><circle cx="{mx}" cy="{y}" r="62" fill="{CHARCOAL_DEEP}" stroke="{LIME}" stroke-width="{SW}"/>' + padlock(mx, y - 8, 1.15)
    # phone: mouth (mic) and ears (sound arcs)
    b += phone(px, py) + mic(px + 105, py + 322, 1.0)
    b += waves(px + 105, py + 14, 34, 3, 215, 325)           # ears: sound arriving at the top
    b += waves(px - 6, py + 322, 26, 3, 135, 225)            # mouth: voice leaving beside the mic
    # home array
    b += house_array(hx, hy) + f'<circle cx="{hx+190}" cy="{hy+60}" r="0"/>'
    if labels:
        b += text(px + 105, 112, "PHONE", 26, LIME, 700, spacing=0.12, font=RFONT) + text(px + 105, 152, "mouth and ears", 30, OFFWHITE, 400, font=RFONT)
        b += text(hx + 190, 112, "HOME ARRAY", 26, LIME, 700, spacing=0.12, font=RFONT) + text(hx + 190, 152, "the thinking", 30, OFFWHITE, 400, font=RFONT)
        b += text(mx, y + 112, "PQ-PAIRED", 24, LIME, 700, spacing=0.12, font=RFONT)
        b += text(600, 806, "Your phone talks and listens. Your arrays at home do the work.", 32, OFFWHITE, 400, font=RFONT)
    return svg(W, H, b, SCENE_DEFS)


def scene_plugs(labels):
    W, H = 1200, 900
    b = panel(W, H, 23)
    cx, cy, L = 300, 430, 300
    ty = [200, 480]
    tx = 800
    for y0 in ty:
        yc = y0 + 95
        b += f'<path d="M{cx+L*0.42},{cy} C{cx+330},{cy} {tx-330},{yc} {tx-120},{yc}" {LIMEL}/>' + plug(tx - 122, yc) + tile(tx, y0)
    b += f'<circle cx="{cx}" cy="{cy}" r="250" fill="url(#halo)"/><circle cx="{cx}" cy="{cy}" r="{L*0.57}" fill="{CHARCOAL_DEEP}"/>'
    b += logo_use(cx - L / 2, cy - L / 2, L)
    # tile 1: native apps (grid)
    gx, gy = tx + 125, ty[0] + 95
    b += "".join(f'<rect x="{gx-52+i*58}" y="{gy-52+j*58}" width="46" height="46" rx="11" fill="{LIME if (i, j) == (0, 0) else "none"}" '
                 f'stroke="{LIME if (i, j) == (0, 0) else OFFWHITE}" stroke-width="{SW}"/>' for i in range(2) for j in range(2))
    # tile 2: search (magnifier)
    sx, sy = tx + 118, ty[1] + 88
    b += f'<circle cx="{sx}" cy="{sy}" r="42" {LINE}/><line x1="{sx+31}" y1="{sy+31}" x2="{sx+62}" y2="{sy+62}" {LIMEL}/>'
    if labels:
        b += text(tx + 125, ty[0] + 240, "Native apps", 30, OFFWHITE, 700, font=RFONT) + text(tx + 125, ty[1] + 240, "Search", 30, OFFWHITE, 700, font=RFONT)
        b += text(cx, cy + 232, "PLUGS", 26, LIME, 700, spacing=0.12, font=RFONT)
    return svg(W, H, b, SCENE_DEFS)


def scene_privacy(labels):
    W, H = 1200, 900
    b = panel(W, H, 37)
    cx, cy = 600, 400
    b += f'<circle cx="{cx}" cy="{cy}" r="330" fill="url(#halo)"/>'
    b += f'<path d="{shield_path(cx, cy, 1.75)}" fill="{CHARCOAL_DEEP}" stroke="{LIME}" stroke-width="{SW+3}" stroke-linejoin="round"/>'
    # inside: phone and home array, linked
    b += f'<line x1="{cx-62}" y1="{cy-10}" x2="{cx+34}" y2="{cy-10}" stroke="{LIME}" stroke-width="{SW}" stroke-dasharray="2 18" stroke-linecap="round"/>'
    b += f'<rect x="{cx-128}" y="{cy-78}" width="66" height="128" rx="14" {LINE}/><line x1="{cx-104}" y1="{cy+30}" x2="{cx-86}" y2="{cy+30}" {LINE}/>'
    hx = cx + 34
    b += f'<path d="M{hx},{cy-40} L{hx+56},{cy-84} L{hx+112},{cy-40} V{cy+50} H{hx} Z" {LINE}/>'
    b += "".join(f'<rect x="{hx+22}" y="{cy-30+i*24}" width="68" height="14" rx="4" fill="{STEEL}"/>' + node(hx + 80, cy - 23 + i * 24, 4) for i in range(3))
    b += logo_use(cx - 46, cy + 92, 92)
    # outside: the cloud, struck out; nothing leaves
    for sx, flip in ((170, 1), (1030, -1)):
        b += cloud(sx, 230, 1.5)
        b += f'<line x1="{sx-80}" y1="{310}" x2="{sx+80}" y2="{150}" stroke="{LIME}" stroke-width="{SW+3}" stroke-linecap="round"/>'
        ex = cx + flip * -235
        b += f'<line x1="{ex}" y1="{cy-60}" x2="{sx+flip*110}" y2="{250}" stroke="{STEEL}" stroke-width="5" stroke-dasharray="4 16" stroke-linecap="round"/>'
        b += f'<line x1="{ex-12}" y1="{cy-78}" x2="{ex+12}" y2="{cy-42}" stroke="{LIME}" stroke-width="{SW}" stroke-linecap="round"/>'
    if labels:
        b += text(600, 760, "ZERO COLLECTION", 44, "#FFFFFF", 700, spacing=0.08, font=RFONT)
        b += text(600, 812, "Stays on hardware you own.", 30, OFFWHITE, 400, font=RFONT)
    return svg(W, H, b, SCENE_DEFS)


def build_illustrations():
    d = out("illustrations")
    scenes = {"onboarding_welcome": scene_welcome, "bridge_phone_to_home_array": scene_bridge,
              "plugs_native_apps_search": scene_plugs, "privacy_zero_collection": scene_privacy,
              "ledger_forge": scene_ledger_forge}
    thumbs = []
    for name, fn in scenes.items():
        for labels in (True, False):
            suffix = "" if labels else "_no_text"
            s = fn(labels)
            write(os.path.join(d, "svg", name + suffix + ".svg"), s.replace(RFONT, FONT))
            im = render(s, os.path.join(d, "png", name + suffix + ".png"), 1200, 900, 4 / 3)
            if labels:
                thumbs.append(im.resize((800, 600), Image.LANCZOS))
    sheet = Image.new("RGBA", (1660, 1880), (243, 245, 244, 255))
    for i, t in enumerate(thumbs):
        sheet.alpha_composite(t, (20 + (i % 2) * 820, 20 + (i // 2) * 620))
    sheet.convert("RGB").save(out("previews", "illustrations_preview.png"), optimize=True)


# ----------------------------------------------------------------------------- badges
def badge_glyph(kind, cx, cy, k=1.0):
    if kind == "zero_collection":
        return (f'<path d="{shield_path(cx, cy, 0.46*k)}" {LIMEL}/>' + cloud(cx, cy - 6 * k, 0.42 * k, OFFWHITE)
                + f'<line x1="{cx-36*k}" y1="{cy+28*k}" x2="{cx+36*k}" y2="{cy-40*k}" {LIMEL}/>')
    if kind == "local_only":
        return (f'<rect x="{cx-28*k}" y="{cy-50*k}" width="{56*k}" height="{100*k}" rx="{12*k}" {LINE}/>'
                + node(cx, cy - 4 * k, 13 * k) + f'<line x1="{cx-9*k}" y1="{cy+34*k}" x2="{cx+9*k}" y2="{cy+34*k}" {LINE}/>')
    if kind == "pq_paired":
        return (padlock(cx, cy - 4 * k, 1.25 * k) + node(cx - 62 * k, cy + 10 * k, 9 * k, OFFWHITE) + node(cx + 62 * k, cy + 10 * k, 9 * k, OFFWHITE)
                + f'<line x1="{cx-52*k}" y1="{cy+10*k}" x2="{cx-34*k}" y2="{cy+10*k}" {LINE}/><line x1="{cx+34*k}" y1="{cy+10*k}" x2="{cx+52*k}" y2="{cy+10*k}" {LINE}/>')
    if kind == "ledger_forge":
        return ledger_crystal(cx, cy - 34 * k, 0.72 * k, solid=False) + anvil(cx + 5 * k, cy + 34 * k, 0.48 * k)
    if kind == "home_array":
        return (f'<path d="M{cx-58*k},{cy-14*k} L{cx},{cy-58*k} L{cx+58*k},{cy-14*k}" {LINE}/>'
                + "".join(f'<rect x="{cx-44*k}" y="{cy-4*k+i*22*k}" width="{88*k}" height="{14*k}" rx="{4*k}" {LINE.replace(f"stroke-width=\"{SW}\"", "stroke-width=\"5\"")}/>'
                          + node(cx + 30 * k, cy + 3 * k + i * 22 * k, 4 * k) for i in range(3)))


BADGES = [("zero_collection", "Zero collection"), ("local_only", "Local only"), ("pq_paired", "PQ-paired"), ("home_array", "Home array"),
          ("ledger_forge", "Ledger Forge")]


def build_badges():
    d = out("badges")
    row = []
    for kind, label in BADGES:
        rnd = (f'<circle cx="128" cy="128" r="120" fill="{CHARCOAL}" stroke="{LIME}" stroke-width="8"/>'
               f'<circle cx="128" cy="128" r="100" fill="url(#halo)"/>' + badge_glyph(kind, 128, 128, 1.25))
        s = svg(256, 256, rnd, SCENE_DEFS)
        write(os.path.join(d, "svg", f"badge_{kind}.svg"), s)
        render(s, os.path.join(d, "png", f"badge_{kind}_512.png"), 256, 256, 2)
        w = 150 + round(len(label) * 21.5) + 44
        pill = (f'<rect x="4" y="4" width="{w-8}" height="112" rx="56" fill="{CHARCOAL}" stroke="{LIME}" stroke-width="6"/>'
                + f'<g transform="translate(70,60) scale(0.56)">{badge_glyph(kind, 0, 0, 1.0)}</g>' + text(138, 73, label, 38, OFFWHITE, 700, "start", font=RFONT))
        ps = svg(w, 120, pill, SCENE_DEFS)
        write(os.path.join(d, "svg", f"chip_{kind}.svg"), ps.replace(RFONT, FONT))
        row.append((render(ps, os.path.join(d, "png", f"chip_{kind}.png"), w, 120, 2),
                    Image.open(os.path.join(d, "png", f"badge_{kind}_512.png"))))
    sheet = Image.new("RGBA", (1540, 640), (243, 245, 244, 255))
    x = 30
    for chip, rnd in row:
        sheet.alpha_composite(rnd.resize((256, 256), Image.LANCZOS), (x, 30))
        x += 300
    dr = ImageDraw.Draw(sheet); dr.rectangle((0, 470, 1540, 640), fill=(34, 38, 41, 255))
    for y0 in (330, 500):
        x = 30
        for k, (chip, _) in enumerate(row):
            c = chip.resize((chip.size[0] // 4, 60), Image.LANCZOS)
            sheet.alpha_composite(c, (x, y0 + (k % 2) * 70)); x += 300
    sheet.convert("RGB").save(out("previews", "badges_preview.png"), optimize=True)


if __name__ == "__main__":
    os.makedirs(out("previews"), exist_ok=True)
    # Desktop assets are built by build_desktop_companion.py.
    steps = {"logo": build_logo, "android": build_android, "spinner": build_spinner,
             "illustrations": build_illustrations, "badges": build_badges}
    for name in (sys.argv[1:] or steps):
        steps[name](); print("built", name)
