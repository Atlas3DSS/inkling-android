"""Build array_ring/: avatar seats around the spinning Atlas logo for a local compute array.

All sizes are in units of the logo diameter D so the kit scales with the spinner. PNG layers are
drawn for D = 512 px. Uses the geometric logo master. Run after fit_logo_geometry.py.
"""
import json, math, os, sys
import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from build_pack import text, RFONT

A = os.path.join(PACK, "array_ring")
out = lambda *p: os.path.join(A, *p)

D = 512                      # logo diameter in the PNG layers
ORBIT = 0.80                 # seat centre distance from the logo centre, in D
SEAT = 0.26                  # avatar diameter, in D
FRAME = 0.018                # frame ring thickness, in D
LINK = G["line_width"] / G["size"]     # link thickness = the logo's own line weight, in D
CANVAS = 2                   # composite canvas side, in D (seats plus halo fit inside)
START = {1: -90, 2: 180, 3: -90, 4: -135, 5: -90, 6: -90}     # first seat angle; 0 = right, clockwise, y down
HOST_RING = 1.24             # host accent ring radius, as a multiple of the avatar radius
HOST_RING_W = 0.012          # host accent ring thickness, in D
T_ROTATION_MS = 6000
T_PULSE_MS = 2000


def slots(n):
    return [{"index": i, "angle_deg": (START[n] + i * 360 / n) % 360,
             "x": round(ORBIT * math.cos(math.radians(START[n] + i * 360 / n)), 4),
             "y": round(ORBIT * math.sin(math.radians(START[n] + i * 360 / n)), 4)} for i in range(n)]


def seat_svg(kind, letter="A", size=256):
    """One seat on a square canvas whose side is 1.5x the avatar diameter (room for the halo)."""
    c = size / 2; r = size / 3; fw = r * 2 * FRAME / SEAT
    if kind == "mask":
        b = f'<circle cx="{c}" cy="{c}" r="{r - fw/2:.2f}" fill="#FFFFFF"/>'
    elif kind == "frame":
        b = f'<circle cx="{c}" cy="{c}" r="{r:.2f}" fill="none" stroke="{LIME}" stroke-width="{fw:.2f}"/>'
    elif kind == "frame_idle":
        b = f'<circle cx="{c}" cy="{c}" r="{r:.2f}" fill="none" stroke="{STEEL}" stroke-width="{fw:.2f}"/>'
    elif kind == "frame_joining":
        b = f'<circle cx="{c}" cy="{c}" r="{r:.2f}" fill="none" stroke="{LIME}" stroke-width="{fw:.2f}" stroke-dasharray="{fw*0.2:.2f} {fw*2.6:.2f}" stroke-linecap="round"/>'
    elif kind == "host_ring":
        # Second ring outside the frame, with clock ticks: the host keeps the array's clock.
        hr, hw = r * HOST_RING, r * 2 * HOST_RING_W / SEAT
        b = f'<circle cx="{c}" cy="{c}" r="{hr:.2f}" fill="none" stroke="{LIME}" stroke-width="{hw:.2f}"/>'
        for ang in (0, 180, 270):          # no tick at the bottom, where the HOST tab sits
            ux, uy = math.cos(math.radians(ang)), math.sin(math.radians(ang))
            b += (f'<line x1="{c+ux*(hr-hw*2.2):.2f}" y1="{c+uy*(hr-hw*2.2):.2f}" x2="{c+ux*(hr+hw*1.2):.2f}" y2="{c+uy*(hr+hw*1.2):.2f}" '
                  f'stroke="{LIME}" stroke-width="{hw*1.6:.2f}" stroke-linecap="round"/>')
    elif kind in ("medallion", "medallion_blank", "overflow"):
        b = (f'<radialGradient id="md" cx="50%" cy="38%" r="70%"><stop offset="0" stop-color="{CHARCOAL_LIFT}"/><stop offset="1" stop-color="{CHARCOAL_DEEP}"/></radialGradient>'
             f'<circle cx="{c}" cy="{c}" r="{r - fw/2:.2f}" fill="url(#md)"/>')
        if kind != "medallion_blank":
            b += text(c, c + r * 0.34, letter, r * (0.98 if kind == "medallion" else 0.74), LIME, 700, font=RFONT)
    return svg(size, size, b)


def host_tab_svg(label="HOST", h=64):
    """Lime tab with charcoal text. Sits centred on the bottom edge of the host's seat (or of the
    logo ring when this device is the host)."""
    w = round(h * (1.25 + 0.62 * len(label)))
    b = (f'<rect x="3" y="3" width="{w-6}" height="{h-6}" rx="{(h-6)/2}" fill="{LIME}" stroke="{CHARCOAL_DEEP}" stroke-width="6"/>'
         + text(w / 2, h * 0.68, label, h * 0.50, CHARCOAL, 700, spacing=0.10, font=RFONT))
    return svg(w, h, b), w, h


def halo_png(size=384):
    """Lime glow for the active pulse: a blurred ring, centred, same canvas rule as the seat."""
    r = size / 3
    yy, xx = np.mgrid[0:size, 0:size] + 0.5
    d = np.abs(np.hypot(xx - size / 2, yy - size / 2) - r)
    a = np.exp(-(d / (r * 0.16)) ** 2) * 0.9
    im = np.zeros((size, size, 4), "uint8"); im[..., 0], im[..., 1], im[..., 2] = 0x86, 0xC2, 0x32
    im[..., 3] = (a * 255).round()
    return Image.fromarray(im, "RGBA")


def composite_svg(n, letters="ABCDEF", rot=0.0, pulse=1.0, bg=True, offline=(), host=0):
    """`host` is a seat index, or "self" when this device hosts the array, or None."""
    S = int(CANVAS * D); c = S / 2
    b = f'<rect width="{S}" height="{S}" fill="{CHARCOAL}"/>' if bg else ""
    b += f'<circle cx="{c}" cy="{c}" r="{ORBIT*D:.1f}" fill="none" stroke="{STEEL}" stroke-width="2" stroke-dasharray="3 12" opacity=".55"/>'
    r = SEAT * D / 2
    for s in slots(n):
        a = math.radians(s["angle_deg"]); ux, uy = math.cos(a), math.sin(a)
        b += (f'<line x1="{c+ux*D*0.5:.1f}" y1="{c+uy*D*0.5:.1f}" x2="{c+ux*(ORBIT*D-r):.1f}" y2="{c+uy*(ORBIT*D-r):.1f}" '
              f'stroke="{STEEL if s["index"] in offline else LIME}" stroke-width="{LINK*D:.2f}" opacity="{0.5 if s["index"] in offline else 0.85}"/>')
    b += (f'<g transform="rotate({rot:.2f} {c} {c})">' + logo_use(c - D / 2, c - D / 2, D, fill=LIME, extra=f'opacity="{0.20 + 0.30*pulse:.2f}" filter="url(#g)"')
          + logo_use(c - D / 2, c - D / 2, D) + '</g>')
    for s in slots(n):
        x, y = c + s["x"] * D, c + s["y"] * D
        off = s["index"] in offline
        if not off:
            b += f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="none" stroke="{LIME}" stroke-width="{r*0.36:.1f}" opacity="{0.10 + 0.55*pulse:.2f}" filter="url(#h)"/>'
        b += (f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r - FRAME*D/2:.1f}" fill="{CHARCOAL_DEEP}"/>'
              + text(x, y + r * 0.34, letters[s["index"]], r * 0.98, STEEL if off else LIME, 700, font=RFONT)
              + f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="none" stroke="{STEEL if off else LIME}" stroke-width="{FRAME*D:.1f}"/>')
        if host == s["index"]:
            b += f'<g transform="translate({x - r*1.5:.1f},{y - r*1.5:.1f}) scale({r*3/256:.4f})">' + seat_svg("host_ring").split("</defs>")[1].replace("</svg>", "") + "</g>"
            b += host_tab_at(x, y + r + D * 0.03, D * 0.085)
    if host == "self":
        b += host_tab_at(c, c + D * 0.5 + D * 0.03, D * 0.085)
    defs = ('<filter id="g" x="-40%" y="-40%" width="180%" height="180%"><feGaussianBlur stdDeviation="16"/></filter>'
            '<filter id="h" x="-80%" y="-80%" width="260%" height="260%"><feGaussianBlur stdDeviation="9"/></filter>')
    return svg(S, S, b, defs)


def host_tab_at(cx, cy, h):
    s, w, hh = host_tab_svg()
    k = h / hh
    return f'<g transform="translate({cx - w*k/2:.1f},{cy - h/2:.1f}) scale({k:.4f})">' + s.split("</defs>")[1].replace("</svg>", "") + "</g>"


def build():
    os.makedirs(out("previews"), exist_ok=True)
    # geometry
    geo = {"unit": "logo diameter D; origin at the logo centre; x right, y down; angles clockwise from +x",
           "orbit_radius": ORBIT, "avatar_diameter": SEAT, "frame_thickness": FRAME, "link_thickness": round(LINK, 4),
           "link_from_radius": 0.5, "link_to_radius": round(ORBIT - SEAT / 2, 4), "canvas_side": CANVAS,
           "seat_layer_canvas_side": round(SEAT * 1.5, 4), "max_seats": 6,
           "host_ring_radius": round(SEAT / 2 * HOST_RING, 4), "host_ring_thickness": HOST_RING_W,
           "host_tab_height": 0.085, "host_tab_centre": "0.03 D below the bottom edge of the host seat; 0.03 D below the bottom edge of the logo ring when this device is the host",
           "rotation_period_ms": T_ROTATION_MS, "pulse_period_ms": T_PULSE_MS,
           "slots": {str(n): slots(n) for n in range(1, 7)}}
    json.dump(geo, open(out("slot_geometry.json"), "w"), indent=1)
    # seat layers: canvas side is 1.5x the avatar diameter, so draw each at SEAT * 1.5 * D
    px = round(SEAT * 1.5 * D)                       # 200 px at D = 512
    for kind in ("mask", "frame", "frame_idle", "frame_joining", "medallion_blank", "host_ring"):
        s = seat_svg(kind)
        write(out("svg", f"seat_{kind}.svg"), s.replace(RFONT, FONT))
        for k, tag in ((1, ""), (2, "@2x")):
            render(s, out("png", f"seat_{kind}{tag}.png"), 256, 256, px * k / 256)
    write(out("svg", "seat_medallion_template.svg"), seat_svg("medallion", "{LETTER}").replace(RFONT, FONT))
    write(out("svg", "seat_overflow_template.svg"), seat_svg("overflow", "+{N}").replace(RFONT, FONT))
    ts, tw, th = host_tab_svg()
    write(out("svg", "host_tab.svg"), ts.replace(RFONT, FONT))
    for k, tag in ((1, ""), (2, "@2x")):
        render(ts, out("png", f"host_tab{tag}.png"), tw, th, k * D * 0.085 / th)
    for k, tag in ((1, ""), (2, "@2x")):
        halo_png(384).resize((px * k, px * k), Image.LANCZOS).save(out("png", f"seat_halo{tag}.png"), optimize=True)
    # orbit track and links for each seat count (static, transparent, composite canvas)
    S = int(CANVAS * D)
    for n in range(1, 7):
        b = f'<circle cx="{S/2}" cy="{S/2}" r="{ORBIT*D:.1f}" fill="none" stroke="{STEEL}" stroke-width="2" stroke-dasharray="3 12" opacity=".55"/>'
        r = SEAT * D / 2
        for s in slots(n):
            a = math.radians(s["angle_deg"]); ux, uy = math.cos(a), math.sin(a)
            b += (f'<line x1="{S/2+ux*D*0.5:.1f}" y1="{S/2+uy*D*0.5:.1f}" x2="{S/2+ux*(ORBIT*D-r):.1f}" y2="{S/2+uy*(ORBIT*D-r):.1f}" '
                  f'stroke="{LIME}" stroke-width="{LINK*D:.2f}" opacity=".85"/>')
        sv = svg(S, S, b)
        write(out("svg", f"track_links_{n}.svg"), sv)
        render(sv, out("png", f"track_links_{n}.png"), S, S, 1)
    # previews: one to six peers
    sheet = Image.new("RGB", (3 * 520 + 20, 2 * 520 + 20), (17, 20, 22))
    for n in range(1, 7):
        im = render(composite_svg(n, offline=(2,) if n == 5 else ()), out("previews", f"array_ring_{n}_peers.png"), S, S, 0.5, opaque=True)
        sheet.paste(im.resize((500, 500), Image.LANCZOS), (20 + ((n - 1) % 3) * 520, 20 + ((n - 1) // 3) * 520))
    sheet.save(out("previews", "array_ring_1_to_6.png"), optimize=True)
    # phase-sync preview: two devices side by side, same phase
    frames = []
    N = 60
    for f in range(N):
        t = f / N * T_ROTATION_MS
        rot = 360 * t / T_ROTATION_MS
        pulse = 0.5 + 0.5 * math.cos(2 * math.pi * t / T_PULSE_MS)
        a = render(composite_svg(3, "KMR", rot, pulse, host="self"), out("previews", "_f.png"), S, S, 0.25, opaque=True)
        b = render(composite_svg(3, "JMR", rot, pulse, host=0), out("previews", "_f.png"), S, S, 0.25, opaque=True)
        fr = Image.new("RGB", (a.size[0] * 2 + 24, a.size[1]), (17, 20, 22))
        fr.paste(a, (0, 0)); fr.paste(b, (a.size[0] + 24, 0)); frames.append(fr)
    os.remove(out("previews", "_f.png"))
    frames[0].save(out("previews", "array_ring_phase_sync.webp"), save_all=True, append_images=frames[1:], duration=T_ROTATION_MS // N, loop=0, lossless=True)
    strip = Image.new("RGB", (frames[0].size[0], frames[0].size[1] * 4))
    for k in range(4):
        strip.paste(frames[k * 15], (0, frames[0].size[1] * k))
    pal = strip.quantize(colors=255, method=Image.MEDIANCUT, dither=Image.NONE)
    gf = [f.quantize(palette=pal, dither=Image.FLOYDSTEINBERG) for f in frames]
    gf[0].save(out("previews", "array_ring_phase_sync.gif"), save_all=True, append_images=gf[1:], duration=T_ROTATION_MS // N, loop=0, optimize=False, disposal=1)
    still = Image.new("RGB", (frames[0].size[0], frames[0].size[1] * 3))
    for k, f in enumerate((0, 10, 25)):
        still.paste(frames[f], (0, frames[0].size[1] * k))
    still.save(out("previews", "array_ring_phase_sync_frames.png"), optimize=True)


if __name__ == "__main__":
    build(); print("built array_ring")
