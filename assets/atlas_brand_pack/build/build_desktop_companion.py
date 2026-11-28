"""Build desktop_companion/: assets for Atlas Companion Host (with Ledger Forge) on Windows and Linux.

Toolkit-neutral: SVG masters plus PNG, ICO and BMP exports. Uses the geometric logo master and the
scene vocabulary from build_pack.py. Run after fit_logo_geometry.py.
"""
import os, sys, random
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import build_pack as bp
from build_pack import (text, node, panel, phone, cloud, padlock, shield_path, anvil, ledger_crystal, sparks,
                        laptop, container_box, gpu_card, host_icon, background_data_uri, BG_DEFS, SCENE_DEFS,
                        LINE, LIMEL, STEELL, SW, RFONT)

APP_ID = "com.atlas3dss.companion"          # assumed; confirm when the app is scaffolded
APP_NAME = "Atlas Companion Host"
D = os.path.join(PACK, "desktop_companion")
out = lambda *p: os.path.join(D, *p)


def resized(im, w, h=None):
    return im.convert("RGBa").resize((w, h or w), Image.LANCZOS).convert("RGBA")


def save(im, path, **kw):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    im.save(path, **kw)


# ----------------------------------------------------------------------------- app icon
def build_icons():
    write(out("icons", "companion_host.svg"), host_icon(256, True))
    write(out("icons", "companion_host_small.svg"), host_icon(256, False))
    big = render(host_icon(256, True), out("icons", "png", "companion_host_1024.png"), 256, 256, 4)
    small = render(host_icon(256, False), out("icons", "png", "companion_host_small_1024.png"), 256, 256, 4)
    pick = lambda n: resized(big if n >= 48 else small, n)      # the array tab is illegible below 48 px
    for n in (16, 20, 22, 24, 32, 40, 48, 64, 96, 128, 256, 512):
        save(pick(n), out("icons", "png", f"companion_host_{n}.png"), optimize=True)
    os.remove(out("icons", "png", "companion_host_small_1024.png"))
    return pick, big


def build_windows(pick):
    ico = [16, 20, 24, 32, 40, 48, 64, 128, 256]
    os.makedirs(out("windows"), exist_ok=True)
    pick(256).save(out("windows", "atlas_companion_host.ico"), sizes=[(s, s) for s in ico], append_images=[pick(s) for s in ico[:-1]])

    # Installer art. Wizard text is drawn by the installer in dark type, so text areas stay light.
    uri, (bw, bh) = background_data_uri(700)
    defs = BG_DEFS + (f'<linearGradient id="veil" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{CHARCOAL_DEEP}" stop-opacity=".80"/>'
                      f'<stop offset="1" stop-color="{CHARCOAL_DEEP}" stop-opacity=".96"/></linearGradient>')

    def side(w, h):
        L = w * 0.62
        return (f'<clipPath id="sc"><rect width="{w}" height="{h}"/></clipPath><g clip-path="url(#sc)">'
                f'<image href="{uri}" x="{-(bw-w)/2}" y="0" width="{bw}" height="{bh}"/><rect width="{w}" height="{h}" fill="url(#veil)"/>'
                f'<circle cx="{w/2}" cy="{h*0.30}" r="{L*0.9}" fill="url(#halo)"/></g>'
                + logo_use((w - L) / 2, h * 0.30 - L / 2, L)
                + text(w / 2, h * 0.62, "Atlas", w * 0.135, "#FFFFFF", 700, font=RFONT)
                + text(w / 2, h * 0.62 + w * 0.15, "Companion Host", w * 0.098, "#FFFFFF", 700, font=RFONT)
                + f'<rect x="{w/2-w*0.16}" y="{h*0.62+w*0.21}" width="{w*0.32}" height="{w*0.026}" fill="{LIME}"/>'
                + text(w / 2, h - w * 0.11, "with Ledger Forge", w * 0.078, MUTED_ON_DARK, 400, font=RFONT))

    def art(name, w, h, body):
        im = render(svg(w, h, body, defs), out("windows", "installer", name + ".png"), w, h, 1, opaque=True)
        im.save(out("windows", "installer", name + ".bmp"))                      # 24-bit BMP, as NSIS and WiX expect
        im2 = render(svg(w, h, body, defs), out("windows", "installer", name + "@2x.png"), w, h, 2, opaque=True)
        im2.save(out("windows", "installer", name + "@2x.bmp"))

    art("nsis_welcome_finish_164x314", 164, 314, side(164, 314))
    art("nsis_header_150x57", 150, 57, f'<rect width="150" height="57" fill="{CHARCOAL}"/><circle cx="118" cy="28" r="40" fill="url(#halo)"/>' + logo_use(96, 6.5, 44))
    art("wix_dialog_493x312", 493, 312, '<rect width="493" height="312" fill="#FFFFFF"/>' + side(164, 312))
    art("wix_banner_493x58", 493, 58, '<rect width="493" height="58" fill="#FFFFFF"/>' + logo_use(437, 7, 44))

    # MSIX / AppX visual assets.
    tile_bg = lambda w, h: (f'<rect width="{w}" height="{h}" fill="url(#bg)"/><circle cx="{w/2}" cy="{h/2}" r="{min(w, h)*0.46}" fill="url(#halo)"/>')

    def tile(w, h, frac, label=False):
        L = min(w, h) * frac
        b = tile_bg(w, h)
        if label:           # wide tile and splash: logo beside the name
            x0 = w * 0.16
            b += logo_use(x0, (h - L) / 2, L) + text(x0 + L + h * 0.12, h / 2 - h * 0.02, "Atlas", h * 0.17, "#FFFFFF", 700, "start", font=RFONT)
            b += text(x0 + L + h * 0.12, h / 2 + h * 0.15, "Companion Host", h * 0.12, OFFWHITE, 400, "start", font=RFONT)
        else:
            b += logo_use((w - L) / 2, (h - L) / 2, L)
        return svg(w, h, b, BG_DEFS)

    scales = {100: 1, 125: 1.25, 150: 1.5, 200: 2, 400: 4}
    tiles = [("Square44x44Logo", 44, 44, 0.70, False), ("Square71x71Logo", 71, 71, 0.60, False), ("Square150x150Logo", 150, 150, 0.52, False),
             ("Square310x310Logo", 310, 310, 0.50, False), ("Wide310x150Logo", 310, 150, 0.56, True), ("StoreLogo", 50, 50, 0.70, False),
             ("SplashScreen", 620, 300, 0.50, True)]
    for name, w, h, frac, label in tiles:
        master = render(tile(w, h, frac, label), out("windows", "msix", f"{name}.scale-400.png"), w, h, 4, opaque=True)
        for sc, k in scales.items():
            if sc != 400:
                master.resize((round(w * k), round(h * k)), Image.LANCZOS).save(out("windows", "msix", f"{name}.scale-{sc}.png"), optimize=True)
    for n in (16, 24, 32, 48, 256):
        save(pick(n), out("windows", "msix", f"Square44x44Logo.targetsize-{n}.png"), optimize=True)
        save(pick(n), out("windows", "msix", f"Square44x44Logo.targetsize-{n}_altform-unplated.png"), optimize=True)


def build_linux(pick):
    for n in (16, 22, 24, 32, 48, 64, 128, 256, 512):
        save(pick(n), out("linux", "hicolor", f"{n}x{n}", "apps", f"{APP_ID}.png"), optimize=True)
    write(out("linux", "hicolor", "scalable", "apps", f"{APP_ID}.svg"), host_icon(256, True))
    write(out("linux", "hicolor", "symbolic", "apps", f"{APP_ID}-symbolic.svg"),
          f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 300 300" width="16" height="16"><path d="{LOGO_D}" fill="currentColor"/></svg>')
    write(out("linux", f"{APP_ID}.desktop"),
          "[Desktop Entry]\nType=Application\nName=Atlas Companion Host\nGenericName=Home array host\n"
          "Comment=Pair your phone with your home array and forge verified ledgers\n"
          f"Exec=atlas-companion-host %U\nIcon={APP_ID}\nTerminal=false\nCategories=Utility;Network;\n"
          f"StartupWMClass={APP_ID}\nKeywords=atlas;inkling;ledger;forge;\n")
    save(pick(256), out("linux", "appimage", ".DirIcon"), format="PNG", optimize=True)
    save(pick(256), out("linux", "appimage", f"{APP_ID}.png"), optimize=True)


# ----------------------------------------------------------------------------- tray / status
STATES = ("idle", "connected", "forging", "error", "offline")


def tray_svg(state, col, accent):
    """Logo silhouette with a shape-coded status mark bottom right, so states read without colour."""
    b = f'<path d="{LOGO_D}" fill="{col}"/>'
    if state != "idle":
        cx, cy, r = 226, 226, 70
        b = (f'<mask id="k"><rect width="300" height="300" fill="#fff"/><circle cx="{cx}" cy="{cy}" r="{r+16}" fill="#000"/></mask>'
             f'<path d="{LOGO_D}" fill="{col}" mask="url(#k)"/>')
        if state == "connected":
            b += f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{accent}"/>'
        elif state == "forging":
            b += (f'<circle cx="{cx}" cy="{cy}" r="{r-13}" fill="none" stroke="{accent}" stroke-width="26" stroke-dasharray="{(r-13)*3.14159:.1f} {(r-13)*3.14159:.1f}" '
                  f'stroke-linecap="butt" transform="rotate(-90 {cx} {cy})"/><circle cx="{cx}" cy="{cy}" r="20" fill="{accent}"/>')
        elif state == "error":
            b += (f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{col}"/><rect x="{cx-13}" y="{cy-46}" width="26" height="54" rx="8" fill="{"#222629" if col != "#222629" else "#FFFFFF"}"/>'
                  f'<circle cx="{cx}" cy="{cy+34}" r="15" fill="{"#222629" if col != "#222629" else "#FFFFFF"}"/>')
        elif state == "offline":
            b += (f'<circle cx="{cx}" cy="{cy}" r="{r-13}" fill="none" stroke="{col}" stroke-width="26"/>'
                  f'<line x1="{cx-40}" y1="{cy+40}" x2="{cx+40}" y2="{cy-40}" stroke="{col}" stroke-width="26" stroke-linecap="round"/>')
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 300 300" width="300" height="300">{b}</svg>'


def build_tray():
    themes = {"light": ("#FFFFFF", LIME), "dark": (CHARCOAL, GREEN_DARK), "mono_light": ("#FFFFFF", "#FFFFFF"), "mono_dark": (CHARCOAL, CHARCOAL)}
    sheet = Image.new("RGBA", (30 + len(STATES) * 150, 30 + 4 * 80), (34, 38, 41, 255))
    from PIL import ImageDraw
    ImageDraw.Draw(sheet).rectangle((0, 110, sheet.size[0], 190), fill=(243, 245, 244, 255))
    ImageDraw.Draw(sheet).rectangle((0, 270, sheet.size[0], 350), fill=(243, 245, 244, 255))
    for ti, (theme, (col, acc)) in enumerate(themes.items()):
        for si, state in enumerate(STATES):
            s = tray_svg(state, col, acc)
            write(out("tray", "svg", f"tray_{state}_{theme}.svg"), s)
            master = render(s, out("tray", "png", f"tray_{state}_{theme}_256.png"), 300, 300, 256 / 300)
            for n in (16, 20, 22, 24, 32, 48, 64):
                im = render(s, out("tray", "png", f"tray_{state}_{theme}_{n}.png"), 300, 300, n / 300)
                if n in (22, 48):
                    sheet.alpha_composite(im, (30 + si * 150 + (0 if n == 22 else 40), 30 + ti * 80 + (13 if n == 22 else 0)))
    os.makedirs(out("tray", "ico"), exist_ok=True)
    # Windows notification-area .ico per state (white glyph for the dark taskbar, dark for the light one).
    for theme in ("light", "dark"):
        for state in STATES:
            ims = {n: Image.open(out("tray", "png", f"tray_{state}_{theme}_{n}.png")) for n in (16, 20, 24, 32, 48)}
            ims[48].save(out("tray", "ico", f"tray_{state}_{theme}.ico"), sizes=[(n, n) for n in ims], append_images=[ims[n] for n in (16, 20, 24, 32)])
    save(sheet, out("previews", "tray_states_preview.png"), optimize=True)


# ----------------------------------------------------------------------------- navigation glyphs
def nav_glyph(kind):
    s = 'fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"'
    g = {
        "pair": f'<rect x="3" y="5" width="11" height="8" rx="1.5" {s}/><path d="M6 16h5M8.5 13v3" {s}/><rect x="16" y="8" width="5.5" height="11" rx="1.5" {s}/>',
        "forge": f'<path d="M3 11h14v2.2l-2.6.6-1.2 1.6v1.6l2.3 2v1.5H6.5V19l2.3-2v-1.6L7 13.8 4.4 13z" {s}/><path d="M12 2.5l3.2 1.8v3.4L12 9.5 8.8 7.7V4.3z" {s}/>',
        "ledgers": f'<path d="M12 3l7.5 4.3v9.4L12 21l-7.5-4.3V7.3z" {s}/><path d="M4.5 7.3L12 11.6l7.5-4.3M12 11.6V21" {s}/>',
        "import": f'<path d="M12 3v11M7.5 10l4.5 4.5 4.5-4.5M4 17v3h16v-3" {s}/>',
        "export": f'<path d="M12 15V4M7.5 8L12 3.5 16.5 8M4 17v3h16v-3" {s}/>',
        "privacy": f'<path d="M12 3l7 2.8v5.4c0 4.6-3.2 7.6-7 9.3-3.8-1.7-7-4.7-7-9.3V5.8z" {s}/><path d="M8.8 11.8l2.3 2.4 4.2-4.6" {s}/>',
        "home_bridge": f'<path d="M3.5 11L12 4l8.5 7M6 9.5V20h12V9.5" {s}/><circle cx="9.5" cy="15" r="1.3" fill="currentColor"/><circle cx="14.5" cy="15" r="1.3" fill="currentColor"/><path d="M9.5 15h5" {s}/>',
        "array": f'<rect x="4" y="4" width="16" height="4.5" rx="1.2" {s}/><rect x="4" y="9.8" width="16" height="4.5" rx="1.2" {s}/><rect x="4" y="15.6" width="16" height="4.5" rx="1.2" {s}/>',
        "settings": f'<circle cx="12" cy="12" r="3" {s}/><path d="M12 3v3M12 18v3M3 12h3M18 12h3M5.6 5.6l2.1 2.1M16.3 16.3l2.1 2.1M5.6 18.4l2.1-2.1M16.3 7.7l2.1-2.1" {s}/>',
        "log": f'<path d="M6 3h9l4 4v14H6z" {s}/><path d="M9 11h7M9 14.5h7M9 18h4" {s}/>',
    }[kind]
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="24" height="24">{g}</svg>'


NAV = ("pair", "forge", "ledgers", "import", "export", "privacy", "home_bridge", "array", "settings", "log")


def build_nav():
    sheet = Image.new("RGBA", (30 + len(NAV) * 78, 190), (34, 38, 41, 255))
    from PIL import ImageDraw
    ImageDraw.Draw(sheet).rectangle((0, 96, sheet.size[0], 190), fill=(243, 245, 244, 255))
    for i, k in enumerate(NAV):
        s = nav_glyph(k)
        write(out("nav", "svg", f"nav_{k}.svg"), s)
        for theme, col in (("light", OFFWHITE), ("dark", "#25292B"), ("lime", LIME)):
            cs = s.replace("currentColor", col)
            for n in (24, 48):
                im = render(cs, out("nav", "png", f"nav_{k}_{theme}_{n}.png"), 24, 24, n / 24)
                if n == 48 and theme != "lime":
                    sheet.alpha_composite(im, (30 + i * 78, 24 if theme == "light" else 120))
    save(sheet, out("previews", "nav_glyphs_preview.png"), optimize=True)


# ----------------------------------------------------------------------------- screens
def monitor(x, y, w=360, h=240):
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="18" fill="{CHARCOAL_DEEP}" stroke="{OFFWHITE}" stroke-width="{SW}"/>'
            f'<line x1="{x+w/2}" y1="{y+h}" x2="{x+w/2}" y2="{y+h+44}" {LINE}/><line x1="{x+w/2-70}" y1="{y+h+44}" x2="{x+w/2+70}" y2="{y+h+44}" {LINE}/>')


def qr(x, y, size, seed=7):
    """A QR-like pictogram (not a scannable code)."""
    n = 13; c = size / n; rnd = random.Random(seed); s = ""
    finder = lambda i, j: (i < 4 and j < 4) or (i < 4 and j >= n - 4) or (i >= n - 4 and j < 4)
    for i in range(n):
        for j in range(n):
            if not finder(i, j) and rnd.random() < 0.46:
                s += f'<rect x="{x+j*c+c*0.1:.1f}" y="{y+i*c+c*0.1:.1f}" width="{c*0.8:.1f}" height="{c*0.8:.1f}" rx="{c*0.15:.1f}" fill="{OFFWHITE}"/>'
    for fi, fj in ((0, 0), (0, n - 3), (n - 3, 0)):
        s += (f'<rect x="{x+fj*c+c*0.25:.1f}" y="{y+fi*c+c*0.25:.1f}" width="{c*2.5:.1f}" height="{c*2.5:.1f}" rx="{c*0.5:.1f}" fill="none" stroke="{LIME}" stroke-width="{c*0.5:.1f}"/>'
              f'<rect x="{x+fj*c+c:.1f}" y="{y+fi*c+c:.1f}" width="{c:.1f}" height="{c:.1f}" rx="{c*0.2:.1f}" fill="{LIME}"/>')
    return s


def dashed(x1, y1, x2, y2, col=LIME):
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{col}" stroke-width="{SW}" stroke-dasharray="2 20" stroke-linecap="round"/>'


def arrow(x, y, d=1):
    return f'<path d="M{x-22*d},{y-20} l{22*d},20 l{-22*d},20" {LIMEL}/>'


def caption(labels, kicker, title, sub=None):
    if not labels:
        return ""
    s = text(600, 96, kicker, 26, LIME, 700, spacing=0.12, font=RFONT) + text(600, 790, title, 46, "#FFFFFF", 700, font=RFONT)
    return s + (text(600, 842, sub, 29, OFFWHITE, 400, font=RFONT) if sub else "")


def file_card(x, y, w=150, h=190):
    return (f'<path d="M{x},{y} h{w-44} l44,44 v{h-44} h{-w} Z" fill="{CHARCOAL_DEEP}" {LINE.replace("fill=\"none\" ", "")}/>'
            f'<path d="M{x+w-44},{y} v44 h44" {LINE}/>' + ledger_crystal(x + w / 2, y + h / 2 + 18, 0.62))


def s_welcome(L):
    b = panel(1200, 900, 61)
    b += monitor(210, 250, 420, 280) + f'<circle cx="420" cy="390" r="170" fill="url(#halo)"/>' + logo_use(420 - 95, 390 - 95, 190)
    b += dashed(650, 390, 838, 390) + "".join(node(x, 390, 9) for x in (700, 745, 790)) + phone(860, 220, 190, 360)
    b += "".join(gpu_card(245, 606 + i * 56, 350, 44) for i in range(2))
    return svg(1200, 900, b + caption(L, "WELCOME", "Atlas Companion Host", "Your home array, paired with your phone."), SCENE_DEFS)


def s_pair(L):
    b = panel(1200, 900, 67)
    b += monitor(170, 210, 420, 330) + qr(280, 275, 200)
    px, py = 850, 230
    b += phone(px, py, 200, 380, logo=False)
    c = 34; bx, by, bw, bh = px + 40, py + 110, 120, 120
    b += "".join(f'<path d="M{x},{y+dy*c} v{-dy*c} h{dx*c}" {LIMEL}/>' for x, y, dx, dy in
                 ((bx, by, 1, 1), (bx + bw, by, -1, 1), (bx, by + bh, 1, -1), (bx + bw, by + bh, -1, -1)))
    b += qr(bx + 24, by + 24, 72, 7)
    mx = 720
    b += dashed(610, 375, 830, 375) + f'<circle cx="{mx}" cy="375" r="96" fill="url(#halo)"/><circle cx="{mx}" cy="375" r="58" fill="{CHARCOAL_DEEP}" stroke="{LIME}" stroke-width="{SW}"/>' + padlock(mx, 367, 1.1)
    return svg(1200, 900, b + caption(L, "PAIR WITH YOUR PHONE", "Scan the code with Atlas Inkling", "PQ-paired. The link stays between your devices."), SCENE_DEFS)


def s_import_export(L):
    b = panel(1200, 900, 71)
    cx, cy = 600, 400
    b += f'<circle cx="{cx}" cy="{cy}" r="230" fill="url(#halo)"/>' + monitor(cx - 190, cy - 150, 380, 250) + ledger_crystal(cx, cy - 26, 1.15)
    b += file_card(110, 300) + dashed(280, 395, 392, 395) + arrow(398, 395)
    b += dashed(808, 395, 900, 395) + arrow(912, 395) + phone(940, 250, 160, 300, logo=False) + ledger_crystal(1020, 395, 0.6)
    if L:
        b += text(185, 540, "Import", 30, OFFWHITE, 700, font=RFONT) + text(1020, 600, "Export", 30, OFFWHITE, 700, font=RFONT)
        b += text(185, 268, "verified_ledger.sqlite", 22, MUTED_ON_DARK, 400, font=RFONT)
    return svg(1200, 900, b + caption(L, "LEDGER PACKS", "Import or export a ledger pack", "One portable file. It moves only where you send it."), SCENE_DEFS)


def s_progress(L):
    b = panel(1200, 900, 73)
    cx = 600
    b += f'<circle cx="{cx}" cy="330" r="240" fill="url(#halo)"/>' + sparks(cx, 300, 1.25) + ledger_crystal(cx, 300, 1.5) + anvil(cx, 480, 1.3)
    x0, w = 330, 540
    b += f'<rect x="{x0}" y="640" width="{w}" height="22" rx="11" fill="{CHARCOAL_DEEP}" stroke="{STEEL}" stroke-width="3"/><rect x="{x0}" y="640" width="{w*0.62}" height="22" rx="11" fill="{LIME}"/>'
    return svg(1200, 900, b + caption(L, "LEDGER FORGE", "Forging your ledger", "Runs on this machine."), SCENE_DEFS)


def s_done(L):
    b = panel(1200, 900, 79)
    cx, cy = 600, 400
    b += f'<circle cx="{cx}" cy="{cy}" r="300" fill="url(#halo)"/><circle cx="{cx}" cy="{cy}" r="190" fill="{CHARCOAL_DEEP}" stroke="{LIME}" stroke-width="{SW+3}"/>' + ledger_crystal(cx, cy, 2.1)
    return svg(1200, 900, b + caption(L, "LEDGER FORGE", "Ledger ready", "Send it to your phone, or keep forging."), SCENE_DEFS)


def s_error(L):
    b = panel(1200, 900, 83)
    cx, cy = 600, 400
    hexp = [(0, -52), (45, -26), (45, 26), (0, 52), (-45, 26), (-45, -26)]
    pts = " ".join(f"{cx+x*2.1:.1f},{cy+y*2.1:.1f}" for x, y in hexp)
    b += f'<polygon points="{pts}" fill="{CHARCOAL_DEEP}" stroke="{STEEL}" stroke-width="{SW}" stroke-dasharray="26 18" stroke-linejoin="round"/>'
    b += f'<rect x="{cx-11}" y="{cy-58}" width="22" height="74" rx="11" fill="{OFFWHITE}"/><circle cx="{cx}" cy="{cy+48}" r="14" fill="{OFFWHITE}"/>'
    return svg(1200, 900, b + caption(L, "LEDGER FORGE", "The forge stopped", "Open the log to see what happened."), SCENE_DEFS)


def s_empty(L):
    b = panel(1200, 900, 89)
    cx, cy = 600, 380
    hexp = [(0, -52), (45, -26), (45, 26), (0, 52), (-45, 26), (-45, -26)]
    pts = " ".join(f"{cx+x*1.7:.1f},{cy+y*1.7:.1f}" for x, y in hexp)
    b += f'<polygon points="{pts}" fill="none" stroke="{STEEL}" stroke-width="{SW}" stroke-dasharray="4 22" stroke-linecap="round" stroke-linejoin="round"/>'
    b += f'<line x1="{cx-26}" y1="{cy}" x2="{cx+26}" y2="{cy}" {LIMEL}/><line x1="{cx}" y1="{cy-26}" x2="{cx}" y2="{cy+26}" {LIMEL}/>'
    b += anvil(cx, cy + 190, 1.0, STEELL)
    return svg(1200, 900, b + caption(L, "LEDGERS", "No ledgers yet", "Forge one here, or import a pack."), SCENE_DEFS)


def s_privacy(L):
    s = bp.scene_privacy(False)
    cap = caption(L, "PRIVACY", "Zero collection", "No accounts. No telemetry. No Atlas servers.")
    return s.replace("</svg>", cap + "</svg>")


def s_home_bridge(L):
    b = panel(1200, 900, 97)
    hx, hy, hw, hh = 250, 150, 700, 540
    roof = 170
    b += f'<path d="M{hx},{hy+roof} L{hx+hw/2},{hy} L{hx+hw},{hy+roof} V{hy+hh} H{hx} Z" fill="{CHARCOAL_DEEP}" fill-opacity=".7" stroke="{OFFWHITE}" stroke-width="{SW}" stroke-linejoin="round"/>'
    cx, cy = 600, 470
    devs = [(380, 400, "bulb"), (820, 400, "thermo"), (380, 590, "switch"), (820, 590, "phone")]
    for x, y, _ in devs:
        b += f'<line x1="{cx}" y1="{cy}" x2="{x}" y2="{y}" {LIMEL} opacity=".7"/>'
    b += f'<circle cx="{cx}" cy="{cy}" r="150" fill="url(#halo)"/>' + "".join(gpu_card(cx - 110, cy - 78 + i * 54, 220, 44) for i in range(3))
    for x, y, k in devs:
        b += f'<circle cx="{x}" cy="{y}" r="58" fill="{CHARCOAL_DEEP}" stroke="{LIME}" stroke-width="{SW}"/>'
        if k == "bulb":
            b += f'<path d="M{x-18},{y-4} a18,18 0 1 1 36,0 c0,10 -8,13 -8,22 h-20 c0,-9 -8,-12 -8,-22 Z" {LINE}/><line x1="{x-8}" y1="{y+30}" x2="{x+8}" y2="{y+30}" {LINE}/>'
        elif k == "thermo":
            b += f'<circle cx="{x}" cy="{y}" r="26" {LINE}/><line x1="{x}" y1="{y}" x2="{x+12}" y2="{y-14}" {LINE}/>' + node(x, y, 5, OFFWHITE)
        elif k == "switch":
            b += f'<rect x="{x-30}" y="{y-16}" width="60" height="32" rx="16" {LINE}/>' + node(x + 13, y, 10)
        else:
            b += f'<rect x="{x-17}" y="{y-30}" width="34" height="60" rx="8" {LINE}/><line x1="{x-5}" y1="{y+20}" x2="{x+5}" y2="{y+20}" {LINE}/>'
    b += cloud(1060, 170, 1.0) + f'<line x1="1005" y1="225" x2="1115" y2="115" stroke="{LIME}" stroke-width="{SW+2}" stroke-linecap="round"/>'
    return svg(1200, 900, b + caption(L, "HOME ASSISTANT BRIDGE", "Bridge to Home Assistant", "On your local network only."), SCENE_DEFS)


SCREENS = {"01_welcome": s_welcome, "02_pair_with_phone": s_pair, "03_forge_a_ledger": bp.scene_ledger_forge, "04_import_export_pack": s_import_export,
           "05_forging_progress": s_progress, "06_forge_done": s_done, "07_forge_error": s_error, "08_no_ledgers_yet": s_empty,
           "09_privacy_zero_collection": s_privacy, "10_home_assistant_lan_bridge": s_home_bridge}


def build_screens():
    thumbs = []
    for name, fn in SCREENS.items():
        for labels in (True, False):
            suffix = "" if labels else "_no_text"
            s = fn(labels)
            write(out("screens", "svg", name + suffix + ".svg"), s.replace(RFONT, FONT))
            im = render(s, out("screens", "png", name + suffix + ".png"), 1200, 900, 4 / 3)
            if labels:
                thumbs.append(im.resize((560, 420), Image.LANCZOS))
    for part in range(2):
        sheet = Image.new("RGBA", (20 + 3 * 580, 20 + 2 * 440), (243, 245, 244, 255))
        for i, t in enumerate(thumbs[part * 5:part * 5 + 5]):
            sheet.alpha_composite(t, (20 + (i % 3) * 580, 20 + (i // 3) * 440))
        save(sheet.convert("RGB"), out("previews", f"screens_preview_{part+1}.png"), optimize=True)


def build_previews(pick):
    from PIL import ImageDraw
    sheet = Image.new("RGBA", (1500, 700), (17, 20, 22, 255))
    x = 30
    for n in (256, 128, 64, 48, 32, 24, 16):
        sheet.alpha_composite(pick(n), (x, 30 + 256 - n)); x += n + 22
    sheet.paste(Image.open(out("windows", "installer", "nsis_welcome_finish_164x314.png")), (30, 330))
    sheet.paste(Image.open(out("windows", "installer", "wix_dialog_493x312.png")), (220, 330))
    sheet.paste(Image.open(out("windows", "installer", "wix_banner_493x58.png")), (740, 330))
    sheet.paste(Image.open(out("windows", "installer", "nsis_header_150x57.png")), (740, 410))
    sheet.paste(Image.open(out("windows", "msix", "Wide310x150Logo.scale-100.png")), (740, 490))
    sheet.paste(Image.open(out("windows", "msix", "Square150x150Logo.scale-100.png")), (1070, 490))
    sheet.paste(Image.open(out("windows", "msix", "SplashScreen.scale-100.png")), (850, 30))
    save(sheet.convert("RGB"), out("previews", "icons_installer_preview.png"), optimize=True)


if __name__ == "__main__":
    pick, _ = build_icons(); print("icons")
    steps = {"windows": lambda: build_windows(pick), "linux": lambda: build_linux(pick), "tray": build_tray, "nav": build_nav,
             "screens": build_screens, "previews": lambda: build_previews(pick)}
    for name in (sys.argv[1:] or steps):
        steps[name](); print("built", name)
