# Atlas brand pack

Icons, spinner layers, illustrations and badges for Atlas Inkling (Android) and the Windows/Linux
Companion Host. Everything follows `agent-runbooks/atlas-brand.md`: the supplied Atlas logo and
background, lime `#86C232` on charcoal `#222629`, system sans-serif only.

## The logo

The only logo source is `brand/atlas/atlas-logo-full.png` (300 px); the vault holds no vector
original. `logo/atlas_logo.svg` is a geometric master fitted to that raster by
`build/fit_logo_geometry.py`: one circle ring, eleven node discs of one radius (16.53), and fourteen
straight struts at the ring's line weight (8.6), with the original's top-to-bottom shading, dark
edge line and lighter inner line. Parameters are in `build/logo_geometry.json`. Strut lines keep
their fitted positions, which in the original pass up to 3 px off the node centres.

Rendered at 300 px against the original (`build/verify_logo.py`, sheet in
`previews/logo_master_vs_original.png`): outline overlap 99.3 %, mean alpha difference 0.7 of 255,
11 of 90,000 pixels with alpha off by more than 64 of 255, mean colour difference 1 to 3 levels
of 255 on opaque pixels.

## Contents

| Folder | Files | Use |
|---|---|---|
| `logo/` | `atlas_logo.svg`, `atlas_logo_mono.svg` (`currentColor`), 512 and 1024 px PNG | General |
| `android/res/` | `mipmap-anydpi-v26/ic_launcher*.xml`, `mipmap-*/ic_launcher{,_round,_foreground,_background,_monochrome}.png` (mdpi to xxxhdpi) | Copy into `app/src/main/res/` |
| `android/` | `ic_launcher_{foreground,background,monochrome}_432.png` | The xxxhdpi masters |
| `android/play/` | `play_store_icon_512.png`, `play_feature_graphic_1024x500.png` | Play listing (both RGB, no alpha) |
| `desktop_companion/` | Atlas Companion Host for Windows and Linux: icons, installer art, MSIX tiles, hicolor set, tray states, nav glyphs, ten screens | See `desktop_companion/MANIFEST.md` |
| `spinner/` | `atlas_logo_512.png`, `atlas_spinner_glow_768.png`, `atlas_spinner_shadow_768.png` | ChatScreen thinking spinner |
| `illustrations/` | five scenes as SVG and 1600x1200 PNG, each with and without text | Onboarding, bridge, plugs, privacy, Ledger Forge |
| `badges/` | round badges (SVG, 512 px PNG) and labelled chips | Zero collection, local only, PQ-paired, home array, Ledger Forge |
| `array_ring/` | seat mask, frames, halo, monogram medallion, host ring and tab, slot geometry for 1 to 6 peers | Peers around the spinning logo; see `array_ring/SPEC.md` |
| `previews/` | contact sheets and `spinner_slow_spin.gif` / `.webp` | Review only; do not ship |

## Integration notes

**Launcher.** The logo is 252 px of the 432 px foreground, inside the 264 px (66 dp) safe zone. Point
the manifest at `@mipmap/ic_launcher` and `@mipmap/ic_launcher_round`; it currently uses
`@drawable/atlas_logo`.

**Spinner.** Stack shadow, glow, then logo, all centred, and rotate the three together. The two
768 px layers hold a 512 px logo with 128 px of margin for the blur, so draw them at 1.5 times the
logo's size. The shadow is black at 50 % with no offset baked in; translate it about 3 % of the logo
size downward after rotating so the offset stays fixed while the logo turns. The preview GIF uses one
turn every 6 s.

**Illustrations and chips.** Use the `_no_text` scenes where the app supplies localised copy. SVG
text uses a system font stack; the PNGs were rendered with Liberation Sans.

## Rebuilding

```bash
python3 build/fit_logo_geometry.py /path/to/brand/atlas/atlas-logo-full.png build/logo_geometry.json   # about 3 minutes
python3 build/build_pack.py            # or: build_pack.py android spinner
python3 build/build_desktop_companion.py
python3 build/build_array_ring.py
python3 build/verify_logo.py /path/to/brand/atlas/atlas-logo-full.png previews
```

Needs Pillow, numpy and a headless Chromium; set `ATLAS_CHROME` and
`ATLAS_BRAND_DIR` if the defaults in `build/common.py` and `build/build_pack.py` do not match.
