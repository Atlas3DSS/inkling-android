# Atlas Companion Host: desktop asset pack (Windows and Linux)

Assets for the desktop Companion Host with its built-in Ledger Forge section. Built by
`../build/build_desktop_companion.py` from the geometric logo master (`../logo/atlas_logo.svg`).
Colours and type follow `agent-runbooks/atlas-brand.md`; text in PNG and BMP files was rendered with
Liberation Sans, and SVG text names a system font stack.

## Assumptions to confirm when the app is scaffolded

The desktop code did not exist when this pack was made, so these are placeholders:

- **One app**, "Atlas Companion Host", with Ledger Forge as a section, not a separate app.
- **App id** `com.atlas3dss.companion`. It is in the Linux icon file names and the `.desktop` file.
- **Executable** `atlas-companion-host` in the `.desktop` `Exec=` line.
- **Toolkit not chosen.** Everything is SVG plus PNG, ICO or BMP, with no toolkit-specific format.
- **Screen list** is the ten states named in the brief; real screens may differ.

## Contents

| Folder | Files | Notes |
|---|---|---|
| `icons/` | `companion_host.svg`, `companion_host_small.svg`, `png/companion_host_{16..1024}.png` | Sizes under 48 px use the small master, which drops the array tab |
| `windows/` | `atlas_companion_host.ico` (16, 20, 24, 32, 40, 48, 64, 128, 256) | Executable and shortcut icon |
| `windows/installer/` | `nsis_welcome_finish_164x314`, `nsis_header_150x57`, `wix_dialog_493x312`, `wix_banner_493x58`, each as 24-bit `.bmp` and `.png`, at 1x and `@2x` | WiX art is white where the installer draws its own dark text |
| `windows/msix/` | `Square44x44Logo`, `Square71x71Logo`, `Square150x150Logo`, `Square310x310Logo`, `Wide310x150Logo`, `StoreLogo`, `SplashScreen` at scales 100, 125, 150, 200, 400; `Square44x44Logo.targetsize-{16,24,32,48,256}` plated and unplated | Tile background is the Atlas charcoal; set the manifest `BackgroundColor` to `#222629` |
| `linux/hicolor/` | `{16..512}x{16..512}/apps/com.atlas3dss.companion.png`, `scalable/apps/…svg`, `symbolic/apps/…-symbolic.svg` | Install under `/usr/share/icons/hicolor/` |
| `linux/` | `com.atlas3dss.companion.desktop`, `appimage/.DirIcon`, `appimage/com.atlas3dss.companion.png` | Not run through `desktop-file-validate` (not installed here) |
| `tray/` | five states (idle, connected, forging, error, offline) in four themes (`light`, `dark`, `mono_light`, `mono_dark`): SVG, PNG 16 to 256, and Windows `.ico` for `light` and `dark` | `light` is a white glyph for dark trays. States are shape-coded so they read without colour |
| `nav/` | ten section glyphs (pair, forge, ledgers, import, export, privacy, home_bridge, array, settings, log): SVG with `currentColor`, PNG 24 and 48 in three colours | 24 px grid, 2 px stroke |
| `screens/` | ten scenes as SVG and 1600x1200 PNG, with and without text | See list below |
| `previews/` | contact sheets | Review only; do not ship |

## Screens and their wording

The wording is draft copy for the owner to approve. The `_no_text` files carry none.

| File | Kicker | Title | Line |
|---|---|---|---|
| `01_welcome` | WELCOME | Atlas Companion Host | Your home array, paired with your phone. |
| `02_pair_with_phone` | PAIR WITH YOUR PHONE | Scan the code with Atlas Inkling | PQ-paired. The link stays between your devices. |
| `03_forge_a_ledger` | LEDGER FORGE | — | Make your own ledger. Forged on hardware you own, carried on your phone. |
| `04_import_export_pack` | LEDGER PACKS | Import or export a ledger pack | One portable file. It moves only where you send it. |
| `05_forging_progress` | LEDGER FORGE | Forging your ledger | Runs on this machine. |
| `06_forge_done` | LEDGER FORGE | Ledger ready | Send it to your phone, or keep forging. |
| `07_forge_error` | LEDGER FORGE | The forge stopped | Open the log to see what happened. |
| `08_no_ledgers_yet` | LEDGERS | No ledgers yet | Forge one here, or import a pack. |
| `09_privacy_zero_collection` | PRIVACY | Zero collection | No accounts. No telemetry. No Atlas servers. |
| `10_home_assistant_lan_bridge` | HOME ASSISTANT BRIDGE | Bridge to Home Assistant | On your local network only. |

Notes on the drawings:

- The code in `02_pair_with_phone` is a pictogram, not a scannable QR code.
- `10_home_assistant_lan_bridge` uses generic device glyphs and the product name in text only; it does
  not use Home Assistant's logo.
- The progress bar in `05_forging_progress` is a still at about 62 %; the app should draw its own.
