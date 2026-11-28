"""Render the geometric logo SVG at the original's size and report the pixel difference."""
import sys, os
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

src = sys.argv[1]
out_dir = sys.argv[2] if len(sys.argv) > 2 else None
o = Image.open(src).convert("RGBA")
import tempfile
with tempfile.TemporaryDirectory() as td:
    im = render(svg(SIZE, SIZE, logo_use(0, 0, SIZE)), os.path.join(td, "r.png"), SIZE, SIZE)
a, b = np.asarray(im).astype(int), np.asarray(o).astype(int)
ma, mb = a[..., 3] > 127, b[..., 3] > 127
da = np.abs(a[..., 3] - b[..., 3])
both = (a[..., 3] > 250) & (b[..., 3] > 250)
dc = np.abs(a[..., :3] - b[..., :3])[both]
print("svg bytes", len(svg(SIZE, SIZE, logo_use(0, 0, SIZE))))
print("outline overlap (IoU) %.4f" % ((ma & mb).sum() / (ma | mb).sum()))
print("alpha: mean abs diff %.2f of 255, pixels off by more than 64: %d of %d" % (da.mean(), (da > 64).sum(), da.size))
print("colour on opaque pixels: mean abs diff", dc.mean(0).round(2), "median", np.median(dc, axis=0), "p95", np.percentile(dc, 95, axis=0))
if out_dir:
    k = 3
    side = Image.new("RGBA", (SIZE * k * 3, SIZE * k), (255, 255, 255, 255))
    side.alpha_composite(o.resize((SIZE * k, SIZE * k), Image.NEAREST), (0, 0))
    side.alpha_composite(im.resize((SIZE * k, SIZE * k), Image.NEAREST), (SIZE * k, 0))
    diff = np.zeros((SIZE, SIZE, 4), "uint8"); diff[..., 3] = 255
    pa, pb = a[..., :3] * a[..., 3:] / 255, b[..., :3] * b[..., 3:] / 255      # premultiplied, so empty pixels compare equal
    diff[..., 0] = np.clip(np.maximum(np.abs(pa - pb).max(2), np.abs(a[..., 3] - b[..., 3])) * 3, 0, 255)
    side.alpha_composite(Image.fromarray(diff, "RGBA").resize((SIZE * k, SIZE * k), Image.NEAREST), (SIZE * k * 2, 0))
    side.convert("RGB").save(os.path.join(out_dir, "logo_master_vs_original.png"), optimize=True)
