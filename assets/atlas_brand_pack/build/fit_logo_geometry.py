"""Fit exact geometry to the supplied Atlas logo raster and write logo_geometry.json.

The logo is modelled as one circle ring, eleven equal node discs and fourteen straight struts of
the ring's line weight. Parameters are fitted by minimising squared alpha error against the 300 px
original, then snapped to two decimals with one shared node radius and one shared line weight.
Strut lines are fitted independently of the node centres: in the original they pass up to 3 px off
centre. Shading is read from the original: a per-row fill colour, a near-black edge line and a
lighter inner line. Needs Pillow and numpy. Usage: fit_logo_geometry.py <logo.png> <out.json>
"""
import sys, json, itertools
import numpy as np
from PIL import Image

SRC, OUT = sys.argv[1], sys.argv[2]
a = np.asarray(Image.open(SRC).convert("RGBA")).astype(float)
A = a[..., 3] / 255
H, W = A.shape
yy, xx = np.mgrid[0:H, 0:W] + 0.5
M = A >= 0.5


def erode(m, r):
    out = m.copy(); p = np.pad(m, r)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= r * r:
                out &= p[r + dy:r + dy + H, r + dx:r + dx + W]
    return out


def components(m):
    lab = np.zeros(m.shape, int); comps = []
    for y, x in zip(*np.where(m)):
        if lab[y, x]:
            continue
        stack = [(y, x)]; lab[y, x] = len(comps) + 1; pts = []
        while stack:
            cy, cx = stack.pop(); pts.append((cy, cx))
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                v, u = cy + dy, cx + dx
                if 0 <= v < H and 0 <= u < W and m[v, u] and not lab[v, u]:
                    lab[v, u] = len(comps) + 1; stack.append((v, u))
        comps.append(np.array(pts))
    return comps


# 1. Node discs survive an 8 px erosion; struts and ring (about 8.6 px wide) do not.
nodes = np.array([[c[:, 1].mean() + 0.5, c[:, 0].mean() + 0.5, 16.5] for c in components(erode(M, 8))])
N = len(nodes)

# 2. Struts: node pairs whose connecting line is covered, minus pairs that only pass through a third node.
def covered(p, q):
    t = np.linspace(0, 1, 200)
    return M[(p[1] + (q[1] - p[1]) * t).astype(int).clip(0, H - 1), (p[0] + (q[0] - p[0]) * t).astype(int).clip(0, W - 1)].mean()

def passes_through(i, j):
    p, q = nodes[i, :2], nodes[j, :2]; d = q - p; L = np.hypot(*d)
    for k in range(N):
        if k in (i, j):
            continue
        t = np.dot(nodes[k, :2] - p, d) / L ** 2
        if 0.1 < t < 0.9 and abs(np.cross(d, nodes[k, :2] - p)) / L < 8:
            return True
    return False

EDGES = [(i, j) for i, j in itertools.combinations(range(N), 2) if covered(nodes[i], nodes[j]) > 0.9 and not passes_through(i, j)]
NE = len(EDGES)

# 3. Ring start: circle through the outer nodes.
outer = nodes[np.hypot(nodes[:, 0] - W / 2, nodes[:, 1] - H / 2) > 110, :2]
cx, cy, c = np.linalg.lstsq(np.c_[2 * outer, np.ones(len(outer))], (outer ** 2).sum(1), rcond=None)[0]
R = np.sqrt(c + cx * cx + cy * cy)


def sdf(p):
    sd = np.abs(np.hypot(xx - p[0], yy - p[1]) - p[2]) - p[3] / 2
    for x, y, r in p[4:4 + 3 * N].reshape(N, 3):
        sd = np.minimum(sd, np.hypot(xx - x, yy - y) - r)
    for ax, ay, bx, by, w in p[4 + 3 * N:].reshape(NE, 5):
        dx, dy = bx - ax, by - ay
        t = np.clip(((xx - ax) * dx + (yy - ay) * dy) / (dx * dx + dy * dy), 0, 1)
        sd = np.minimum(sd, np.hypot(xx - ax - t * dx, yy - ay - t * dy) - w / 2)
    return sd

cover = lambda p: np.clip(0.5 - sdf(p), 0, 1)
loss = lambda p: ((cover(p) - A) ** 2).sum()

# 4. Coordinate descent with step halving.
p = np.r_[cx, cy, R + 0.8, 8.6, nodes.ravel(), np.array([[*nodes[i, :2], *nodes[j, :2], 8.5] for i, j in EDGES]).ravel()]
step = np.full(len(p), 0.5); best = loss(p)
while step.max() >= 0.01:
    improved = False
    for k in range(len(p)):
        for s in (step[k], -step[k]):
            q = p.copy(); q[k] += s; l = loss(q)
            if l < best - 1e-9:
                p, best, improved = q, l, True; break
    if not improved:
        step *= 0.5

# 5. Snap: one node radius, one line weight, strut ends at the foot of each node centre, two decimals.
nd = p[4:4 + 3 * N].reshape(N, 3); st = p[4 + 3 * N:].reshape(NE, 5)
grid = [(loss(np.r_[p[:3], w, np.c_[nd[:, :2], np.full(N, r)].ravel(), np.c_[st[:, :4], np.full(NE, w)].ravel()]), r, w)
        for r in np.arange(16.3, 16.8, 0.01) for w in np.arange(8.4, 8.8, 0.02)]
_, r, w = min(grid)
nd[:, 2] = r; st[:, 4] = w; p[3] = w
for k, (i, j) in enumerate(EDGES):
    s = st[k, :2].copy(); d = st[k, 2:4] - s; d /= np.hypot(*d)
    st[k, :2] = s + d * np.dot(nd[i, :2] - s, d); st[k, 2:4] = s + d * np.dot(nd[j, :2] - s, d)
p = np.round(p, 2)

# 6. Shading. Fill: mean colour per row of pixels more than 3.2 px inside the edge.
depth = -sdf(p)
deep = depth > 3.2
rows = np.array([a[y][deep[y]][:, :3].mean(0) if deep[y].sum() >= 3 else [np.nan] * 3 for y in range(H)])
ok = ~np.isnan(rows[:, 0])
fill = np.array([np.interp(np.arange(H), np.where(ok)[0], rows[ok, c]) for c in range(3)]).T
stops = [[round(i / 20, 2), "#%02x%02x%02x" % tuple(int(round(v)) for v in fill[min(H - 1, round(i / 20 * (H - 1)))])] for i in range(21)]
ratio = a[..., :3].sum(2) / fill[:, None, :].sum(2)
profile = [[round(float(lo), 2), round(float(ratio[(depth >= lo) & (depth < lo + 0.25) & (A > 0.02)].mean()), 3)] for lo in np.arange(0, 3, 0.25)]

c = cover(p)
geo = {
    "source": "brand/atlas/atlas-logo-full.png", "size": W,
    "ring": {"cx": p[0], "cy": p[1], "r": p[2]},
    "line_width": p[3], "node_radius": float(nd[0, 2]),
    "nodes": [[float(x), float(y)] for x, y in np.round(nd[:, :2], 2)],
    "struts": [[float(v) for v in s] for s in np.round(st[:, :4], 2)],
    "fill_stops": stops,
    # Edge treatment read from the brightness-by-depth profile: a near-black line 0.92 px deep,
    # then a line 1.18 times the fill brightness to 2.1 px deep.
    "rim": {"depth": 0.92, "color": "#030402"}, "highlight": {"depth": 2.1, "gain": 1.18},
    "edge_profile_depth_ratio": profile,
    "fit": {"alpha_iou": round(float(((c >= .5) & M).sum() / ((c >= .5) | M).sum()), 4),
            "mean_abs_alpha_error_of_255": round(float(np.abs(c - A).mean() * 255), 3),
            "max_abs_alpha_error_of_1": round(float(np.abs(c - A).max()), 3)},
}
json.dump(geo, open(OUT, "w"), indent=1)
print(json.dumps(geo["fit"]), "nodes", N, "struts", NE, "r", geo["node_radius"], "w", geo["line_width"])
