"""Seamless blending of the photometric correction's overlaps (version 3).

Design: docs/specs/2026-12-06-photometric-blending-design.md §4.3.

Fine detail always comes from the tile that owns a pixel; only the smooth
brightness/colour difference between overlapping tiles is faded across each
overlap. For every tile t the blend map is

    o_t(p, b) = sum_{u != t} W_u(p) * S[log C_t - log C_u](p, b)

with C the gains-corrected canvas images, W the normalised feather weights
(distance to each footprint's edge) and S a robust, edge-aware smoothing that
keeps misregistration spikes at strong edges out of the blend (no halos).
The maps are stored on a coarse canvas grid; the corrected pixel of tile t is
its gains-corrected value times exp(-o_t), with o_t the bilinear interpolation
of the stored grid, so what is stored is exactly what is applied.

Pure arrays only: photometric.py connects this module to a run.
"""

import itertools
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage as ndi

BLEND_SIGMA = 4.0          # px, scale of the smooth tile difference (design §4.3: from {4, 8, 16}; measured 2026-12-07)
EDGE_QUANTILE = 0.8        # pixels above this gradient quantile get no weight (misregistration)
EDGE_MIN_GRADIENT = 0.02   # ... but only if also steeper than this (log per px): smooth areas stay
OUTLIER_K = 3.0            # second round: |r - S| above OUTLIER_K robust sigmas gets no weight
OUTLIER_FLOOR = 0.005      # floor of that robust sigma (log units; about the block noise)
MIN_SUPPORT = 0.05         # normalised-convolution support below this uses the fallback scale
FALLBACK_SCALE = 4.0       # fallback scale, in units of sigma
BLEND_QUANTUM = 2.0 ** -12  # log units (0.024 %): stored offsets are integer multiples of this
BAND_CHUNK = 16            # bands smoothed at a time (bounds the working set per pair)
QUANTUM_MAX = 32767         # ... within the int16 range (|offset| <= 8 log units)


def grid_for(sigma):
    """Spacing (px) of the stored blend grid for a blend scale sigma (<= sigma / 2)."""
    return max(2, int(sigma // 2))


def constants():
    """The blending constants in force (recorded in the photometric block)."""
    return {"BLEND_SIGMA": BLEND_SIGMA, "EDGE_QUANTILE": EDGE_QUANTILE,
            "EDGE_MIN_GRADIENT": EDGE_MIN_GRADIENT,
            "OUTLIER_K": OUTLIER_K, "OUTLIER_FLOOR": OUTLIER_FLOOR,
            "MIN_SUPPORT": MIN_SUPPORT, "FALLBACK_SCALE": FALLBACK_SCALE,
            "BLEND_QUANTUM": BLEND_QUANTUM}


def quantize(a):
    """`a` rounded to the storage lattice (integer multiples of BLEND_QUANTUM in
    the int16 range), float32: what the sidecar stores and the correction applies."""
    k = np.clip(np.rint(np.asarray(a, np.float64) / BLEND_QUANTUM), -QUANTUM_MAX, QUANTUM_MAX)
    return (k * BLEND_QUANTUM).astype(np.float32)


def _delta2(q):
    """Plane-predictor residual of an int16 grid (ny, nx, ...): the second
    difference over rows and columns, with int16 wrap-around."""
    d = q.copy()
    d[1:] -= q[:-1]
    e = d.copy()
    e[:, 1:] -= d[:, :-1]
    return e


def _undelta2(e):
    """Exact inverse of _delta2 (cumulative sums, int16 wrap-around)."""
    return np.cumsum(np.cumsum(e, axis=1, dtype=np.int16), axis=0, dtype=np.int16)


def feather_weights(footprints, boxes, canvas_shape):
    """Per tile, on its box: distance to the edge of its footprint, normalised
    over all tiles covering each canvas pixel (float32; 0 outside the footprint).
    The canvas border is not an edge: no other tile lies beyond it."""
    H, W = canvas_shape
    total = np.zeros(canvas_shape, np.float64)
    dists = []
    for fp, (y0, y1, x0, x1) in zip(footprints, boxes):
        pad = np.pad(np.asarray(fp, np.uint8), 1)              # the box border is an edge ...
        if y0 == 0:                                            # ... unless it is the canvas border
            pad[0] = pad[1]
        if y1 == H:
            pad[-1] = pad[-2]
        if x0 == 0:
            pad[:, 0] = pad[:, 1]
        if x1 == W:
            pad[:, -1] = pad[:, -2]
        d = cv2.distanceTransform(pad, cv2.DIST_L2, 5)[1:-1, 1:-1].astype(np.float64)
        dists.append(d)
        total[y0:y1, x0:x1] += d
    out = []
    for d, (y0, y1, x0, x1) in zip(dists, boxes):
        tot = total[y0:y1, x0:x1]
        out.append(np.where(tot > 0, d / np.where(tot > 0, tot, 1.0), 0.0).astype(np.float32))
    return out


def _gauss(a, s):
    return ndi.gaussian_filter(a, (s, s, 0), mode="constant")


def _gradient(guide):
    """Gradient magnitude of a 2-D guide (0 along an axis shorter than 2 px)."""
    gy = np.gradient(guide, axis=0) if guide.shape[0] > 1 else np.zeros_like(guide)
    gx = np.gradient(guide, axis=1) if guide.shape[1] > 1 else np.zeros_like(guide)
    return np.hypot(gy, gx)


def _bin_sums(a, k):
    """Sums of (h, w, ...) `a` over k x k pixel bins (zero-padded to whole bins)."""
    h, w = a.shape[:2]
    ny, nx = -(-h // k), -(-w // k)
    a = np.pad(a, [(0, ny * k - h), (0, nx * k - w)] + [(0, 0)] * (a.ndim - 2))
    return a.reshape(ny, k, nx, k, *a.shape[2:]).sum(axis=(1, 3))


def _read_back(c, k, h, w):
    """Bilinear interpolation of bin-centre values c (ny, nx, nb) at the h x w
    pixels of the binned area (clamped beyond the outer bin centres)."""
    def axis(n_pix, n_bins):
        pos = (np.arange(n_pix) - (k - 1) / 2.0) / k
        i0 = np.clip(np.floor(pos).astype(int), 0, max(n_bins - 2, 0))
        f = np.clip(pos - i0, 0.0, 1.0) if n_bins > 1 else np.zeros(n_pix)
        return i0, np.minimum(i0 + 1, n_bins - 1), f.astype(np.float32)
    iy0, iy1, fy = axis(h, c.shape[0])
    ix0, ix1, fx = axis(w, c.shape[1])
    cy = c[iy0] * (1 - fy)[:, None, None] + c[iy1] * fy[:, None, None]
    return cy[:, ix0] * (1 - fx)[None, :, None] + cy[:, ix1] * fx[None, :, None]


def strong_edges(valid_any, guide):
    """(hb, wb) bool: pixels with some valid band whose `guide` gradient is above
    both its EDGE_QUANTILE quantile there and EDGE_MIN_GRADIENT."""
    with np.errstate(invalid="ignore"):
        grad = _gradient(np.asarray(guide, np.float64))
    ok = np.asarray(valid_any, bool) & np.isfinite(grad)
    if not ok.any():
        return ok
    edge = max(float(np.quantile(grad[ok], EDGE_QUANTILE)), EDGE_MIN_GRADIENT)
    return ok & (grad > edge)


def robust_smooth(r, valid, guide, sigma, strong=None):
    """Smooth field (hb, wb, nb) float32 of the log ratios r, finite everywhere.

    Normalised Gaussian convolution of the valid entries, with no weight for
    pixels at strong edges of `guide` (where 0.5-2 px misregistrations make
    spikes) and, in a second round, for outliers. Where the support is thin
    the scale grows by FALLBACK_SCALE; without any support the result is 0.
    The convolution runs on bins of grid_for(sigma) px (weighted sums per bin,
    Gaussian narrowed by the binning and the bilinear read-back), which keeps
    its cost small at every scale; the edge and outlier weights stay per pixel.
    strong: the strong-edge mask when already known (shared by band chunks)."""
    valid = np.asarray(valid, bool)
    r = np.where(valid, np.asarray(r, np.float32), np.float32(0.0))
    m = valid.astype(np.float32)
    m[strong_edges(valid.any(axis=2), guide) if strong is None else strong] = 0.0
    k = grid_for(sigma)
    h, w = r.shape[:2]

    def smooth(mask, s):
        """Bin-centre (value, support) of the normalised convolution at scale s px."""
        sb = np.sqrt(max(s * s - k * k / 4.0, 0.0)) / k
        den = _gauss(_bin_sums(mask, k) / np.float32(k * k), sb)
        num = _gauss(_bin_sums(mask * r, k) / np.float32(k * k), sb)
        return num / np.maximum(den, np.float32(1e-12)), den

    S, _ = smooth(m, sigma)
    res = np.abs(r - _read_back(S, k, h, w))
    for b in range(r.shape[2]):
        mb = m[..., b] > 0
        if mb.any():
            s_b = max(1.4826 * float(np.median(res[..., b][mb])), OUTLIER_FLOOR)
            m[..., b] *= res[..., b] <= OUTLIER_K * s_b
    S, den = smooth(m, sigma)
    thin = den < MIN_SUPPORT
    if thin.any():
        S2, den2 = smooth(m, sigma * FALLBACK_SCALE)
        S = np.where(thin, np.where(den2 >= MIN_SUPPORT, S2, np.float32(0.0)), S)
    return _read_back(S, k, h, w)


@dataclass
class BlendMaps:
    """Blend maps o_t of every tile on a coarse canvas grid (None: tile not blended)."""
    grids: list        # per tile (ny, nx, n_bands) float32 on the storage lattice, or None
    origins: list      # per tile (y0, x0): canvas position of node (0, 0)
    grid: int          # node spacing, px
    sigma: float       # blend scale the maps were made with, px
    n_bands: int

    def log_offset(self, t, cy, cx):
        """(n, n_bands) float64: bilinear interpolation of tile t's grid at canvas
        pixels (cy, cx); zeros when the tile has no map."""
        cy = np.asarray(cy, np.float64).ravel()
        cx = np.asarray(cx, np.float64).ravel()
        g = self.grids[t]
        if g is None:
            return np.zeros((cy.size, self.n_bands))
        y0, x0 = self.origins[t]
        fy, fx = (cy - y0) / self.grid, (cx - x0) / self.grid
        i0 = np.clip(np.floor(fy).astype(int), 0, g.shape[0] - 2)
        j0 = np.clip(np.floor(fx).astype(int), 0, g.shape[1] - 2)
        ty = np.clip(fy - i0, 0.0, 1.0)[:, None]
        tx = np.clip(fx - j0, 0.0, 1.0)[:, None]
        return ((1.0 - ty) * (1.0 - tx) * g[i0, j0] + (1.0 - ty) * tx * g[i0, j0 + 1]
                + ty * (1.0 - tx) * g[i0 + 1, j0] + ty * tx * g[i0 + 1, j0 + 1])

    def save(self, path):
        """Store the maps exactly: int16 multiples of BLEND_QUANTUM, as plane-predictor
        residuals, zlib-compressed. Refuses maps off that lattice (blend_grids makes
        them on it), so what is stored is always what was applied."""
        arrays = {"grid": np.array(self.grid), "sigma": np.array(self.sigma),
                  "n_bands": np.array(self.n_bands), "quantum": np.array(BLEND_QUANTUM),
                  "origins": np.array(self.origins, np.int64).reshape(-1, 2),
                  "has": np.array([g is not None for g in self.grids])}
        for t, g in enumerate(self.grids):
            if g is not None:
                k = np.asarray(g, np.float64) / BLEND_QUANTUM
                q = np.rint(k)
                if not (np.array_equal(k, q) and np.abs(q).max(initial=0) <= QUANTUM_MAX):
                    raise ValueError(f"blend map of tile {t} is not on the storage lattice")
                arrays[f"g{t}"] = _delta2(q.astype(np.int16))
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path):
        """Read a sidecar written by save(); raises if it is missing or damaged."""
        with np.load(path) as z:
            has, quantum = z["has"], float(z["quantum"])
            grids = [(_undelta2(z[f"g{t}"]).astype(np.float64) * quantum).astype(np.float32)
                     if has[t] else None for t in range(has.size)]
            return cls(grids=grids, origins=[(int(o[0]), int(o[1])) for o in z["origins"]],
                       grid=int(z["grid"]), sigma=float(z["sigma"]), n_bands=int(z["n_bands"]))

    def summary(self):
        """Tiles blended, share of grid nodes with a nonzero map, and the median /
        p95 of the per-node band-median |o| over those nodes."""
        present = [g for g in self.grids if g is not None]
        total = sum(g.shape[0] * g.shape[1] for g in present)
        per_node = [np.median(np.abs(g), axis=2)[np.abs(g).max(axis=2) > 0] for g in present]
        nz = np.concatenate(per_node) if per_node else np.zeros(0)
        return {"tiles_blended": len(present),
                "nodes_nonzero_fraction": float(nz.size / total) if total else 0.0,
                "abs_offset_median": float(np.median(nz)) if nz.size else 0.0,
                "abs_offset_p95": float(np.percentile(nz, 95)) if nz.size else 0.0}


def _intersect(a, b):
    y0, y1, x0, x1 = max(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), min(a[3], b[3])
    return (y0, y1, x0, x1) if y1 > y0 and x1 > x0 else None


def _crop(arr, box, sub):
    """The part of `arr` (defined on canvas box `box`) inside canvas box `sub`."""
    return arr[sub[0] - box[0]:sub[1] - box[0], sub[2] - box[2]:sub[3] - box[2]]


def blend_grids(values, footprints, boxes, canvas_shape, n_bands, floor, sigma=None):
    """Blend maps of every tile (design §4.3).

    values(t, box): tile t's gains-corrected values on canvas box (y0, y1, x0, x1),
    (hb, wb, n_bands), NaN outside its footprint (used as float32). footprints[t]:
    bool array over boxes[t]. sigma None: the module's BLEND_SIGMA, read at call time."""
    sigma = float(BLEND_SIGMA if sigma is None else sigma)
    grid = grid_for(sigma)
    weights = feather_weights(footprints, boxes, canvas_shape)
    shapes = [((y1 - y0 - 1) // grid + 2, (x1 - x0 - 1) // grid + 2) for y0, y1, x0, x1 in boxes]
    acc = [np.zeros(s + (int(n_bands),), np.float32) for s in shapes]
    touched = [False] * len(boxes)
    for t, u in itertools.combinations(range(len(boxes)), 2):
        B = _intersect(boxes[t], boxes[u])
        if B is None:
            continue
        both = _crop(footprints[t], boxes[t], B) & _crop(footprints[u], boxes[u], B)
        if not both.any():
            continue
        vt, vu = np.asarray(values(t, B), np.float32), np.asarray(values(u, B), np.float32)
        chunks = [(b0, min(b0 + BAND_CHUNK, int(n_bands))) for b0 in range(0, int(n_bands),
                                                                           BAND_CHUNK)]

        def chunk(b0, b1):
            a, c = vt[..., b0:b1], vu[..., b0:b1]
            with np.errstate(invalid="ignore"):
                return a, c, np.isfinite(a) & np.isfinite(c) & (a > floor) & (c > floor)
        cnt = np.zeros(both.shape, np.int64)
        tot = np.zeros(both.shape, np.float64)
        for b0, b1 in chunks:
            a, c, ok = chunk(b0, b1)
            cnt += ok.sum(axis=2)
            tot += np.where(ok, (a + c) / 2.0, 0.0).sum(axis=2, dtype=np.float64)
        mean = tot / np.maximum(cnt, 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            guide = np.where(both & (cnt > 0) & (mean > 0), np.log(np.where(mean > 0, mean, 1.0)),
                             np.nan)
        strong = strong_edges(cnt > 0, guide)
        targets = []                              # (tile, node rows, node cols, px rows, px cols, weight, sign)
        for a_, b_, sign in ((t, u, 1.0), (u, t, -1.0)):
            ys = boxes[a_][0] + np.arange(shapes[a_][0]) * grid
            xs = boxes[a_][2] + np.arange(shapes[a_][1]) * grid
            iy = np.nonzero((ys >= B[0]) & (ys < B[1]))[0]
            jx = np.nonzero((xs >= B[2]) & (xs < B[3]))[0]
            if iy.size == 0 or jx.size == 0:
                continue
            YY, XX = np.meshgrid(ys[iy] - B[0], xs[jx] - B[2], indexing="ij")
            wb = _crop(weights[b_], boxes[b_], B)[YY, XX]
            targets.append((a_, iy, jx, YY, XX, (sign * wb)[..., None].astype(np.float32)))
            touched[a_] = True
        for b0, b1 in chunks:
            a, c, ok = chunk(b0, b1)
            with np.errstate(invalid="ignore", divide="ignore"):
                r = np.where(ok, np.log(np.where(ok, a, 1.0)) - np.log(np.where(ok, c, 1.0)), 0.0)
            S = robust_smooth(r, ok, guide, sigma, strong=strong)
            for a_, iy, jx, YY, XX, sw in targets:
                acc[a_][iy[:, None], jx[None, :], b0:b1] += sw * S[YY, XX]
    grids = [quantize(acc[t]) if touched[t] else None for t in range(len(boxes))]
    return BlendMaps(grids=grids, origins=[(int(b[0]), int(b[2])) for b in boxes], grid=grid,
                     sigma=sigma, n_bands=int(n_bands))
