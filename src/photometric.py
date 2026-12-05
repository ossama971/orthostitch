"""Optional photometric correction of a finished hyperspectral OrthoStitch run.

Fits, from the tile overlaps, a gain per tile plus one brightness pattern in
the camera frame shared by every snapshot, along two shared spectral shapes
(see photometric_model.py), and writes a clearly labelled corrected mosaic
next to the untouched lossless one.

    python src/photometric.py --run OUT_DIR [--tiles DIR] [--ortho PATH]

Design: docs/specs/2026-12-03-photometric-design.md. Every constant below was
measured on the three hyperspectral artworks (Runs/2026-12-03_photometry-recon).
"""

import itertools
import os
import sys
from dataclasses import dataclass

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stitcher  # noqa: E402

# --- sampling of overlap blocks ---------------------------------------------
BLOCK = 8                  # block size, canvas px
MARGIN = 6                 # source px kept away from tile borders
BRIGHT = 0.01              # min registration-range mean (x reflectance scale factor)
FLOOR = 0.004              # min value of a (block, band) used in log space (x scale factor)
FLAT_KEEP = 0.5            # keep the flattest half of each pair's bright blocks
MAX_BLOCKS_PER_PAIR = 1500
EVAL_OFFSET = 4            # evaluation grid offset from the fit grid (px)


@dataclass
class Samples:
    """Overlap blocks seen by two tiles: block-mean spectra and block centres."""
    mi: np.ndarray      # (N, n_bands) float64, tile i
    mj: np.ndarray      # (N, n_bands) float64, tile j
    ti: np.ndarray      # (N,) int, ti < tj
    tj: np.ndarray
    xi: np.ndarray      # (N,) block centre in tile i sensor px
    yi: np.ndarray
    xj: np.ndarray
    yj: np.ndarray
    cy: np.ndarray      # (N,) block centre, pre-rotation canvas px
    cx: np.ndarray

    @property
    def n(self):
        return int(self.ti.size)


def _pair_blocks(ctx, i, j, offset, flat_only, reg, bright):
    """Blocks of one tile pair as a dict of arrays, or None."""
    h, w = ctx.loader.shape
    bi, bj = ctx.tile_maps[i][:4], ctx.tile_maps[j][:4]
    box = (max(bi[0], bj[0]), min(bi[1], bj[1]), max(bi[2], bj[2]), min(bi[3], bj[3]))
    if box[1] - box[0] < 2 * BLOCK or box[3] - box[2] < 2 * BLOCK:
        return None
    box = (box[0] + offset, box[1], box[2] + offset, box[3])
    coords = [stitcher.tile_source_coords(ctx.Hc[t], ctx.k, ctx.g, box) for t in (i, j)]
    rounded = [(np.rint(sx).astype(np.intp), np.rint(sy).astype(np.intp)) for sx, sy in coords]
    valid = np.ones(coords[0][0].shape, bool)
    for ix, iy in rounded:
        valid &= (ix >= MARGIN) & (ix <= w - 1 - MARGIN) & (iy >= MARGIN) & (iy <= h - 1 - MARGIN)
    nby, nbx = valid.shape[0] // BLOCK, valid.shape[1] // BLOCK
    if nby == 0 or nbx == 0:
        return None
    vb = valid[:nby * BLOCK, :nbx * BLOCK].reshape(nby, BLOCK, nbx, BLOCK).all(axis=(1, 3))
    by, bx = np.nonzero(vb)
    if by.size == 0:
        return None
    a = np.arange(BLOCK)
    YY = np.broadcast_to(by[:, None, None] * BLOCK + a[None, :, None], (by.size, BLOCK, BLOCK))
    XX = np.broadcast_to(bx[:, None, None] * BLOCK + a[None, None, :], (by.size, BLOCK, BLOCK))
    means, cvs, centres = [], [], []
    for t, (sx, sy), (ix, iy) in zip((i, j), coords, rounded):
        vals = np.asarray(ctx.loader.cube(t)[iy[YY, XX], :, ix[YY, XX]], np.float64)  # (n,B,B,b)
        regimg = vals[..., reg].mean(-1)                                             # (n,B,B)
        m = regimg.mean(axis=(1, 2))
        means.append(vals.mean(axis=(1, 2)))
        cvs.append(regimg.std(axis=(1, 2)) / np.maximum(m, 1e-12))
        centres.append((sx[YY, XX].mean(axis=(1, 2)), sy[YY, XX].mean(axis=(1, 2)), m))
    keep = (centres[0][2] > bright) & (centres[1][2] > bright)
    if not keep.any():
        return None
    if flat_only:
        cv = np.maximum(cvs[0], cvs[1])
        keep &= cv <= np.quantile(cv[keep], FLAT_KEEP)
    idx = np.nonzero(keep)[0]
    if idx.size > MAX_BLOCKS_PER_PAIR:
        rng = np.random.default_rng(1000 * i + j)
        idx = np.sort(rng.choice(idx, MAX_BLOCKS_PER_PAIR, replace=False))
    n = idx.size
    return {"mi": means[0][idx], "mj": means[1][idx],
            "ti": np.full(n, i), "tj": np.full(n, j),
            "xi": centres[0][0][idx], "yi": centres[0][1][idx],
            "xj": centres[1][0][idx], "yj": centres[1][1][idx],
            "cy": box[0] + by[idx] * BLOCK + (BLOCK - 1) / 2.0,
            "cx": box[2] + bx[idx] * BLOCK + (BLOCK - 1) / 2.0}


def sample_overlaps(ctx, offset=0, flat_only=True):
    """Block-mean spectra of every overlapping tile pair, using exactly the
    stitch's rounded source pixels (design §3 step 1)."""
    lo, hi, _ = stitcher.select_bands(ctx.loader.wavelengths)
    reg = np.arange(lo, hi)
    bright = BRIGHT * ctx.loader.reflectance_scale
    parts = []
    for i, j in itertools.combinations(range(len(ctx.loader.names)), 2):
        p = _pair_blocks(ctx, i, j, offset, flat_only, reg, bright)
        if p is not None:
            parts.append(p)
    nb = ctx.loader.n_bands
    if not parts:
        e = np.zeros(0)
        return Samples(np.zeros((0, nb)), np.zeros((0, nb)), e.astype(int), e.astype(int),
                       e, e, e, e, e, e)
    cat = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return Samples(**cat)
