"""Optional photometric correction of a finished hyperspectral OrthoStitch run.

Fits, from the tile overlaps, a gain per tile plus one brightness pattern in
the camera frame shared by every snapshot, along two shared spectral shapes
(see photometric_model.py), and writes a clearly labelled corrected mosaic
next to the untouched lossless one.

    python src/photometric.py --run OUT_DIR [--tiles DIR] [--ortho PATH]

Design: docs/specs/2026-12-03-photometric-design.md. Every constant below was
measured on the three hyperspectral artworks (Runs/2026-12-03_photometry-recon).
"""

import argparse
import itertools
import json
import os
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import envi_io  # noqa: E402
import photometric_blend  # noqa: E402
import stitcher  # noqa: E402
from eval_context import RunError, load_run, run_fingerprint  # noqa: E402
from photometric_model import (LINE_FORMS, MONOMIALS, N_LINEAR, N_SHAPES,  # noqa: E402
                               PhotometricModel, gain_range, line_interp, line_nodes,
                               monomials, normalize_gauge, sensor_norm)

# --- sampling of overlap blocks ---------------------------------------------
BLOCK = 8                  # block size, canvas px
MARGIN = 6                 # source px kept away from tile borders
BRIGHT = 0.01              # min registration-range mean (x reflectance scale factor)
FLOOR = 0.004              # min value of a (block, band) used in log space (x scale factor)
FLAT_KEEP = 0.5            # keep the flattest half of each pair's bright blocks
MAX_BLOCKS_PER_PAIR = 1500
EVAL_OFFSET = 4            # evaluation grid offset from the fit grid (px)

# --- outputs ------------------------------------------------------------------
SUFFIX = "_photocorr"
CHUNK = 65_536             # mosaic pixels corrected per batch (bounds memory)
WRITE_ROWS = 64            # mosaic file rows written per block (bounds memory)
DESCRIPTION = ('PHOTOMETRICALLY CORRECTED (not lossless). Model: camera-frame linear + '
               'quadric + tile gain (+ scan-line gains), 2 spectral shapes (photometric v3). '
               'Parameters: placement.json "photometric" block. Lossless mosaic: '
               '{name}_pano.bil')
DESCRIPTION_BLENDED = ('PHOTOMETRICALLY CORRECTED AND BLENDED (not lossless). Model: '
                       'camera-frame linear + quadric + tile gain (+ scan-line gains), 2 '
                       'spectral shapes, overlaps blended (photometric v3). Parameters: '
                       'placement.json "photometric" block; blend maps: '
                       '{name}_pano_photocorr_blend.npz. Lossless mosaic: {name}_pano.bil')

# --- guards (Hugin-style plausibility, design §3 step 7) ------------------------
# allowed G at every tile, sensor position and band. Measured blue-band gains of
# dark tiles reach ~0.42 (Pedro José, 400 nm), so the range is 1/3-3x (user, 2026-12-05)
GAIN_RANGE = (1.0 / 3.0, 3.0)
MIN_PAIRS = 2
MIN_BLOCKS = 200
# the camera-frame quadric is fitted only when the overlaps can see all of it: the
# smallest / largest singular value of its design columns, after projecting out the
# tile gains (real artworks 0.43-0.77; a single row of tiles cannot see v^2: ~1e-4)
FIELD_MIN_CONDITION = 0.05
# tilt gauge: a direction in which the tiles' positions spread less than this
# fraction of the main direction (e.g. across a single row) holds its linear
# camera term at 0 instead of keeping the tile gains free of a trend along it
TILT_MIN_SPREAD = 0.1

# scan-line gains (design 2026-12-06 §4.2): one profile per tile along the sensor rows,
# the pushbroom scan (time) axis; measured on Croke: 8-row bands, held-out 7.2 -> 5.0 %
LINE_BIN = 8               # sensor rows between profile nodes
LINE_SMOOTH = 0.05         # second-difference smoothing, relative to the data weight
LINE_RIDGE = 1e-3          # ridge, relative: rows no overlap sees stay at 0
LINE_MIN_GAIN = 0.05       # keep the profiles only if held-out mismatch drops >= 5 % (relative)
STRIPE_MIN_BLOCKS = 30     # stripe check: a neighbour pair is held out only with this many blocks

MODEL_VERSION = 3          # 1 (to 2026-12-05): no linear camera terms; 2 (to 2026-12-06):
#                            no scan-line gains, no blending
MODEL_NAME = "camera-field (linear + quadric) + tile-gain + scan-line gains, 2 spectral shapes"
FORMULA = ("corrected = captured * exp(-(sum_k (a[t][k] + c[k]·[u, v, u², uv, v²]) "
           "* s[k][band] + l[t](y) * sigma[band]) - o[t](p)[band])")
GAUGE = ("geometric mean of G over tiles and sensor = 1 per band; tile gains have no "
         "linear trend across the mosaic (overlaps cannot separate it from the linear "
         "camera terms, which carry it); scan-line profiles have zero mean per tile; their "
         "slopes average to zero over the tiles (a slope shared by all tiles is the linear "
         "camera term)")
NO_QUADRIC = "no_camera_quadric"
PHOTO_ONLY = "photometric correction is implemented for hyperspectral (ENVI) runs only"


class PhotometricRefused(Exception):
    """The correction was not written (message says why); stitch outputs are complete."""


# --- fit ----------------------------------------------------------------------
OUTLIER_FRAC = 0.10        # worst residuals dropped per band in the second round (Goldman)
CV_CELL = 32               # canvas checkerboard cell of the 2-fold cross-validation (px)
REGIONS = {"400-450": (400.0, 450.0), "455-550": (455.0, 550.0), "555-900": (555.0, 900.0),
           "905-1000": (905.0, 1000.0), "all": (0.0, np.inf)}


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
        ctx.loader.release(i)                      # at most one pair's pages in memory
        ctx.loader.release(j)
        if p is not None:
            parts.append(p)
    nb = ctx.loader.n_bands
    if not parts:
        e = np.zeros(0)
        return Samples(np.zeros((0, nb)), np.zeros((0, nb)), e.astype(int), e.astype(int),
                       e, e, e, e, e, e)
    cat = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return Samples(**cat)


# ----------------------------------------------------------------------------
# fit (design §3 steps 2-6)
# ----------------------------------------------------------------------------
def _log_ratio(samples, floor):
    """D = log mi - log mj on valid (finite, > floor) entries, 0 elsewhere."""
    mi, mj = samples.mi, samples.mj
    with np.errstate(invalid="ignore"):
        valid = np.isfinite(mi) & np.isfinite(mj) & (mi > floor) & (mj > floor)
    D = np.zeros(mi.shape)
    D[valid] = np.log(mi[valid]) - np.log(mj[valid])
    return D, valid


def _design(samples, h, w, n_tiles, use_field):
    """Pair design matrix F (+tile i, -tile j, camera-field monomials at i minus
    at j: the linear terms always, the quadric with use_field) and the gauge
    matrix G (see _gauge)."""
    cx, cy, rho = sensor_norm(h, w)
    nf = len(MONOMIALS) if use_field else N_LINEAR
    F = np.zeros((samples.n, n_tiles + nf))
    rows = np.arange(samples.n)
    np.add.at(F, (rows, samples.ti), 1.0)
    np.add.at(F, (rows, samples.tj), -1.0)
    F[:, n_tiles:] = (monomials((samples.xi - cx) / rho, (samples.yi - cy) / rho)
                      - monomials((samples.xj - cx) / rho, (samples.yj - cy) / rho))[:, :nf]
    return F, _gauge(F, n_tiles)


def _gauge(F, n_tiles):
    """Penalty matrix pinning what the overlaps cannot see.

    Level: the sum of the tile amplitudes. Tilt: a camera pattern brighter on one
    side of the sensor and tile gains rising steadily across the mosaic fit the
    overlaps equally (Goldman 2010 §5.2). The tile amplitudes are kept free of that
    trend, so the correction never adds a brightness ramp across the mosaic: the
    trend goes to the linear camera terms. Along a direction in which the tiles do
    not spread (a single row) the linear term is invisible and is held at 0."""
    ncol = F.shape[1]
    g = np.zeros(ncol)
    g[:n_tiles] = 1.0
    G = np.outer(g, g)
    A, B = F[:, :n_tiles], F[:, n_tiles:n_tiles + N_LINEAR]
    linked = np.abs(A).sum(axis=0) > 0
    if not linked.any():
        return G
    # (u, v) at which one fixed canvas point falls on each tile's sensor, up to a constant
    Z = np.linalg.lstsq(A, B, rcond=None)[0]
    Z[~linked] = 0.0
    Z[linked] -= Z[linked].mean(axis=0)
    U, sv, Vt = np.linalg.svd(Z, full_matrices=False)
    for k in range(N_LINEAR):
        h = np.zeros(ncol)
        if sv[0] > 1e-9 and sv[k] >= TILT_MIN_SPREAD * sv[0]:
            h[:n_tiles] = U[:, k]                       # tile amplitudes: no trend along k
        else:
            h[n_tiles:n_tiles + N_LINEAR] = Vt[k]       # linear camera term along k: 0
        G += np.outer(h, h)
    return G


def _penalty(A):
    return 1e3 * (np.trace(A) / A.shape[0] + 1e-12)


def _outlier_round(res, W):
    """Zero the weights of each band's OUTLIER_FRAC largest |residuals|."""
    W = W.copy()
    for b in range(W.shape[1]):
        m = W[:, b] > 0
        if m.sum() >= 50:
            q = np.quantile(np.abs(res[m, b]), 1.0 - OUTLIER_FRAC)
            W[m & (np.abs(res[:, b]) > q), b] = 0.0
    return W


def _stage1(F, G, D, W):
    """Unconstrained per-band fit: theta ((ncol) x bands)."""
    theta = np.zeros((F.shape[1], D.shape[1]))
    for b in range(D.shape[1]):
        w = W[:, b]
        A = F.T @ (F * w[:, None])
        A = A + _penalty(A) * G
        theta[:, b] = np.linalg.lstsq(A, F.T @ (w * D[:, b]), rcond=None)[0]
    return theta


def _stage3(F, G, D, W, S):
    """Joint fit with fixed spectral shapes S (K x bands): Gamma (ncol x K)."""
    ncol, K = F.shape[1], S.shape[0]
    A = np.zeros((ncol * K, ncol * K))
    rhs = np.zeros(ncol * K)
    for b in range(D.shape[1]):
        w = W[:, b]
        if not w.any():
            continue
        A += np.kron(F.T @ (F * w[:, None]), np.outer(S[:, b], S[:, b]))
        rhs += np.kron(F.T @ (w * D[:, b]), S[:, b])
    A += _penalty(A) * np.kron(G, np.eye(K))
    return np.linalg.lstsq(A, rhs, rcond=None)[0].reshape(ncol, K)


def fit(samples, h, w, tiles, wavelengths, use_field=True, rows=None, floor=FLOOR):
    """Fit the model to the overlap blocks (rows: training mask, None = all).

    Returns (model, info) with info = {"shape_energy": [e1, e2],
    "unlinked_tiles": [names of tiles without any usable overlap block]}."""
    T = len(tiles)
    D, valid = _log_ratio(samples, floor)
    rows = np.ones(samples.n, bool) if rows is None else np.asarray(rows, bool)
    W = (valid & rows[:, None]).astype(float)
    F, G = _design(samples, h, w, T, use_field)
    # stage 1: per band, two rounds
    theta = _stage1(F, G, D, W)
    theta = _stage1(F, G, D, _outlier_round(D - F @ theta, W))
    # stage 2: shared spectral shapes
    _, sv, Vt = np.linalg.svd(theta, full_matrices=False)
    S = Vt[:N_SHAPES].copy()
    for k in range(S.shape[0]):
        if S[k].sum() < 0:
            S[k] = -S[k]
    energy = sv ** 2 / max(float((sv ** 2).sum()), 1e-300)
    # stage 3: joint fit with the shapes fixed, two rounds
    gamma = _stage3(F, G, D, W, S)
    gamma = _stage3(F, G, D, _outlier_round(D - F @ gamma @ S, W), S)
    amps = gamma[:T].copy()
    field = np.zeros((S.shape[0], len(MONOMIALS)))
    field[:, :F.shape[1] - T] = gamma[T:].T          # columns follow MONOMIALS
    used = W.any(axis=1)
    linked = np.array([bool(used[(samples.ti == t) | (samples.tj == t)].any()) for t in range(T)])
    if linked.any() and not linked.all():
        amps[~linked] = amps[linked].mean(axis=0)
    cx, cy, rho = sensor_norm(h, w)
    model = PhotometricModel(tiles=list(tiles), wavelengths=[float(x) for x in wavelengths],
                             shapes=S, amplitudes=amps, field=field, cx=cx, cy=cy, rho=rho)
    info = {"shape_energy": [float(e) for e in energy[:N_SHAPES]],
            "unlinked_tiles": [tiles[t] for t in range(T) if not linked[t]]}
    return normalize_gauge(model, h, w), info


# ----------------------------------------------------------------------------
# mismatch between overlapping tiles, and cross-validation
# ----------------------------------------------------------------------------
def _block_log_gains(samples, model):
    """(Gi, Gj): each tile's log gain at the block centres, (N, bands)."""
    Gi = np.zeros(samples.mi.shape)
    Gj = np.zeros(samples.mj.shape)
    for t in range(len(model.tiles)):
        m = samples.ti == t
        if m.any():
            Gi[m] = model.log_gain(t, samples.xi[m], samples.yi[m])
        m = samples.tj == t
        if m.any():
            Gj[m] = model.log_gain(t, samples.xj[m], samples.yj[m])
    return Gi, Gj


def _residuals(samples, model, floor):
    """Log-ratio residuals, validity and both tiles' corrected spectra."""
    D, valid = _log_ratio(samples, floor)
    if model is None:
        return D, valid, samples.mi, samples.mj
    Gi, Gj = _block_log_gains(samples, model)
    return D - (Gi - Gj), valid, samples.mi * np.exp(-Gi), samples.mj * np.exp(-Gj)


def _sam_deg(a, b):
    c = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-300)
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def _stats(res, valid, ci, cj, wavelengths):
    wl = np.asarray(wavelengths, float)
    sigma = {}
    for name, (lo, hi) in REGIONS.items():
        b = (wl >= lo) & (wl <= hi)
        r = res[:, b][valid[:, b]]
        sigma[name] = float(1.4826 * np.median(np.abs(r - np.median(r)))) if r.size else None
    full = valid.all(axis=1)
    sam = _sam_deg(ci[full], cj[full]) if full.any() else np.zeros(0)
    return {"robust_sigma": sigma,
            "sam_median_deg": float(np.median(sam)) if sam.size else None,
            "sam_p90_deg": float(np.percentile(sam, 90)) if sam.size else None,
            "n_blocks": int(res.shape[0])}


def mismatch(samples, wavelengths, model=None, rows=None, floor=FLOOR):
    """Photometric disagreement between overlapping tiles (model None: as
    captured): robust sigma of the log ratio per region, and the spectral
    angle between the two tiles' spectra at the same spot."""
    res, valid, ci, cj = _residuals(samples, model, floor)
    if rows is not None:
        rows = np.asarray(rows, bool)
        res, valid, ci, cj = res[rows], valid[rows], ci[rows], cj[rows]
    return _stats(res, valid, ci, cj, wavelengths)


def cross_validate(samples, h, w, tiles, wavelengths, use_field, floor=FLOOR, lines=None):
    """2-fold spatial cross-validation of the whole fit: held-out mismatch
    before and after, pooled over both folds. lines: None, or a scan-line form
    (LINE_FORMS) whose profiles are refitted on each training half too."""
    fold = ((samples.cy // CV_CELL).astype(int) + (samples.cx // CV_CELL).astype(int)) % 2 == 0
    res, valid, ci, cj = _residuals(samples, None, floor)
    res, ci, cj = res.copy(), ci.copy(), cj.copy()
    for train in (fold, ~fold):
        test = ~train
        if not test.any() or not train.any():
            continue
        model, _ = fit(samples, h, w, tiles, wavelengths, use_field, rows=train, floor=floor)
        if lines:
            model = with_line_gains(model, fit_line_gains(samples, model, h, rows=train,
                                                          floor=floor, form=lines), lines)
        r, _, a, b = _residuals(samples, model, floor)
        res[test], ci[test], cj[test] = r[test], a[test], b[test]
    return {"before": mismatch(samples, wavelengths, None, floor=floor),
            "after": _stats(res, valid, ci, cj, wavelengths)}


# ----------------------------------------------------------------------------
# scan-line gains (design 2026-12-06 §4.2)
# ----------------------------------------------------------------------------
def _row_basis(h, n_nodes, bin_lines):
    """(h, n_nodes) interpolation weights of every sensor row 0..h-1."""
    i0, f = line_interp(np.arange(h, dtype=float), n_nodes, bin_lines)
    B = np.zeros((h, n_nodes))
    B[np.arange(h), i0] += 1.0 - f
    B[np.arange(h), i0 + 1] += f
    return B


def fit_line_gains(samples, model, h, rows=None, floor=FLOOR, form="flat", bin_lines=None):
    """Scan-line profiles (n_tiles, n_nodes) fitted to what `model` leaves in the
    overlap blocks (rows: training mask, None = all). Each tile's interpolated
    profile has zero mean over the sensor rows 0..h-1 (the mean belongs to the
    tile gain). The tiles' slopes may differ, but they average to zero: a slope
    common to all tiles is the camera-frame field's linear v-term, while the
    differences between tiles are seen by the overlaps (design 2026-12-07)."""
    import scipy.sparse as sp
    bin_lines = LINE_BIN if bin_lines is None else int(bin_lines)
    T, N = len(model.tiles), line_nodes(h, bin_lines).size
    D, valid = _log_ratio(samples, floor)
    rows = np.ones(samples.n, bool) if rows is None else np.asarray(rows, bool)
    W = (valid & rows[:, None]).astype(float)
    Gi, Gj = _block_log_gains(samples, model)
    R = D - (Gi - Gj)                                     # what the gain model leaves
    sig = np.ones(D.shape[1]) if form == "flat" else np.asarray(model.shapes[0], float)
    den = (W * sig ** 2).sum(axis=1)
    q = (den > 0).astype(float)
    r = np.where(den > 0, (W * R * sig).sum(axis=1) / np.where(den > 0, den, 1.0), 0.0)
    i0, fi = line_interp(samples.yi, N, bin_lines)
    j0, fj = line_interp(samples.yj, N, bin_lines)
    k = np.arange(samples.n)
    X = sp.csr_matrix((np.concatenate([1.0 - fi, fi, -(1.0 - fj), -fj]),
                       (np.concatenate([k, k, k, k]),
                        np.concatenate([samples.ti * N + i0, samples.ti * N + i0 + 1,
                                        samples.tj * N + j0, samples.tj * N + j0 + 1]))),
                      shape=(samples.n, T * N))
    B = _row_basis(h, N, bin_lines)
    yc = np.arange(h, dtype=float) - (h - 1) / 2.0
    c_mean, c_slope = B.mean(axis=0), (yc @ B) / (yc @ yc)
    D2 = np.diff(np.eye(N), 2, axis=0)
    per_tile = (LINE_SMOOTH * (D2.T @ D2) + LINE_RIDGE * np.eye(N)
                + 1e3 * np.outer(c_mean, c_mean))
    s_all = np.tile(c_slope, T)                           # sum of the tiles' slopes
    reg = np.kron(np.eye(T), per_tile) + 1e3 * np.outer(s_all, s_all)

    def solve(weights):
        A = (X.T @ sp.diags(weights) @ X).toarray()
        m = np.trace(A) / A.shape[0] + 1e-12
        return np.linalg.solve(A + m * reg, X.T @ (weights * r))

    sol = solve(q)
    used = q > 0
    if used.sum() >= 50:                                  # one outlier round (Goldman)
        res = np.abs(r - X @ sol)
        sol = solve(q * (res <= np.quantile(res[used], 1.0 - OUTLIER_FRAC)))
    lines = sol.reshape(T, N)
    nodes_c = np.arange(N) * bin_lines - (h - 1) / 2.0
    common = np.mean([(yc @ (B @ lines[t])) / (yc @ yc) for t in range(T)])
    for t in range(T):                                    # exact gauge: no mean, no common slope
        lines[t] -= (B @ lines[t]).mean() + common * nodes_c
    return lines


def with_line_gains(model, lines, form, bin_lines=None):
    """Copy of `model` with the scan-line profiles attached."""
    return replace(model, lines=np.asarray(lines, float), line_form=form,
                   line_bin=LINE_BIN if bin_lines is None else int(bin_lines))


def stripe_check(samples, h, w, tiles, wavelengths, use_field, form, floor=FLOOR):
    """The scan-line profiles' stripe check (design 2026-12-07): each neighbour
    pair with at least STRIPE_MIN_BLOCKS blocks is held out in turn, the gain
    model and the profiles (`form`) are refitted on all other blocks, and the
    pair's residuals without and with those profiles are pooled over the pairs.
    A real scan-line gain is the same for every neighbour that sees those rows,
    so it carries over to the held-out pair; a profile learned from something
    local in one overlap does not. Returns the pooled held-out mismatch (all
    bands) without/with, the number of pairs held out, and the pair that got
    worst (None values when no pair could be held out). A pair that is the only
    link of a tile or group of tiles to the rest is not held out either (counted in
    `pairs_skipped`): without it that tile's gain would be arbitrary."""
    T = len(tiles)
    key = np.minimum(samples.ti, samples.tj) * T + np.maximum(samples.ti, samples.tj)
    present = np.unique(key)
    seen = [int(v) for v in np.unique(np.concatenate([samples.ti, samples.tj]))]

    def groups(without=None):
        """Number of separate groups of tiles linked by the pairs present."""
        parent = {t: t for t in seen}

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
        for kk in present:
            if kk != without:
                parent[find(int(kk // T))] = find(int(kk % T))
        return len({find(t) for t in seen})

    linked = groups()
    D, valid = _log_ratio(samples, floor)
    r0, r1 = np.zeros_like(D), np.zeros_like(D)
    c0i, c0j = np.zeros_like(samples.mi), np.zeros_like(samples.mj)
    c1i, c1j = np.zeros_like(samples.mi), np.zeros_like(samples.mj)
    held = np.zeros(samples.n, bool)
    pairs, skipped, worst = 0, 0, None
    for k in present:
        m = key == k
        if m.sum() < STRIPE_MIN_BLOCKS:
            continue
        if groups(without=k) > linked:             # the only link of a tile to the rest
            skipped += 1
            continue
        model, _ = fit(samples, h, w, tiles, wavelengths, use_field, rows=~m, floor=floor)
        lined = with_line_gains(model, fit_line_gains(samples, model, h, rows=~m, floor=floor,
                                                      form=form), form)
        a, b = _residuals(samples, model, floor), _residuals(samples, lined, floor)
        r0[m], c0i[m], c0j[m] = a[0][m], a[2][m], a[3][m]
        r1[m], c1i[m], c1j[m] = b[0][m], b[2][m], b[3][m]
        held |= m
        pairs += 1
        s0 = _stats(a[0][m], valid[m], a[2][m], a[3][m], wavelengths)["robust_sigma"]["all"]
        s1 = _stats(b[0][m], valid[m], b[2][m], b[3][m], wavelengths)["robust_sigma"]["all"]
        if s0 is not None and s1 is not None and (worst is None or s1 - s0 > worst[2] - worst[1]):
            worst = ([tiles[int(k // T)], tiles[int(k % T)]], s0, s1)
    out = {"heldout_all_without": None, "heldout_all_with": None, "pairs": pairs,
           "pairs_skipped": skipped, "worst_pair": None, "worst_pair_without": None,
           "worst_pair_with": None}
    if held.any():
        out["heldout_all_without"] = _stats(r0[held], valid[held], c0i[held], c0j[held],
                                            wavelengths)["robust_sigma"]["all"]
        out["heldout_all_with"] = _stats(r1[held], valid[held], c1i[held], c1j[held],
                                         wavelengths)["robust_sigma"]["all"]
    if worst is not None:
        out["worst_pair"], out["worst_pair_without"], out["worst_pair_with"] = worst
    return out


def line_candidates(cv_without, cv_with):
    """The scan-line forms whose checkerboard held-out mismatch is at least
    LINE_MIN_GAIN (relative) below the mismatch without profiles, best first."""
    base = cv_without["after"]["robust_sigma"]["all"]
    if base is None or not base > 0:
        return []
    scores = {f: cv["after"]["robust_sigma"]["all"] for f, cv in cv_with.items()}
    ok = [f for f, v in scores.items() if v is not None and (base - v) / base >= LINE_MIN_GAIN]
    return sorted(ok, key=scores.get)


def choose_line_term(cv_without, cv_with, stripe):
    """The scan-line form to keep: the best of line_candidates whose stripe check
    (stripe: {form: stripe_check result}) also lowers the held-out mismatch by
    at least LINE_MIN_GAIN; otherwise None."""
    for f in line_candidates(cv_without, cv_with):
        r = stripe.get(f) or {}
        b, a = r.get("heldout_all_without"), r.get("heldout_all_with")
        if b is not None and a is not None and b > 0 and (b - a) / b >= LINE_MIN_GAIN:
            return f
    return None


def field_conditioning(samples, h, w, n_tiles, floor=FLOOR):
    """How well the overlaps observe the camera-frame quadric: smallest / largest
    singular value of its design columns after projecting out the tile gains
    (0 = some direction is invisible, e.g. v^2 in a single row of tiles). The
    linear terms are not judged: the tilt gauge fixes them (see _gauge)."""
    _, valid = _log_ratio(samples, floor)
    rows = valid.any(axis=1)
    if rows.sum() < 3:
        return 0.0
    F, _ = _design(samples, h, w, n_tiles, True)
    A, B = F[rows, :n_tiles], F[rows, n_tiles + N_LINEAR:]
    resid = B - A @ np.linalg.lstsq(A, B, rcond=None)[0]
    sv = np.linalg.svd(resid, compute_uv=False)
    return float(sv.min() / sv.max()) if sv.max() > 0 else 0.0


def tile_groups(samples, n_tiles, floor=FLOOR):
    """Groups of tiles connected through usable overlap blocks (singletons are
    tiles without any)."""
    _, valid = _log_ratio(samples, floor)
    used = valid.any(axis=1)
    parent = list(range(n_tiles))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for i, j in set(zip(samples.ti[used].tolist(), samples.tj[used].tolist())):
        parent[find(i)] = find(j)
    groups = {}
    for t in range(n_tiles):
        groups.setdefault(find(t), []).append(t)
    return sorted(groups.values(), key=len, reverse=True)


# ----------------------------------------------------------------------------
# apply (design §4)
# ----------------------------------------------------------------------------
def correct_pixels(model, values, t, x, y, offset=None):
    """Corrected spectra (n, bands) float32 of tile t's pixels at sensor px
    (x, y): captured * exp(-log G - offset), computed in float64 (offset: the
    blend map at those pixels, or None)."""
    lg = model.log_gain(t, x, y)
    if offset is not None:
        lg = lg + offset
    return (np.asarray(values, np.float64) * np.exp(-lg)).astype(np.float32)


def corrected_paths(out_dir, name):
    out_dir = Path(out_dir)
    mosaic = out_dir / f"{name}_pano{SUFFIX}.bil"
    return {"mosaic": mosaic, "header": Path(str(mosaic) + ".hdr"),
            "preview": out_dir / f"{name}_pano{SUFFIX}_rgb.png",
            "blend": out_dir / f"{name}_pano{SUFFIX}_blend.npz"}


def tile_values(ctx, model, t, box):
    """Tile t's gains-corrected values (hb, wb, bands) float32 on canvas box
    (y0, y1, x0, x1), read at exactly the stitch's rounded source pixels;
    NaN where the tile does not cover the canvas."""
    by0, by1, bx0, bx1, ix, iy = ctx.tile_maps[t]
    y0, y1, x0, x1 = box
    h, w = ctx.loader.shape
    out = np.full((y1 - y0, x1 - x0, ctx.loader.n_bands), np.nan, np.float32)
    sy0, sy1, sx0, sx1 = max(y0, by0), min(y1, by1), max(x0, bx0), min(x1, bx1)
    if sy1 <= sy0 or sx1 <= sx0:
        return out
    sx = ix[sy0 - by0:sy1 - by0, sx0 - bx0:sx1 - bx0]
    sy = iy[sy0 - by0:sy1 - by0, sx0 - bx0:sx1 - bx0]
    inside = (sx >= 0) & (sx < w) & (sy >= 0) & (sy < h)
    ry, rx = np.nonzero(inside)
    region = out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0]
    cube = ctx.loader.cube(t)
    for s in range(0, ry.size, CHUNK):
        py, px = ry[s:s + CHUNK], rx[s:s + CHUNK]
        src_x, src_y = sx[py, px], sy[py, px]
        region[py, px] = correct_pixels(model, np.asarray(cube[src_y, :, src_x]), t, src_x, src_y)
    return out


def compute_blend(ctx, model, sigma=None):
    """Blend maps of this run's overlaps (design 2026-12-06 §4.3); sigma None:
    photometric_blend.BLEND_SIGMA at call time."""
    h, w = ctx.loader.shape
    boxes, footprints = [], []
    for by0, by1, bx0, bx1, ix, iy in ctx.tile_maps:
        boxes.append((by0, by1, bx0, bx1))
        footprints.append((ix >= 0) & (ix < w) & (iy >= 0) & (iy < h))

    def values(t, box):                           # one tile's pages mapped at a time
        v = tile_values(ctx, model, t, box)
        ctx.loader.release(t)
        return v
    return photometric_blend.blend_grids(
        values, footprints, boxes, ctx.label.shape, ctx.loader.n_bands,
        FLOOR * ctx.loader.reflectance_scale, sigma=sigma)


def _canvas_strip(k, i0, i1, H, W):
    """Canvas box (y0, y1, x0, x1) of file rows i0..i1 of a mosaic stored rotated by
    rot90 k over axes (0, 2): canvas rows for k = 0, 2, canvas columns for k = 1, 3."""
    return [(i0, i1, 0, W), (0, H, W - i1, W - i0), (H - i1, H - i0, 0, W),
            (0, H, i0, i1)][k % 4]


def _correct_strip(ctx, model, blend, lossless, box):
    """Corrected values of canvas box `box` (float32, shaped like `lossless`, its
    lossless values): each owned pixel corrected with its tile's gain (and blend
    map); holes stay 0."""
    y0, y1, x0, x1 = box
    out = np.zeros(lossless.shape, np.float32)
    for t, (by0, by1, bx0, bx1, ix, iy) in enumerate(ctx.tile_maps):
        sy0, sy1, sx0, sx1 = max(y0, by0), min(y1, by1), max(x0, bx0), min(x1, bx1)
        if sy1 <= sy0 or sx1 <= sx0:
            continue
        cy, cx = np.nonzero(ctx.label[sy0:sy1, sx0:sx1] == t)
        cy, cx = cy + sy0, cx + sx0
        for s in range(0, cy.size, CHUNK):
            py, px = cy[s:s + CHUNK], cx[s:s + CHUNK]
            off = None if blend is None else blend.log_offset(t, py, px)
            out[py - y0, :, px - x0] = correct_pixels(
                model, lossless[py - y0, :, px - x0], t, ix[py - by0, px - bx0],
                iy[py - by0, px - bx0], off)
    return out


def _lossless_limits(path, bands):
    """The lossless preview's stretch limits (read through a short-lived map)."""
    mm = envi_io.open_bil(path)
    try:
        return stitcher.pseudo_rgb_limits(mm, bands)
    finally:
        del mm


def write_corrected(ctx, model, blend=None):
    """Write the corrected mosaic and its preview next to the lossless ones.

    Every owned canvas pixel is its lossless value corrected with the gain at
    its (rounded) source pixel and, with `blend`, the owning tile's blend map
    there; holes stay 0. The mosaic is streamed: blocks of WRITE_ROWS file rows
    are read from the lossless file, corrected on the canvas and rotated back,
    so memory does not grow with the mosaic. The preview shares the lossless
    preview's stretch so the two compare directly. With `blend` the maps are
    stored in the sidecar file; without, a stale sidecar is removed. Returns the
    file names."""
    paths = corrected_paths(ctx.out_dir, ctx.name)
    src = ctx.pano_path
    hdr = envi_io.read_hdr(str(src) + ".hdr")
    shape = envi_io.bil_shape(hdr)
    H, W = ctx.label.shape
    k = ctx.rot_k
    bands = list(ctx.loader.rgb_bands)
    limits = _lossless_limits(src, bands)
    preview = np.zeros((shape[0], shape[2], 3), np.uint8)
    with open(paths["mosaic"], "wb") as f:
        for i0 in range(0, shape[0], WRITE_ROWS):
            i1 = min(shape[0], i0 + WRITE_ROWS)
            lossless = np.rot90(envi_io.read_bil_rows(src, i0, i1, hdr), -k, axes=(0, 2))
            out = _correct_strip(ctx, model, blend, lossless, _canvas_strip(k, i0, i1, H, W))
            rows = np.ascontiguousarray(np.rot90(out, k, axes=(0, 2)))
            rows.tofile(f)
            # NaN pixels (kept as NaN in the mosaic) are shown black, not cast to an undefined byte
            preview[i0:i1] = stitcher.pseudo_rgb(np.nan_to_num(rows[:, bands, :], nan=0.0),
                                                 (0, 1, 2), limits)
    desc = DESCRIPTION if blend is None else DESCRIPTION_BLENDED
    envi_io.write_bil_header(paths["mosaic"], shape, hdr, desc.format(name=ctx.name))
    cv2.imwrite(str(paths["preview"]), cv2.cvtColor(preview, cv2.COLOR_RGB2BGR))
    files = {"mosaic": paths["mosaic"].name, "preview": paths["preview"].name}
    if blend is not None:
        blend.save(paths["blend"])
        files["blend"] = paths["blend"].name
    elif paths["blend"].exists():
        paths["blend"].unlink()
    return files


def blend_record(blend, files, error=None):
    """The placement.json "blend" entry of a correction."""
    return {"applied": blend is not None, "method": "robust two-band",
            "sigma_px": None if blend is None else float(blend.sigma),
            "grid_px": None if blend is None else int(blend.grid),
            "file": files.get("blend"),
            "summary": None if blend is None else blend.summary(),
            "error": error}


def load_blend(out_dir, name, block):
    """The run's blend maps, or None when its correction is not blended. Raises
    when the block says blended but the sidecar is missing or damaged."""
    if not ((block or {}).get("blend") or {}).get("applied"):
        return None
    return photometric_blend.BlendMaps.load(corrected_paths(out_dir, name)["blend"])


# ----------------------------------------------------------------------------
# guards, file housekeeping and the command (design §3 step 7, §4, §5)
# ----------------------------------------------------------------------------
def plausible(model, h, w):
    """True when G stays within GAIN_RANGE at every tile, sensor position and band."""
    lo, hi = gain_range(model, h, w)
    return GAIN_RANGE[0] <= lo and hi <= GAIN_RANGE[1]


def benefit_ok(cv):
    """True when the held-out mismatch (all bands) is lower after correction."""
    return cv["after"]["robust_sigma"]["all"] < cv["before"]["robust_sigma"]["all"]


def remove_corrected(out_dir, name):
    """Delete this run's corrected mosaic, header and preview; returns what was removed."""
    removed = []
    for p in corrected_paths(out_dir, name).values():
        if p.exists():
            p.unlink()
            removed.append(p)
    return removed


def valid_corrected_preview(out_dir, name):
    """The corrected preview, if placement.json holds a correction made for
    this stitch (matching run fingerprint) and its files exist; else None."""
    pj = Path(out_dir) / "placement.json"
    try:
        report = json.loads(pj.read_text())
    except (OSError, ValueError):
        return None
    block = report.get("photometric")
    paths = corrected_paths(out_dir, name)
    if (not block or block.get("run_fingerprint") != run_fingerprint(report)
            or corrected_problem(out_dir, name, block) or not paths["preview"].is_file()):
        return None
    return paths["preview"]


def corrected_problem(out_dir, name, block=None):
    """Why the corrected mosaic cannot be read (missing, no header, wrong size,
    or blend maps missing when `block` says it was blended), or None when it
    is complete."""
    paths = corrected_paths(out_dir, name)
    if not paths["mosaic"].is_file():
        return f"{paths['mosaic'].name} is missing"
    try:
        hdr = envi_io.read_hdr(paths["header"])
        dtype = np.dtype(envi_io.DTYPE_MAP[int(hdr["data type"])])
        size = int(hdr["lines"]) * int(hdr["samples"]) * int(hdr["bands"]) * dtype.itemsize
    except (OSError, ValueError, KeyError):
        return f"{paths['header'].name} is missing or unreadable"
    if paths["mosaic"].stat().st_size != size:
        return f"{paths['mosaic'].name} is incomplete ({paths['mosaic'].stat().st_size} of {size} bytes)"
    if block is not None and (block.get("blend") or {}).get("applied"):
        try:
            load_blend(out_dir, name, block)
        except Exception:                          # missing, truncated or not an npz
            return f"{paths['blend'].name} is missing or unreadable"
    return None


def _constants():
    """The sampling, fit and guard constants this correction was made with."""
    names = ("BLOCK", "MARGIN", "BRIGHT", "FLOOR", "FLAT_KEEP", "MAX_BLOCKS_PER_PAIR",
             "OUTLIER_FRAC", "CV_CELL", "N_SHAPES", "GAIN_RANGE", "MIN_PAIRS", "MIN_BLOCKS",
             "FIELD_MIN_CONDITION", "TILT_MIN_SPREAD", "LINE_BIN", "LINE_SMOOTH", "LINE_RIDGE",
             "LINE_MIN_GAIN", "STRIPE_MIN_BLOCKS")
    g = globals()
    out = {n: list(g[n]) if isinstance(g[n], tuple) else g[n] for n in names}
    return {**out, **photometric_blend.constants()}


def _write_block(out_dir, block):
    """Store the block in placement.json by atomic replace."""
    pj = Path(out_dir) / "placement.json"
    report = json.loads(pj.read_text())
    report["photometric"] = block
    tmp = pj.with_name("placement.json.tmp")
    tmp.write_text(json.dumps(report, indent=2))
    os.replace(tmp, pj)


def _pct(v):
    return "n/a" if v is None else f"{100 * v:.1f}%"


def _deg(v):
    return "n/a" if v is None else f"{v:.2f}°"


def run(out_dir, tiles_dir=None, ortho_path=None, status=None, blend=True, scan_lines=False):
    """Correct a finished hyperspectral run; returns the stored block.

    Each step is printed as it starts; status(msg), if given, is called with it
    too (the stitch passes it to the GUI's progress bar). blend: fade the tiles'
    smooth differences across the overlaps (False: the gains-only correction).
    scan_lines: also try the scan-line gain term. It is off by default: on the
    artworks measured its profiles were far larger than lamp flicker can be, and a
    kept profile can still swing in rows at the tile ends that no overlap sees
    (design 2026-12-07, outcome).
    Raises PhotometricRefused (nothing written) or eval_context.RunError."""
    t0 = time.time()

    def step(msg):
        print(f"  {msg} …")
        if status:
            status(msg)
    step("loading the run")
    ctx = load_run(out_dir, tiles_dir, ortho_path)
    if ctx.loader.wavelengths is None:
        raise PhotometricRefused(PHOTO_ONLY)
    h, w = ctx.loader.shape
    tiles, wl = list(ctx.loader.names), ctx.loader.wavelengths
    floor = FLOOR * ctx.loader.reflectance_scale
    step("sampling tile overlaps")
    samples = sample_overlaps(ctx)
    ctx.loader.release()                           # sampling's mapped pages leave memory
    n_pairs = len(set(zip(samples.ti.tolist(), samples.tj.tolist())))
    print(f"    {n_pairs} overlapping pairs, {samples.n} blocks")
    if n_pairs < MIN_PAIRS or samples.n < MIN_BLOCKS:
        raise PhotometricRefused(f"too little overlap data ({n_pairs} pairs, {samples.n} blocks)")
    groups = [g for g in tile_groups(samples, len(tiles), floor) if len(g) > 1]
    if len(groups) > 1:
        names = "; ".join("{" + ", ".join(tiles[t] for t in g) + "}" for g in groups)
        raise PhotometricRefused(f"overlap blocks split the tiles into {len(groups)} groups "
                                 f"whose relative brightness cannot be measured: {names}")
    fallback, notes = None, []
    conditioning = field_conditioning(samples, h, w, len(tiles), floor)
    if conditioning < FIELD_MIN_CONDITION:
        fallback = NO_QUADRIC
        notes.append(f"camera-frame quadric not observable from these overlaps (conditioning "
                     f"{conditioning:.2g} < {FIELD_MIN_CONDITION}); fitted tile gains and the "
                     "linear camera terms only")
    step("fitting the gain model")
    model, info = fit(samples, h, w, tiles, wl, use_field=fallback is None, floor=floor)
    if not plausible(model, h, w):
        if fallback is None:
            fallback = NO_QUADRIC
            notes.append("the camera-frame quadric gave implausible gains; fitted tile gains "
                         "and the linear camera terms only")
            step("fitting again without the camera-frame quadric")
            model, info = fit(samples, h, w, tiles, wl, use_field=False, floor=floor)
        if not plausible(model, h, w):
            lo, hi = gain_range(model, h, w)
            raise PhotometricRefused(f"implausible gains (range {lo:.2f}–{hi:.2f}, allowed "
                                     f"{GAIN_RANGE[0]:.2f}–{GAIN_RANGE[1]:.2f})")
    step("cross-validating (held-out check)")
    cv = cross_validate(samples, h, w, tiles, wl, use_field=fallback is None, floor=floor)
    if not benefit_ok(cv):
        raise PhotometricRefused("correction would not improve held-out consistency ("
                                 f"{_pct(cv['before']['robust_sigma']['all'])} -> "
                                 f"{_pct(cv['after']['robust_sigma']['all'])})")
    lines_info = {"tried": bool(scan_lines), "kept": False, "form": None, "bin_lines": LINE_BIN,
                  "heldout_all_without": cv["after"]["robust_sigma"]["all"],
                  "heldout_all_with": {}, "stripe_check": {}}
    candidates, stripe, form = [], {}, None
    if scan_lines:                                 # opt-in (design 2026-12-07, outcome)
        step("fitting scan-line gains")
        cv_lines = {f: cross_validate(samples, h, w, tiles, wl, use_field=fallback is None,
                                      floor=floor, lines=f) for f in LINE_FORMS}
        candidates = line_candidates(cv, cv_lines)
        if candidates:
            step("checking the scan-line gains for stripes (each neighbour pair held out)")
            stripe = {f: stripe_check(samples, h, w, tiles, wl, fallback is None, f, floor=floor)
                      for f in candidates}
        form = choose_line_term(cv, cv_lines, stripe)
        lines_info.update(heldout_all_with={f: c["after"]["robust_sigma"]["all"]
                                            for f, c in cv_lines.items()}, stripe_check=stripe)
    if form is not None:
        lined = with_line_gains(model, fit_line_gains(samples, model, h, floor=floor, form=form),
                                form)
        if plausible(lined, h, w):
            model, cv = lined, cv_lines[form]
            lines_info.update(kept=True, form=form)
        else:
            notes.append("scan-line gains gave implausible gains; not used")
    maps, blend_error = None, None
    if blend:
        step("blending the overlaps")
        try:
            maps = compute_blend(ctx, model)
        except Exception as e:                     # the gains-only correction is still valid
            blend_error = f"{type(e).__name__}: {e}"
            notes.append(f"blending failed ({blend_error}); wrote the gains-only correction")
    step("writing the corrected mosaic")
    try:
        files = write_corrected(ctx, model, maps)
    except Exception as e:                         # applying or saving the maps failed
        if maps is None:
            raise
        blend_error = f"{type(e).__name__}: {e}"
        notes.append(f"blending failed ({blend_error}); wrote the gains-only correction")
        maps = None
        files = write_corrected(ctx, model, None)
    warnings = notes + [f"tile {n} has no usable overlap; gain left at the average"
                        for n in info["unlinked_tiles"]]
    model_dict = model.to_dict()
    block = {"model": MODEL_NAME, "version": MODEL_VERSION, "run_fingerprint": ctx.fingerprint,
             "formula": FORMULA, "gauge": GAUGE, **model_dict, "files": files,
             "line_gains": {**model_dict.get("line_gains", {}), **lines_info},
             "blend": blend_record(maps, files, blend_error),
             "fallback_used": fallback, "warnings": warnings,
             "diagnostics": {"cv": cv, "n_pairs": n_pairs, "n_blocks": samples.n,
                             "shape_energy": info["shape_energy"],
                             "field_conditioning": float(conditioning),
                             "seconds": round(time.time() - t0, 3)},
             "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
             "orthostitch_version": stitcher._version(), "constants": _constants()}
    _write_block(ctx.out_dir, block)
    b, a = cv["before"], cv["after"]
    print(f"  photometric correction: held-out mismatch {_pct(b['robust_sigma']['all'])} -> "
          f"{_pct(a['robust_sigma']['all'])}")
    print(f"  inter-tile spectral angle {_deg(b['sam_median_deg'])} -> "
          f"{_deg(a['sam_median_deg'])} (median)")
    shown = lines_info["form"] or (candidates[0] if candidates else None)
    sc = stripe.get(shown) if shown else None
    stripe_txt = (f"; stripe check {_pct(sc['heldout_all_without'])} -> "
                  f"{_pct(sc['heldout_all_with'])} ({sc['pairs']} pairs held out)") if sc else ""
    if not lines_info["tried"]:
        print("  scan-line gains: off (--scan-lines tries them)")
    elif lines_info["kept"]:
        print(f"  scan-line gains: used ({lines_info['form']}), held-out "
              f"{_pct(lines_info['heldout_all_without'])} -> "
              f"{_pct(lines_info['heldout_all_with'][lines_info['form']])}{stripe_txt}")
    else:
        tried = [v for v in lines_info["heldout_all_with"].values() if v is not None]
        print(f"  scan-line gains: not used (held-out {_pct(lines_info['heldout_all_without'])} "
              f"-> {_pct(min(tried) if tried else None)} at best{stripe_txt})")
    if maps is not None:
        print(f"  blended the overlaps (sigma {maps.sigma:g} px)")
    if fallback:
        print(f"  fallback: {fallback}")
    for msg in warnings:
        print(f"  warning: {msg}")
    written = [files["mosaic"], files["preview"]] + ([files["blend"]] if "blend" in files else [])
    print(f"  wrote {', '.join(written)} (lossless mosaic unchanged)")
    return block


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Optional photometric correction of a finished hyperspectral OrthoStitch "
                    "run (writes <name>_pano_photocorr.bil next to the lossless mosaic)")
    ap.add_argument("--run", required=True, help="stitch output folder (contains placement.json)")
    ap.add_argument("--tiles", help="tiles folder (overrides the run's provenance)")
    ap.add_argument("--ortho", help="ortho image (overrides the run's provenance)")
    ap.add_argument("--no-blend", action="store_true",
                    help="write the gains-only correction (no fading across the overlaps)")
    ap.add_argument("--scan-lines", action="store_true",
                    help="also try a brightness profile along each tile's scan lines (lamp "
                         "flicker); kept only if it passes the held-out and stripe checks")
    args = ap.parse_args(argv)
    try:
        run(args.run, args.tiles, args.ortho, blend=not args.no_blend, scan_lines=args.scan_lines)
        return 0
    except (RunError, PhotometricRefused) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
