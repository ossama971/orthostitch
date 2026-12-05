"""Spectral metrics of a finished run.

M4 losslessness: every owned mosaic pixel, read back from the written file,
equals its source tile pixel in every band.
M5 seam visibility: per band, the brightness step across tile seams relative
to the ordinary step between adjacent pixels of the same tile.
"""

import numpy as np

CHUNK = 1_000_000          # pixels compared per batch (bounds memory)


def _equal_rows(src, out):
    """Row-wise exact equality; NaN counts as equal to NaN."""
    if np.issubdtype(out.dtype, np.floating):
        eq = (src == out) | (np.isnan(src) & np.isnan(out))
    else:
        eq = src == out
    return eq.all(axis=1)


def lossless_exhaustive(ctx):
    """M4: bit-exact check of every owned pixel of the written mosaic."""
    pano = ctx.pano()
    checked = mismatches = 0
    src_dtype = None
    for t, (by0, by1, bx0, bx1, ix, iy) in enumerate(ctx.tile_maps):
        sy, sx = np.nonzero(ctx.label[by0:by1, bx0:bx1] == t)
        if sy.size == 0:
            continue
        cube = ctx.loader.cube(t)
        src_dtype = src_dtype or str(cube.dtype)
        for s in range(0, sy.size, CHUNK):
            cy, cx = sy[s:s + CHUNK], sx[s:s + CHUNK]
            src = np.asarray(cube[iy[cy, cx], :, ix[cy, cx]])
            out = np.asarray(pano[cy + by0, :, cx + bx0])
            checked += cy.size
            mismatches += int((~_equal_rows(src.astype(out.dtype), out)).sum())
    return {"pixels_checked": int(checked), "mismatches": int(mismatches),
            "bands": int(pano.shape[1]), "dtype_disk": str(pano.dtype),
            "dtype_source": src_dtype, "bit_exact": mismatches == 0}


def _neighbour_pairs(label, seam):
    """Flat index pairs of horizontal + vertical 4-neighbours.

    seam=True: different labels, both >= 0. seam=False: same label >= 0."""
    W = label.shape[1]
    out_a, out_b = [], []
    for a, b, step in ((label[:, :-1], label[:, 1:], 1), (label[:-1, :], label[1:, :], W)):
        cond = (a >= 0) & (b >= 0) & ((a != b) if seam else (a == b))
        ys, xs = np.nonzero(cond)
        ia = ys * W + xs
        out_a.append(ia)
        out_b.append(ia + step)
    return np.concatenate(out_a), np.concatenate(out_b)


def seam_pairs(label):
    """Flat index pairs (ia, ib) of 4-neighbours on a seam (holes excluded)."""
    return _neighbour_pairs(label, seam=True)


def texture_pairs(label, n, rng, max_rounds=20):
    """Up to n random 4-neighbour pairs inside one tile (same label >= 0).

    Sampled directly instead of enumerating every pair, so memory stays small
    on gigapixel-scale photographic canvases."""
    H, W = label.shape
    flat = label.ravel()
    out_a, out_b, got = [], [], 0
    for _ in range(max_rounds):
        m = 2 * (n - got) + 1000
        vert = rng.random(m) < 0.5
        y = rng.integers(0, max(H - 1, 1), m)
        x = rng.integers(0, max(W - 1, 1), m)
        a = y * W + x
        b = np.where(vert, a + W, a + 1)
        ok = (flat[a] >= 0) & (flat[a] == flat[b])
        take = min(n - got, int(ok.sum()))
        out_a.append(a[ok][:take])
        out_b.append(b[ok][:take])
        got += take
        if got >= n:
            break
    if not out_a:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.concatenate(out_a), np.concatenate(out_b)


def _subsample(ia, ib, n, rng):
    if ia.size > n:
        sel = np.sort(rng.choice(ia.size, n, replace=False))
        return ia[sel], ib[sel]
    return ia, ib


def _median_step(pano, ia, ib, W):
    """Per-band median |pano[a] - pano[b]| over the index pairs."""
    ya, xa = np.divmod(ia, W)
    yb, xb = np.divmod(ib, W)
    A = np.asarray(pano[ya, :, xa], np.float64)
    B = np.asarray(pano[yb, :, xb], np.float64)
    return np.median(np.abs(A - B), axis=0)


def seam_visibility(ctx, max_pairs=200_000, pano=None):
    """M5: per-band seam step, texture step and their ratio (1 = invisible).

    pano: the mosaic to measure (default: the run's lossless mosaic)."""
    rng = np.random.default_rng(0)
    pano = ctx.pano() if pano is None else pano
    W = ctx.label.shape[1]
    sa, sb = _subsample(*seam_pairs(ctx.label), max_pairs, rng)
    ta, tb = texture_pairs(ctx.label, max_pairs, rng)
    seam = _median_step(pano, sa, sb, W) if sa.size else np.full(pano.shape[1], np.nan)
    tex = _median_step(pano, ta, tb, W) if ta.size else np.full(pano.shape[1], np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(tex > 0, seam / tex, np.nan)
    wl = ctx.loader.wavelengths
    per_band = [{"band": b,
                 "wavelength_nm": None if wl is None else float(wl[b]),
                 "seam_step": float(seam[b]), "texture": float(tex[b]),
                 "ratio": None if np.isnan(ratio[b]) else float(ratio[b])}
                for b in range(pano.shape[1])]
    finite = ratio[np.isfinite(ratio)]
    return {"n_seam_pairs": int(sa.size),
            "median_ratio": float(np.median(finite)) if finite.size else None,
            "per_band": per_band}
