"""Photometric metrics of a run, lossless and (when present) corrected.

M7 photometric consistency: how much overlapping tiles disagree at the same
spot (robust sigma of the per-band log ratio by wavelength region, and the
spectral angle between the two tiles' spectra). Measured on a block grid offset
from the fit's, so it is in-sample but not the fit's own blocks; the held-out
(cross-validated) numbers come from the photometric block's diagnostics.

M8 correction footprint: how far the correction moved the spectra (angle
between lossless and corrected spectra), the gain range, and a check that every
owned pixel of the corrected file is exactly lossless x exp(-log G - o) from the
stored parameters (o: the stored blend map of the owning tile, 0 without blending).
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import photometric  # noqa: E402
from photometric_model import gain_range  # noqa: E402

REL_TOL = 1e-6           # M8 reproducibility tolerance (float32 rounding)


def eval_samples(ctx):
    """The evaluation block sample (offset grid, all bright blocks)."""
    return photometric.sample_overlaps(ctx, offset=photometric.EVAL_OFFSET, flat_only=False)


def consistency(ctx, model=None, samples=None):
    """M7 on the lossless data (model None) or as corrected by `model`."""
    s = eval_samples(ctx) if samples is None else samples
    out = photometric.mismatch(s, ctx.loader.wavelengths, model,
                               floor=photometric.FLOOR * ctx.loader.reflectance_scale)
    out["in_sample"] = True
    return out


def _sam_deg(a, b):
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    ok = np.isfinite(na) & np.isfinite(nb) & (na > 0) & (nb > 0)
    c = (a[ok] * b[ok]).sum(1) / (na[ok] * nb[ok])
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def footprint(ctx, model, blend=None):
    """M8: spectral change, gain range and exhaustive reproducibility check
    (blend: the run's stored blend maps, None for a gains-only correction)."""
    lossless, corrected = ctx.pano(), ctx.pano_photocorr()
    checked = violations = 0
    max_rel = 0.0
    sams = []
    for t, (by0, by1, bx0, bx1, ix, iy) in enumerate(ctx.tile_maps):
        sy, sx = np.nonzero(ctx.label[by0:by1, bx0:bx1] == t)
        for s in range(0, sy.size, photometric.CHUNK):
            cy, cx = sy[s:s + photometric.CHUNK], sx[s:s + photometric.CHUNK]
            src = np.asarray(lossless[cy + by0, :, cx + bx0])
            got = np.asarray(corrected[cy + by0, :, cx + bx0])
            off = None if blend is None else blend.log_offset(t, cy + by0, cx + bx0)
            want = photometric.correct_pixels(model, src, t, ix[cy, cx], iy[cy, cx], off)
            diff = np.abs(got.astype(np.float64) - want)
            same_nan = np.isnan(got) & np.isnan(want)
            with np.errstate(invalid="ignore"):
                bad = ~((diff <= REL_TOL * np.abs(want)) | same_nan)
                rel = np.where(np.isfinite(diff) & (np.abs(want) > 0),
                               diff / np.maximum(np.abs(want), 1e-30), 0.0)
            violations += int(bad.any(axis=1).sum())
            max_rel = max(max_rel, float(rel.max()) if rel.size else 0.0)
            checked += cy.size
            sams.append(_sam_deg(src.astype(np.float64), got.astype(np.float64)))
    sams = np.concatenate(sams) if sams else np.zeros(0)
    h, w = ctx.loader.shape
    lo, hi = gain_range(model, h, w)
    return {"sam_change_median_deg": float(np.median(sams)) if sams.size else None,
            "sam_change_p95_deg": float(np.percentile(sams, 95)) if sams.size else None,
            "gain_min": lo, "gain_max": hi, "pixels_checked": int(checked),
            "violations": int(violations), "max_rel_err": max_rel}
