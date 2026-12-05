import numpy as np
import pytest

import photometric
from eval_context import load_run
from photometric import EVAL_OFFSET, FLOOR, MARGIN, sample_overlaps
from tests.conftest import TILE_H, TILE_W, truth_log_gain


@pytest.fixture(scope="module")
def ctx(stitched_photo_hsi_run):
    return load_run(stitched_photo_hsi_run)


@pytest.fixture(scope="module")
def samples(ctx):
    return sample_overlaps(ctx)


def _truth_diff(s):
    out = np.zeros_like(s.mi)
    for r in range(s.mi.shape[0]):
        out[r] = (truth_log_gain(int(s.ti[r]), s.xi[r:r + 1], s.yi[r:r + 1])[0]
                  - truth_log_gain(int(s.tj[r]), s.xj[r:r + 1], s.yj[r:r + 1])[0])
    return out


def test_samples_follow_truth(samples):
    ok = ((samples.mi > FLOOR) & (samples.mj > FLOOR)).all(axis=1)
    assert ok.sum() > 200
    err = np.abs(np.log(samples.mi[ok] / samples.mj[ok]) - _truth_diff(samples)[ok])
    assert np.all(np.median(err, axis=0) < 0.01)


def test_samples_inside_margins_and_deterministic(ctx, samples):
    for x in (samples.xi, samples.xj):
        assert x.min() >= MARGIN and x.max() <= TILE_W - 1 - MARGIN
    for y in (samples.yi, samples.yj):
        assert y.min() >= MARGIN and y.max() <= TILE_H - 1 - MARGIN
    assert np.all(samples.ti < samples.tj)
    again = sample_overlaps(ctx)
    for name in ("mi", "mj", "ti", "tj", "xi", "yi", "xj", "yj", "cy", "cx"):
        np.testing.assert_array_equal(getattr(again, name), getattr(samples, name))


def test_eval_sampling_differs(ctx, samples):
    ev = sample_overlaps(ctx, offset=EVAL_OFFSET, flat_only=False)
    assert ev.mi.shape[0] > samples.mi.shape[0]
    key = lambda s: set(zip(s.ti.tolist(), s.tj.tolist(), s.cy.tolist(), s.cx.tolist()))
    assert not (key(ev) & key(samples))


def test_reflectance_scale_read(ctx):
    assert ctx.loader.reflectance_scale == 1.0


# --- Task 3: fit, mismatch, cross-validation --------------------------------
from dataclasses import replace  # noqa: E402

from photometric import cross_validate, fit  # noqa: E402


def _fit(ctx, s, **kw):
    return fit(s, TILE_H, TILE_W, list(ctx.loader.names), ctx.loader.wavelengths, **kw)


def _recovery_error(ctx, model):
    gx, gy = np.meshgrid(np.linspace(0, TILE_W - 1, 9), np.linspace(0, TILE_H - 1, 9))
    r = np.concatenate([model.log_gain(t, gx, gy) - truth_log_gain(t, gx, gy)
                        for t in range(len(ctx.loader.names))])
    return np.abs(r - r.mean(axis=0)).max()


def _copy(s):
    return replace(s, **{k: getattr(s, k).copy() for k in
                         ("mi", "mj", "ti", "tj", "xi", "yi", "xj", "yj", "cy", "cx")})


def test_fit_recovers_truth(ctx, samples):
    model, info = _fit(ctx, samples)
    assert _recovery_error(ctx, model) <= 0.02
    assert info["unlinked_tiles"] == []
    assert len(info["shape_energy"]) == 2 and info["shape_energy"][0] > 0.5


def test_shapes_orthonormal_and_signed(ctx, samples):
    model, _ = _fit(ctx, samples)
    np.testing.assert_allclose(model.shapes @ model.shapes.T, np.eye(2), atol=1e-9)
    assert np.all(model.shapes.sum(axis=1) >= 0)


def test_cv_improves_on_corrupted(ctx, samples):
    cv = cross_validate(samples, TILE_H, TILE_W, list(ctx.loader.names),
                        ctx.loader.wavelengths, use_field=True)
    before, after = cv["before"], cv["after"]
    assert after["robust_sigma"]["all"] < 0.5 * before["robust_sigma"]["all"]
    assert after["sam_median_deg"] < before["sam_median_deg"]
    assert before["n_blocks"] == after["n_blocks"] == samples.n


def test_fit_without_field_has_zero_field(ctx, samples):
    model, _ = _fit(ctx, samples, use_field=False)
    assert np.all(model.field == 0)


def test_fit_ignores_nan_and_nonpositive(ctx, samples):
    s = _copy(samples)
    s.mi[:50, 0] = np.nan
    s.mj[50:100, 1] = -0.01
    model, _ = _fit(ctx, s)
    for arr in (model.shapes, model.amplitudes, model.field):
        assert np.all(np.isfinite(arr))
    assert _recovery_error(ctx, model) <= 0.03


def test_unlinked_tile_gets_gauge_mean(ctx, samples):
    keep = (samples.ti != 3) & (samples.tj != 3)
    s = replace(samples, **{k: getattr(samples, k)[keep] for k in
                            ("mi", "mj", "ti", "tj", "xi", "yi", "xj", "yj", "cy", "cx")})
    model, info = _fit(ctx, s)
    assert info["unlinked_tiles"] == [ctx.loader.names[3]]
    for arr in (model.shapes, model.amplitudes, model.field):
        assert np.all(np.isfinite(arr))
    np.testing.assert_allclose(model.amplitudes[3], model.amplitudes.mean(axis=0), atol=1e-12)


def test_band_without_data_gets_no_correction(ctx, samples):
    s = _copy(samples)
    s.mi[:, 5] = 0.0
    model, _ = _fit(ctx, s)
    assert np.all(np.abs(model.shapes[:, 5]) < 1e-6)


# --- final review: camera-field observability --------------------------------
from photometric import field_conditioning  # noqa: E402
from photometric import Samples  # noqa: E402


def _layout_samples(offsets, size=512, step=16, margin=8):
    """Overlap blocks of square tiles placed by pure translation (canvas px)."""
    rows = {k: [] for k in ("ti", "tj", "xi", "yi", "xj", "yj", "cy", "cx")}
    for i in range(len(offsets)):
        for j in range(i + 1, len(offsets)):
            (ax, ay), (bx, by) = offsets[i], offsets[j]
            x0, x1 = max(ax, bx) + margin, min(ax, bx) + size - margin
            y0, y1 = max(ay, by) + margin, min(ay, by) + size - margin
            for Y in range(y0, y1, step):
                for X in range(x0, x1, step):
                    for k, v in (("ti", i), ("tj", j), ("xi", X - ax), ("yi", Y - ay),
                                 ("xj", X - bx), ("yj", Y - by), ("cy", Y), ("cx", X)):
                        rows[k].append(v)
    n = len(rows["ti"])
    arr = {k: np.asarray(v, float) for k, v in rows.items()}
    return Samples(mi=np.ones((n, 3)), mj=np.ones((n, 3)), ti=arr["ti"].astype(int),
                   tj=arr["tj"].astype(int), xi=arr["xi"], yi=arr["yi"], xj=arr["xj"],
                   yj=arr["yj"], cy=arr["cy"], cx=arr["cx"])


def test_field_conditioning_flags_single_row_scan():
    strip = _layout_samples([(0, 0), (350, 0), (700, 0)])         # v^2 cannot be seen
    grid = _layout_samples([(0, 0), (350, 0), (0, 350), (350, 350)])
    assert field_conditioning(strip, 512, 512, 3) < photometric.FIELD_MIN_CONDITION
    assert field_conditioning(grid, 512, 512, 4) > photometric.FIELD_MIN_CONDITION


def test_field_conditioning_of_fixture_is_fine(ctx, samples):
    assert field_conditioning(samples, TILE_H, TILE_W, 4) > photometric.FIELD_MIN_CONDITION
