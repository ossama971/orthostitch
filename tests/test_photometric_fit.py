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


def _recovery_error(ctx, model, s):
    """Largest error of the fitted log gain, up to what overlaps cannot see: a
    per-band constant and a per-band brightness ramp across the canvas (the
    fixture's tiles are pure translations; their offsets come from s)."""
    gx, gy = np.meshgrid(np.linspace(0, TILE_W - 1, 9), np.linspace(0, TILE_H - 1, 9))
    r, X, Y = [], [], []
    for t in range(len(ctx.loader.names)):
        i, j = s.ti == t, s.tj == t
        ox = np.median(np.r_[s.cx[i] - s.xi[i], s.cx[j] - s.xj[j]])
        oy = np.median(np.r_[s.cy[i] - s.yi[i], s.cy[j] - s.yj[j]])
        r.append(model.log_gain(t, gx, gy) - truth_log_gain(t, gx, gy))
        X.append(gx.ravel() + ox)
        Y.append(gy.ravel() + oy)
    r = np.concatenate(r)
    A = np.c_[np.ones(r.shape[0]), np.concatenate(X), np.concatenate(Y)]
    return np.abs(r - A @ np.linalg.lstsq(A, r, rcond=None)[0]).max()


def _copy(s):
    return replace(s, **{k: getattr(s, k).copy() for k in
                         ("mi", "mj", "ti", "tj", "xi", "yi", "xj", "yj", "cy", "cx")})


def test_fit_recovers_truth(ctx, samples):
    model, info = _fit(ctx, samples)
    assert _recovery_error(ctx, model, samples) <= 0.02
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


def test_fit_without_quadric_has_zero_quadric(ctx, samples):
    """Without the quadric the linear camera terms stay: they carry the tilt."""
    model, _ = _fit(ctx, samples, use_field=False)
    assert np.all(model.field[:, 2:] == 0)
    assert np.abs(model.field[:, :2]).max() > 0


def test_fit_ignores_nan_and_nonpositive(ctx, samples):
    s = _copy(samples)
    s.mi[:50, 0] = np.nan
    s.mj[50:100, 1] = -0.01
    model, _ = _fit(ctx, s)
    for arr in (model.shapes, model.amplitudes, model.field):
        assert np.all(np.isfinite(arr))
    assert _recovery_error(ctx, model, samples) <= 0.03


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


# --- tilt gauge: no brightness ramp across the mosaic (2026-12-06) ------------
# Overlaps cannot tell a camera pattern that is brighter on one side of the sensor
# from tile gains that rise steadily across the mosaic (Goldman 2010 §5.2). Putting
# all of it in the tile gains made one end of every real mosaic too bright.
from photometric import mismatch  # noqa: E402

GRID3 = [(x, y) for y in (0, 350, 700) for x in (0, 350, 700)]
SHAPE = np.array([1.3, 1.2, 1.0, 0.8])
WL4 = [450.0, 550.0, 650.0, 850.0]
RHO512 = float(np.hypot(256, 256))


def _seen_through(s, log_gain):
    """s with the block spectra of a random scene seen through log_gain(t, x, y)."""
    scene = np.random.default_rng(7).uniform(0.1, 0.5, (s.n, SHAPE.size))
    return replace(s, mi=scene * np.exp(log_gain(s.ti, s.xi, s.yi)),
                   mj=scene * np.exp(log_gain(s.tj, s.xj, s.yj)))


def _camera_linear(t, x, y):
    """A camera-frame pattern brighter on one side of the sensor, no tile gains."""
    u, v = (np.asarray(x, float) - 255.5) / RHO512, (np.asarray(y, float) - 255.5) / RHO512
    return np.outer(0.3 * u - 0.2 * v, SHAPE)


def _tile_mean_log_gain(model, n_tiles):
    gx, gy = np.meshgrid(np.linspace(0, 511, 9), np.linspace(0, 511, 9))
    return np.array([model.log_gain(t, gx, gy).mean(axis=0) for t in range(n_tiles)])


def _trend_per_1000px(values, offsets):
    """Least-squares slope (per 1000 canvas px, x and y) of per-tile values."""
    xy = np.asarray(offsets, float)
    A = np.c_[np.ones(len(xy)), xy / 1000.0]
    return np.linalg.lstsq(A, values, rcond=None)[0][1:]


def test_one_sided_camera_pattern_is_not_turned_into_a_mosaic_ramp():
    s = _seen_through(_layout_samples(GRID3), _camera_linear)
    model, _ = fit(s, 512, 512, [f"t{i}" for i in range(9)], WL4)
    gx, gy = np.meshgrid(np.linspace(0, 511, 9), np.linspace(0, 511, 9))
    r = np.stack([model.log_gain(t, gx, gy) - _camera_linear(t, gx.ravel(), gy.ravel())
                  for t in range(9)])
    assert np.abs(r - r.mean(axis=(0, 1))).max() < 0.01


def test_tile_gains_have_no_trend_across_the_mosaic():
    xy = np.asarray(GRID3, float)
    bump = np.zeros(9)
    bump[4] = 0.1                                         # centre tile genuinely brighter
    a = 0.5e-3 * xy[:, 0] - 0.3e-3 * xy[:, 1] + bump      # plus a steady ramp

    def tile_trend(t, x, y):
        return np.outer(a[np.asarray(t)], SHAPE)
    s = _seen_through(_layout_samples(GRID3), tile_trend)
    model, _ = fit(s, 512, 512, [f"t{i}" for i in range(9)], WL4)
    m = _tile_mean_log_gain(model, 9)
    assert np.abs(_trend_per_1000px(m, GRID3)).max() < 1e-3
    np.testing.assert_allclose(m[4] - np.delete(m, 4, axis=0).mean(axis=0), 0.1 * SHAPE,
                               atol=1e-3)
    assert mismatch(s, WL4, model)["robust_sigma"]["all"] < 1e-6   # overlaps still agree


def test_single_row_keeps_cross_row_linear_term_at_zero():
    """A row of tiles cannot see a linear pattern across the row: it stays ~0
    instead of being blown up by the few px of vertical jitter (unpinned it
    reaches ~-5.8 here). Not exactly 0: the row itself is tilted by ~0.6 deg."""
    row = [(0, 0), (350, 4), (700, -3)]
    a = 0.5e-3 * np.array([0.0, 350.0, 700.0]) + np.array([0.0, 0.03, -0.02])
    s = _seen_through(_layout_samples(row), lambda t, x, y: np.outer(a[np.asarray(t)], SHAPE))
    model, _ = fit(s, 512, 512, ["t0", "t1", "t2"], WL4, use_field=False)
    assert np.all(np.isfinite(model.field))
    assert np.abs(model.field[:, 1]).max() < 0.01                  # v term
    m = _tile_mean_log_gain(model, 3)
    along = np.polyfit([0.0, 0.35, 0.70], m, 1)[0]                 # per 1000 px along the row
    assert np.abs(along).max() < 1e-3                               # no trend along the row


# --- scan-line gains (version 3) ----------------------------------------------------
from photometric import LINE_MIN_GAIN, choose_line_term, fit_line_gains, with_line_gains  # noqa: E402
from photometric_model import line_interp  # noqa: E402

FLICKER_LAYOUT = [(0, 0), (350, 37), (0, 350), (350, 387)]
NAMES4 = [f"t{i}" for i in range(4)]


def _flicker(t, x, y):
    """Achromatic scan-line flicker on tiles 1 and 2 (sensor row y)."""
    t, y = np.asarray(t), np.asarray(y, float)
    amp = np.where(t == 1, 0.06, np.where(t == 2, 0.04, 0.0))
    return np.outer(amp * np.sin(2 * np.pi * y / 64 + t), np.ones(SHAPE.size))


def _profile(lines, t, y):
    i0, f = line_interp(y, lines.shape[1], 8)
    return (1 - f) * lines[t, i0] + f * lines[t, i0 + 1]


def test_line_gains_explain_scan_line_flicker():
    s = _seen_through(_layout_samples(FLICKER_LAYOUT), _flicker)
    model, _ = fit(s, 512, 512, NAMES4, WL4)
    before = mismatch(s, WL4, model)["robust_sigma"]["all"]
    lines = fit_line_gains(s, model, 512, form="flat")
    after = mismatch(s, WL4, with_line_gains(model, lines, "flat"))["robust_sigma"]["all"]
    assert before > 0.02 and after < 0.3 * before


DRIFT_SLOPES = np.array([0.08, -0.05, 0.0, 0.06, 0.02, -0.07, 0.04, 0.0, -0.03])
NAMES9 = [f"t{i}" for i in range(9)]


def _drift(t, x, y):
    """Achromatic brightness drift along each tile's scan (sensor rows), its own slope per tile."""
    t, y = np.asarray(t), np.asarray(y, float)
    return np.outer(DRIFT_SLOPES[t] * (y - 255.5) / 511.0, np.ones(SHAPE.size))


def test_line_gains_follow_per_tile_drift():
    s = _seen_through(_layout_samples(GRID3), _drift)
    model, _ = fit(s, 512, 512, NAMES9, WL4)
    before = mismatch(s, WL4, model)["robust_sigma"]["all"]
    lined = with_line_gains(model, fit_line_gains(s, model, 512, form="flat"), "flat")
    assert before > 0.015 and mismatch(s, WL4, lined)["robust_sigma"]["all"] < 0.5 * before


def test_line_gains_have_zero_mean_per_tile_and_no_common_slope():
    s = _seen_through(_layout_samples(GRID3), _drift)
    model, _ = fit(s, 512, 512, NAMES9, WL4)
    lines = fit_line_gains(s, model, 512, form="flat")
    y = np.arange(512.0)
    slopes = []
    for t in range(9):
        p = _profile(lines, t, y)
        assert abs(p.mean()) < 1e-10
        slopes.append(np.polyfit(y, p, 1)[0])
    assert abs(np.mean(slopes)) < 1e-12 and np.ptp(slopes) * 511 > 0.05


def test_line_gains_stay_small_without_flicker():
    s = _seen_through(_layout_samples(GRID3), _camera_linear)
    model, _ = fit(s, 512, 512, [f"t{i}" for i in range(9)], WL4)
    assert np.abs(fit_line_gains(s, model, 512, form="flat")).max() < 0.005


def test_cross_validation_refits_the_line_gains_per_fold(monkeypatch):
    s = _seen_through(_layout_samples(FLICKER_LAYOUT), _flicker)
    seen, real = [], photometric.fit_line_gains
    monkeypatch.setattr(photometric, "fit_line_gains",
                        lambda *a, **kw: seen.append(np.asarray(kw["rows"])) or real(*a, **kw))
    with_l = cross_validate(s, 512, 512, NAMES4, WL4, True, lines="flat")
    without = cross_validate(s, 512, 512, NAMES4, WL4, True)
    assert len(seen) == 2 and not seen[0].all() and np.array_equal(seen[0], ~seen[1])
    assert with_l["after"]["robust_sigma"]["all"] < without["after"]["robust_sigma"]["all"]


# --- stripe check: each neighbour pair held out in turn (design 2026-12-07) ----------
from photometric import STRIPE_MIN_BLOCKS, line_candidates, stripe_check  # noqa: E402

STRIP3 = [(0, 0), (350, 0), (700, 0)]


def _noisy(s, sd=0.01, seed=3):
    rng = np.random.default_rng(seed)
    return replace(s, mi=s.mi * np.exp(rng.normal(0, sd, s.mi.shape)),
                   mj=s.mj * np.exp(rng.normal(0, sd, s.mj.shape)))


def _one_side_ramp(tile, side):
    """A sheen ramp along the rows that `tile` sees on one side of its sensor only."""
    def log_gain(t, x, y):
        t, x, y = np.asarray(t), np.asarray(x, float), np.asarray(y, float)
        on = (t == tile) & ((x < 170) if side == "left" else (x > 340))
        return np.outer(np.where(on, 0.12 * (y - 255.5) / 511.0, 0.0), np.ones(SHAPE.size))
    return log_gain


def _gain(r):
    return (r["heldout_all_without"] - r["heldout_all_with"]) / r["heldout_all_without"]


def test_choose_line_term_needs_both_held_out_tests():
    cv = lambda a: {"after": {"robust_sigma": {"all": a}}}  # noqa: E731
    sc = lambda b, a: {"heldout_all_without": b, "heldout_all_with": a}  # noqa: E731
    assert LINE_MIN_GAIN == 0.05 and STRIPE_MIN_BLOCKS == 30
    both = {"flat": cv(0.090), "shape1": cv(0.094)}
    assert line_candidates(cv(0.100), {"flat": cv(0.097), "shape1": cv(0.094)}) == ["shape1"]
    assert line_candidates(cv(0.100), both) == ["flat", "shape1"]
    assert choose_line_term(cv(0.100), both, {"flat": sc(0.1, 0.09), "shape1": sc(0.1, 0.09)}) == "flat"
    assert choose_line_term(cv(0.100), both, {"flat": sc(0.1, 0.097), "shape1": sc(0.1, 0.09)}) == "shape1"
    assert choose_line_term(cv(0.100), both, {"flat": sc(0.1, 0.097), "shape1": sc(None, None)}) is None
    assert choose_line_term(cv(0.100), {"flat": cv(0.097)}, {"flat": sc(0.1, 0.05)}) is None


def test_stripe_check_confirms_real_drift():
    s = _noisy(_seen_through(_layout_samples(GRID3), _drift))
    r = stripe_check(s, 512, 512, NAMES9, WL4, True, "flat")
    assert r["pairs"] == 20 and r["pairs_skipped"] == 0 and _gain(r) > 0.25   # prototype: +51 %


def test_stripe_check_rejects_a_ramp_only_one_neighbour_sees():
    s = _noisy(_seen_through(_layout_samples(STRIP3), _one_side_ramp(0, "right")))
    names = ["t0", "t1", "t2"]
    without = cross_validate(s, 512, 512, names, WL4, True)
    with_ = {"flat": cross_validate(s, 512, 512, names, WL4, True, lines="flat")}
    cv0, cv1 = without["after"]["robust_sigma"]["all"], with_["flat"]["after"]["robust_sigma"]["all"]
    assert (cv0 - cv1) / cv0 > LINE_MIN_GAIN                        # the checkerboard is fooled
    stripe = {"flat": stripe_check(s, 512, 512, names, WL4, True, "flat")}
    assert choose_line_term(without, with_, stripe) is None


def test_stripe_check_skips_pairs_that_would_cut_a_tile_off():
    gains = np.array([0.0, 0.25, -0.2])          # in a single row every pair is the only link
    s = _seen_through(_layout_samples(STRIP3),
                      lambda t, x, y: np.outer(gains[np.asarray(t)], np.ones(SHAPE.size)))
    r = stripe_check(s, 512, 512, ["t0", "t1", "t2"], WL4, True, "flat")
    assert r["pairs"] == 0 and r["pairs_skipped"] == 2 and r["heldout_all_with"] is None


def test_stripe_check_rejects_a_sheen_on_one_side_of_a_tile():
    s = _noisy(_seen_through(_layout_samples(GRID3), _one_side_ramp(4, "left")))
    assert _gain(stripe_check(s, 512, 512, NAMES9, WL4, True, "flat")) < 0


def test_stripe_check_holds_out_only_pairs_with_enough_blocks(monkeypatch):
    s = _seen_through(_layout_samples(FLICKER_LAYOUT), _flicker)
    counts = np.unique(np.minimum(s.ti, s.tj) * 100 + np.maximum(s.ti, s.tj), return_counts=True)[1]
    monkeypatch.setattr(photometric, "STRIPE_MIN_BLOCKS", int(counts.min()) + 1)
    assert stripe_check(s, 512, 512, NAMES4, WL4, True, "flat")["pairs"] == counts.size - 1
    monkeypatch.setattr(photometric, "STRIPE_MIN_BLOCKS", int(counts.max()) + 1)
    r = stripe_check(s, 512, 512, NAMES4, WL4, True, "flat")
    assert r["pairs"] == 0 and r["heldout_all_with"] is None and r["worst_pair"] is None


def test_stripe_check_refits_with_the_runs_field_setting(monkeypatch):
    s = _seen_through(_layout_samples(FLICKER_LAYOUT), _flicker)
    seen, real = [], photometric.fit
    monkeypatch.setattr(photometric, "fit", lambda *a, **kw: seen.append(a[5]) or real(*a, **kw))
    stripe_check(s, 512, 512, NAMES4, WL4, False, "flat")
    assert seen and not any(seen)
