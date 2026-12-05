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
