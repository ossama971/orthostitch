import json
import math

import numpy as np
import pytest

from photometric_model import PhotometricModel, gain_range, normalize_gauge, sensor_norm

H = W = 512
RHO = math.hypot(256, 256)


def _model(shapes, amplitudes, field, n_tiles=2):
    cx, cy, rho = sensor_norm(H, W)
    shapes = np.asarray(shapes, float)
    return PhotometricModel(tiles=[f"t{i}" for i in range(n_tiles)],
                            wavelengths=[400.0 + 10 * b for b in range(shapes.shape[1])],
                            shapes=shapes, amplitudes=np.asarray(amplitudes, float),
                            field=np.asarray(field, float), cx=cx, cy=cy, rho=rho)


def test_log_gain_matches_formula():
    s = [[1, .5, .2], [0, 1, -1]]
    a = [[.1, .02], [-.1, 0]]
    f = [[.07, -.04, -.2, .05, .3], [0, .02, .01, 0, 0]]     # u, v, u^2, uv, v^2
    m = _model(s, a, f)
    u, v = (0 - 255.5) / RHO, (511 - 255.5) / RHO
    k1 = -.1 + .07 * u - .04 * v + (-.2) * u * u + .05 * u * v + .3 * v * v   # tile 1, shape 1
    k2 = 0.0 + .02 * v + .01 * u * u                                          # tile 1, shape 2
    want = [k1 * 1 + k2 * 0, k1 * .5 + k2 * 1, k1 * .2 + k2 * -1]
    got = m.log_gain(1, np.array([0.0]), np.array([511.0]))
    assert got.shape == (1, 3)
    np.testing.assert_allclose(got[0], want, atol=1e-12, rtol=0)


def test_gauge_zero_mean():
    rng = np.random.default_rng(0)
    m = _model(rng.normal(size=(2, 4)), rng.normal(0, .2, (2, 2)), rng.normal(0, .3, (2, 3)))
    g = normalize_gauge(m, H, W)
    ys, xs = np.mgrid[0:H, 0:W]
    x, y = xs.ravel().astype(float), ys.ravel().astype(float)
    before = [m.log_gain(t, x, y) for t in range(2)]
    after = [g.log_gain(t, x, y) for t in range(2)]
    mean = (after[0].mean(0) + after[1].mean(0)) / 2
    assert np.all(np.abs(mean) < 1e-9)
    # only a per-band constant moved: tile-to-tile differences are unchanged
    np.testing.assert_allclose(after[0] - after[1], before[0] - before[1], atol=1e-12)


def test_dict_round_trip():
    rng = np.random.default_rng(1)
    m = _model(rng.normal(size=(2, 3)), rng.normal(size=(2, 2)), rng.normal(size=(2, 3)))
    d = m.to_dict()
    back = PhotometricModel.from_dict(json.loads(json.dumps(d)))
    for name in ("shapes", "amplitudes", "field"):
        np.testing.assert_array_equal(getattr(back, name), getattr(m, name))
    assert back.tiles == m.tiles and back.wavelengths == m.wavelengths
    assert (back.cx, back.cy, back.rho) == (m.cx, m.cy, m.rho)
    assert d["tile_amplitudes"]["t1"] == pytest.approx(list(m.amplitudes[1]))
    assert d["normalisation"]["monomials"] == ["u", "v", "u^2", "u*v", "v^2"]


def test_gain_range_includes_corners():
    m = _model([[1.0], [0.0]], [[0, 0], [0, 0]], [[0.5, 0, 0], [0, 0, 0]])
    uc = 255.5 / RHO
    lo, hi = gain_range(m, H, W)
    assert lo == pytest.approx(1.0, abs=1e-12)
    assert hi == pytest.approx(math.exp(0.5 * uc * uc), rel=1e-12)


def test_field_log_gain_is_the_shared_camera_part():
    """The camera-frame part of log G is the same for every tile; the rest is
    the tile's amplitude along the shapes."""
    rng = np.random.default_rng(2)
    m = _model(rng.normal(size=(2, 4)), rng.normal(0, .2, (2, 2)), rng.normal(0, .3, (2, 5)))
    x, y = np.array([0.0, 100.0, 511.0]), np.array([511.0, 30.0, 0.0])
    f = m.field_log_gain(x, y)
    for t in range(2):
        np.testing.assert_allclose(m.log_gain(t, x, y) - f,
                                   np.broadcast_to(m.amplitudes[t] @ m.shapes, f.shape), atol=1e-12)
    u, v = (511.0 - 255.5) / RHO, (0.0 - 255.5) / RHO       # third point by hand
    want = sum((m.field[k, 0] * u + m.field[k, 1] * v + m.field[k, 2] * u * u
                + m.field[k, 3] * u * v + m.field[k, 4] * v * v) * m.shapes[k] for k in range(2))
    np.testing.assert_allclose(f[2], want, atol=1e-12)
    np.testing.assert_allclose(m.field_log_gain([255.5], [255.5]), 0.0, atol=1e-12)


def test_quadric_only_field_reads_with_zero_linear_terms():
    """A 3-column field (blocks written before 2026-12-06: u^2, uv, v^2 only)
    means no linear terms, so old corrected mosaics stay reproducible."""
    old = _model([[1.0, .5], [0.0, 1.0]], [[.1, 0], [-.1, 0]], [[-.2, .05, .3], [.01, 0, 0]])
    assert old.field.shape == (2, 5)
    np.testing.assert_array_equal(old.field[:, :2], 0.0)
    np.testing.assert_array_equal(old.field[:, 2:], [[-.2, .05, .3], [.01, 0, 0]])
    d = old.to_dict()
    d["camera_field"] = [row[2:] for row in d["camera_field"]]
    d["normalisation"]["monomials"] = ["u^2", "u*v", "v^2"]
    back = PhotometricModel.from_dict(json.loads(json.dumps(d)))
    x, y = np.array([0.0, 300.0]), np.array([511.0, 20.0])
    np.testing.assert_allclose(back.log_gain(1, x, y), old.log_gain(1, x, y), atol=1e-12)


def test_gauge_mean_is_zero_with_linear_terms():
    rng = np.random.default_rng(3)
    m = _model(rng.normal(size=(2, 4)), rng.normal(0, .2, (2, 2)), rng.normal(0, .3, (2, 5)))
    g = normalize_gauge(m, H, W)
    ys, xs = np.mgrid[0:H, 0:W]
    x, y = xs.ravel().astype(float), ys.ravel().astype(float)
    mean = (g.log_gain(0, x, y).mean(0) + g.log_gain(1, x, y).mean(0)) / 2
    assert np.all(np.abs(mean) < 1e-9)


# --- scan-line term (version 3) -----------------------------------------------------
from dataclasses import replace  # noqa: E402

from photometric_model import line_interp, line_nodes  # noqa: E402


def _with_lines(m, lines, form="flat"):
    return replace(m, lines=np.asarray(lines, float), line_bin=8, line_form=form)


def test_line_nodes_cover_the_sensor_rows():
    n = line_nodes(512, 8)
    assert n.size == 65 and n[0] == 0 and n[-1] >= 511 and np.all(np.diff(n) == 8)
    i0, f = line_interp([0.0, 13.0, 511.0], 65, 8)
    np.testing.assert_array_equal(i0, [0, 1, 63])
    np.testing.assert_allclose(f, [0.0, 0.625, 0.875])


def test_line_term_is_added_along_the_rows():
    m = _model([[1.0, .5, .2], [0.0, 1.0, -1.0]], [[.1, 0], [-.1, 0]], [[0, 0, 0], [0, 0, 0]])
    lines = np.zeros((2, 65))
    lines[1] = 0.01 * np.arange(65)                       # linear in y: interpolation is exact
    x, y = np.array([3.0, 400.0]), np.array([13.0, 500.0])
    want = 0.01 * y / 8
    flat = _with_lines(m, lines)
    np.testing.assert_allclose(flat.log_gain(1, x, y) - m.log_gain(1, x, y),
                               np.outer(want, np.ones(3)), atol=1e-12)
    np.testing.assert_allclose(flat.log_gain(0, x, y), m.log_gain(0, x, y), atol=1e-12)
    s1 = _with_lines(m, lines, "shape1")
    np.testing.assert_allclose(s1.log_gain(1, x, y) - m.log_gain(1, x, y),
                               np.outer(want, m.shapes[0]), atol=1e-12)


def test_line_gains_round_trip():
    m = _model([[1.0, .5], [0.0, 1.0]], [[.1, 0], [-.1, 0]], [[0, 0, 0], [0, 0, 0]])
    m = _with_lines(m, np.random.default_rng(4).normal(0, .02, (2, 65)), "shape1")
    d = json.loads(json.dumps(m.to_dict()))
    lg = d["line_gains"]
    assert lg["axis"] == "sensor_y" and lg["bin_lines"] == 8 and lg["form"] == "shape1"
    assert set(lg["profiles"]) == {"t0", "t1"}
    back = PhotometricModel.from_dict(d)
    np.testing.assert_array_equal(back.lines, m.lines)
    assert (back.line_bin, back.line_form) == (8, "shape1")


def test_block_without_line_profiles_reads_as_no_line_term():
    m = _model([[1.0, .5], [0.0, 1.0]], [[.1, 0], [-.1, 0]], [[0, 0, 0], [0, 0, 0]])
    d = m.to_dict()
    assert "line_gains" not in d
    assert PhotometricModel.from_dict(d).lines is None
    d["line_gains"] = {"kept": False}                   # a v3 block whose line term was dropped
    assert PhotometricModel.from_dict(d).lines is None


def test_gain_range_sees_a_single_flickering_line():
    m = _model([[1.0], [0.0]], [[0, 0], [0, 0]], [[0, 0, 0], [0, 0, 0]])
    lines = np.zeros((2, 65))
    lines[0, 4] = math.log(4.0)                         # row 32: between the 9 x 9 grid rows
    lo, hi = gain_range(_with_lines(m, lines), H, W)
    assert hi == pytest.approx(4.0, rel=1e-12)


def test_normalize_gauge_keeps_the_line_term():
    m = _model([[1.0, .5], [0.0, 1.0]], [[.1, 0], [-.1, 0]], [[0, 0, 0], [0, 0, 0]])
    g = normalize_gauge(_with_lines(m, np.zeros((2, 65))), H, W)
    assert g.lines is not None and (g.line_bin, g.line_form) == (8, "flat")
