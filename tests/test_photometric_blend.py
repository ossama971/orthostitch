import numpy as np
import pytest
from scipy import ndimage as ndi

from photometric_blend import BlendMaps, blend_grids, feather_weights, grid_for, robust_smooth

CANVAS = (160, 300)
BOXES = [(0, 160, 0, 180), (0, 160, 120, 300)]       # overlap: columns 120-179
NB = 3
FLOOR = 0.004


def _scene(shape=CANVAS):
    y, x = np.mgrid[0:shape[0], 0:shape[1]].astype(float)
    base = 0.3 + 0.1 * np.sin(x / 40.0) * np.cos(y / 30.0)
    base[:, 150:] += 0.4                               # a sharp edge inside the overlap
    return base[..., None] * np.array([1.0, 0.9, 0.8])


def _diff(shape=CANVAS):
    """Smooth disagreement between the tiles (log), up to +-0.08."""
    y, x = np.mgrid[0:shape[0], 0:shape[1]].astype(float)
    return 0.08 * np.sin(y / 30.0) * np.cos(x / 40.0)


def _images(shape=CANVAS, shift=0):
    """Tile A sees the scene x exp(+d/2), tile B x exp(-d/2). shift: A's copy of the
    edge lands `shift` px later (a local misregistration)."""
    s, d = _scene(shape), _diff(shape)[..., None]
    a, b = s * np.exp(d / 2), s * np.exp(-d / 2)
    if shift:
        a = a.copy()
        a[:, 150:150 + shift] = a[:, 149:150]
    return [a, b]


def _values(images, boxes):
    def values(t, box):
        y0, y1, x0, x1 = box
        out = images[t][y0:y1, x0:x1].astype(float).copy()
        by0, by1, bx0, bx1 = boxes[t]
        yy, xx = np.mgrid[y0:y1, x0:x1]
        out[~((yy >= by0) & (yy < by1) & (xx >= bx0) & (xx < bx1))] = np.nan
        return out
    return values


def _footprints(boxes):
    return [np.ones((b[1] - b[0], b[3] - b[2]), bool) for b in boxes]


def _blend(images, boxes=BOXES, canvas=CANVAS, sigma=8.0):
    return blend_grids(_values(images, boxes), _footprints(boxes), boxes, canvas, NB, FLOOR,
                       sigma=sigma)


def _adjusted(maps, images, t, ys, xs):
    """Tile t's log values after its blend map, at canvas pixels (ys, xs)."""
    return np.log(images[t][ys, xs]) - maps.log_offset(t, ys, xs)


def _cols(y0, y1, x0, x1):
    ys, xs = np.mgrid[y0:y1, x0:x1]
    return ys.ravel(), xs.ravel()


def test_grid_spacing_follows_sigma():
    assert [grid_for(s) for s in (3.0, 4.0, 8.0, 16.0)] == [2, 2, 4, 8]


def test_feather_weights_sum_to_one_and_fade_across_the_overlap():
    a, b = feather_weights(_footprints(BOXES), BOXES, CANVAS)
    np.testing.assert_allclose(a[:, :120], 1.0)
    np.testing.assert_allclose(b[:, 60:], 1.0)
    np.testing.assert_allclose(a[:, 120:180] + b[:, :60], 1.0, atol=1e-6)
    row = a[80, 120:180]
    assert np.all(np.diff(row) <= 1e-6) and row[0] > 0.9 and row[-1] < 0.1


def test_robust_smoothing_ignores_a_misaligned_edge():
    a, b = _images(shift=2)
    va, vb = a[:, 120:180], b[:, 120:180]
    r = np.log(va) - np.log(vb)
    guide = np.log((va + vb).mean(axis=2) / 2)
    smooth = robust_smooth(r, np.ones(r.shape, bool), guide, 8.0)
    truth = np.repeat(_diff()[:, 120:180, None], NB, axis=2)
    inner = (slice(16, -16), slice(16, -16))
    assert np.abs(smooth - truth)[inner].max() < 0.01
    plain = ndi.gaussian_filter(r, (8, 8, 0), mode="nearest")
    assert np.abs(plain - truth)[inner].max() > 0.05      # a plain blend would leave a halo


def test_robust_smoothing_filters_only_the_coarse_grid(monkeypatch):
    """Cost: the Gaussian runs on bins of grid_for(sigma) px, never on full-resolution
    arrays (at full resolution the wide fallback took most of the blend's time)."""
    import photometric_blend as pb
    seen = []
    real = pb._gauss

    def spy(a, s, *order):
        seen.append(a.shape[0] * a.shape[1])
        return real(a, s, *order)
    monkeypatch.setattr(pb, "_gauss", spy)
    a, b = _images(shift=2)
    va, vb = a[:, 120:180], b[:, 120:180]
    r = np.log(va) - np.log(vb)
    va[40:80, 10:50] = np.nan                               # a wide hole: the fallback runs
    valid = np.isfinite(va) & np.isfinite(vb)
    robust_smooth(np.where(valid, r, 0.0), valid, np.log((va + vb).mean(axis=2) / 2), 8.0)
    # 14 moment filters per fitting round (2 rounds) + 2 for the plain fallback
    assert len(seen) == 30 and max(seen) <= r.shape[0] * r.shape[1] / 4


def _materials(shape=CANVAS, edge_row=80, crack=None):
    """Dark background above edge_row, a bright gilded frame below. The tiles disagree
    by 0 (log) on the background and by 0.1 on the frame: the disagreement depends on
    the material. crack: rows (r0, r1) of a thin dark crack across the frame."""
    y = np.mgrid[0:shape[0], 0:shape[1]][0]
    bright = y >= edge_row
    scene = np.where(bright, 0.6, 0.1)
    if crack:
        scene[crack[0]:crack[1]] *= 0.05
    d = np.where(bright, 0.1, 0.0)[..., None]
    s = scene[..., None] * np.array([1.0, 0.9, 0.8])
    return [s * np.exp(d / 2), s * np.exp(-d / 2)]


def _overlap_inputs(images):
    a, b = images[0][:, 120:180], images[1][:, 120:180]
    return np.log(a) - np.log(b), np.log((a + b).mean(axis=2) / 2)


def test_smoothing_keeps_each_side_of_a_strong_edge():
    """Where the tiles' difference steps with the material, each side keeps its own
    value up to the edge (a plain normalised convolution averages across it)."""
    r, guide = _overlap_inputs(_materials())
    smooth = robust_smooth(r, np.ones(r.shape, bool), guide, 8.0)
    away = np.abs(np.arange(r.shape[0]) - 79.5) >= 2
    assert np.abs(smooth - r)[away].max() <= 0.01


def test_blend_map_keeps_each_side_of_a_material_edge():
    """In the stored map each side of the edge keeps its own offset beyond one grid
    cell: the map is stored every grid_for(sigma) px, so at most that ramp remains."""
    maps = _blend(_materials(), sigma=8.0)
    rows = np.arange(40, 121)
    o = maps.log_offset(0, rows, np.full(rows.size, 150))[:, 0]
    dark, bright = o[rows <= 64].mean(), o[rows >= 96].mean()
    step = bright - dark
    assert step > 0.04                                     # tile 0 is pulled down on the frame
    away = np.abs(rows - 79.5) >= grid_for(8.0)
    assert np.abs(o - dark)[away & (rows < 80)].max() <= 0.1 * step
    assert np.abs(o - bright)[away & (rows >= 80)].max() <= 0.1 * step


def test_smoothing_does_not_extrapolate_at_a_masked_crack():
    """A thin dark crack (no weight: strong edge) near the material edge gets an offset
    within the range of its surroundings', not one extrapolated from the guide."""
    r, guide = _overlap_inputs(_materials(crack=(90, 92)))
    smooth = robust_smooth(r, np.ones(r.shape, bool), guide, 8.0)
    assert smooth[90:92].min() >= -0.005 and smooth[90:92].max() <= 0.105


def test_smoothing_ignores_texture_the_tiles_agree_on():
    """Fine texture both tiles show alike leaves no texture in the smooth difference."""
    rng = np.random.default_rng(1)
    tex = ndi.gaussian_filter(rng.normal(size=(CANVAS[0], 60)), 1.0)
    scene = np.exp(np.log(0.3) + 0.1 * tex / tex.std())[..., None] * np.array([1.0, 0.9, 0.8])
    d = _diff()[:, 120:180, None]
    r, guide = _overlap_inputs([np.pad(scene * np.exp(d / 2), ((0, 0), (120, 120), (0, 0))),
                                np.pad(scene * np.exp(-d / 2), ((0, 0), (120, 120), (0, 0)))])
    smooth = robust_smooth(r, np.ones(r.shape, bool), guide, 8.0)
    inner = (slice(16, -16), slice(16, -16))
    assert np.abs(smooth - np.repeat(d, NB, axis=2))[inner].max() < 0.01


def test_blend_in_band_chunks_is_the_same_and_smaller(monkeypatch):
    """Each pair is smoothed a few bands at a time (one shared strong-edge mask), so
    the working set does not grow with the band count; the maps do not change."""
    import tracemalloc

    import photometric_blend as pb
    nb = 48
    images = [im[..., :1] * np.linspace(1.0, 0.6, nb) for im in _images(shift=2)]
    inputs = {}                                    # made outside the measurement

    def values(t, box):
        if (t, box) not in inputs:
            inputs[(t, box)] = _values(images, BOXES)(t, box).astype(np.float32)
        return inputs[(t, box)]
    pair = (0, 160, 120, 180)
    for t in (0, 1):
        values(t, pair)
    out, peak = {}, {}
    for chunk in (8, nb):
        monkeypatch.setattr(pb, "BAND_CHUNK", chunk)
        tracemalloc.start()
        try:
            out[chunk] = blend_grids(values, _footprints(BOXES), BOXES, CANVAS, nb, FLOOR,
                                     sigma=8.0)
            peak[chunk] = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    for a, b in zip(out[8].grids, out[nb].grids):
        np.testing.assert_allclose(a, b, atol=2 * pb.BLEND_QUANTUM)
    assert peak[8] < 0.5 * peak[nb], peak


def test_blend_makes_the_seam_continuous():
    images = _images()
    maps = _blend(images)
    ys, xs = _cols(16, 144, 140, 161)                      # around the middle of the overlap
    gap = _adjusted(maps, images, 0, ys, xs) - _adjusted(maps, images, 1, ys, xs)
    raw = np.log(images[0][ys, xs]) - np.log(images[1][ys, xs])
    assert np.abs(raw).max() > 0.05 and np.abs(gap).max() < 0.01


def test_blend_is_zero_away_from_the_overlap():
    maps = _blend(_images())
    g = maps.grid
    ys, xs = _cols(0, 160, 0, 120 - g)
    assert np.all(maps.log_offset(0, ys, xs) == 0.0)
    ys, xs = _cols(0, 160, 180 + g, 300)
    assert np.all(maps.log_offset(1, ys, xs) == 0.0)


def test_blend_moves_each_tile_at_most_its_disagreement():
    maps = _blend(_images())
    ys, xs = _cols(0, 160, 120, 180)
    d = np.abs(_diff()[ys, xs])[:, None]
    for t in (0, 1):
        assert np.all(np.abs(maps.log_offset(t, ys, xs)) <= d + 0.02)


def test_three_tiles_agree_where_they_all_overlap():
    canvas = (260, 300)
    boxes = [(0, 170, 0, 180), (0, 170, 120, 300), (90, 260, 60, 240)]
    _, x = np.mgrid[0:260, 0:300].astype(float)
    logs = [_diff(canvas) / 2, -_diff(canvas) / 2, 0.05 * np.sin(x / 50.0)]
    images = [_scene(canvas) * np.exp(lg)[..., None] for lg in logs]
    maps = _blend(images, boxes, canvas)
    ys, xs = _cols(106, 154, 136, 164)
    adj = [_adjusted(maps, images, t, ys, xs) for t in range(3)]
    for i in range(3):
        for j in range(i + 1, 3):
            assert np.abs(adj[i] - adj[j]).max() < 0.02


def test_blend_maps_round_trip(tmp_path):
    maps = _blend(_images())
    maps.save(tmp_path / "b.npz")
    back = BlendMaps.load(tmp_path / "b.npz")
    assert (back.grid, back.sigma, back.n_bands, back.origins) == \
        (maps.grid, maps.sigma, maps.n_bands, maps.origins)
    ys, xs = _cols(0, 160, 100, 200)
    for t in (0, 1):
        np.testing.assert_array_equal(back.log_offset(t, ys, xs), maps.log_offset(t, ys, xs))
    s = maps.summary()
    assert s["tiles_blended"] == 2 and 0 < s["nodes_nonzero_fraction"] < 1
    assert 0 < s["abs_offset_median"] <= s["abs_offset_p95"] < 0.1


def test_blend_offsets_lie_on_the_storage_lattice():
    """What is stored is what is applied: the maps are integer multiples of the
    storage step (int16 range) as soon as they are made."""
    import photometric_blend as pb
    for g in _blend(_images()).grids:
        k = g.astype(np.float64) / pb.BLEND_QUANTUM
        assert np.all(k == np.rint(k)) and np.abs(k).max() <= 32767


def test_quantize_rounds_to_the_lattice_and_clips():
    import photometric_blend as pb
    q = pb.BLEND_QUANTUM
    got = pb.quantize(np.array([1e-5, 0.5 + q / 3, -0.25 - q / 3, 100.0, -100.0]))
    assert got.dtype == np.float32
    np.testing.assert_array_equal(got, np.float32([0.0, 0.5, -0.25, 32767 * q, -32767 * q]))


def test_sidecar_is_compact(tmp_path):
    """The stored maps take under half the space of the same maps as float32 with
    the same zlib (the file's fixed overhead aside)."""
    import zipfile
    import zlib
    maps = _blend(_images(), sigma=4.0)
    maps.save(tmp_path / "b.npz")
    f32 = sum(len(zlib.compress(g.tobytes(), 6)) for g in maps.grids if g is not None)
    with zipfile.ZipFile(tmp_path / "b.npz") as z:
        stored = sum(i.compress_size for i in z.infolist() if i.filename.startswith("g"))
    assert stored < 0.5 * f32


def test_saving_maps_off_the_lattice_is_refused(tmp_path):
    g = np.full((3, 3, 1), 0.1234567, np.float32)
    maps = BlendMaps(grids=[g], origins=[(0, 0)], grid=4, sigma=8.0, n_bands=1)
    with pytest.raises(ValueError, match="lattice"):
        maps.save(tmp_path / "b.npz")


def test_log_offset_is_bilinear_in_the_stored_grid():
    g = np.arange(9, dtype=np.float32).reshape(3, 3, 1)
    maps = BlendMaps(grids=[g], origins=[(10, 20)], grid=4, sigma=8.0, n_bands=1)
    got = maps.log_offset(0, np.array([10, 12, 14]), np.array([20, 22, 24]))[:, 0]
    np.testing.assert_allclose(got, [0.0, 2.0, 4.0])        # node, mid-cell mean, node
    empty = BlendMaps(grids=[None], origins=[(0, 0)], grid=4, sigma=8.0, n_bands=2)
    assert np.all(empty.log_offset(0, np.array([1]), np.array([1])) == 0.0)


def test_blend_survives_nan_and_dark_bands():
    a, b = (im.copy() for im in _images())
    a[60:70, 140:160, :] = np.nan                            # dead pixels inside the overlap
    a[..., 2] *= 1e-3
    b[..., 2] *= 1e-3                                        # a band below the floor everywhere
    maps = _blend([a, b])
    assert all(g is not None and np.all(np.isfinite(g)) for g in maps.grids)
    ys, xs = _cols(0, 160, 120, 180)
    assert np.all(maps.log_offset(0, ys, xs)[:, 2] == 0.0)


def test_narrow_overlap_stays_bounded_and_continuous():
    boxes = [(0, 160, 0, 166), (0, 160, 150, 300)]         # 16 px wide (Pedro has 26 px)
    images = _images()
    maps = _blend(images, boxes)
    ys, xs = _cols(16, 144, 150, 166)
    for t in (0, 1):
        assert np.abs(maps.log_offset(t, ys, xs)).max() <= np.abs(_diff()).max() + 0.02
    ys, xs = _cols(16, 144, 157, 159)
    gap = _adjusted(maps, images, 0, ys, xs) - _adjusted(maps, images, 1, ys, xs)
    assert np.abs(gap).max() < 0.02


def test_tile_without_overlap_gets_no_map():
    canvas = (160, 400)
    boxes = BOXES + [(0, 160, 320, 400)]
    maps = _blend(_images(canvas) + [_scene(canvas)], boxes, canvas)
    assert maps.grids[2] is None
    assert np.all(maps.log_offset(2, np.array([50]), np.array([350])) == 0.0)


def test_canvas_border_is_not_a_footprint_edge():
    """Along the mosaic's outer border both tiles end at the canvas edge: the fade
    must still run across the overlap there, not drop to 50/50 in one step."""
    a, _ = feather_weights(_footprints(BOXES), BOXES, CANVAS)
    for row in (0, 2, 159):
        assert a[row, 120] > 0.9 and a[row, 179] < 0.1
        assert np.all(np.diff(a[row, 118:181]) <= 1e-6)
