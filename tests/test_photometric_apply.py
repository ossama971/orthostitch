import hashlib
import json
import shutil

import cv2
import numpy as np
import pytest
from scipy import ndimage as ndi

import envi_io
import photometric
import stitcher
from eval_context import load_run
from photometric import corrected_paths, correct_pixels, write_corrected
from tests.conftest import TILE_H, TILE_W


@pytest.fixture(scope="module")
def model(stitched_photo_hsi_run):
    ctx = load_run(stitched_photo_hsi_run)
    m, _ = photometric.fit(photometric.sample_overlaps(ctx), TILE_H, TILE_W,
                           list(ctx.loader.names), ctx.loader.wavelengths)
    return m


def _copy(src, tmp_path, name="run"):
    dst = tmp_path / name
    shutil.copytree(src, dst)
    return dst


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _unrotated(path, k):
    return np.rot90(np.asarray(envi_io.open_bil(path)), -k, axes=(0, 2))


def test_correct_pixels_formula(model):
    rng = np.random.default_rng(0)
    vals = rng.random((7, 6)).astype(np.float32)
    x, y = rng.uniform(0, TILE_W - 1, 7), rng.uniform(0, TILE_H - 1, 7)
    want = (vals.astype(np.float64) * np.exp(-model.log_gain(2, x, y))).astype(np.float32)
    got = correct_pixels(model, vals, 2, x, y)
    assert got.dtype == np.float32
    np.testing.assert_array_equal(got, want)


def test_write_corrected_files(tmp_path, stitched_photo_hsi_run, model):
    run = _copy(stitched_photo_hsi_run, tmp_path)
    lossless = run / "HSI_pano.bil"
    before = _sha(lossless)
    ctx = load_run(run)
    files = write_corrected(ctx, model)
    paths = corrected_paths(run, "HSI")
    assert files == {"mosaic": "HSI_pano_photocorr.bil", "preview": "HSI_pano_photocorr_rgb.png"}
    for k in ("mosaic", "header", "preview"):
        assert paths[k].is_file()
    assert not paths["blend"].exists()                    # gains only: no blend maps
    hdr = envi_io.read_hdr(paths["header"])
    assert hdr["description"][0].startswith("PHOTOMETRICALLY CORRECTED (not lossless)")
    assert hdr["wavelength"] == envi_io.read_hdr(str(lossless) + ".hdr")["wavelength"]
    assert _sha(lossless) == before
    corr = _unrotated(paths["mosaic"], ctx.rot_k)
    pano = ctx.pano()
    for t, (by0, by1, bx0, bx1, ix, iy) in enumerate(ctx.tile_maps):
        sy, sx = np.nonzero(ctx.label[by0:by1, bx0:bx1] == t)
        want = correct_pixels(model, np.asarray(pano[sy + by0, :, sx + bx0]), t,
                              ix[sy, sx], iy[sy, sx])
        np.testing.assert_array_equal(corr[sy + by0, :, sx + bx0], want)
    hy, hx = np.nonzero(ctx.label < 0)
    assert np.all(corr[hy, :, hx] == 0)


def test_preview_uses_lossless_limits(tmp_path, stitched_photo_hsi_run, model):
    run = _copy(stitched_photo_hsi_run, tmp_path)
    ctx = load_run(run)
    write_corrected(ctx, model)
    b = ctx.loader.rgb_bands
    limits = stitcher.pseudo_rgb_limits(ctx.pano(), b)
    corr = _unrotated(corrected_paths(run, "HSI")["mosaic"], ctx.rot_k)
    rgb = np.rot90(stitcher.pseudo_rgb(corr, b, limits), ctx.rot_k, axes=(0, 1))
    on_disk = cv2.imread(str(corrected_paths(run, "HSI")["preview"]), cv2.IMREAD_COLOR)
    np.testing.assert_array_equal(cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR),
                                  on_disk)
    own = stitcher.pseudo_rgb(corr, b)             # its own stretch would differ
    assert not np.array_equal(own, stitcher.pseudo_rgb(corr, b, limits))


def test_nan_pixels_stay_nan(tmp_path, stitched_photo_hsi_run, model):
    run = _copy(stitched_photo_hsi_run, tmp_path)
    ctx = load_run(run)
    ys, xs = np.nonzero(ctx.label_post() >= 0)
    y, x = int(ys[len(ys) // 2]), int(xs[len(xs) // 2])
    hdr = envi_io.read_hdr(str(run / "HSI_pano.bil") + ".hdr")
    mm = np.memmap(run / "HSI_pano.bil", dtype=np.float32, mode="r+",
                   shape=(int(hdr["lines"]), int(hdr["bands"]), int(hdr["samples"])))
    mm[y, 0, x] = np.nan
    mm.flush()
    del mm
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")             # no undefined NaN -> uint8 cast in the preview
        write_corrected(load_run(run), model)
    out = np.asarray(envi_io.open_bil(corrected_paths(run, "HSI")["mosaic"]))
    assert np.isnan(out[y, 0, x]) and np.all(np.isfinite(out[y, 1:, x]))
    assert np.isnan(out).sum() == 1


def _rotate_run(run):
    """Rotate a run's outputs by one more rot90 (k += 1), as stitched_rotated_run does
    for PNG."""
    bil = run / "HSI_pano.bil"
    hdr = envi_io.read_hdr(str(bil) + ".hdr")
    pano = np.array(envi_io.open_bil(bil))
    w_old = pano.shape[2]
    envi_io.write_bil(bil, np.rot90(pano, 1, axes=(0, 2)), hdr, hdr.get("description", [""])[0])
    for png in ("HSI_pano_rgb.png", "seam_map.png"):
        img = cv2.imread(str(run / png))
        cv2.imwrite(str(run / png), np.ascontiguousarray(np.rot90(img, 1)))
    rep = json.loads((run / "placement.json").read_text())
    r_inv = np.array([[0, -1, w_old - 1], [1, 0, 0], [0, 0, 1]], float)
    rep["pano_to_ortho_H"] = (np.array(rep["pano_to_ortho_H"]) @ r_inv).tolist()
    rep["rotation_k"] = (rep.get("rotation_k", 0) + 1) % 4
    (run / "placement.json").write_text(json.dumps(rep, indent=2))


def test_rotated_run_corrected_matches_unrotated(tmp_path, stitched_photo_hsi_run, model):
    flat = _copy(stitched_photo_hsi_run, tmp_path, "flat")
    rot = _copy(stitched_photo_hsi_run, tmp_path, "rot")
    _rotate_run(rot)
    write_corrected(load_run(flat), model)
    write_corrected(load_run(rot), model)
    a = np.asarray(envi_io.open_bil(corrected_paths(flat, "HSI")["mosaic"]))
    b = np.asarray(envi_io.open_bil(corrected_paths(rot, "HSI")["mosaic"]))
    assert load_run(flat).rot_k == 0
    np.testing.assert_array_equal(b, np.rot90(a, 1, axes=(0, 2)))


@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_streamed_write_in_small_blocks_matches_for_every_rotation(tmp_path,
                                                                    stitched_photo_hsi_run,
                                                                    model, monkeypatch, k):
    """The mosaic is written in blocks of file rows; blocks that cut the canvas into
    strips (rows or columns, by rotation) give exactly the rotated one-block result."""
    flat = _copy(stitched_photo_hsi_run, tmp_path, "flat")
    monkeypatch.setattr(photometric, "WRITE_ROWS", 100_000)
    write_corrected(load_run(flat), model)
    rot = _copy(stitched_photo_hsi_run, tmp_path, "rot")
    for _ in range(k):
        _rotate_run(rot)
    monkeypatch.setattr(photometric, "WRITE_ROWS", 7)
    write_corrected(load_run(rot), model)
    assert load_run(rot).rot_k == k
    a = np.asarray(envi_io.open_bil(corrected_paths(flat, "HSI")["mosaic"]))
    b = np.asarray(envi_io.open_bil(corrected_paths(rot, "HSI")["mosaic"]))
    np.testing.assert_array_equal(b, np.rot90(a, k, axes=(0, 2)))
    pa = cv2.imread(str(corrected_paths(flat, "HSI")["preview"]), cv2.IMREAD_COLOR)
    pb = cv2.imread(str(corrected_paths(rot, "HSI")["preview"]), cv2.IMREAD_COLOR)
    np.testing.assert_array_equal(pb, np.rot90(pa, k))


def test_streamed_write_never_holds_the_whole_mosaic(tmp_path, stitched_photo_hsi_run, model,
                                                     monkeypatch):
    import tracemalloc
    run = _copy(stitched_photo_hsi_run, tmp_path)
    ctx = load_run(run)
    monkeypatch.setattr(photometric, "WRITE_ROWS", 8)
    size = (run / "HSI_pano.bil").stat().st_size
    tracemalloc.start()
    try:
        write_corrected(ctx, model)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 0.75 * size, f"peak {peak} B for a {size} B mosaic"


# --- blending (version 3) -------------------------------------------------------------
from eval_spectra import seam_visibility  # noqa: E402
from photometric import compute_blend, load_blend, tile_values  # noqa: E402


@pytest.fixture(scope="module")
def patchy(stitched_patchy_hsi_run):
    """(gains model, blend maps) of the patchy fixture."""
    ctx = load_run(stitched_patchy_hsi_run)
    m, _ = photometric.fit(photometric.sample_overlaps(ctx), TILE_H, TILE_W,
                           list(ctx.loader.names), ctx.loader.wavelengths)
    return m, compute_blend(ctx, m)


def _both(tmp_path, run, model, blend):
    """Contexts of two copies of `run`, corrected without and with the blend."""
    a, b = _copy(run, tmp_path, "gains"), _copy(run, tmp_path, "blend")
    write_corrected(load_run(a), model)
    write_corrected(load_run(b), model, blend)
    return load_run(a), load_run(b)


def _sam(a, b):
    c = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def test_tile_values_are_the_gains_corrected_source_pixels(tmp_path, stitched_patchy_hsi_run,
                                                           patchy):
    model, _ = patchy
    ctx = load_run(_copy(stitched_patchy_hsi_run, tmp_path))
    write_corrected(ctx, model)
    corr = ctx.pano_photocorr()
    for t, (by0, by1, bx0, bx1, _, _) in enumerate(ctx.tile_maps):
        v = tile_values(ctx, model, t, (by0, by1, bx0, bx1))
        ys, xs = np.nonzero(ctx.label[by0:by1, bx0:bx1] == t)
        np.testing.assert_array_equal(v[ys, xs].astype(np.float32),
                                      np.asarray(corr[ys + by0, :, xs + bx0]))


def test_blend_removes_the_seams(tmp_path, stitched_patchy_hsi_run, stitched_hsi_run, patchy):
    gains, blended = _both(tmp_path, stitched_patchy_hsi_run, *patchy)
    m_gain = seam_visibility(gains, pano=gains.pano_photocorr())["median_ratio"]
    m_blend = seam_visibility(blended, pano=blended.pano_photocorr())["median_ratio"]
    m_clean = seam_visibility(load_run(stitched_hsi_run))["median_ratio"]
    assert m_gain >= m_clean + 0.3                           # the patches leave visible seams
    assert m_blend <= max(1.15 * m_clean, m_clean + 0.1)     # ... which the blend removes


def test_blend_leaves_single_tile_pixels_exact(tmp_path, stitched_patchy_hsi_run, patchy):
    gains, blended = _both(tmp_path, stitched_patchy_hsi_run, *patchy)
    g = patchy[1].grid
    a, b = np.asarray(gains.pano_photocorr()), np.asarray(blended.pano_photocorr())
    for t in range(len(gains.tile_maps)):
        others = np.zeros(gains.label.shape, bool)
        for u, (cy0, cy1, cx0, cx1, jx, jy) in enumerate(gains.tile_maps):
            if u != t:
                others[cy0:cy1, cx0:cx1] |= (jx >= 0) & (jx < TILE_W) & (jy >= 0) & (jy < TILE_H)
        far = ~ndi.binary_dilation(others, structure=np.ones((3, 3), bool), iterations=g + 1)
        ys, xs = np.nonzero((gains.label == t) & far)
        assert ys.size > 0
        np.testing.assert_array_equal(b[ys, :, xs], a[ys, :, xs])


def test_blend_keeps_spectral_shape_within_the_tiles_disagreement(tmp_path,
                                                                   stitched_patchy_hsi_run, patchy):
    """In blend zones a pixel turns at most as far as the tiles there disagree (+0.5 deg).
    Both tiles carry the same scene noise here, so their per-pixel spectra differ only by
    the smooth patches: no low-pass is needed to get the tiles' smooth spectra."""
    model, blend = patchy
    gains, blended = _both(tmp_path, stitched_patchy_hsi_run, model, blend)
    a, b = gains.pano_photocorr(), blended.pano_photocorr()
    vals = [tile_values(gains, model, t, tuple(m[:4])) for t, m in enumerate(gains.tile_maps)]
    ok = total = 0
    for t, (by0, by1, bx0, bx1, _, _) in enumerate(gains.tile_maps):
        ys, xs = np.nonzero(gains.label[by0:by1, bx0:bx1] == t)
        zone = np.abs(blend.log_offset(t, ys + by0, xs + bx0)).max(axis=1) > 0
        ys, xs = ys[zone], xs[zone]
        cy, cx = ys + by0, xs + bx0
        turn = _sam(np.asarray(a[cy, :, cx], float), np.asarray(b[cy, :, cx], float))
        worst = np.zeros(cy.size)
        for u, (uy0, uy1, ux0, ux1, _, _) in enumerate(gains.tile_maps):
            if u == t:
                continue
            inb = (cy >= uy0) & (cy < uy1) & (cx >= ux0) & (cx < ux1)
            vu = np.full((cy.size, vals[u].shape[2]), np.nan)
            vu[inb] = vals[u][cy[inb] - uy0, cx[inb] - ux0]
            worst = np.fmax(worst, np.nan_to_num(_sam(vals[t][ys, xs], vu)))
        ok += int((turn <= worst + 0.5).sum())
        total += cy.size
    assert total > 0 and ok >= 0.99 * total


def test_blended_file_is_labelled_and_keeps_its_maps(tmp_path, stitched_patchy_hsi_run, patchy):
    model, blend = patchy
    run = _copy(stitched_patchy_hsi_run, tmp_path)
    files = write_corrected(load_run(run), model, blend)
    paths = corrected_paths(run, "HSI")
    assert files == {"mosaic": "HSI_pano_photocorr.bil", "preview": "HSI_pano_photocorr_rgb.png",
                     "blend": "HSI_pano_photocorr_blend.npz"}
    hdr = envi_io.read_hdr(paths["header"])
    assert hdr["description"][0].startswith("PHOTOMETRICALLY CORRECTED AND BLENDED (not lossless)")
    back = load_blend(run, "HSI", {"blend": {"applied": True}})
    ys, xs = (a.ravel() for a in np.mgrid[0:50, 0:50])
    np.testing.assert_array_equal(back.log_offset(0, ys, xs), blend.log_offset(0, ys, xs))
    write_corrected(load_run(run), model)                    # re-written without the blend
    assert not paths["blend"].exists()
    assert load_blend(run, "HSI", {"blend": {"applied": False}}) is None


def test_footprint_reproduces_and_inverts_the_blend(tmp_path, stitched_patchy_hsi_run, patchy):
    from eval_photometric import footprint
    model, blend = patchy
    ctx = load_run(_copy(stitched_patchy_hsi_run, tmp_path))
    write_corrected(ctx, model, blend)
    fp = footprint(ctx, model, blend)
    assert fp["violations"] == 0 and fp["pixels_checked"] > 0
    assert footprint(ctx, model)["violations"] > 0           # ignoring the maps is caught
    lossless, corr = np.asarray(ctx.pano()), np.asarray(ctx.pano_photocorr())
    by0, by1, bx0, bx1, ix, iy = ctx.tile_maps[1]
    ys, xs = np.nonzero(ctx.label[by0:by1, bx0:bx1] == 1)
    undo = corr[ys + by0, :, xs + bx0] * np.exp(model.log_gain(1, ix[ys, xs], iy[ys, xs])
                                                  + blend.log_offset(1, ys + by0, xs + bx0))
    np.testing.assert_allclose(undo, lossless[ys + by0, :, xs + bx0], rtol=1e-6)


def test_missing_maps_make_a_blended_correction_unusable(tmp_path, corrected_photo_hsi_run):
    run = _copy(corrected_photo_hsi_run, tmp_path)
    corrected_paths(run, "HSI")["blend"].unlink(missing_ok=True)
    rep = json.loads((run / "placement.json").read_text())
    rep["photometric"]["blend"] = {"applied": True, "file": "HSI_pano_photocorr_blend.npz"}
    (run / "placement.json").write_text(json.dumps(rep))
    assert "HSI_pano_photocorr_blend.npz" in photometric.corrected_problem(run, "HSI",
                                                                           rep["photometric"])
    assert photometric.valid_corrected_preview(run, "HSI") is None
    assert load_run(run).photometric_block() is None


def test_rotated_run_blend_matches_unrotated(tmp_path, stitched_patchy_hsi_run, patchy):
    model, _ = patchy
    flat = _copy(stitched_patchy_hsi_run, tmp_path, "flat")
    rot = _copy(stitched_patchy_hsi_run, tmp_path, "rot")
    _rotate_run(rot)
    for run in (flat, rot):
        ctx = load_run(run)
        write_corrected(ctx, model, compute_blend(ctx, model))
    a = np.asarray(envi_io.open_bil(corrected_paths(flat, "HSI")["mosaic"]))
    b = np.asarray(envi_io.open_bil(corrected_paths(rot, "HSI")["mosaic"]))
    np.testing.assert_array_equal(b, np.rot90(a, 1, axes=(0, 2)))


def test_nan_pixels_stay_nan_with_blend(tmp_path, stitched_patchy_hsi_run, patchy):
    model, blend = patchy
    run = _copy(stitched_patchy_hsi_run, tmp_path)
    lab = load_run(run).label                                # rotation_k is 0 here
    ys, xs = np.nonzero((lab[:, :-1] >= 0) & (lab[:, 1:] >= 0) & (lab[:, :-1] != lab[:, 1:]))
    y, x = int(ys[len(ys) // 2]), int(xs[len(xs) // 2])     # a seam pixel: inside an overlap
    hdr = envi_io.read_hdr(str(run / "HSI_pano.bil") + ".hdr")
    mm = np.memmap(run / "HSI_pano.bil", dtype=np.float32, mode="r+",
                   shape=(int(hdr["lines"]), int(hdr["bands"]), int(hdr["samples"])))
    mm[y, 0, x] = np.nan
    mm.flush()
    del mm
    write_corrected(load_run(run), model, blend)
    out = np.asarray(envi_io.open_bil(corrected_paths(run, "HSI")["mosaic"]))
    assert np.isnan(out[y, 0, x]) and np.all(np.isfinite(out[y, 1:, x]))
    assert np.isnan(out).sum() == 1


def test_blend_releases_each_tile_right_after_reading_it(stitched_patchy_hsi_run, patchy,
                                                          monkeypatch):
    ctx = load_run(stitched_patchy_hsi_run)
    reads, released = [], []
    real_values, real_release = photometric.tile_values, ctx.loader.release

    def values(c, m, t, box):
        reads.append(t)
        return real_values(c, m, t, box)

    def release(i=None):
        released.append(i)
        return real_release(i)
    monkeypatch.setattr(photometric, "tile_values", values)
    monkeypatch.setattr(ctx.loader, "release", release)
    compute_blend(ctx, patchy[0])
    assert reads and released == reads


def test_sampling_holds_at_most_two_tiles_pages(stitched_patchy_hsi_run, monkeypatch):
    """Sampling lets each pair's tiles go before the next pair (peak memory)."""
    ctx = load_run(stitched_patchy_hsi_run)
    held = set()
    real_cube, real_release = ctx.loader.cube, ctx.loader.release

    def cube(t):
        held.add(t)
        assert len(held) <= 2, held
        return real_cube(t)

    def release(i=None):
        held.clear() if i is None else held.discard(i)
        return real_release(i)
    monkeypatch.setattr(ctx.loader, "cube", cube)
    monkeypatch.setattr(ctx.loader, "release", release)
    assert photometric.sample_overlaps(ctx).n > 0
