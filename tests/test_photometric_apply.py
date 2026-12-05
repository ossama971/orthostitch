import hashlib
import json
import shutil

import cv2
import numpy as np
import pytest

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
    for p in paths.values():
        assert p.is_file()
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
    """Rotate a run's outputs by rot90 k=1, as stitched_rotated_run does for PNG."""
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
    rep["rotation_k"] = 1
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
