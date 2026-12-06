import os
import numpy as np
import cv2
import pytest

# loosened thresholds: the synthetic scene yields fewer SIFT inliers than real data
SYNTH_PARAMS = {"MIN_INLIERS": 12, "MIN_ANCHOR_INLIERS": 10}

TILE_H, TILE_W = 800, 650


def _scene(seed=0, H=1400, W=1100):
    """A SIFT-friendly synthetic painting: many high-contrast random shapes."""
    rng = np.random.default_rng(seed)
    img = np.full((H, W, 3), 30, np.uint8)
    for _ in range(700):
        c = (int(rng.integers(0, W)), int(rng.integers(0, H)))
        col = tuple(int(v) for v in rng.integers(40, 255, 3))
        if rng.random() < 0.5:
            cv2.circle(img, c, int(rng.integers(6, 36)), col, -1, cv2.LINE_AA)
        else:
            c2 = (int(rng.integers(0, W)), int(rng.integers(0, H)))
            cv2.line(img, c, c2, col, int(rng.integers(1, 5)), cv2.LINE_AA)
    return img


def _boxes(H, W):
    """2x2 grid of overlapping crops: name -> (y, x) top-left."""
    return {
        "tile_00": (0, 0),
        "tile_01": (0, W - TILE_W),
        "tile_02": (H - TILE_H, 0),
        "tile_03": (H - TILE_H, W - TILE_W),
    }


def write_png_fixture(root, rename=None):
    """4 overlapping RGB PNG tiles cropped from one scene + the scene as ortho.

    rename: optional fn(name) -> file stem (e.g. to test unusual tile names).
    Returns (tiles_dir, ortho_path)."""
    scene = _scene()
    H, W = scene.shape[:2]
    tiles_dir = root / "VIS"
    tiles_dir.mkdir(parents=True)
    for name, (y, x) in _boxes(H, W).items():
        crop = scene[y:y + TILE_H, x:x + TILE_W]
        stem = rename(name) if rename else name
        cv2.imwrite(str(tiles_dir / f"{stem}.png"), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
    ortho_path = root / "ortho.png"
    cv2.imwrite(str(ortho_path), cv2.cvtColor(scene, cv2.COLOR_RGB2BGR))
    return tiles_dir, ortho_path


@pytest.fixture
def synthetic_modality(tmp_path):
    """4 overlapping RGB tiles cut from one scene + the scene as the ortho.

    Tiles are crops, so they overlap pairwise AND match the ortho strongly."""
    tiles_dir, ortho_path = write_png_fixture(tmp_path)
    return dict(tiles_dir=tiles_dir, ortho_path=ortho_path, out_dir=tmp_path / "out")


HSI_WAVELENGTHS = (450, 500, 550, 600, 650, 700)

# ground-truth photometric corruption of the HSI fixture (see the photometric
# design spec): per-tile amplitudes, a shared camera-frame quadric (u^2, uv,
# v^2) and two spectral shapes over the fixture's 6 bands
PHOTO_TRUTH = {"amplitudes": [[0.15, 0.03], [-0.10, -0.02], [0.05, 0.0], [-0.12, 0.01]],
               "field": [[-0.25, 0.05, 0.20], [0.05, 0.0, -0.03]],
               "shapes": [[1.3, 1.2, 1.1, 1.0, 0.9, 0.8], [0.4, -0.2, 0.1, -0.3, 0.2, 0.0]]}


def _photo_log_gain(p, t, x, y):
    """(n, n_bands) log gain of tile t at tile px (x, y) for truth dict p,
    written out independently of src/photometric_model.py."""
    x = np.asarray(x, float).ravel()
    y = np.asarray(y, float).ravel()
    rho = np.hypot(TILE_W / 2.0, TILE_H / 2.0)
    u = (x - (TILE_W - 1) / 2.0) / rho
    v = (y - (TILE_H - 1) / 2.0) / rho
    a = np.asarray(p["amplitudes"], float)[t]
    c = np.asarray(p["field"], float)
    s = np.asarray(p["shapes"], float)
    coef = a[None, :] + np.outer(u * u, c[:, 0]) + np.outer(u * v, c[:, 1]) \
        + np.outer(v * v, c[:, 2])                    # (n, 2)
    return coef @ s


def truth_log_gain(t, x, y):
    """Ground-truth log gain PHOTO_TRUTH puts on tile t at tile px (x, y)."""
    return _photo_log_gain(PHOTO_TRUTH, t, x, y)


# smooth, patchy, colour-shifted per-tile differences the gain model cannot
# capture (what version 3's blending has to hide): white noise smoothed at
# sigma_px, scaled to std, with a spectral tilt per tile
PATCH_TRUTH = {"sigma_px": 40.0, "std": 0.12, "tilts": [0.5, -0.5, 0.3, -0.3], "seed": 7}


# scan-line flicker on one tile (what version 3's line term has to find): a log
# gain amplitude * sin(2 pi row / period_lines) along that tile's sensor rows
FLICKER_TRUTH = {"tile": 1, "amplitude": 0.06, "period_lines": 64}


def _patch_log_gain(p, t):
    """(TILE_H, TILE_W, n_bands) log multiplier PATCH_TRUTH-like dict p puts on tile t."""
    from scipy.ndimage import gaussian_filter
    f = gaussian_filter(np.random.default_rng(p["seed"] + t).normal(size=(TILE_H, TILE_W)),
                        p["sigma_px"])
    f *= p["std"] / f.std()
    nb = len(HSI_WAVELENGTHS)
    tilt = 1.0 + p["tilts"][t] * (np.arange(nb) - (nb - 1) / 2.0) / ((nb - 1) / 2.0)
    return f[..., None] * tilt[None, None, :]


def write_hsi_fixture(root, gains=None, photometric=None, patches=None, flicker=None):
    """The same 2x2 crops as 6-band float32 ENVI BIL cubes (+ RGB scene ortho).

    Bands: R, G, B, (R+G)/2, 0.7*B, mean, in [0, 1], with seeded noise
    (sigma 0.005) added to the scene before cropping so overlaps agree exactly.
    gains: {tile_index: factor} multiplies that tile's cube before writing.
    photometric: a PHOTO_TRUTH-like dict; each tile is multiplied by its
    exp(log gain) over its full pixel grid before writing.
    patches: a PATCH_TRUTH-like dict; each tile is then multiplied by its
    smooth patchy exp(log multiplier).
    flicker: a FLICKER_TRUTH-like dict; that tile is then multiplied by its
    scan-line flicker along the rows.
    Returns (tiles_dir, ortho_path)."""
    import envi_io
    scene = _scene()
    H, W = scene.shape[:2]
    rgb = scene.astype(np.float32) / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    cube = np.stack([r, g, b, (r + g) / 2, 0.7 * b, rgb.mean(-1)], axis=1)  # (H, 6, W)
    cube += np.random.default_rng(1).normal(0, 0.005, cube.shape).astype(np.float32)
    hdr = {"wavelength units": "Nanometers", "reflectance scale factor": "1.0",
           "wavelength": [str(w) for w in HSI_WAVELENGTHS]}
    tiles_dir = root / "HSI"
    tiles_dir.mkdir(parents=True)
    for t, (name, (y, x)) in enumerate(_boxes(H, W).items()):
        tile = cube[y:y + TILE_H, :, x:x + TILE_W]
        if gains and t in gains:
            tile = tile * np.float32(gains[t])
        if photometric:
            ys, xs = np.mgrid[0:TILE_H, 0:TILE_W]
            lg = _photo_log_gain(photometric, t, xs, ys).reshape(TILE_H, TILE_W, -1)
            tile = (tile * np.exp(lg).transpose(0, 2, 1)).astype(np.float32)
        if patches:
            pg = _patch_log_gain(patches, t)                     # (TILE_H, TILE_W, bands)
            tile = (tile * np.exp(pg).transpose(0, 2, 1)).astype(np.float32)
        if flicker and t == flicker["tile"]:
            rows = np.arange(TILE_H, dtype=float)
            fl = flicker["amplitude"] * np.sin(2 * np.pi * rows / flicker["period_lines"])
            tile = (tile * np.exp(fl)[:, None, None]).astype(np.float32)
        envi_io.write_bil(tiles_dir / f"{name}.bil", tile, hdr, "synthetic test tile")
    ortho_path = root / "ortho.png"
    cv2.imwrite(str(ortho_path), cv2.cvtColor(scene, cv2.COLOR_RGB2BGR))
    return tiles_dir, ortho_path


@pytest.fixture(scope="session")
def stitched_png_run(tmp_path_factory):
    """A finished stitch of the synthetic PNG scene; returns its output folder.

    Shared by all tests: copy it before modifying anything inside."""
    import stitcher
    root = tmp_path_factory.mktemp("png_run")
    tiles_dir, ortho_path = write_png_fixture(root)
    out = root / "out"
    stitcher.stitch(str(tiles_dir), str(ortho_path), str(out), "VIS", params=SYNTH_PARAMS)
    return out


@pytest.fixture(scope="session")
def stitched_hsi_run(tmp_path_factory):
    """A finished stitch of the synthetic 6-band ENVI scene (output prefix HSI)."""
    import stitcher
    root = tmp_path_factory.mktemp("hsi_run")
    tiles_dir, ortho_path = write_hsi_fixture(root)
    out = root / "out"
    stitcher.stitch(str(tiles_dir), str(ortho_path), str(out), "HSI", params=SYNTH_PARAMS)
    return out


@pytest.fixture(scope="session")
def stitched_photo_hsi_run(tmp_path_factory):
    """The HSI fixture corrupted with PHOTO_TRUTH, stitched without correction
    (output prefix HSI). Shared: copy it before modifying anything inside."""
    import stitcher
    root = tmp_path_factory.mktemp("photo_hsi_run")
    tiles_dir, ortho_path = write_hsi_fixture(root, photometric=PHOTO_TRUTH)
    out = root / "out"
    stitcher.stitch(str(tiles_dir), str(ortho_path), str(out), "HSI", params=SYNTH_PARAMS)
    return out


@pytest.fixture(scope="session")
def stitched_patchy_hsi_run(tmp_path_factory):
    """The HSI fixture corrupted with PHOTO_TRUTH and PATCH_TRUTH, stitched without
    correction (output prefix HSI). Shared: copy it before modifying anything inside."""
    import stitcher
    root = tmp_path_factory.mktemp("patchy_hsi_run")
    tiles_dir, ortho_path = write_hsi_fixture(root, photometric=PHOTO_TRUTH, patches=PATCH_TRUTH)
    out = root / "out"
    stitcher.stitch(str(tiles_dir), str(ortho_path), str(out), "HSI", params=SYNTH_PARAMS)
    return out


@pytest.fixture(scope="session")
def stitched_flicker_hsi_run(tmp_path_factory):
    """The HSI fixture corrupted with PHOTO_TRUTH and FLICKER_TRUTH, stitched without
    correction (output prefix HSI). Shared: copy it before modifying anything inside."""
    import stitcher
    root = tmp_path_factory.mktemp("flicker_hsi_run")
    tiles_dir, ortho_path = write_hsi_fixture(root, photometric=PHOTO_TRUTH, flicker=FLICKER_TRUTH)
    out = root / "out"
    stitcher.stitch(str(tiles_dir), str(ortho_path), str(out), "HSI", params=SYNTH_PARAMS)
    return out


@pytest.fixture(scope="session")
def corrected_photo_hsi_run(tmp_path_factory, stitched_photo_hsi_run):
    """stitched_photo_hsi_run with the photometric correction applied (both
    mosaics + the placement.json block). Shared: copy it before modifying."""
    import shutil
    import photometric
    out = tmp_path_factory.mktemp("corrected_photo_hsi_run") / "out"
    shutil.copytree(stitched_photo_hsi_run, out)
    photometric.run(out)
    return out


@pytest.fixture(scope="session")
def stitched_rotated_run(tmp_path_factory, stitched_png_run):
    """The PNG run with its outputs rotated by rot90 k=1, as the stitcher writes
    a run whose panorama had to be turned to match the ortho.

    Anchoring puts the mosaic in the ortho frame, so a sideways ortho alone
    never yields rotation_k != 0; this rebuilds that state from a real run."""
    import json
    import shutil
    import tifffile
    out = tmp_path_factory.mktemp("rot_run") / "out"
    shutil.copytree(stitched_png_run, out)
    pano = tifffile.imread(str(out / "VIS_pano.tif"))
    w_old = pano.shape[1]
    tifffile.imwrite(str(out / "VIS_pano.tif"), np.ascontiguousarray(np.rot90(pano, 1)),
                     photometric="rgb")
    for png in ("VIS_pano_rgb.png", "seam_map.png"):
        img = cv2.imread(str(out / png))
        cv2.imwrite(str(out / png), np.ascontiguousarray(np.rot90(img, 1)))
    rep = json.loads((out / "placement.json").read_text())
    # new post-rotation px (x', y') came from old (w_old-1-y', x')
    r_inv = np.array([[0, -1, w_old - 1], [1, 0, 0], [0, 0, 1]], float)
    rep["pano_to_ortho_H"] = (np.array(rep["pano_to_ortho_H"]) @ r_inv).tolist()
    rep["rotation_k"] = 1
    (out / "placement.json").write_text(json.dumps(rep, indent=2))
    return out


SHIFT_PX = 2.0


@pytest.fixture(scope="session")
def stitched_shifted_run(tmp_path_factory):
    """PNG scene stitched with tile index 1 rendered SHIFT_PX px off in x.

    The error is injected after bundle adjustment, so the mosaic really carries
    it (and stays lossless). Returns (out_dir, shifted_tile_index)."""
    import stitcher
    root = tmp_path_factory.mktemp("shift_run")
    tiles_dir, ortho_path = write_png_fixture(root)
    out = root / "out"
    orig = stitcher.normalize_scale

    def shifted(Hs, k, g, shape):
        Hs = orig(Hs, k, g, shape)
        Hs[1] = np.array([[1, 0, SHIFT_PX], [0, 1, 0], [0, 0, 1]], float) @ Hs[1]
        return Hs

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(stitcher, "normalize_scale", shifted)
        stitcher.stitch(str(tiles_dir), str(ortho_path), str(out), "VIS", params=SYNTH_PARAMS)
    return out, 1
