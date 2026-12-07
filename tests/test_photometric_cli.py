import itertools
import json
import shutil

import numpy as np
import pytest

import photometric
from eval_context import load_run
from photometric_model import PhotometricModel
from tests.conftest import TILE_H, TILE_W

BLOCK_KEYS = {"model", "version", "run_fingerprint", "formula", "gauge", "tiles", "wavelengths",
              "spectral_shapes", "tile_amplitudes", "camera_field", "normalisation", "files",
              "fallback_used", "warnings", "diagnostics", "date", "orthostitch_version",
              "constants", "line_gains", "blend"}
DIAG_KEYS = {"cv", "n_pairs", "n_blocks", "shape_energy", "seconds", "field_conditioning"}


def _copy(src, tmp_path, name="run"):
    dst = tmp_path / name
    shutil.copytree(src, dst)
    return dst


def _report(run):
    return json.loads((run / "placement.json").read_text())


def _no_corrected_files(run, name):
    return not any(run.glob(f"{name}_pano_photocorr*"))


def test_cli_corrects_run(tmp_path, stitched_photo_hsi_run, capsys):
    run = _copy(stitched_photo_hsi_run, tmp_path)
    assert photometric.main(["--run", str(run)]) == 0
    block = _report(run)["photometric"]
    assert set(block) == BLOCK_KEYS and set(block["diagnostics"]) == DIAG_KEYS
    assert block["run_fingerprint"] == load_run(run).fingerprint
    cv = block["diagnostics"]["cv"]
    assert cv["after"]["robust_sigma"]["all"] < cv["before"]["robust_sigma"]["all"]
    assert block["fallback_used"] is None and block["warnings"] == []
    assert block["files"] == {"mosaic": "HSI_pano_photocorr.bil",
                              "preview": "HSI_pano_photocorr_rgb.png",
                              "blend": "HSI_pano_photocorr_blend.npz"}
    assert block["version"] == 3 and block["blend"]["applied"] is True
    assert block["line_gains"]["kept"] is False
    assert photometric.valid_corrected_preview(run, "HSI") == run / "HSI_pano_photocorr_rgb.png"
    c = block["constants"]
    assert c["GAIN_RANGE"] == pytest.approx([1 / 3, 3.0]) and c["N_SHAPES"] == 2
    assert c["BLOCK"] == 8 and c["FLOOR"] == 0.004 and c["MIN_BLOCKS"] == 200
    assert c["BLEND_SIGMA"] == 4.0 and c["LINE_BIN"] == 8
    assert c["STRIPE_MIN_BLOCKS"] == 30
    assert "zero mean per tile; their slopes average to zero over the tiles" in block["gauge"]
    out = capsys.readouterr().out
    assert "held-out mismatch" in out and "inter-tile spectral angle" in out


def test_geometry_untouched(tmp_path, stitched_photo_hsi_run):
    run = _copy(stitched_photo_hsi_run, tmp_path)
    before, fp = _report(run), load_run(run).fingerprint
    photometric.run(run)
    after = _report(run)
    assert {k: v for k, v in after.items() if k != "photometric"} == before
    assert load_run(run).fingerprint == fp


def test_gauge_from_block(tmp_path, stitched_photo_hsi_run):
    run = _copy(stitched_photo_hsi_run, tmp_path)
    m = PhotometricModel.from_dict(photometric.run(run))
    ys, xs = np.mgrid[0:TILE_H, 0:TILE_W]
    total = sum(m.log_gain(t, xs, ys).mean(axis=0) for t in range(len(m.tiles))) / len(m.tiles)
    assert np.all(np.abs(total) < 1e-6)


def test_photo_run_refused(tmp_path, stitched_png_run, capsys):
    run = _copy(stitched_png_run, tmp_path)
    assert photometric.main(["--run", str(run)]) == 2
    assert "hyperspectral (ENVI) runs only" in capsys.readouterr().err
    assert _no_corrected_files(run, "VIS") and "photometric" not in _report(run)


def test_old_run_needs_paths(tmp_path, stitched_photo_hsi_run, capsys):
    run = _copy(stitched_photo_hsi_run, tmp_path)
    rep = _report(run)
    rep.pop("provenance")
    (run / "placement.json").write_text(json.dumps(rep))
    assert photometric.main(["--run", str(run)]) == 2
    assert "--tiles" in capsys.readouterr().err


def test_too_little_data_refused(tmp_path, stitched_photo_hsi_run, monkeypatch, capsys):
    run = _copy(stitched_photo_hsi_run, tmp_path)
    monkeypatch.setattr(photometric, "MIN_BLOCKS", 10 ** 9)
    assert photometric.main(["--run", str(run)]) == 2
    assert "too little overlap data" in capsys.readouterr().err
    assert _no_corrected_files(run, "HSI") and "photometric" not in _report(run)


def test_fallback_then_refusal(tmp_path, stitched_photo_hsi_run, monkeypatch, capsys):
    run = _copy(stitched_photo_hsi_run, tmp_path)
    answers = itertools.chain([False], itertools.repeat(True))   # later checks pass
    monkeypatch.setattr(photometric, "plausible", lambda m, h, w: next(answers))
    block = photometric.run(run)
    assert block["fallback_used"] == photometric.NO_QUADRIC
    assert np.all(np.asarray(block["camera_field"])[:, 2:] == 0)      # quadric dropped, linear kept

    run2 = _copy(stitched_photo_hsi_run, tmp_path, "run2")
    monkeypatch.setattr(photometric, "plausible", lambda m, h, w: False)
    assert photometric.main(["--run", str(run2)]) == 2
    assert "implausible gains" in capsys.readouterr().err
    assert _no_corrected_files(run2, "HSI") and "photometric" not in _report(run2)


def test_benefit_guard_refuses(tmp_path, stitched_photo_hsi_run, monkeypatch, capsys):
    run = _copy(stitched_photo_hsi_run, tmp_path)
    monkeypatch.setattr(photometric, "benefit_ok", lambda cv: False)
    assert photometric.main(["--run", str(run)]) == 2
    assert "would not improve" in capsys.readouterr().err
    assert _no_corrected_files(run, "HSI") and "photometric" not in _report(run)


def test_benefit_ok_compares_held_out_all():
    cv = lambda b, a: {"before": {"robust_sigma": {"all": b}}, "after": {"robust_sigma": {"all": a}}}
    assert photometric.benefit_ok(cv(0.10, 0.05))
    assert not photometric.benefit_ok(cv(0.10, 0.10))
    assert not photometric.benefit_ok(cv(0.10, 0.12))


def test_plausible_uses_gain_range(stitched_photo_hsi_run):
    ctx = load_run(stitched_photo_hsi_run)
    m, _ = photometric.fit(photometric.sample_overlaps(ctx), TILE_H, TILE_W,
                           list(ctx.loader.names), ctx.loader.wavelengths)
    assert photometric.plausible(m, TILE_H, TILE_W)
    m.amplitudes[0] += 3.0                       # a tile ~20x brighter than possible
    assert not photometric.plausible(m, TILE_H, TILE_W)


def test_plausible_accepts_real_blue_range():
    """Measured blue-band gains of a dark tile reach ~0.42 (Pedro José, 400 nm):
    plausible. A third of the light or less, or 3x more, is not."""
    from photometric_model import sensor_norm

    def model(a):
        cx, cy, rho = sensor_norm(TILE_H, TILE_W)
        return PhotometricModel(tiles=["a", "b"], wavelengths=[400.0], shapes=np.array([[1.0], [0.0]]),
                                amplitudes=np.array([[a, 0.0], [0.0, 0.0]]),
                                field=np.zeros((2, 3)), cx=cx, cy=cy, rho=rho)
    assert photometric.plausible(model(np.log(0.42)), TILE_H, TILE_W)
    assert photometric.plausible(model(np.log(2.8)), TILE_H, TILE_W)
    assert not photometric.plausible(model(np.log(0.30)), TILE_H, TILE_W)
    assert not photometric.plausible(model(np.log(3.2)), TILE_H, TILE_W)


def test_rerun_is_idempotent(tmp_path, stitched_photo_hsi_run):
    run = _copy(stitched_photo_hsi_run, tmp_path)
    first = photometric.run(run)
    data1 = (run / "HSI_pano_photocorr.bil").read_bytes()
    second = photometric.run(run)
    for b in (first, second):
        b.pop("date")
        b["diagnostics"].pop("seconds")
    assert first == second
    assert (run / "HSI_pano_photocorr.bil").read_bytes() == data1
    assert (run / "placement.json").read_text().count('"photometric":') == 1


def test_remove_corrected(tmp_path, stitched_photo_hsi_run):
    run = _copy(stitched_photo_hsi_run, tmp_path)
    photometric.run(run)
    paths = photometric.corrected_paths(run, "HSI")
    existing = [p for p in paths.values() if p.exists()]
    removed = photometric.remove_corrected(run, "HSI")
    assert len(existing) >= 3 and sorted(removed) == sorted(existing)
    assert not any(p.exists() for p in paths.values())
    assert photometric.remove_corrected(run, "HSI") == []
    assert photometric.valid_corrected_preview(run, "HSI") is None


# --- Task 6: stitch hook and stale-file cleanup -------------------------------
import evaluate  # noqa: E402
import stitcher  # noqa: E402
from tests.conftest import PHOTO_TRUTH, SYNTH_PARAMS, write_hsi_fixture  # noqa: E402

LOSSLESS = ("HSI_pano.bil", "HSI_pano_rgb.png", "seam_map.png", "placement.json")


def _stitch(tmp_path, **kw):
    tiles, ortho = write_hsi_fixture(tmp_path, photometric=PHOTO_TRUTH)
    out = tmp_path / "out"
    report = stitcher.stitch(str(tiles), str(ortho), str(out), "HSI", params=SYNTH_PARAMS, **kw)
    return out, report


def test_off_by_default(stitched_hsi_run):
    assert _no_corrected_files(stitched_hsi_run, "HSI")
    assert "photometric" not in _report(stitched_hsi_run)


def test_stitch_photometric_hook(tmp_path):
    out, _ = _stitch(tmp_path, photometric=True)
    assert photometric.valid_corrected_preview(out, "HSI") is not None
    assert _report(out)["photometric"]["run_fingerprint"] == load_run(out).fingerprint


def test_stitch_survives_photometric_error(tmp_path, monkeypatch, capsys):
    def boom(*a, **kw):
        raise RuntimeError("boom")
    monkeypatch.setattr(photometric, "run", boom)
    out, report = _stitch(tmp_path, photometric=True)
    assert report["artwork"] == "HSI"
    assert all((out / f).is_file() for f in LOSSLESS)
    assert "photometric correction failed" in capsys.readouterr().out


def test_stitch_reports_refusal(tmp_path, monkeypatch, capsys):
    def refuse(*a, **kw):
        raise photometric.PhotometricRefused("too little overlap data (1 pairs, 3 blocks)")
    monkeypatch.setattr(photometric, "run", refuse)
    out, _ = _stitch(tmp_path, photometric=True)
    assert all((out / f).is_file() for f in LOSSLESS)
    assert ("photometric correction not written: too little overlap data"
            in capsys.readouterr().out)


def test_restitch_removes_stale_correction(tmp_path, capsys):
    out, _ = _stitch(tmp_path, photometric=True)
    assert not _no_corrected_files(out, "HSI")
    tiles, ortho = tmp_path / "HSI", tmp_path / "ortho.png"
    capsys.readouterr()
    stitcher.stitch(str(tiles), str(ortho), str(out), "HSI", params=SYNTH_PARAMS)
    assert _no_corrected_files(out, "HSI") and "photometric" not in _report(out)
    assert "removed stale corrected mosaic" in capsys.readouterr().out


def test_photometric_runs_before_evaluate(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(photometric, "run", lambda *a, **kw: calls.append("photometric"))
    monkeypatch.setattr(evaluate, "run", lambda *a, **kw: calls.append("evaluate"))
    _stitch(tmp_path, photometric=True, evaluate=True)
    assert calls == ["photometric", "evaluate"]


# --- final review fixes --------------------------------------------------------
from dataclasses import replace  # noqa: E402

SAMPLE_FIELDS = ("mi", "mj", "ti", "tj", "xi", "yi", "xj", "yj", "cy", "cx")


def _filtered_sampler(monkeypatch, keep_fn):
    orig = photometric.sample_overlaps

    def sampler(ctx, *a, **kw):
        s = orig(ctx, *a, **kw)
        keep = keep_fn(s)
        return replace(s, **{k: getattr(s, k)[keep] for k in SAMPLE_FIELDS})
    monkeypatch.setattr(photometric, "sample_overlaps", sampler)


def test_unobservable_field_falls_back(tmp_path, stitched_photo_hsi_run, monkeypatch, capsys):
    run = _copy(stitched_photo_hsi_run, tmp_path)
    monkeypatch.setattr(photometric, "field_conditioning", lambda *a, **kw: 1e-4)
    block = photometric.run(run)
    assert block["fallback_used"] == photometric.NO_QUADRIC
    assert np.all(np.asarray(block["camera_field"])[:, 2:] == 0)      # quadric dropped, linear kept
    assert any("not observable" in w for w in block["warnings"])
    assert block["diagnostics"]["field_conditioning"] == pytest.approx(1e-4)
    assert "not observable" in capsys.readouterr().out


def test_disconnected_tile_groups_refused(tmp_path, stitched_photo_hsi_run, monkeypatch, capsys):
    run = _copy(stitched_photo_hsi_run, tmp_path)
    _filtered_sampler(monkeypatch, lambda s: ((s.ti == 0) & (s.tj == 1)) | ((s.ti == 2) & (s.tj == 3)))
    assert photometric.main(["--run", str(run)]) == 2
    assert "split the tiles into 2 groups" in capsys.readouterr().err
    assert _no_corrected_files(run, "HSI") and "photometric" not in _report(run)


def test_broken_corrected_files_not_offered(tmp_path, corrected_photo_hsi_run):
    run = _copy(corrected_photo_hsi_run, tmp_path, "nohdr")
    (run / "HSI_pano_photocorr.bil.hdr").unlink()
    assert photometric.valid_corrected_preview(run, "HSI") is None
    run = _copy(corrected_photo_hsi_run, tmp_path, "short")
    data = (run / "HSI_pano_photocorr.bil").read_bytes()
    (run / "HSI_pano_photocorr.bil").write_bytes(data[:len(data) // 2])
    assert photometric.valid_corrected_preview(run, "HSI") is None


def test_stale_cleanup_failure_does_not_fail_stitch(tmp_path, monkeypatch, capsys):
    def locked(*a, **kw):
        raise PermissionError("file is open in another program")
    monkeypatch.setattr(photometric, "remove_corrected", locked)
    out, report = _stitch(tmp_path)
    assert report["artwork"] == "HSI" and all((out / f).is_file() for f in LOSSLESS)
    assert "could not remove a stale corrected mosaic" in capsys.readouterr().out


# --- progress after stage 6 (2026-12-06) ------------------------------------------
def test_stitch_reports_correction_and_evaluation_as_stages(tmp_path, capsys):
    """The correction and the evaluation are numbered stages after the six of
    the stitch, and the correction reports its steps while it runs."""
    import stitcher
    tiles, ortho = write_hsi_fixture(tmp_path, photometric=PHOTO_TRUTH)
    calls = []
    stitcher.stitch(str(tiles), str(ortho), str(tmp_path / "out"), "HSI",
                    progress_cb=lambda i, t, m: calls.append((i, t, m)),
                    params=SYNTH_PARAMS, evaluate=True, photometric=True)
    assert {t for _, t, _ in calls} == {8}
    assert [i for i, _, _ in calls] == sorted(i for i, _, _ in calls)
    photo = [m for i, _, m in calls if i == 7]
    assert len(photo) >= 5 and all(m.startswith("photometric correction") for m in photo)
    for step in ("sampling", "fitting", "cross-validating", "blending", "writing"):
        assert any(step in m for m in photo), step
    assert not any("scan-line" in m for m in photo)          # opt-in, off in the stitch
    assert [m for i, _, m in calls if i == 8] == ["evaluation"]
    out = capsys.readouterr().out
    assert "[7/8] photometric correction" in out and "[8/8] evaluation" in out
    assert out.index("sampling tile overlaps") < out.index("held-out mismatch")
    assert out.index("writing the corrected mosaic") < out.index("wrote HSI_pano_photocorr")


# --- version 3: scan-line gains, blending, --no-blend --------------------------------
from eval_photometric import footprint  # noqa: E402
from tests.conftest import FLICKER_TRUTH  # noqa: E402


def test_no_blend_writes_the_gains_only_correction(tmp_path, stitched_photo_hsi_run):
    run = _copy(stitched_photo_hsi_run, tmp_path)
    assert photometric.main(["--run", str(run), "--no-blend"]) == 0
    block = _report(run)["photometric"]
    assert block["blend"]["applied"] is False and block["blend"]["error"] is None
    assert "blend" not in block["files"]
    assert not photometric.corrected_paths(run, "HSI")["blend"].exists()
    assert footprint(load_run(run), PhotometricModel.from_dict(block))["violations"] == 0


def test_rerun_without_blend_removes_the_old_maps(tmp_path, stitched_photo_hsi_run):
    run = _copy(stitched_photo_hsi_run, tmp_path)
    photometric.run(run)
    assert photometric.corrected_paths(run, "HSI")["blend"].exists()
    photometric.run(run, blend=False)
    assert not photometric.corrected_paths(run, "HSI")["blend"].exists()
    assert photometric.valid_corrected_preview(run, "HSI") is not None


def test_blend_failure_writes_the_gains_only_correction(tmp_path, stitched_photo_hsi_run,
                                                        monkeypatch, capsys):
    run = _copy(stitched_photo_hsi_run, tmp_path)

    def boom(*a, **kw):
        raise MemoryError("synthetic")
    monkeypatch.setattr(photometric, "compute_blend", boom)
    block = photometric.run(run)
    assert block["blend"]["applied"] is False and "MemoryError" in block["blend"]["error"]
    assert any("blending failed" in w for w in block["warnings"])
    assert photometric.valid_corrected_preview(run, "HSI") is not None
    assert "blending failed" in capsys.readouterr().out


@pytest.mark.parametrize("where, exc", [("log_offset", MemoryError), ("save", OSError)])
def test_failure_applying_the_blend_writes_the_gains_only_correction(
        tmp_path, stitched_photo_hsi_run, monkeypatch, capsys, where, exc):
    import envi_io
    import photometric_blend
    run = _copy(stitched_photo_hsi_run, tmp_path)
    photometric.run(run, blend=False)               # an earlier gains-only correction

    def boom(*a, **kw):
        raise exc("synthetic")
    monkeypatch.setattr(photometric_blend.BlendMaps, where, boom)
    block = photometric.run(run)
    assert block["blend"]["applied"] is False and exc.__name__ in block["blend"]["error"]
    assert any("blending failed" in w for w in block["warnings"])
    assert "blending failed" in capsys.readouterr().out
    paths = photometric.corrected_paths(run, "HSI")
    assert not paths["blend"].exists() and "blend" not in block["files"]
    hdr = envi_io.read_hdr(paths["header"])
    assert hdr["description"][0].startswith("PHOTOMETRICALLY CORRECTED (not lossless)")
    assert photometric.corrected_problem(run, "HSI", block) is None
    assert footprint(load_run(run), PhotometricModel.from_dict(block))["violations"] == 0


def test_scan_line_flicker_is_corrected_and_kept(tmp_path, stitched_flicker_hsi_run):
    run = _copy(stitched_flicker_hsi_run, tmp_path)
    assert photometric.main(["--run", str(run), "--scan-lines"]) == 0
    block = _report(run)["photometric"]
    lg = block["line_gains"]
    assert lg["tried"] is True and lg["kept"] is True and lg["form"] == "flat"
    assert lg["heldout_all_with"]["flat"] < (1 - photometric.LINE_MIN_GAIN) * lg["heldout_all_without"]
    sc = lg["stripe_check"]["flat"]
    assert sc["pairs"] >= 4
    assert sc["heldout_all_with"] < (1 - photometric.LINE_MIN_GAIN) * sc["heldout_all_without"]
    model = PhotometricModel.from_dict(block)
    y_all = np.arange(TILE_H, dtype=float)
    truth = FLICKER_TRUTH["amplitude"] * np.sin(2 * np.pi * y_all / FLICKER_TRUTH["period_lines"])
    truth -= truth.mean()    # the gauge: no mean per tile (the two tiles' slopes differ)
    # compare where the overlap of tiles 0 and 1 is seen, one profile node inside its blocks
    # (rows nearer a tile edge carry no block, depending on how the run registered)
    s = photometric.sample_overlaps(load_run(run))
    k = (s.ti == 0) & (s.tj == 1)
    lo, hi = int(np.ceil(s.yj[k].min())) + 8, int(np.floor(s.yj[k].max())) - 8
    y = y_all[lo:hi + 1]
    got = model.line_log_gain(1, y) - model.line_log_gain(0, y)  # tiles 0 and 1 share rows
    assert hi - lo > 0.9 * TILE_H
    assert np.corrcoef(got, truth[lo:hi + 1])[0, 1] > 0.98
    assert np.abs(got - truth[lo:hi + 1]).max() < 0.03


def test_line_term_needs_the_stripe_check(tmp_path, stitched_flicker_hsi_run, monkeypatch):
    run = _copy(stitched_flicker_hsi_run, tmp_path)
    flat = {"heldout_all_without": 0.05, "heldout_all_with": 0.05, "pairs": 4,
            "worst_pair": None, "worst_pair_without": None, "worst_pair_with": None}
    monkeypatch.setattr(photometric, "stripe_check", lambda *a, **kw: dict(flat))
    block = photometric.run(run, scan_lines=True)
    assert block["line_gains"]["kept"] is False and "flat" in block["line_gains"]["stripe_check"]
    assert PhotometricModel.from_dict(block).lines is None


def test_scan_line_term_is_off_by_default(tmp_path, stitched_flicker_hsi_run, capsys):
    run = _copy(stitched_flicker_hsi_run, tmp_path)
    block = photometric.run(run)
    lg = block["line_gains"]
    assert lg["tried"] is False and lg["kept"] is False
    assert lg["heldout_all_with"] == {} and lg["stripe_check"] == {}
    assert PhotometricModel.from_dict(block).lines is None
    assert "--scan-lines" in capsys.readouterr().out


def test_line_term_is_dropped_without_flicker(tmp_path, stitched_photo_hsi_run):
    run = _copy(stitched_photo_hsi_run, tmp_path)
    lg = photometric.run(run, scan_lines=True)["line_gains"]
    assert lg["tried"] is True and lg["kept"] is False and "profiles" not in lg
    assert PhotometricModel.from_dict(_report(run)["photometric"]).lines is None


def test_implausible_line_gains_are_dropped(tmp_path, stitched_flicker_hsi_run, monkeypatch):
    run = _copy(stitched_flicker_hsi_run, tmp_path)
    real = photometric.plausible
    monkeypatch.setattr(photometric, "plausible",
                        lambda m, h, w: m.lines is None and real(m, h, w))
    block = photometric.run(run, scan_lines=True)
    assert block["line_gains"]["kept"] is False
    assert any("scan-line" in w for w in block["warnings"])


def test_version_2_block_still_evaluates(tmp_path, stitched_photo_hsi_run):
    import evaluate
    run = _copy(stitched_photo_hsi_run, tmp_path)
    photometric.run(run, blend=False)
    rep = _report(run)
    for k in ("blend", "line_gains"):
        rep["photometric"].pop(k)
    rep["photometric"]["version"] = 2
    (run / "placement.json").write_text(json.dumps(rep))
    assert evaluate.run(run, figures=False)["M8"]["violations"] == 0


def test_run_releases_the_tile_pages_after_sampling(tmp_path, stitched_photo_hsi_run,
                                                     monkeypatch):
    """Sampling reads every overlap of every tile; their mapped pages are let go
    before the blend and the write (peak memory)."""
    import modality
    calls = []
    real = modality.EnviLoader.release

    def spy(self, i=None):
        calls.append(i)
        return real(self, i)
    monkeypatch.setattr(modality.EnviLoader, "release", spy)
    photometric.run(_copy(stitched_photo_hsi_run, tmp_path), blend=False)
    assert None in calls
