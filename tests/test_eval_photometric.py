import csv
import json
import shutil

import numpy as np
import pytest

import envi_io
import evaluate
import photometric
from eval_context import load_run
from photometric_model import PhotometricModel

CORR_COLS = ("m5_photocorr_median_ratio", "m7_photocorr_all", "m7_heldout_before_all",
             "m7_heldout_after_all", "m7_photocorr_sam_median_deg", "m8_sam_change_median_deg",
             "m8_gain_min", "m8_gain_max", "m8_violations")


def _copy(src, tmp_path, name="run"):
    dst = tmp_path / name
    shutil.copytree(src, dst)
    return dst


def _row(run):
    return next(csv.DictReader((run / "evaluation" / "metrics.csv").open()))


def test_evaluate_corrected_run(tmp_path, corrected_photo_hsi_run):
    run = _copy(corrected_photo_hsi_run, tmp_path)
    m = evaluate.run(run, figures=False)
    assert set(m) >= {"M5_photocorr", "M7", "M8"}
    assert set(m["M7"]) == {"lossless", "corrected", "held_out"}
    assert all(m["M7"][k] is not None for k in ("lossless", "corrected", "held_out"))
    assert m["M8"]["violations"] == 0 and m["M8"]["pixels_checked"] > 0
    assert m["M8"]["gain_min"] < 1 < m["M8"]["gain_max"]
    assert (m["M7"]["corrected"]["robust_sigma"]["all"]
            < m["M7"]["lossless"]["robust_sigma"]["all"])
    assert m["M7"]["lossless"]["in_sample"] is True
    row = _row(run)
    assert all(row[c] != "" for c in CORR_COLS)
    saved = json.loads((run / "evaluation" / "metrics.json").read_text())
    assert saved["M8"]["violations"] == 0


def test_seams_fade(tmp_path, corrected_photo_hsi_run, stitched_hsi_run):
    m = evaluate.run(_copy(corrected_photo_hsi_run, tmp_path, "corr"), figures=False)
    clean = evaluate.run(_copy(stitched_hsi_run, tmp_path, "clean"), figures=False)
    m5c, m5_lossless = m["M5_photocorr"]["median_ratio"], m["M5"]["median_ratio"]
    m5_clean = clean["M5"]["median_ratio"]
    assert m5c < m5_lossless
    assert m5c <= max(1.15 * m5_clean, m5_clean + 0.1)


def test_footprint_detects_tamper(tmp_path, corrected_photo_hsi_run):
    from eval_photometric import footprint
    run = _copy(corrected_photo_hsi_run, tmp_path)
    ctx = load_run(run)
    model = PhotometricModel.from_dict(ctx.report["photometric"])
    blend = photometric.load_blend(run, "HSI", ctx.report["photometric"])
    assert footprint(ctx, model, blend)["violations"] == 0
    ys, xs = np.nonzero(ctx.label_post() >= 0)
    y, x = int(ys[len(ys) // 3]), int(xs[len(xs) // 3])
    path = run / "HSI_pano_photocorr.bil"
    hdr = envi_io.read_hdr(str(path) + ".hdr")
    mm = np.memmap(path, dtype=np.float32, mode="r+",
                   shape=(int(hdr["lines"]), int(hdr["bands"]), int(hdr["samples"])))
    mm[y, 2, x] *= np.float32(1.01)
    mm.flush()
    del mm
    fp = footprint(load_run(run), model, blend)
    assert fp["violations"] == 1 and fp["max_rel_err"] == pytest.approx(0.01, rel=1e-3)


def test_uncorrected_run_still_evaluates(tmp_path, stitched_hsi_run):
    run = _copy(stitched_hsi_run, tmp_path)
    m = evaluate.run(run, figures=False)
    assert m["M5_photocorr"] is None and m["M8"] is None
    assert m["M7"]["lossless"] is not None
    assert m["M7"]["corrected"] is None and m["M7"]["held_out"] is None
    row = _row(run)
    assert row["m7_lossless_all"] != "" and row["m7_lossless_sam_median_deg"] != ""
    assert all(row[c] == "" for c in CORR_COLS)


def test_photo_run_has_no_m7(tmp_path, stitched_png_run):
    m = evaluate.run(_copy(stitched_png_run, tmp_path), figures=False)
    assert m["M7"] is None and m["M5_photocorr"] is None and m["M8"] is None


def _assert_corrected_skipped(m, out):
    assert m["M5_photocorr"] is None and m["M8"] is None and m["M7"]["corrected"] is None
    assert "corrected mosaic ignored" in out


def test_missing_corrected_file_skipped(tmp_path, corrected_photo_hsi_run, capsys):
    run = _copy(corrected_photo_hsi_run, tmp_path, "missing")
    (run / "HSI_pano_photocorr.bil").unlink()
    capsys.readouterr()
    _assert_corrected_skipped(evaluate.run(run, figures=False), capsys.readouterr().out)

    run = _copy(corrected_photo_hsi_run, tmp_path, "stale")
    rep = json.loads((run / "placement.json").read_text())
    rep["photometric"]["run_fingerprint"] = "0123456789abcdef"
    (run / "placement.json").write_text(json.dumps(rep))
    capsys.readouterr()
    _assert_corrected_skipped(evaluate.run(run, figures=False), capsys.readouterr().out)


def test_summarize_mixes_runs(tmp_path, corrected_photo_hsi_run, stitched_hsi_run):
    a = _copy(corrected_photo_hsi_run, tmp_path, "a")
    b = _copy(stitched_hsi_run, tmp_path, "b")
    for r in (a, b):
        evaluate.run(r, figures=False)
    out_csv, out_tex = evaluate.summarize([a, b], tmp_path / "t.csv")
    rows = list(csv.DictReader(out_csv.open()))
    assert len(rows) == 2
    assert rows[0]["m5_photocorr_median_ratio"] != "" and rows[1]["m5_photocorr_median_ratio"] == ""
    assert "M5 corr." in out_tex.read_text()


# --- final review fixes --------------------------------------------------------
def test_evaluate_survives_no_overlap_blocks(tmp_path, stitched_hsi_run, monkeypatch, capsys):
    from dataclasses import replace
    import photometric
    orig = photometric.sample_overlaps

    def none(ctx, *a, **kw):                   # e.g. a painting too dark for any block
        s = orig(ctx, *a, **kw)
        keep = np.zeros(s.n, bool)
        return replace(s, **{k: getattr(s, k)[keep] for k in
                             ("mi", "mj", "ti", "tj", "xi", "yi", "xj", "yj", "cy", "cx")})
    monkeypatch.setattr(photometric, "sample_overlaps", none)
    m = evaluate.run(_copy(stitched_hsi_run, tmp_path), figures=False)
    assert m["M7"]["lossless"]["robust_sigma"]["all"] is None
    assert "M7 photometric consistency: n/a" in capsys.readouterr().out


@pytest.mark.parametrize("damage", ["no_header", "truncated"])
def test_broken_corrected_file_skipped(tmp_path, corrected_photo_hsi_run, capsys, damage):
    run = _copy(corrected_photo_hsi_run, tmp_path)
    mosaic = run / "HSI_pano_photocorr.bil"
    if damage == "no_header":
        (run / "HSI_pano_photocorr.bil.hdr").unlink()
    else:
        data = mosaic.read_bytes()
        mosaic.write_bytes(data[:len(data) // 2])
    capsys.readouterr()
    m = evaluate.run(run, figures=False)
    _assert_corrected_skipped(m, capsys.readouterr().out)
    assert m["M4"]["mismatches"] == 0                  # the rest of the evaluation still ran
