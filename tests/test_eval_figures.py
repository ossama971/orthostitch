import cv2
import pytest

from eval_context import load_run
from eval_figures import FIGURES, make_figures
from eval_ortho import auto_landmarks, ortho_frame, tre
from eval_overlap import overlap_alignment
from eval_spectra import seam_visibility


@pytest.mark.parametrize("run", ["stitched_png_run", "stitched_hsi_run", "stitched_rotated_run"])
def test_all_figures_written(run, request, tmp_path):
    ctx = load_run(request.getfixturevalue(run))
    of = ortho_frame(ctx)
    lms = auto_landmarks(ctx, of)
    paths = make_figures(ctx, of, overlap_alignment(ctx), lms, tre(ctx, of, lms),
                         seam_visibility(ctx), tmp_path / "figures")
    assert sorted(p.name for p in paths) == sorted(FIGURES)
    for p in paths:
        assert p.stat().st_size > 0
        img = cv2.imread(str(p))
        assert img is not None and min(img.shape[:2]) > 100


def test_seam_crop_picks_only_tiles_sharing_a_seam(stitched_shifted_run):
    from eval_figures import seam_crop_picks
    ctx = load_run(stitched_shifted_run[0])
    m1 = overlap_alignment(ctx)
    picks = seam_crop_picks(ctx, m1)
    # 2x2 grid: 4 seam-sharing pairs (diagonal pairs share no seam) -> 3 picks
    assert [p["which"] for p in picks] == ["worst", "median", "best"]
    lab = ctx.label_post()
    for p in picks:
        cx, cy = p["centre"]
        a, b = p["mask_idx"]
        win = lab[max(cy - 3, 0):cy + 4, max(cx - 3, 0):cx + 4]
        assert (win == a).any() and (win == b).any()
    assert picks[0]["median_px"] >= picks[1]["median_px"] >= picks[2]["median_px"]


def test_figures_survive_empty_metrics(stitched_png_run, tmp_path):
    ctx = load_run(stitched_png_run)
    of = ortho_frame(ctx)
    empty_m1 = {"per_pair": {}, "global": {"n_patches": 0, "median_px": None}, "points": []}
    empty_m2 = tre(ctx, of, [])
    paths = make_figures(ctx, of, empty_m1, [], empty_m2, seam_visibility(ctx),
                         tmp_path / "figures")
    assert len(paths) == len(FIGURES) and all(cv2.imread(str(p)) is not None for p in paths)


def test_hyphenated_tile_names_evaluate(tmp_path):
    import evaluate
    import stitcher
    from tests.conftest import SYNTH_PARAMS, write_png_fixture
    tiles, ortho = write_png_fixture(tmp_path, rename=lambda n: n.replace("_", "-"))
    out = tmp_path / "out"
    stitcher.stitch(str(tiles), str(ortho), str(out), "VIS", params=SYNTH_PARAMS)
    m = evaluate.run(out)                         # figures included
    pairs = m["M1"]["per_pair"].values()
    assert pairs and all({"a", "b"} <= set(v) and "-" in v["a"] for v in pairs)
    assert (out / "evaluation" / "figures" / "seam_crops.png").is_file()


def test_corrected_run_figures(corrected_photo_hsi_run, tmp_path):
    import shutil
    import evaluate
    from eval_figures import PHOTO_FIGURES
    run = tmp_path / "run"
    shutil.copytree(corrected_photo_hsi_run, run)
    evaluate.run(run)                               # figures included
    figs = sorted(p.name for p in (run / "evaluation" / "figures").iterdir())
    assert figs == sorted(FIGURES + PHOTO_FIGURES)
    for name in PHOTO_FIGURES:
        img = cv2.imread(str(run / "evaluation" / "figures" / name))
        assert img is not None and min(img.shape[:2]) > 100


def test_seam_picks_ranked(corrected_photo_hsi_run):
    from eval_figures import photometric_seam_picks
    ctx = load_run(corrected_photo_hsi_run)
    picks = photometric_seam_picks(ctx)
    assert len(picks) == 3                          # 4 seam-sharing pairs in the 2x2 grid
    steps = [p["step"] for p in picks]
    assert steps == sorted(steps, reverse=True) and steps[0] > 0
    lab = ctx.label_post()
    for p in picks:
        cx, cy = p["centre"]
        a, b = p["mask_idx"]
        win = lab[max(cy - 3, 0):cy + 4, max(cx - 3, 0):cx + 4]
        assert (win == a).any() and (win == b).any()


def test_stale_photo_figures_removed(corrected_photo_hsi_run, tmp_path):
    """After a re-stitch without correction, re-evaluating must not leave the
    old photometric figures next to the fresh ones."""
    import json
    import shutil
    import evaluate
    import photometric
    from eval_figures import PHOTO_FIGURES
    run = tmp_path / "run"
    shutil.copytree(corrected_photo_hsi_run, run)
    evaluate.run(run)
    photometric.remove_corrected(run, "HSI")
    rep = json.loads((run / "placement.json").read_text())
    rep.pop("photometric")
    (run / "placement.json").write_text(json.dumps(rep))
    evaluate.run(run)
    assert sorted(p.name for p in (run / "evaluation" / "figures").iterdir()) == sorted(FIGURES)
    assert not any((run / "evaluation" / "figures" / f).exists() for f in PHOTO_FIGURES)
