import os
import shutil

import cv2
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import gui  # noqa: E402
from tests.conftest import write_hsi_fixture, write_png_fixture  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    from PyQt6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_photometric_checkbox_follows_modality(qapp, tmp_path):
    win = gui.MainWindow()
    assert not win.photo_chk.isChecked() and not win.photo_chk.isEnabled()
    hsi_tiles, _ = write_hsi_fixture(tmp_path / "hsi")
    win.bil_edit.setText(str(hsi_tiles))
    assert win.photo_chk.isEnabled() and not win.photo_chk.isChecked()
    win.photo_chk.setChecked(True)
    png_tiles, _ = write_png_fixture(tmp_path / "png")
    win.bil_edit.setText(str(png_tiles))
    assert not win.photo_chk.isEnabled() and not win.photo_chk.isChecked()
    win.close()


def test_worker_passes_flag(qapp, monkeypatch):
    seen = {}
    monkeypatch.setattr(gui.stitcher, "stitch", lambda *a, **kw: seen.update(kw))
    gui.Worker("tiles", "ortho.tif", "out", "HSI", {}, photometric=True).run()
    assert seen["photometric"] is True and seen["evaluate"] is False
    gui.Worker("tiles", "ortho.tif", "out", "HSI", {}).run()
    assert seen["photometric"] is False


def test_view_toggle(qapp, corrected_photo_hsi_run):
    run = corrected_photo_hsi_run
    win = gui.MainWindow()
    win.seam_viewer.set_image(run / "seam_map.png")
    win._refresh_views(str(run), "HSI")
    assert win.view_corrected_btn.isEnabled() and win.view_lossless_btn.isChecked()
    assert win.rgb_viewer.current_path.name == "HSI_pano_rgb.png"
    win.show_view("corrected")
    assert win.rgb_viewer.current_path.name == "HSI_pano_photocorr_rgb.png"
    assert win.view_corrected_btn.isChecked() and not win.view_lossless_btn.isChecked()
    assert win.seam_viewer.current_path.name == "seam_map.png"
    win.show_view("lossless")
    assert win.rgb_viewer.current_path.name == "HSI_pano_rgb.png"
    win.close()


def test_view_toggle_disabled_when_file_missing(qapp, tmp_path, stitched_photo_hsi_run,
                                                corrected_photo_hsi_run):
    win = gui.MainWindow()
    win._refresh_views(str(stitched_photo_hsi_run), "HSI")          # never corrected
    assert not win.view_corrected_btn.isEnabled()
    run = tmp_path / "run"
    shutil.copytree(corrected_photo_hsi_run, run)
    (run / "HSI_pano_photocorr_rgb.png").unlink()
    win._refresh_views(str(run), "HSI")
    assert not win.view_corrected_btn.isEnabled()
    win.show_view("corrected")                                       # ignored: nothing to show
    assert win.rgb_viewer.current_path.name == "HSI_pano_rgb.png"
    win.close()


# --- the toggle keeps the view, so a zoomed-in spot can be compared (2026-12-06) --
def _view_state(viewer):
    """(zoom x, zoom y, scene centre x, y, rotation) of what the viewer shows."""
    v = viewer.view
    t = v.transform()
    c = v.mapToScene(v.viewport().rect().center())
    return [t.m11(), t.m12(), t.m21(), t.m22(), c.x(), c.y(), viewer._angle]


def test_view_toggle_keeps_zoom_pan_and_rotation(qapp, corrected_photo_hsi_run):
    win = gui.MainWindow()
    win.show()
    win._refresh_views(str(corrected_photo_hsi_run), "HSI")
    viewer = win.rgb_viewer
    fitted = _view_state(viewer)
    viewer.rotate(90)
    viewer.view.zoom(2.5)
    viewer.view.centerOn(140.0, 610.0)                      # off-centre spot
    qapp.processEvents()
    before = _view_state(viewer)
    win.view_corrected_btn.click()
    qapp.processEvents()
    assert viewer.current_path.name == "HSI_pano_photocorr_rgb.png"
    assert _view_state(viewer) == pytest.approx(before, abs=1.0)
    win.view_lossless_btn.click()
    qapp.processEvents()
    assert viewer.current_path.name == "HSI_pano_rgb.png"
    assert _view_state(viewer) == pytest.approx(before, abs=1.0)
    win._refresh_views(str(corrected_photo_hsi_run), "HSI")  # a new run starts fitted
    qapp.processEvents()
    assert _view_state(viewer) == pytest.approx(fitted, abs=1.0)
    win.close()


def test_refit_after_zooming_matches_the_first_fit(qapp, tmp_path):
    """A new run fits the preview again; with scroll bars that take room (Linux,
    Windows), the fit used to be measured while the zoomed view still showed them."""
    old_style = qapp.style().name()
    qapp.setStyle("Fusion")
    try:
        cv2.imwrite(str(tmp_path / "a.png"),
                    (np.random.default_rng(0).random((1203, 917, 3)) * 255).astype(np.uint8))
        win = gui.MainWindow()
        win.show()
        viewer = win.rgb_viewer
        viewer.set_image(tmp_path / "a.png")
        qapp.processEvents()
        fitted = _view_state(viewer)
        viewer.view.zoom(2.5)
        viewer.view.centerOn(140.0, 610.0)
        qapp.processEvents()
        viewer.set_image(tmp_path / "a.png")                # fits again
        qapp.processEvents()
        assert _view_state(viewer) == pytest.approx(fitted, abs=0.01)
        win.close()
    finally:
        qapp.setStyle(old_style)


@pytest.mark.parametrize("size", [(1180, 880), (1181, 877), (1023, 767)])
def test_switching_previews_never_moves_the_view(qapp, tmp_path, size):
    """However often lossless and corrected are switched, at any window size, the
    view stays on the same spot (restoring it by its centre drifted ~1 px a switch)."""
    img = (np.random.default_rng(0).random((1203, 917, 3)) * 255).astype(np.uint8)
    cv2.imwrite(str(tmp_path / "a.png"), img)
    cv2.imwrite(str(tmp_path / "b.png"), np.ascontiguousarray(img[..., ::-1]))
    win = gui.MainWindow()
    win.resize(*size)
    win.show()
    viewer = win.rgb_viewer
    viewer.set_image(tmp_path / "a.png")
    viewer.rotate(90)
    viewer.view.zoom(2.5)
    viewer.view.centerOn(140.0, 610.0)
    qapp.processEvents()
    before = _view_state(viewer)
    for name in ["b.png", "a.png"] * 5:
        viewer.set_image(tmp_path / name, keep_view=True)
        qapp.processEvents()
    assert _view_state(viewer) == pytest.approx(before, abs=0.01)
    win.close()
