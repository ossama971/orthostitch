"""Smoke-test mode of the GUI, which the release workflow runs on every packaged app:
with ORTHOSTITCH_SMOKE_TEST=1 the app opens its main window, imports the modules it
otherwise loads only when a feature is used, and exits with code 0."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GUI = ROOT / "src" / "gui.py"
TIMEOUT_S = 60          # a few seconds normally; without the smoke test the GUI never exits


def _start_gui(tmp_path, missing=(), bundle=None):
    """Start src/gui.py as a program in smoke-test mode.

    missing: module names made unimportable (None in sys.modules), as if they had
    been left out of a packaged app.
    bundle: a folder to act as a packaged app's bundle (sys.frozen, sys._MEIPASS)."""
    frozen = (f"sys.frozen = True; sys._MEIPASS = {str(bundle)!r}; " if bundle else "")
    boot = (f"import runpy, sys; {frozen}sys.modules.update(dict.fromkeys({list(missing)!r})); "
            f"runpy.run_path({str(GUI)!r}, run_name='__main__')")
    env = dict(os.environ, ORTHOSTITCH_SMOKE_TEST="1", QT_QPA_PLATFORM="offscreen")
    return subprocess.run([sys.executable, "-c", boot], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=TIMEOUT_S)


def test_smoke_test_opens_the_window_and_exits_cleanly(tmp_path):
    result = _start_gui(tmp_path)
    assert result.returncode == 0, result.stderr


def test_smoke_test_fails_when_an_on_demand_module_is_missing(tmp_path):
    # the photometric correction is imported only when a run uses it
    result = _start_gui(tmp_path, missing=["photometric"])
    assert result.returncode != 0
    assert "ModuleNotFoundError" in result.stderr and "photometric" in result.stderr


def test_smoke_test_fails_when_a_packaged_app_cannot_name_its_version(tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()                                   # no version stamp in it
    result = _start_gui(tmp_path, bundle=bundle)
    assert result.returncode != 0
    assert "version" in result.stderr


def test_smoke_test_passes_a_packaged_app_with_its_version_stamp(tmp_path):
    import appversion
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / appversion.STAMP_NAME).write_text("v1.0.0\n")
    result = _start_gui(tmp_path, bundle=bundle)
    assert result.returncode == 0, result.stderr
    assert "v1.0.0" in result.stdout
