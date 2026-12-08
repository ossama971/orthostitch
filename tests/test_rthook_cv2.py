"""The cv2 runtime hook must find OpenCV's native module in a bundle on every system."""
import importlib
import sys

import pytest


@pytest.fixture
def rthook():
    before = list(sys.meta_path)
    mod = importlib.import_module("rthook_cv2")
    yield mod
    sys.meta_path[:] = before                 # importing it installs a finder


@pytest.mark.parametrize("native", ["cv2.abi3.so",                  # macOS, Linux
                                    "cv2.cpython-311-darwin.so",
                                    "cv2.pyd"])                     # Windows
def test_finds_the_native_module(rthook, tmp_path, native):
    (tmp_path / "cv2").mkdir()
    (tmp_path / "cv2" / "__init__.py").write_text("")
    (tmp_path / "cv2" / native).write_bytes(b"")
    assert rthook.native_candidates(str(tmp_path)) == [str(tmp_path / "cv2" / native)]


def test_finds_nothing_without_a_native_module(rthook, tmp_path):
    (tmp_path / "cv2").mkdir()
    (tmp_path / "cv2" / "__init__.py").write_text("")
    assert rthook.native_candidates(str(tmp_path)) == []
