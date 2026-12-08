# -*- mode: python ; coding: utf-8 -*-
#
# PyInstaller spec for OrthoStitch — cross-platform, single spec.
#
# Supports: macOS (.app bundle), Windows (.exe), Linux (ELF binary)
#
# Build:
#   Mac/Linux:  bash build_app.sh
#   Windows:    build_app.bat
#   or manually: pyinstaller --clean orthostitch.spec
#
# Output:
#   dist/OrthoStitch/          portable folder (all platforms)
#   dist/OrthoStitch.app       macOS .app bundle (macOS only)
#
# ─── Icon ────────────────────────────────────────────────────────────────────
# Place your icon files at:
#   docs/assets/icon.icns   (macOS)
#   docs/assets/icon.ico    (Windows)
# then set the icon= arguments below.
# ─────────────────────────────────────────────────────────────────────────────

import os
import sys
from pathlib import Path

from PyInstaller.building.api import EXE, COLLECT, PYZ
from PyInstaller.building.build_main import Analysis
from PyInstaller.utils.hooks import collect_all, collect_submodules

IS_MAC = sys.platform == 'darwin'
IS_WIN = sys.platform == 'win32'

ICON_MAC = 'docs/assets/icon.icns' if Path('docs/assets/icon.icns').exists() else None
ICON_WIN = 'docs/assets/icon.ico'  if Path('docs/assets/icon.ico').exists()  else None
ICON = ICON_MAC if IS_MAC else (ICON_WIN if IS_WIN else None)

# ── collect_all for packages that ship native libraries PyInstaller may miss ─
datas, binaries, hidden = [], [], []

for pkg in ('rawpy', 'imagecodecs'):
    d, b, h = collect_all(pkg)
    datas    += d
    binaries += b
    hidden   += h
# cv2 is intentionally NOT in collect_all: PyInstaller has a built-in hook for
# opencv-python and collect_all causes a double-import recursion crash on macOS.

# scipy hidden submodules (numeric routines loaded at runtime via Cython)
hidden += collect_submodules('scipy')

# ── version ──────────────────────────────────────────────────────────────────
# macOS bundle metadata; CFBundleShortVersionString is the app's version (the
# release workflow checks that a release tag v<version> matches it)
INFO_PLIST = {
    # Enables native Retina rendering
    'NSHighResolutionCapable': True,
    # Allow the app to open files via Finder drag-and-drop
    'CFBundleDocumentTypes': [
        {
            'CFBundleTypeName': 'Image Files',
            'CFBundleTypeExtensions': ['tif', 'tiff', 'png', 'jpg', 'jpeg'],
            'CFBundleTypeRole': 'Viewer',
        }
    ],
    'CFBundleShortVersionString': '1.0.0',
    'CFBundleVersion': '1.0.0',
    # Camera / microphone usage strings are not needed; remove the
    # entitlement if App Store submission is ever pursued.
}

# A packaged app has no git repository, so `git describe` of the tree being built
# (e.g. "v1.0.0" on a release tag) is written into the bundle and recorded as
# orthostitch_version in every run's placement.json (see src/appversion.py).
sys.path.insert(0, os.path.join(SPECPATH, 'src'))
import appversion
datas.append((appversion.write_stamp(workpath, SPECPATH,
                                     fallback=INFO_PLIST['CFBundleShortVersionString']), '.'))

# ── Analysis ─────────────────────────────────────────────────────────────────
a = Analysis(
    ['src/gui.py'],
    # pathex makes the sibling modules (stitcher, modality, envi_io, ortho)
    # importable — they live in the same directory as gui.py (src/)
    pathex=[os.path.abspath('src')],
    binaries=binaries,
    datas=datas,
    hiddenimports=hidden + [
        'stitcher',
        'appversion',
        'modality',
        'envi_io',
        'ortho',
        # evaluation (src/evaluate.py shadows an unrelated PyPI "evaluate";
        # pathex=src keeps ours first)
        'evaluate',
        'eval_context',
        'eval_overlap',
        'eval_ortho',
        'eval_spectra',
        'eval_figures',
        'landmarks_tool',
        # optional photometric correction
        'photometric_model',
        'photometric',
        'photometric_blend',
        'eval_photometric',
        'matplotlib.backends.backend_agg',
        # rawpy optional import guard: if rawpy not installed the GUI still works
        'rawpy',
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=['src/rthook_cv2.py'],
    # matplotlib is NOT excluded: the evaluation figures (eval_figures) need it.
    # The ML / data-science stacks below are never used; they only get pulled in
    # through optional imports (e.g. scipy tries torch) when installed where the
    # app is built, adding ~800 MB. tests/test_build_spec.py guards both lists.
    excludes=['tkinter', 'pandas', 'IPython', 'notebook',
              'torch', 'torchvision', 'transformers', 'datasets', 'tensorflow',
              'jax', 'dask', 'xarray', 'seaborn', 'sklearn', 'skimage'],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='OrthoStitch',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    # no UPX: PyInstaller uses it wherever the build machine has it (GitHub's Ubuntu
    # runners do), so release builds would differ from local ones and start slower
    upx=False,
    # console=False hides the black terminal window on Windows; progress/log
    # output goes to the Qt GUI instead.  Set to True only when debugging a
    # crash inside the bundle.
    console=False,
    icon=ICON,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    name='OrthoStitch',
)

# ── macOS .app bundle ─────────────────────────────────────────────────────────
if IS_MAC:
    from PyInstaller.building.osx import BUNDLE
    app = BUNDLE(
        coll,
        name='OrthoStitch.app',
        icon=ICON_MAC,
        bundle_identifier='es.ugr.colorimaginglab.orthostitch',
        info_plist=INFO_PLIST,
    )
