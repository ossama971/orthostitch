#!/usr/bin/env bash
# Build the OrthoStitch stand-alone app for macOS or Linux.
#
# Usage:
#   bash build_app.sh           # normal build (recommended)
#   bash build_app.sh --onefile # single-file variant (slower start-up)
#
# Output:
#   dist/OrthoStitch/          portable directory (all platforms)
#   dist/OrthoStitch.app       macOS .app bundle  (macOS only)
#
# Requirements: Python 3.9+ (python3 on PATH, or set PYTHON=...).
# The script builds from its own clean virtual environment holding only
# requirements.txt + PyInstaller, so other packages in your Python (torch, ...)
# cannot leak into the app. It lives outside the project folder (which may be
# cloud-synced): ~/.cache/orthostitch/build-venv, or set BUILD_VENV=...
# The first run downloads the dependencies; later runs reuse them.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

ONEFILE=0
for arg in "$@"; do
    [[ "$arg" == "--onefile" ]] && ONEFILE=1
done

# ── isolated build environment ───────────────────────────────────────────────
PYTHON="${PYTHON:-python3}"
BUILD_VENV="${BUILD_VENV:-${XDG_CACHE_HOME:-$HOME/.cache}/orthostitch/build-venv}"
if [[ ! -x "$BUILD_VENV/bin/python" ]]; then
    echo "==> Creating build environment in $BUILD_VENV …"
    "$PYTHON" -m venv "$BUILD_VENV"
fi
echo "==> Installing requirements + PyInstaller into the build environment …"
"$BUILD_VENV/bin/python" -m pip install --quiet --upgrade pip
"$BUILD_VENV/bin/python" -m pip install --quiet -r requirements.txt pyinstaller
PYI=("$BUILD_VENV/bin/python" -m PyInstaller)

# ── clean previous build artefacts ───────────────────────────────────────────
echo "==> Cleaning previous build …"
rm -rf build/ dist/ __pycache__/

# ── build ────────────────────────────────────────────────────────────────────
if [[ $ONEFILE -eq 1 ]]; then
    echo "==> Building single-file variant …"
    "${PYI[@]}" --clean --noconfirm \
        --onefile \
        --windowed \
        --name OrthoStitch \
        --paths src \
        --hidden-import stitcher \
        --hidden-import modality \
        --hidden-import envi_io \
        --hidden-import ortho \
        --collect-all rawpy \
        --collect-all imagecodecs \
        --collect-submodules scipy \
        --exclude-module tkinter \
        --runtime-hook src/rthook_cv2.py \
        src/gui.py
    echo ""
    echo "==> Built: dist/OrthoStitch"
else
    echo "==> Building from orthostitch.spec …"
    "${PYI[@]}" --clean --noconfirm orthostitch.spec
    echo ""
    echo "==> Built: dist/OrthoStitch/"
    if [[ "$OSTYPE" == "darwin"* ]]; then
        echo "    macOS bundle: dist/OrthoStitch.app"
        echo ""
        echo "    To run:  open dist/OrthoStitch.app"
        if ! codesign --verify --deep --strict dist/OrthoStitch.app 2>/dev/null; then
            echo ""
            echo "    WARNING: the bundle's code signature is not valid, so copies of it"
            echo "    may not open on other Macs. This happens when the project is in an"
            echo "    iCloud-synced folder (e.g. Desktop or Documents): iCloud tags the"
            echo "    bundle with Finder info that codesign refuses. The app runs on this"
            echo "    Mac; to share it, build from a folder outside iCloud."
        fi
    else
        echo ""
        echo "    To run:  ./dist/OrthoStitch/OrthoStitch"
    fi
fi
