# OrthoStitch

> Lossless ortho-anchored panorama stitching for hyperspectral and photographic imaging tiles — with a cross-platform desktop GUI.

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![Platform](https://img.shields.io/badge/platform-macOS%20%7C%20Windows%20%7C%20Linux-lightgrey)
![PyQt6](https://img.shields.io/badge/GUI-PyQt6-41CD52)
![License](https://img.shields.io/badge/license-MIT-green)

<!-- Replace with actual screenshots once captured (see docs/assets/.gitkeep for guidance) -->
<!-- ![App screenshot](docs/assets/screenshot_main.png) -->

---

## Overview

OrthoStitch takes a grid (or irregular layout) of imaging tiles — either hyperspectral cubes (ENVI BIL) or photographic captures (PNG / TIFF / JPEG / Nikon NEF RAW) — and assembles them into a single, spatially-consistent panorama using a reference orthoimage of the same subject.

The pipeline is fully **lossless**: every pixel in the output is a bit-exact copy of exactly one source tile pixel. Geometry is estimated entirely on derived grayscale images; spectral data is moved only by integer nearest-neighbor indexing — no interpolation, no blending, no photometric adjustment.

Designed for **multi-modal cultural heritage imaging**: VNIR hyperspectral, visible photography, IR reflectography, and UV fluorescence of paintings and manuscripts.

---

## Features

- **Lossless output** — nearest-neighbor copy only; verified against 1000 random pixels after assembly
- **Any modality** — ENVI BIL hyperspectral, PNG/TIFF/JPEG photography, Nikon NEF RAW
- **Ortho-anchored V3 pipeline** — tiles are jointly registered *and* anchored to the orthoimage in a single bundle adjustment; output orientation always matches the supplied ortho
- **Shared radial distortion** — estimates a single k₁/k₂ lens model from tile overlaps (no calibration target needed)
- **Dark painting support** — tunable SIFT contrast threshold keeps low-contrast keypoints for dim/low-texture subjects
- **High-res photographic tiles** — canvas resolution capped to prevent gigapixel RAM exhaustion while preserving losslessness
- **Interactive GUI** — pan, zoom, rotate result viewers; live progress log; Advanced options dialog for every registration parameter
- **CLI mode** — scriptable from any shell or pipeline

---

## Supported input modalities

| Tile format | Extension(s) | Output mosaic | Notes |
|---|---|---|---|
| ENVI BIL hyperspectral | `*.bil` + `*.bil.hdr` | `*_pano.bil` + `*.hdr` | Wavelength axis preserved |
| Photographic (8/16-bit) | `*.png` `*.tif` `*.tiff` `*.jpg` | `*_pano.tif` | 1- or 3-channel |
| Nikon RAW | `*.nef` | `*_pano.tif` | Requires `rawpy`; demosaiced to RGB |

One modality per folder. Mixed folders are rejected with a clear error.

---

## Installation

### Option A — from source (recommended for development)

```bash
git clone https://github.com/ossama971/orthostitch.git
cd orthostitch
pip install -r requirements.txt
```

Dependencies:

| Package | Purpose |
|---|---|
| `numpy` | array math |
| `opencv-python` | SIFT, RANSAC, image I/O |
| `scipy` | least-squares bundle adjustment |
| `tifffile` | TIFF read/write |
| `imagecodecs` | TIFF codec support |
| `PyQt6` | GUI (optional — CLI works without it) |
| `rawpy` | Nikon NEF decoding (optional) |

### Option B — pre-built executable (no Python needed)

Download the file for your system from the latest release on the
[Releases page](../../releases/latest) and unpack it:

| Platform | File | How to run | Needs |
|---|---|---|---|
| macOS | `OrthoStitch-mac.zip` → `OrthoStitch.app` | Double-click, or `open OrthoStitch.app` | Apple Silicon Mac, macOS 15 or later |
| Windows | `OrthoStitch-win.zip` → `OrthoStitch/` | `OrthoStitch\OrthoStitch.exe` | 64-bit Windows 10 or later |
| Linux | `OrthoStitch-linux.tar.gz` → `OrthoStitch/` | `./OrthoStitch/OrthoStitch` | x86-64 with glibc 2.35 or later (Ubuntu 22.04+, Debian 12+) |

On an Intel Mac, or another system not listed, run from source (Option A).

> **macOS**: the app is not signed by a registered Apple developer, so the first
> launch is blocked ("Apple could not verify…"). Click **Done**, then open
> **System Settings → Privacy & Security** and click **Open Anyway** next to the
> message about OrthoStitch. (Since macOS 15, Control-click → **Open** no longer
> offers this.) Or, in Terminal: `xattr -dr com.apple.quarantine OrthoStitch.app`.
> Later launches work normally.
>
> **Windows**: SmartScreen may say "Windows protected your PC": click **More info →
> Run anyway**.
>
> **Linux**: if the app reports that the Qt platform plugin "xcb" could not be
> loaded, install Qt's X11 libraries, e.g. on Ubuntu/Debian
> `sudo apt install libxcb-cursor0 libxkbcommon-x11-0`.

---

## Quick start

### GUI

From the repository root:

```bash
python src/gui.py
```

<!-- ![Inputs card](docs/assets/screenshot_inputs.png) -->

**Step by step:**

1. **Tiles folder** — click *Browse…* or drag-and-drop a folder. The detected modality
   and tile count appear below the field (e.g. `hyperspectral · 12 tiles · ENVI BIL`).
2. **Ortho image** — the reference image the panorama will be aligned and oriented to
   (any TIFF/PNG/JPEG).
3. **Artwork name** — used as the output filename prefix; auto-filled from the folder
   name.
4. **Output folder** — where results are written; auto-filled to `<tiles_folder>/stitched`.
5. Click **Stitch**. Progress appears in the right panel (6 stages).

<!-- ![App after stitching](docs/assets/screenshot_main.png) -->

Once done, the two result viewers show the **pseudo-RGB preview** and the **seam map**.
Each viewer supports:

| Control | Action |
|---|---|
| Mouse wheel | Zoom in / out |
| Click + drag | Pan |
| `+` / `-` buttons | Zoom step |
| **Fit** button | Fit image to window |
| **1:1** button | Actual pixel size |
| **↶ / ↷** buttons | Rotate 90° left / right |

<!-- ![Pseudo-RGB viewer](docs/assets/screenshot_result_rgb.png) -->

Click **Open output folder** to reveal all output files in Finder / Explorer.

---

### CLI

```bash
python src/stitcher.py \
    --tiles /path/to/tiles_folder \
    --ortho /path/to/ortho.tif \
    --out   /path/to/output \
    --name  MyArtwork
```

<!-- ![CLI output](docs/assets/screenshot_cli.png) -->

All six pipeline stages print progress to stdout:

```
[1/6] registering tiles …      done  (4.3 s)
[2/6] matching pairs …         done  (12.1 s)
[3/6] bundle adjustment …      done  (1.8 s)
[4/6] anchoring to ortho …     done  (3.2 s)
[5/6] assembling mosaic …      done  (28.4 s)
[6/6] writing outputs …        done  (2.1 s)
```

### Photometric correction (optional, hyperspectral)

Overlapping hyperspectral tiles often disagree in brightness, so seams stay visible
in the lossless mosaic. The optional photometric correction fits, from the tile
overlaps, one gain per tile plus a brightness pattern in the camera frame shared
by every snapshot (e.g. from a white reference taken once under fixed lamps), both
along two shared spectral shapes. It then writes a **separate, clearly labelled**
corrected mosaic. The lossless mosaic is always written as well and never changes.
The correction only evens out the tiles: overlaps cannot see brightness changes
across the whole painting (room lighting, a steady ramp), so it leaves the
large-scale brightness as captured.

Blending makes the corrected mosaic look like one photograph, and a scan-line term can be
tried on request:
- **Scan-line flicker (opt-in, `--scan-lines`).** A brightness profile along each tile's
  scan lines (lamp flicker or drift while the pushbroom camera scanned). Each tile may have
  its own slope; a slope shared by all tiles belongs to the camera pattern. It is off by
  default: on the artworks measured so far the fitted profiles were far larger than lamp
  flicker can be. When switched on, the profiles are kept only if the gains stay plausible
  and they improve the held-out agreement between tiles twice: on held-out patches of the
  overlaps, and, pooled over all neighbour pairs, on held-out neighbours (each pair is left
  out in turn and the profiles are refitted without it). Both checks only see rows that
  overlaps see, so a kept profile can still swing in the rows at the tile ends that no
  overlap sees.
- **Blending (on by default).** Where two tiles overlap, their remaining smooth
  difference in brightness and colour is faded across the overlap; fine detail
  always comes from the tile that owns the pixel, so nothing is blurred or doubled.
  A spectrum in an overlap is moved towards the neighbouring tile's spectrum, never
  further than the two tiles disagree at that spot, so its overall shape is kept but
  not every band value. For spectral measurements use the lossless mosaic, or the
  gains-only correction (`--no-blend`).
  `--no-blend` writes the gains-only correction instead (every pixel is then one
  measurement times a gain).

```bash
# stitch and correct in one go (off by default)
python src/stitcher.py --tiles … --ortho … --out … --name MyArtwork --photometric

# or correct an existing run folder (add --no-blend for the gains-only correction,
# --scan-lines to also try the scan-line term)
python src/photometric.py --run /path/to/output
```

In the GUI, tick **Photometric correction** before stitching; after the run the
**Lossless | Corrected** switch above the pseudo-RGB preview flips between the two,
keeping the zoom, position and rotation so the same spot can be compared. The
correction runs as an extra stage after the six of the stitch (`[7/7]`, or `[7/8]`
with the evaluation as `[8/8]`), and the log and progress bar show each of its steps.

- Outputs: `<name>_pano_photocorr.bil` (+ `.hdr`, whose description starts with
  "PHOTOMETRICALLY CORRECTED AND BLENDED (not lossless)", or "PHOTOMETRICALLY
  CORRECTED (not lossless)" with `--no-blend`), `<name>_pano_photocorr_rgb.png`
  (same contrast stretch as the lossless preview, so the two compare directly) and,
  when blended, `<name>_pano_photocorr_blend.npz` (the blend maps).
- Every parameter (spectral shapes, tile amplitudes, camera-frame field, scan-line
  profiles, the formula, cross-validated before/after diagnostics) is stored in the
  `"photometric"` block of `placement.json`, and the blend maps in their sidecar
  file, so the correction is reproducible and can be undone (to float precision)
  from the lossless mosaic.
- The correction is refused, and nothing is written, when the overlaps are too
  small, the fitted gains are implausible (outside 1/3–3×), or it would not improve
  held-out consistency between tiles. A refusal never fails the stitch.
- Re-stitching a folder removes a previous corrected mosaic of the same name.
- Hyperspectral (ENVI) runs only for now; photographic modalities are not supported.

---

## Pipeline architecture

```
  Input: tile folder  +  ortho image
        │                    │
        ▼                    ▼
  ┌──────────────────────────────────────────────────────────────────────────┐
  │                     V3 ortho-anchored pipeline                           │
  ├──────────────┬────────────────┬───────────────┬────────────┬────────────┤
  │  Stage 1     │   Stage 2      │   Stage 3     │  Stage 4   │  Stage 5   │
  │  Tile reg.   │  Pairwise      │  Bundle       │  Ortho     │  Assembly  │
  │  images      │  SIFT match    │  adjustment   │  anchoring │            │
  │              │                │               │            │            │
  │  · mean of   │  · all-pairs   │  · spanning   │  · FLANN   │  · Voronoi │
  │    500–900nm │    SIFT feat.  │    tree seed  │    index   │    seams   │
  │    (HSI) or  │  · Lowe ratio  │  · joint LSQ  │    on      │  · band-   │
  │    grayscale │    test        │    of all     │    ortho   │    by-band │
  │    (photo)   │  · RANSAC      │    homograph. │  · ortho-  │    nearest-│
  │  · CLAHE +   │    inlier      │    + shared   │    anchor  │    neighbor│
  │    downscale │    count       │    k₁/k₂      │    weight  │    copy    │
  │    to 1600px │                │               │            │            │
  └──────────────┴────────────────┴───────────────┴────────────┴────────────┘
        │
        ▼
  Stage 6 — Orientation resolved against ortho → outputs written
```

**Why ortho-anchored?**  
Without an absolute reference, a spanning-tree registration drifts over large tile
grids — small per-tile errors accumulate. Anchoring every tile to a known-good ortho
image in the same bundle adjustment bounds the global drift to the ortho's accuracy
(typically < 1 px for a well-captured ortho).

**Losslessness contract**  
After assembly, the pipeline draws 1000 random output pixels, maps each back to its
source tile through the integer seam assignment, and compares the raw channel values.
Any discrepancy aborts with an error. This check verifies end-to-end that no
interpolation crept in.

---

## Advanced options

Click **Advanced…** in the GUI (or edit the module constants in `stitcher.py`) to tune
the registration for your data:

<!-- ![Advanced options dialog](docs/assets/screenshot_advanced.png) -->

| Parameter | Default | Range | When to change |
|---|---|---|---|
| **SIFT contrast threshold** | 0.01 | 0.001 – 0.200 | *Lower* for dark / low-texture paintings to keep more keypoints. OpenCV default is 0.04 — lower it to 0.01 for historical paintings, further for very dark subjects. |
| **SIFT edge threshold** | 20 | 1 – 100 | Higher keeps more edge-like keypoints. Rarely needs changing. |
| **Lowe ratio test** | 0.75 | 0.50 – 0.95 | *Higher* if too few descriptor matches survive; *lower* to suppress ambiguous matches. |
| **Min pair inliers** | 30 | 4 – 1000 | *Lower* if tiles have very small physical overlap. |
| **Min ortho-anchor inliers** | 20 | 4 – 1000 | *Lower* if the ortho is visually dissimilar to the tile modality (e.g. ortho = photo, tiles = UV fluorescence). |
| **RANSAC reproj. threshold** | 3.0 px | 0.5 – 20 | *Higher* for a low-resolution ortho where feature positions are coarser. |
| **Ortho anchor weight** | 0.5 | 0 – 5 | *Higher* forces the panorama to closely follow the ortho at the cost of inter-tile fit; 0 disables anchoring (reverts to free bundle adjustment). |
| **Max output long side** | 12 000 px | 1 000 – 60 000 | **Essential for high-res photographic tiles**: 45 MP NEF tiles at native resolution produce a ~600 MP canvas. Capping to 12 000 px keeps RAM feasible. Output is still bit-exact nearest-neighbor — the grid is simply subsampled. |

The *Reset to defaults* button restores all values; changes only apply to the next run.

---

## Output files

| File | Description |
|---|---|
| `<name>_pano.bil` + `.bil.hdr` | Stitched hyperspectral cube (wavelengths and metadata from source tiles) |
| `<name>_pano.tif` | Stitched photographic panorama (1- or 3-channel TIFF) |
| `<name>_pano_rgb.png` | Pseudo-RGB preview — approx. 640 / 550 / 460 nm (HSI) or captured color (photo) |
| `seam_map.png` | Per-pixel tile ownership map (Voronoi seams, one color per tile) |
| `<name>_rgb_vs_seam.png` | Side-by-side: pseudo-RGB preview and seam map |
| `ortho_overlay.png` | 50 % alpha blend of the panorama warped onto the ortho (registration quality check) |
| `<name>_pano_photocorr.bil` + `.hdr`, `<name>_pano_photocorr_rgb.png` | Optional photometrically corrected mosaic and preview (`--photometric`, hyperspectral only; not lossless) |
| `<name>_pano_photocorr_blend.npz` | Blend maps of the corrected mosaic (when blended); keep it with the corrected mosaic, which cannot be read or reproduced without it |
| `placement.json` | Full registration record: homographies, k₁/k₂, per-pair RMS, anchor inlier counts, per-stage timing, pano-to-ortho homography |

`placement.json` is the primary diagnostic: the `"rms_px"` value per tile pair and
the `"anchor_inliers"` count per tile tell you whether registration was reliable.

Its `"provenance"` block (and the `"photometric"` block, when present) records
`"orthostitch_version"`, the OrthoStitch that produced the run: `git describe` of the
source tree when run from source (e.g. `v1.0.0-3-g1a2b3c4`, `-dirty` for uncommitted
changes), or the version stamped into a packaged app when it was built (`v1.0.0` for the
v1.0.0 release; `v<version>+nogit` if it was built without git, from the version in
`orthostitch.spec`). `"unknown"` means neither was available.

---

## Troubleshooting

### "match graph is disconnected — N groups found"

The tile graph split into N disconnected components, meaning some tiles have no accepted
pairwise match. Common causes and fixes:

| Symptom | Likely cause | Fix |
|---|---|---|
| Dark, low-contrast painting | Default SIFT threshold too strict | Lower **SIFT contrast threshold** to 0.005 – 0.001 |
| Very small tile overlap | Too few features in the overlap zone | Lower **Min pair inliers** (e.g. to 10) |
| Tiles in wrong folder | Non-tile files mixed in | Ensure the folder contains only one modality; exclude `Calibration.*` files |
| Tiles rotated 180° | Descriptor orientation mismatch | Supply an ortho in the correct orientation; the pipeline aligns to it |

The error message lists which tiles belong to each disconnected group, helping you
identify which specific pairs failed.

### High RAM usage or program hangs on large photographic tiles

Photographic tiles (especially Nikon NEF, ~45 MP) at native resolution produce a canvas
of 500 MP or more, which can exceed 64 GB of RAM during assembly.

**Fix**: set **Max output long side** (Advanced dialog) to 12 000 – 24 000 px. At 12 000
px the output is still ~70 MP — sufficient for detailed inspection — and RAM stays under
~4 GB. The output remains bit-exact nearest-neighbor; only the grid spacing changes.

### NEF files fail with "rawpy not found"

`rawpy` is not installed. Install it:

```bash
pip install rawpy
```

If the error is "libraw shared library not found" inside a built executable, `libraw` was
not bundled. Rebuild with the spec file (which includes `--collect-all rawpy`), or add
the library path explicitly:

```bash
pip install rawpy --force-reinstall   # fetches pre-built wheel with libraw
bash build_app.sh
```

### GUI shows blank viewers after stitching

PyQt6 has a default image allocation limit of 256 MB. The pseudo-RGB preview for a
large mosaic can exceed this. The GUI already disables this limit
(`QImageReader.setAllocationLimit(0)`) and downscales previews to ≤ 6000 px for display.
If the viewer still stays blank, check the log panel for a decoding error, and verify
that the output PNG exists in the output folder.

### "RuntimeError: only one modality is allowed per folder"

The tiles folder contains files of more than one modality (e.g. `.bil` and `.tif`).
Keep each modality in its own subdirectory.

---

## Building the executable yourself

PyInstaller cannot cross-compile: you must build on the target OS. On each machine, from the repository root:

```bash
bash build_app.sh           # macOS / Linux
build_app.bat               # Windows

# Optional: single-file variant (slower start, easier to share)
bash build_app.sh --onefile
```

Output goes to `dist/OrthoStitch/` (folder) and `dist/OrthoStitch.app` (macOS bundle).

The scripts build from their **own clean virtual environment**, which contains only `requirements.txt` and PyInstaller. Anything else installed in your Python (e.g. torch) therefore can't leak into the app and inflate it. The environment lives outside the project folder: `~/.cache/orthostitch/build-venv` (macOS/Linux) or `%LOCALAPPDATA%\orthostitch\build-venv` (Windows). Set `BUILD_VENV` to put it elsewhere and `PYTHON` to choose the interpreter. The first build downloads the dependencies; later builds reuse them.

On macOS, two things decide where a self-built app runs:

- **iCloud.** In an iCloud-synced folder (Desktop or Documents with iCloud Drive),
  PyInstaller cannot seal the bundle's code signature: iCloud tags the bundle with
  Finder information that `codesign` refuses, and `build_app.sh` warns about it. The
  app runs on your Mac, but copies of it may not open on others; to share a build,
  make it in a folder outside iCloud.
- **The Python you build with.** The bundle carries that Python's own libraries, so it
  needs at least the macOS they were built for. A pyenv or Homebrew Python links
  Homebrew libraries made for the macOS you are running, which the app then needs too;
  a python.org installer Python avoids this. The bundled OpenCV 5.1 needs macOS 15 in
  any case.

### Release builds (GitHub Actions)

[`.github/workflows/release.yml`](.github/workflows/release.yml) builds the three
downloads of [Option B](#option-b--pre-built-executable-no-python-needed) on GitHub's
runners with the same scripts: macOS on Apple Silicon, Windows, and Linux on Ubuntu
22.04 (the oldest glibc GitHub offers, so the widest range of distributions). Every run
also runs the test suite on all three systems, and starts each packaged app once in
smoke-test mode (below).
The log shows the newest macOS and glibc any bundled binary needs ("Required macOS",
"Required glibc").

- **Dry run**: *Actions → Release → Run workflow* (offered once the workflow is on the
  default branch). The three archives become the run's artifacts, kept for 14 days; no
  release is created.
- **Release**: push a tag `v<version>` matching `CFBundleShortVersionString` in
  `orthostitch.spec`. When the tests, builds and smoke tests pass, a GitHub Release for
  the tag is published with the three archives and their SHA-256 checksums.

```bash
# after setting CFBundleShortVersionString and CFBundleVersion in orthostitch.spec
git tag -a v1.0.0 -m "OrthoStitch 1.0.0"
git push origin v1.0.0
```

**Smoke test.** Started with `ORTHOSTITCH_SMOKE_TEST=1`, the app opens its main window,
imports the modules it otherwise loads only when a feature is used (photometric
correction, evaluation, landmark tool), prints its version and quits with exit code 0:
the packaged app starts and is complete. A packaged app without its build-time version
stamp fails it. To check a build of your own:

```bash
ORTHOSTITCH_SMOKE_TEST=1 dist/OrthoStitch.app/Contents/MacOS/OrthoStitch; echo $?   # macOS
ORTHOSTITCH_SMOKE_TEST=1 ./dist/OrthoStitch/OrthoStitch; echo $?                       # Linux
```

### macOS code signing (optional)

To distribute without the Gatekeeper warning:

```bash
# Self-sign (allows local distribution)
codesign --deep --force --sign - dist/OrthoStitch.app

# Developer ID signing (requires Apple Developer account)
codesign --deep --force \
    --sign "Developer ID Application: Your Name (TEAMID)" \
    dist/OrthoStitch.app
xcrun notarytool submit dist/OrthoStitch.zip \
    --apple-id your@email.com --team-id TEAMID --wait
```

---

## Running the test suite

From the repository root:

```bash
pip install pytest
python -m pytest tests/ -v
```

Tests are synthetic (no real imaging data required): four overlapping PNG crops of a
random scene serve as tiles, with a downscaled version as the ortho. The suite covers
modality detection, loader correctness, feature rescaling, dtype preservation, and
end-to-end integration (stitches four tiles, checks `placement.json`, runs lossless
check).

```
tests/conftest.py          synthetic_modality fixture (4 PNG tiles + ortho)
tests/test_modality.py     loader: RGB layout, grayscale, reg scale cap, errors
tests/test_engine.py       detect_features rescaling, assemble dtype, pseudo_rgb uint8
tests/test_integration.py  end-to-end: stitch → lossless check → placement.json keys
```

---

## Project structure

```
orthostitch/
├── .github/workflows/
│   └── release.yml         Release builds for macOS, Windows and Linux
├── src/                    Application source (all Python modules live here)
│   ├── gui.py              PyQt6 desktop application (entry point for GUI)
│   ├── stitcher.py         Core pipeline: feature detection, matching, bundle
│   │                       adjustment, assembly, lossless verification
│   ├── modality.py         Format-aware tile loaders: EnviLoader (BIL) + ImageLoader
│   │                       (PNG/TIFF/JPEG/NEF); auto-detection by extension
│   ├── envi_io.py          Lightweight ENVI BIL reader/writer (header parsing, memmap)
│   ├── ortho.py            Ortho reference loader (caches decoded grayscale at target px)
│   ├── photometric.py      Optional photometric correction: overlap sampling, fit,
│   │                       guards, corrected mosaic, CLI
│   ├── photometric_model.py  The gain model (tile gains, camera-frame field, spectral shapes,
│   │                       scan-line profiles)
│   ├── photometric_blend.py  Blending of the overlaps (robust two-band blend maps, sidecar)
│   ├── rthook_cv2.py       PyInstaller runtime hook (fixes cv2 recursion in bundles)
│   └── __init__.py
├── tests/
│   ├── conftest.py         Pytest fixtures
│   ├── test_modality.py
│   ├── test_engine.py
│   └── test_integration.py
├── docs/
│   └── assets/             Screenshot files (add yours here; see .gitkeep)
├── conftest.py             Adds src/ to sys.path for the test suite
├── requirements.txt        Python dependencies
├── orthostitch.spec        PyInstaller build spec (all platforms)
├── build_app.sh            macOS / Linux build script
└── build_app.bat           Windows build script
```

### Key data flow

```
tiles_dir/         →  modality.make_loader()  →  loader (EnviLoader | ImageLoader)
                                                        │
                        loader.reg(i)  →  grayscale proxy (CLAHE, ≤1600 px)
                        loader.cube(i) →  full-res tile data (lazy memmap / LRU cache)
                        loader.write() →  stitched output file
                                                        │
                   stitcher.stitch()   →  calls loader at each stage
                                       →  placement.json + preview PNGs
```

---

## Algorithm details

### Radial distortion model

A single (k₁, k₂) Brown–Conrady model is shared across all tiles (they come from the
same camera and lens). The distortion center is the image center; the normalization
radius is the half-width. During bundle adjustment both the per-tile homographies *and*
the two distortion coefficients are optimized jointly.

Typical values for heritage imaging setups:

```
k₁ ≈ +0.02  (barrel — most common)
k₂ ≈ −0.003
```

These are reported in `placement.json` as `"k1"` and `"k2"`.

### Seam computation

Voronoi tesselation in image space: each output pixel is assigned to the source tile
whose registration-proxy center is closest (Euclidean distance in the output canvas).
This is equivalent to a nearest-center hard partition — no feathering, no multi-band
blending — which is what keeps the output lossless.

### Panorama-to-ortho homography

After the panorama is assembled, it is registered to the ortho (SIFT + RANSAC at the
ortho's long side ≤ 2000 px). The resulting 3×3 homography is stored in
`placement.json` as `"pano_to_ortho_H"` (row-major). This is used by downstream tools
(e.g. the web-based spectral visualizer) to co-register multiple modalities without
re-running SIFT.

---

## Citation

If you use OrthoStitch in research, please cite:

```bibtex
@software{orthostitch2026,
  title   = {{OrthoStitch}: lossless ortho-anchored panorama stitching
             for multi-modal cultural heritage imaging},
  author  = {Mohamed, Osama and Color Imaging Lab, University of Granada},
  year    = {2026},
  url     = {https://github.com/ossama971/orthostitch}
}
```

---

## License

MIT — see [LICENSE](LICENSE) for the full text.

> Developed at the **Color Imaging Lab**, University of Granada
> ([colorimaginglab.ugr.es](https://colorimaginglab.ugr.es/))
