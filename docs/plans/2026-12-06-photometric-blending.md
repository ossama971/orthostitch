# Seamless Blending and Scan-Line Gains (photometric v3) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the optional photometric correction's mosaic look like one photograph.
- Scan-line flicker is corrected.
- The smooth brightness/colour difference between overlapping tiles is faded across each
  overlap; fine detail always comes from the owning tile.

**Architecture:**
- **Scan-line term:** the version-2 gain model gains a per-tile profile along the sensor
  rows. It is fitted on what version 2 leaves and kept only if it helps on held-out data.
- **Blend module:** a new pure-array module, `photometric_blend.py`, computes each tile's
  smooth blend map from robustly smoothed pair differences. It stores the maps on a
  coarse grid in a sidecar file.
- **Apply:** `photometric.py` applies the maps per owned pixel, so corrected = lossless ×
  exp(−log G − o) stays reproducible and invertible.
- **Evaluation:** `evaluate` rebuilds that exactly.

**Tech Stack:** Python 3, NumPy, SciPy (`ndimage`, `sparse`), OpenCV (`distanceTransform`),
pytest; PyInstaller spec (`orthostitch.spec`).

**Spec:** `docs/specs/2026-12-06-photometric-blending-design.md` (approved 2026-12-06).
It builds on `docs/specs/2026-12-03-photometric-design.md`.

## Global Constraints

- Optional and off by default; hyperspectral (ENVI) only; never fails the stitch.
- The lossless mosaic is never modified.
- The blended file's header description starts
  `PHOTOMETRICALLY CORRECTED AND BLENDED (not lossless)`. The gains-only header keeps
  `PHOTOMETRICALLY CORRECTED (not lossless)`. Both keep the `PHOTOMETRICALLY CORRECTED`
  prefix that `corrected_problem` checks.
- Geometry untouched (M1/M2 identical), M4 passes.
- Reproducible and invertible from the lossless mosaic + `placement.json` block +
  sidecar `<name>_pano_photocorr_blend.npz` alone. What is stored is what is applied.
- The blend is local to the overlaps: no large-scale brightness change, and the version-2
  tilt gauge stays.
- Pixels more than one grid cell from any overlap are exactly the gains-only values.
- Block `version: 3`; version-1/2 blocks still read.
- No new GUI controls; `--no-blend` (CLI only) writes the gains-only correction.
- Memory below the stitch's own peak (≈ 4–4.6 GB on these artworks). Extra time at most
  about two minutes per artwork.
- Branch `feature/photometric`. Commit messages carry no Claude/Anthropic attribution
  (no `Co-Authored-By`, no "Generated with" lines).
- The repo is on the iCloud-synced Desktop. Before any git operation that rewrites
  files, run:
  `find .git -type f -flags +dataless | while read f; do cat "$f" >/dev/null; done`.

## Review Focus

1. **Dead/NaN pixels or a band below `FLOOR` inside an overlap.** The blend maps stay
   finite, a dark band gets no offset, and NaN in the lossless mosaic stays NaN.
   Pinned in Task 3 (`test_blend_survives_nan_and_dark_bands`) and Task 4
   (`test_nan_pixels_stay_nan_with_blend`).
2. **Overlaps narrower than 2σ (Pedro has a 26 px one).** Offsets stay bounded by the
   disagreement and the seam stays continuous. Task 3
   (`test_narrow_overlap_stays_bounded_and_continuous`).
3. **Three tiles meeting at a corner.** All three agree after the blend. Task 3
   (`test_three_tiles_agree_where_they_all_overlap`).
4. **Re-runs:** a re-stitch, `--no-blend` after a blended run, or a missing or damaged
   sidecar. There is no stale sidecar afterwards, and a blended block without its maps
   makes the correction unusable (GUI toggle off, evaluate skips it). Task 4
   (`test_missing_maps_make_a_blended_correction_unusable`) and Task 5
   (`test_rerun_without_blend_removes_the_old_maps`).
5. **Rotated runs (`rotation_k ≠ 0`).** The blended mosaic is exactly the rotation of the
   unrotated one. Task 4 (`test_rotated_run_blend_matches_unrotated`).

## File Structure

- Create `src/photometric_blend.py`: pure-array blending.
  - Feather weights, robust smoothing, `blend_grids`.
  - `BlendMaps` (interpolation, sidecar I/O, summary).
- Create `tests/test_photometric_blend.py`.
- Modify `src/photometric_model.py`: scan-line term (`lines`, `line_interp`,
  `line_nodes`, serialisation, `gain_range`).
- Modify `src/photometric.py`:
  - line-term fit and keep rule;
  - `tile_values`, `compute_blend`, blended `write_corrected`;
  - sidecar housekeeping and the version-3 block;
  - `--no-blend`.
- Modify `src/eval_photometric.py`: `footprint(..., blend=None)`.
- Modify `src/evaluate.py`: load the maps for M8.
- Modify `src/eval_context.py`: pass the block to `corrected_problem`.
- Modify `orthostitch.spec`: `photometric_blend` in `hiddenimports`.
- Modify `tests/conftest.py`: `PATCH_TRUTH`, `FLICKER_TRUTH`, fixtures.
- Modify tests: `test_photometric_model.py`, `test_photometric_fit.py`,
  `test_photometric_apply.py`, `test_photometric_cli.py`, `test_eval_photometric.py`.
- Docs: `README.md`, a pointer in `docs/specs/2026-12-03-photometric-design.md`.
- Results (outside the repo): `Runs/<date>_photometric-blend/` and
  `Reports/<date>_photometric-blend.md`.

---

### Task 1: Scan-line term in the model

**Files:**
- Modify: `src/photometric_model.py`
- Test: `tests/test_photometric_model.py`

**Interfaces:**
- Consumes: the existing `PhotometricModel`, `gain_range`, `normalize_gauge`.
- Produces:
  - `LINE_FORMS = ("flat", "shape1")`.
  - `line_nodes(h: int, bin_lines: int) -> np.ndarray`: node rows
    `0, bin, 2·bin, …`, the last ≥ h−1.
  - `line_interp(y, n_nodes: int, bin_lines: int) -> tuple[np.ndarray, np.ndarray]`:
    `(i0, f)`, with `i0` in `[0, n_nodes−2]` and `f` in `[0, 1]`, piecewise linear.
  - New `PhotometricModel` fields, appended with defaults:
    - `lines: np.ndarray | None = None`: (n_tiles, n_nodes) log values;
    - `line_bin: int = 8`;
    - `line_form: str = "flat"`.
  - `PhotometricModel.line_log_gain(t, y) -> np.ndarray` (n,): zeros when `lines` is None.
  - `PhotometricModel.line_spectrum() -> np.ndarray` (n_bands,): ones (`"flat"`) or
    `shapes[0]` (`"shape1"`).
  - `log_gain(t, x, y)` adds `outer(line_log_gain(t, y), line_spectrum())`.
  - `to_dict()` adds `"line_gains": {"axis": "sensor_y", "bin_lines", "form",
    "profiles": {tile: [...]}}` only when `lines` is not None. `from_dict()` reads lines
    only when `"profiles"` is present.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_photometric_model.py`)

```python
from dataclasses import replace  # noqa: E402

from photometric_model import line_interp, line_nodes  # noqa: E402


def _with_lines(m, lines, form="flat"):
    return replace(m, lines=np.asarray(lines, float), line_bin=8, line_form=form)


def test_line_nodes_cover_the_sensor_rows():
    n = line_nodes(512, 8)
    assert n.size == 65 and n[0] == 0 and n[-1] >= 511 and np.all(np.diff(n) == 8)
    i0, f = line_interp([0.0, 13.0, 511.0], 65, 8)
    np.testing.assert_array_equal(i0, [0, 1, 63])
    np.testing.assert_allclose(f, [0.0, 0.625, 0.875])


def test_line_term_is_added_along_the_rows():
    m = _model([[1.0, .5, .2], [0.0, 1.0, -1.0]], [[.1, 0], [-.1, 0]], [[0, 0, 0], [0, 0, 0]])
    lines = np.zeros((2, 65))
    lines[1] = 0.01 * np.arange(65)                       # linear in y: interpolation is exact
    x, y = np.array([3.0, 400.0]), np.array([13.0, 500.0])
    want = 0.01 * y / 8
    flat = _with_lines(m, lines)
    np.testing.assert_allclose(flat.log_gain(1, x, y) - m.log_gain(1, x, y),
                               np.outer(want, np.ones(3)), atol=1e-12)
    np.testing.assert_allclose(flat.log_gain(0, x, y), m.log_gain(0, x, y), atol=1e-12)
    s1 = _with_lines(m, lines, "shape1")
    np.testing.assert_allclose(s1.log_gain(1, x, y) - m.log_gain(1, x, y),
                               np.outer(want, m.shapes[0]), atol=1e-12)


def test_line_gains_round_trip():
    m = _model([[1.0, .5], [0.0, 1.0]], [[.1, 0], [-.1, 0]], [[0, 0, 0], [0, 0, 0]])
    m = _with_lines(m, np.random.default_rng(4).normal(0, .02, (2, 65)), "shape1")
    d = json.loads(json.dumps(m.to_dict()))
    lg = d["line_gains"]
    assert lg["axis"] == "sensor_y" and lg["bin_lines"] == 8 and lg["form"] == "shape1"
    assert set(lg["profiles"]) == {"t0", "t1"}
    back = PhotometricModel.from_dict(d)
    np.testing.assert_array_equal(back.lines, m.lines)
    assert (back.line_bin, back.line_form) == (8, "shape1")


def test_block_without_line_profiles_reads_as_no_line_term():
    m = _model([[1.0, .5], [0.0, 1.0]], [[.1, 0], [-.1, 0]], [[0, 0, 0], [0, 0, 0]])
    d = m.to_dict()
    assert "line_gains" not in d
    assert PhotometricModel.from_dict(d).lines is None
    d["line_gains"] = {"kept": False}                   # a v3 block whose line term was dropped
    assert PhotometricModel.from_dict(d).lines is None


def test_gain_range_sees_a_single_flickering_line():
    m = _model([[1.0], [0.0]], [[0, 0], [0, 0]], [[0, 0, 0], [0, 0, 0]])
    lines = np.zeros((2, 65))
    lines[0, 4] = math.log(4.0)                         # row 32: between the 9 x 9 grid rows
    lo, hi = gain_range(_with_lines(m, lines), H, W)
    assert hi == pytest.approx(4.0, rel=1e-12)


def test_normalize_gauge_keeps_the_line_term():
    m = _model([[1.0, .5], [0.0, 1.0]], [[.1, 0], [-.1, 0]], [[0, 0, 0], [0, 0, 0]])
    g = normalize_gauge(_with_lines(m, np.zeros((2, 65))), H, W)
    assert g.lines is not None and (g.line_bin, g.line_form) == (8, "flat")
```

- [ ] **Step 2: Run them to verify they fail**

Run: `python3 -m pytest tests/test_photometric_model.py -q`
Expected: FAIL. `ImportError: cannot import name 'line_interp'`.

- [ ] **Step 3: Implement the scan-line term** in `src/photometric_model.py`:
  - `line_nodes`: `np.arange(int(np.ceil((h - 1) / bin_lines)) + 1) * bin_lines`.
  - `line_interp`: `pos = y / bin_lines`, `i0 = clip(floor(pos), 0, n−2)`,
    `f = clip(pos − i0, 0, 1)`.
  - `log_gain` adds the outer product when `lines` is not None.
  - `normalize_gauge` returns `dataclasses.replace(model, amplitudes=...)` so the line
    fields are carried over.
  - `gain_range` evaluates rows `linspace(0, h−1, n)` ∪ `min(node, h−1)` for every line
    node (when `lines` is set), at the same 9 columns.
  - Update the module docstring formula: `+ l_t(y) · sigma[b]`.

- [ ] **Step 4: Run the model tests**

Run: `python3 -m pytest tests/test_photometric_model.py -q`
Expected: PASS (all, including the existing ones).

- [ ] **Step 5: Commit**

```bash
git add src/photometric_model.py tests/test_photometric_model.py
git commit -m "feat(photometric): scan-line gain term in the model"
```

---

### Task 2: Fitting and keeping the scan-line term

**Files:**
- Modify: `src/photometric.py`
- Test: `tests/test_photometric_fit.py`

**Interfaces:**
- Consumes: Task 1 (`line_nodes`, `line_interp`, `LINE_FORMS`, the model's line fields),
  and the existing `fit`, `_log_ratio`, `_block_log_gains`, `mismatch`, `OUTLIER_FRAC`.
- Produces:
  - Constants: `LINE_BIN = 8`, `LINE_SMOOTH = 0.05`, `LINE_RIDGE = 1e-3`,
    `LINE_MIN_GAIN = 0.05`.
  - `fit_line_gains(samples, model, h, rows=None, floor=FLOOR, form="flat",
    bin_lines=None) -> np.ndarray` (n_tiles, n_nodes). Each tile's interpolated profile
    has exactly zero mean and zero slope over rows `0..h−1`.
  - `with_line_gains(model, lines, form, bin_lines=None) -> PhotometricModel`
    (`dataclasses.replace`).
  - `cross_validate(samples, h, w, tiles, wavelengths, use_field, floor=FLOOR,
    lines=None)`:
    - `lines` is None, `"flat"` or `"shape1"`;
    - with a form, each fold calls `fit_line_gains(samples, model, h, rows=train,
      floor=floor, form=lines)` after `fit(...)`, using the module-level name so tests
      can patch it.
  - `choose_line_term(cv_without: dict, cv_with: dict[str, dict]) -> str | None`. It
    returns the form with the lowest `["after"]["robust_sigma"]["all"]` if that is at
    least `LINE_MIN_GAIN` (relative) below `cv_without`'s; otherwise None.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_photometric_fit.py`;
  `_layout_samples`, `_seen_through`, `_camera_linear`, `GRID3`, `SHAPE`, `WL4`,
  `fit`, `cross_validate`, `mismatch` already exist there)

```python
# --- scan-line gains (version 3) ----------------------------------------------------
from photometric import LINE_MIN_GAIN, choose_line_term, fit_line_gains, with_line_gains  # noqa: E402
from photometric_model import line_interp  # noqa: E402

FLICKER_LAYOUT = [(0, 0), (350, 37), (0, 350), (350, 387)]
NAMES4 = [f"t{i}" for i in range(4)]


def _flicker(t, x, y):
    """Achromatic scan-line flicker on tiles 1 and 2 (sensor row y)."""
    t, y = np.asarray(t), np.asarray(y, float)
    amp = np.where(t == 1, 0.06, np.where(t == 2, 0.04, 0.0))
    return np.outer(amp * np.sin(2 * np.pi * y / 64 + t), np.ones(SHAPE.size))


def _profile(lines, t, y):
    i0, f = line_interp(y, lines.shape[1], 8)
    return (1 - f) * lines[t, i0] + f * lines[t, i0 + 1]


def test_line_gains_explain_scan_line_flicker():
    s = _seen_through(_layout_samples(FLICKER_LAYOUT), _flicker)
    model, _ = fit(s, 512, 512, NAMES4, WL4)
    before = mismatch(s, WL4, model)["robust_sigma"]["all"]
    lines = fit_line_gains(s, model, 512, form="flat")
    after = mismatch(s, WL4, with_line_gains(model, lines, "flat"))["robust_sigma"]["all"]
    assert before > 0.02 and after < 0.3 * before


def test_line_gains_have_zero_mean_and_slope_per_tile():
    s = _seen_through(_layout_samples(FLICKER_LAYOUT), _flicker)
    model, _ = fit(s, 512, 512, NAMES4, WL4)
    lines = fit_line_gains(s, model, 512, form="flat")
    y = np.arange(512.0)
    for t in range(4):
        p = _profile(lines, t, y)
        assert abs(p.mean()) < 1e-10 and abs(np.polyfit(y, p, 1)[0]) < 1e-12


def test_line_gains_stay_small_without_flicker():
    s = _seen_through(_layout_samples(GRID3), _camera_linear)
    model, _ = fit(s, 512, 512, [f"t{i}" for i in range(9)], WL4)
    assert np.abs(fit_line_gains(s, model, 512, form="flat")).max() < 0.005


def test_cross_validation_refits_the_line_gains_per_fold(monkeypatch):
    s = _seen_through(_layout_samples(FLICKER_LAYOUT), _flicker)
    seen, real = [], photometric.fit_line_gains
    monkeypatch.setattr(photometric, "fit_line_gains",
                        lambda *a, **kw: seen.append(np.asarray(kw["rows"])) or real(*a, **kw))
    with_l = cross_validate(s, 512, 512, NAMES4, WL4, True, lines="flat")
    without = cross_validate(s, 512, 512, NAMES4, WL4, True)
    assert len(seen) == 2 and not seen[0].all() and np.array_equal(seen[0], ~seen[1])
    assert with_l["after"]["robust_sigma"]["all"] < without["after"]["robust_sigma"]["all"]


def test_choose_line_term_keeps_only_clear_gains():
    cv = lambda a: {"after": {"robust_sigma": {"all": a}}}  # noqa: E731
    assert LINE_MIN_GAIN == 0.05
    assert choose_line_term(cv(0.100), {"flat": cv(0.096), "shape1": cv(0.094)}) == "shape1"
    assert choose_line_term(cv(0.100), {"flat": cv(0.097), "shape1": cv(0.0955)}) is None
```

- [ ] **Step 2: Run them to verify they fail**

Run: `python3 -m pytest tests/test_photometric_fit.py -q -k "line"`
Expected: FAIL. `ImportError: cannot import name 'LINE_MIN_GAIN'`.

- [ ] **Step 3: Implement `fit_line_gains`, `with_line_gains`, `choose_line_term`, and
  `cross_validate(..., lines=None)`** in `src/photometric.py`. The fit is a sparse least
  squares, solved through dense normal equations, of size n_tiles · n_nodes (≈ 1,200 on
  real data):

```text
R   = D - (Gi - Gj)                    # per block and band: what version 2 leaves (valid & rows)
sig = ones(bands) if form == "flat" else model.shapes[0]
r_k = sum_b W R sig / sum_b W sig^2    # one line signal per block; blocks with no valid band get no weight
row k of X: +(1-fi) at (ti, i0), +fi at (ti, i0+1), -(1-fj) at (tj, j0), -fj at (tj, j0+1)
            with (i0, fi) = line_interp(yi, N, bin), (j0, fj) = line_interp(yj, N, bin)
m = trace(X^T Q X) / (T N) + 1e-12
A = X^T Q X + LINE_SMOOTH m * blockdiag_t(D2^T D2)   # second differences along the nodes
            + LINE_RIDGE m * I
            + 1e3 m * sum_t (c_mean c_mean^T + c_slope c_slope^T) on tile t's block
    c_mean[n]  = mean over pixel rows y = 0..h-1 of the interpolation weight of node n
    c_slope[n] = sum_y (y - ybar) B(y, n) / sum_y (y - ybar)^2
solve A l = X^T Q r; one outlier round (zero the weight of the OUTLIER_FRAC largest |r - X l|), solve again
cleanup, per tile: fit p(y) = interpolated profile on y = 0..h-1 with alpha + beta (y - ybar);
                   subtract alpha + beta (y_n - ybar) from the node values (exact for linear functions)
```

- [ ] **Step 4: Run the fit tests**

Run: `python3 -m pytest tests/test_photometric_fit.py -q`
Expected: PASS (all, including the existing ones).

- [ ] **Step 5: Commit**

```bash
git add src/photometric.py tests/test_photometric_fit.py
git commit -m "feat(photometric): fit scan-line gains, cross-validated keep rule"
```

---

### Task 3: Blend core (`photometric_blend.py`)

**Files:**
- Create: `src/photometric_blend.py`
- Modify: `orthostitch.spec` (add `'photometric_blend'` to `hiddenimports`, next to
  `'photometric'`)
- Test: `tests/test_photometric_blend.py` (new)

**Interfaces:**
- Consumes: nothing from earlier tasks (pure arrays).
- Produces:
  - **Constants:** `BLEND_SIGMA = 8.0`, `EDGE_QUANTILE = 0.8`, `OUTLIER_K = 3.0`,
    `OUTLIER_FLOOR = 0.005`, `MIN_SUPPORT = 0.05`, `FALLBACK_SCALE = 4.0`.
  - `grid_for(sigma) -> int`: `max(2, int(sigma // 2))`.
  - `constants() -> dict`: the six constants above, by name.
  - `feather_weights(footprints, boxes, canvas_shape) -> list[np.ndarray]`.
    - Inputs: `footprints[t]` is a bool array over `boxes[t] = (y0, y1, x0, x1)`.
    - Weight: distance to the footprint edge (`cv2.distanceTransform` on the footprint
      padded by 1 px of zeros), normalised over all tiles covering each canvas pixel.
    - Output: float32, one array per tile on its box.
  - `robust_smooth(r, valid, guide, sigma) -> np.ndarray`.
    - Inputs: `r` (hb, wb, nb) log ratios; `valid` (hb, wb, nb) bool; `guide` (hb, wb)
      log brightness, NaN allowed.
    - Output: float64 (hb, wb, nb), finite everywhere.
  - `@dataclass BlendMaps`, with fields:
    - `grids: list[np.ndarray | None]`, each (ny, nx, nb) float32;
    - `origins: list[tuple[int, int]]` (box y0, x0);
    - `grid: int`;
    - `sigma: float`;
    - `n_bands: int`.

    Methods:
    - `log_offset(t, cy, cx) -> (n, n_bands) float64`: bilinear interpolation of tile t's
      grid at canvas pixels; zeros when the grid is None. Node (i, j) sits at canvas
      `(y0 + i·grid, x0 + j·grid)`; `i0` is clipped to `ny−2`.
    - `save(path)`: `np.savez_compressed` with keys `grid`, `sigma`, `n_bands`,
      `origins` (T, 2), `has` (T,) bool, and `g{t}` for each present grid.
    - `classmethod load(path) -> BlendMaps`: raises on a missing file or a missing key;
      `origins` come back as a list of `(int, int)`.
    - `summary() -> dict`: keys `tiles_blended`, `nodes_nonzero_fraction`,
      `abs_offset_median`, `abs_offset_p95`.
  - `blend_grids(values, footprints, boxes, canvas_shape, n_bands, floor, sigma=None)
    -> BlendMaps`.
    - `values(t, box)` returns tile t's gains-corrected values on the canvas box,
      (hb, wb, nb) float64, NaN outside its footprint.
    - `sigma=None` means the module's `BLEND_SIGMA`, read at call time.

- [ ] **Step 1: Write the failing tests** (new file `tests/test_photometric_blend.py`)

```python
import numpy as np
from scipy import ndimage as ndi

from photometric_blend import BlendMaps, blend_grids, feather_weights, grid_for, robust_smooth

CANVAS = (160, 300)
BOXES = [(0, 160, 0, 180), (0, 160, 120, 300)]       # overlap: columns 120-179
NB = 3
FLOOR = 0.004


def _scene(shape=CANVAS):
    y, x = np.mgrid[0:shape[0], 0:shape[1]].astype(float)
    base = 0.3 + 0.1 * np.sin(x / 40.0) * np.cos(y / 30.0)
    base[:, 150:] += 0.4                               # a sharp edge inside the overlap
    return base[..., None] * np.array([1.0, 0.9, 0.8])


def _diff(shape=CANVAS):
    """Smooth disagreement between the tiles (log), up to +-0.08."""
    y, x = np.mgrid[0:shape[0], 0:shape[1]].astype(float)
    return 0.08 * np.sin(y / 30.0) * np.cos(x / 40.0)


def _images(shape=CANVAS, shift=0):
    """Tile A sees the scene x exp(+d/2), tile B x exp(-d/2). shift: A's copy of the
    edge lands `shift` px later (a local misregistration)."""
    s, d = _scene(shape), _diff(shape)[..., None]
    a, b = s * np.exp(d / 2), s * np.exp(-d / 2)
    if shift:
        a = a.copy()
        a[:, 150:150 + shift] = a[:, 149:150]
    return [a, b]


def _values(images, boxes):
    def values(t, box):
        y0, y1, x0, x1 = box
        out = images[t][y0:y1, x0:x1].astype(float).copy()
        by0, by1, bx0, bx1 = boxes[t]
        yy, xx = np.mgrid[y0:y1, x0:x1]
        out[~((yy >= by0) & (yy < by1) & (xx >= bx0) & (xx < bx1))] = np.nan
        return out
    return values


def _footprints(boxes):
    return [np.ones((b[1] - b[0], b[3] - b[2]), bool) for b in boxes]


def _blend(images, boxes=BOXES, canvas=CANVAS, sigma=8.0):
    return blend_grids(_values(images, boxes), _footprints(boxes), boxes, canvas, NB, FLOOR,
                       sigma=sigma)


def _adjusted(maps, images, t, ys, xs):
    """Tile t's log values after its blend map, at canvas pixels (ys, xs)."""
    return np.log(images[t][ys, xs]) - maps.log_offset(t, ys, xs)


def _cols(y0, y1, x0, x1):
    ys, xs = np.mgrid[y0:y1, x0:x1]
    return ys.ravel(), xs.ravel()


def test_grid_spacing_follows_sigma():
    assert [grid_for(s) for s in (3.0, 4.0, 8.0, 16.0)] == [2, 2, 4, 8]


def test_feather_weights_sum_to_one_and_fade_across_the_overlap():
    a, b = feather_weights(_footprints(BOXES), BOXES, CANVAS)
    np.testing.assert_allclose(a[:, :120], 1.0)
    np.testing.assert_allclose(b[:, 60:], 1.0)
    np.testing.assert_allclose(a[:, 120:180] + b[:, :60], 1.0, atol=1e-6)
    row = a[80, 120:180]
    assert np.all(np.diff(row) <= 1e-6) and row[0] > 0.9 and row[-1] < 0.1


def test_robust_smoothing_ignores_a_misaligned_edge():
    a, b = _images(shift=2)
    va, vb = a[:, 120:180], b[:, 120:180]
    r = np.log(va) - np.log(vb)
    guide = np.log((va + vb).mean(axis=2) / 2)
    smooth = robust_smooth(r, np.ones(r.shape, bool), guide, 8.0)
    truth = np.repeat(_diff()[:, 120:180, None], NB, axis=2)
    inner = (slice(16, -16), slice(16, -16))
    assert np.abs(smooth - truth)[inner].max() < 0.01
    plain = ndi.gaussian_filter(r, (8, 8, 0), mode="nearest")
    assert np.abs(plain - truth)[inner].max() > 0.05      # a plain blend would leave a halo


def test_blend_makes_the_seam_continuous():
    images = _images()
    maps = _blend(images)
    ys, xs = _cols(16, 144, 140, 161)                      # around the middle of the overlap
    gap = _adjusted(maps, images, 0, ys, xs) - _adjusted(maps, images, 1, ys, xs)
    raw = np.log(images[0][ys, xs]) - np.log(images[1][ys, xs])
    assert np.abs(raw).max() > 0.05 and np.abs(gap).max() < 0.01


def test_blend_is_zero_away_from_the_overlap():
    maps = _blend(_images())
    g = maps.grid
    ys, xs = _cols(0, 160, 0, 120 - g)
    assert np.all(maps.log_offset(0, ys, xs) == 0.0)
    ys, xs = _cols(0, 160, 180 + g, 300)
    assert np.all(maps.log_offset(1, ys, xs) == 0.0)


def test_blend_moves_each_tile_at_most_its_disagreement():
    maps = _blend(_images())
    ys, xs = _cols(0, 160, 120, 180)
    d = np.abs(_diff()[ys, xs])[:, None]
    for t in (0, 1):
        assert np.all(np.abs(maps.log_offset(t, ys, xs)) <= d + 0.02)


def test_three_tiles_agree_where_they_all_overlap():
    canvas = (260, 300)
    boxes = [(0, 170, 0, 180), (0, 170, 120, 300), (90, 260, 60, 240)]
    _, x = np.mgrid[0:260, 0:300].astype(float)
    logs = [_diff(canvas) / 2, -_diff(canvas) / 2, 0.05 * np.sin(x / 50.0)]
    images = [_scene(canvas) * np.exp(lg)[..., None] for lg in logs]
    maps = _blend(images, boxes, canvas)
    ys, xs = _cols(106, 154, 136, 164)
    adj = [_adjusted(maps, images, t, ys, xs) for t in range(3)]
    for i in range(3):
        for j in range(i + 1, 3):
            assert np.abs(adj[i] - adj[j]).max() < 0.02


def test_blend_maps_round_trip(tmp_path):
    maps = _blend(_images())
    maps.save(tmp_path / "b.npz")
    back = BlendMaps.load(tmp_path / "b.npz")
    assert (back.grid, back.sigma, back.n_bands, back.origins) == \
        (maps.grid, maps.sigma, maps.n_bands, maps.origins)
    ys, xs = _cols(0, 160, 100, 200)
    for t in (0, 1):
        np.testing.assert_array_equal(back.log_offset(t, ys, xs), maps.log_offset(t, ys, xs))
    s = maps.summary()
    assert s["tiles_blended"] == 2 and 0 < s["nodes_nonzero_fraction"] < 1
    assert 0 < s["abs_offset_median"] <= s["abs_offset_p95"] < 0.1


def test_log_offset_is_bilinear_in_the_stored_grid():
    g = np.arange(9, dtype=np.float32).reshape(3, 3, 1)
    maps = BlendMaps(grids=[g], origins=[(10, 20)], grid=4, sigma=8.0, n_bands=1)
    got = maps.log_offset(0, np.array([10, 12, 14]), np.array([20, 22, 24]))[:, 0]
    np.testing.assert_allclose(got, [0.0, 2.0, 4.0])        # node, mid-cell mean, node
    empty = BlendMaps(grids=[None], origins=[(0, 0)], grid=4, sigma=8.0, n_bands=2)
    assert np.all(empty.log_offset(0, np.array([1]), np.array([1])) == 0.0)


def test_blend_survives_nan_and_dark_bands():
    a, b = (im.copy() for im in _images())
    a[60:70, 140:160, :] = np.nan                            # dead pixels inside the overlap
    a[..., 2] *= 1e-3
    b[..., 2] *= 1e-3                                        # a band below the floor everywhere
    maps = _blend([a, b])
    assert all(g is not None and np.all(np.isfinite(g)) for g in maps.grids)
    ys, xs = _cols(0, 160, 120, 180)
    assert np.all(maps.log_offset(0, ys, xs)[:, 2] == 0.0)


def test_narrow_overlap_stays_bounded_and_continuous():
    boxes = [(0, 160, 0, 166), (0, 160, 150, 300)]         # 16 px wide (Pedro has 26 px)
    images = _images()
    maps = _blend(images, boxes)
    ys, xs = _cols(16, 144, 150, 166)
    for t in (0, 1):
        assert np.abs(maps.log_offset(t, ys, xs)).max() <= np.abs(_diff()).max() + 0.02
    ys, xs = _cols(16, 144, 157, 159)
    gap = _adjusted(maps, images, 0, ys, xs) - _adjusted(maps, images, 1, ys, xs)
    assert np.abs(gap).max() < 0.02


def test_tile_without_overlap_gets_no_map():
    canvas = (160, 400)
    boxes = BOXES + [(0, 160, 320, 400)]
    maps = _blend(_images(canvas) + [_scene(canvas)], boxes, canvas)
    assert maps.grids[2] is None
    assert np.all(maps.log_offset(2, np.array([50]), np.array([350])) == 0.0)
```

- [ ] **Step 2: Run them to verify they fail**

Run: `python3 -m pytest tests/test_photometric_blend.py -q`
Expected: FAIL. `ModuleNotFoundError: No module named 'photometric_blend'`.

- [ ] **Step 3: Implement `src/photometric_blend.py`.** Two algorithms are not fixed by
  the signatures, so here they are.

`robust_smooth(r, valid, guide, sigma)`: normalised convolution, edge-aware and robust.

```text
r = where(valid, r, 0)
grad = hypot(*np.gradient(guide)); ok = valid.any(axis=2) & isfinite(grad)
edge = ok & (grad > quantile(grad[ok], EDGE_QUANTILE))            # misregistration lives at edges
m = valid & ~edge[..., None]                                       # float weights
G(a, s) = scipy.ndimage.gaussian_filter(a, (s, s, 0), mode="constant")
S = G(m r, sigma) / max(G(m, sigma), 1e-12)
per band b: s_b = max(1.4826 * median(|r - S| over m_b), OUTLIER_FLOOR);
            m_b &= |r - S| <= OUTLIER_K * s_b                      # second round
S, den = G(m r, sigma) / G(m, sigma), G(m, sigma)
where den < MIN_SUPPORT: use the same at sigma * FALLBACK_SCALE; where that support is also < MIN_SUPPORT: 0
```

`blend_grids(...)`: one smooth difference per overlapping pair, sampled at both tiles' grid
nodes.

```text
sigma = BLEND_SIGMA if None; grid = grid_for(sigma); W = feather_weights(footprints, boxes, canvas_shape)
grid shape of tile t: ((y1-y0-1)//grid + 2, (x1-x0-1)//grid + 2) nodes, accumulators of zeros
for t < u with intersecting boxes B = (y0, y1, x0, x1) and footprints both true somewhere in B:
    vt, vu = values(t, B), values(u, B)
    valid = isfinite(vt) & isfinite(vu) & (vt > floor) & (vu > floor)
    r = log vt - log vu on valid (0 elsewhere); guide = log(nanmean((vt + vu) / 2, axis=2))
    S = robust_smooth(r, valid, guide, sigma)
    for (a, b, sign) in ((t, u, +1), (u, t, -1)):
        nodes of a whose canvas position lies inside B:
            acc_a[node] += sign * W_b(node position) * S[node position - B origin]   # W_b = 0 outside b's box
grids[t] = acc_t as float32 if tile t was in any pair, else None
```

- [ ] **Step 4: Run the blend tests and the build-spec test**

Run: `python3 -m pytest tests/test_photometric_blend.py tests/test_build_spec.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/photometric_blend.py tests/test_photometric_blend.py orthostitch.spec
git commit -m "feat(photometric): robust two-band blend maps of the overlaps"
```

---

### Task 4: Applying the blend to a run

**Files:**
- Modify: `src/photometric.py`, `src/eval_photometric.py`, `src/eval_context.py`
- Modify: `tests/conftest.py` (patchy fixture)
- Test: `tests/test_photometric_apply.py`, `tests/test_photometric_cli.py` (one
  existing test adapted)

**Interfaces:**
- Consumes: Task 3 (`blend_grids`, `BlendMaps`, `BLEND_SIGMA`); the existing
  `ctx.tile_maps`, `ctx.label`, `ctx.loader.cube(t)`.
- Produces (in `photometric.py`):
  - `DESCRIPTION` (version-3 wording, still starting
    `PHOTOMETRICALLY CORRECTED (not lossless).`) and `DESCRIPTION_BLENDED`. The latter
    starts `PHOTOMETRICALLY CORRECTED AND BLENDED (not lossless).` and names
    `{name}_pano_photocorr_blend.npz`.
  - `correct_pixels(model, values, t, x, y, offset=None)`: subtracts the extra log
    `offset` (n, bands) when given.
  - `tile_values(ctx, model, t, box) -> np.ndarray` (hb, wb, nb) float64: tile t's
    gains-corrected values at exactly the stitch's rounded source pixels (`tile_maps`),
    NaN outside its footprint.
  - `compute_blend(ctx, model, sigma=None) -> BlendMaps`. It calls `blend_grids` with
    footprints = in-bounds masks of `tile_maps`, boxes = `tile_maps[t][:4]`,
    `canvas_shape = ctx.label.shape`, and `floor = FLOOR * reflectance_scale`.
  - `corrected_paths(out_dir, name)` gains `"blend": <name>_pano_photocorr_blend.npz`.
  - `write_corrected(ctx, model, blend=None) -> dict`:
    - applies `blend.log_offset(t, canvas y, canvas x)` to every owned pixel;
    - writes the sidecar and uses `DESCRIPTION_BLENDED` when blended;
    - deletes a stale sidecar when not blended;
    - returns `{"mosaic", "preview"}` plus `"blend": <file name>` only when blended.
  - `remove_corrected` also removes the sidecar (it iterates `corrected_paths`).
  - `blend_record(blend, files, error=None) -> dict`: `{"applied", "method":
    "robust two-band", "sigma_px", "grid_px", "file", "summary", "error"}`.
  - `load_blend(out_dir, name, block) -> BlendMaps | None`: None unless
    `block["blend"]["applied"]`; raises if the sidecar is missing or damaged.
  - `corrected_problem(out_dir, name, block=None)`: also reports
    `"<name>_pano_photocorr_blend.npz is missing or unreadable"` when the block says
    blended and `load_blend` fails.
- `valid_corrected_preview` and `RunContext.photometric_block` pass the block to
  `corrected_problem`.
- `eval_photometric.footprint(ctx, model, blend=None)`: the rebuild includes the blend
  maps.

- [ ] **Step 1: Add the patchy fixture to `tests/conftest.py`**
  - `PATCH_TRUTH = {"sigma_px": 40.0, "std": 0.12, "tilts": [0.5, -0.5, 0.3, -0.3],
    "seed": 7}`.
  - `_patch_log_gain(p, t)` returns (TILE_H, TILE_W, 6):
    - `f = gaussian_filter(default_rng(seed + t).normal(size=(TILE_H, TILE_W)),
      sigma_px)`, rescaled to standard deviation `std`;
    - multiplied by `1 + tilts[t] * (band − 2.5) / 2.5`.
  - `write_hsi_fixture(root, gains=None, photometric=None, patches=None)`: multiplies
    each tile by `exp(_patch_log_gain(patches, t))` after the photometric truth.
  - Session fixture `stitched_patchy_hsi_run`: PHOTO_TRUTH + PATCH_TRUTH, stitched
    without correction, prefix `HSI`.

- [ ] **Step 2: Write the failing tests** (append to `tests/test_photometric_apply.py`;
  add `from scipy import ndimage as ndi` to its imports)

```python
# --- blending (version 3) -------------------------------------------------------------
from eval_spectra import seam_visibility  # noqa: E402
from photometric import compute_blend, load_blend, tile_values  # noqa: E402


@pytest.fixture(scope="module")
def patchy(stitched_patchy_hsi_run):
    """(gains model, blend maps) of the patchy fixture."""
    ctx = load_run(stitched_patchy_hsi_run)
    m, _ = photometric.fit(photometric.sample_overlaps(ctx), TILE_H, TILE_W,
                           list(ctx.loader.names), ctx.loader.wavelengths)
    return m, compute_blend(ctx, m)


def _both(tmp_path, run, model, blend):
    """Contexts of two copies of `run`, corrected without and with the blend."""
    a, b = _copy(run, tmp_path, "gains"), _copy(run, tmp_path, "blend")
    write_corrected(load_run(a), model)
    write_corrected(load_run(b), model, blend)
    return load_run(a), load_run(b)


def _sam(a, b):
    c = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def test_tile_values_are_the_gains_corrected_source_pixels(tmp_path, stitched_patchy_hsi_run,
                                                           patchy):
    model, _ = patchy
    ctx = load_run(_copy(stitched_patchy_hsi_run, tmp_path))
    write_corrected(ctx, model)
    corr = ctx.pano_photocorr()
    for t, (by0, by1, bx0, bx1, _, _) in enumerate(ctx.tile_maps):
        v = tile_values(ctx, model, t, (by0, by1, bx0, bx1))
        ys, xs = np.nonzero(ctx.label[by0:by1, bx0:bx1] == t)
        np.testing.assert_array_equal(v[ys, xs].astype(np.float32),
                                      np.asarray(corr[ys + by0, :, xs + bx0]))


def test_blend_removes_the_seams(tmp_path, stitched_patchy_hsi_run, stitched_hsi_run, patchy):
    gains, blended = _both(tmp_path, stitched_patchy_hsi_run, *patchy)
    m_gain = seam_visibility(gains, pano=gains.pano_photocorr())["median_ratio"]
    m_blend = seam_visibility(blended, pano=blended.pano_photocorr())["median_ratio"]
    m_clean = seam_visibility(load_run(stitched_hsi_run))["median_ratio"]
    assert m_gain >= m_clean + 0.3                           # the patches leave visible seams
    assert m_blend <= max(1.15 * m_clean, m_clean + 0.1)     # ... which the blend removes


def test_blend_leaves_single_tile_pixels_exact(tmp_path, stitched_patchy_hsi_run, patchy):
    gains, blended = _both(tmp_path, stitched_patchy_hsi_run, *patchy)
    g = patchy[1].grid
    a, b = np.asarray(gains.pano_photocorr()), np.asarray(blended.pano_photocorr())
    for t in range(len(gains.tile_maps)):
        others = np.zeros(gains.label.shape, bool)
        for u, (cy0, cy1, cx0, cx1, jx, jy) in enumerate(gains.tile_maps):
            if u != t:
                others[cy0:cy1, cx0:cx1] |= (jx >= 0) & (jx < TILE_W) & (jy >= 0) & (jy < TILE_H)
        far = ~ndi.binary_dilation(others, structure=np.ones((3, 3), bool), iterations=g + 1)
        ys, xs = np.nonzero((gains.label == t) & far)
        assert ys.size > 0
        np.testing.assert_array_equal(b[ys, :, xs], a[ys, :, xs])


def test_blend_keeps_spectral_shape_within_the_tiles_disagreement(tmp_path,
                                                                   stitched_patchy_hsi_run, patchy):
    """In blend zones a pixel turns at most as far as the tiles there disagree (+0.5 deg).
    Both tiles carry the same scene noise here, so their per-pixel spectra differ only by
    the smooth patches: no low-pass is needed to get the tiles' smooth spectra."""
    model, blend = patchy
    gains, blended = _both(tmp_path, stitched_patchy_hsi_run, model, blend)
    a, b = gains.pano_photocorr(), blended.pano_photocorr()
    vals = [tile_values(gains, model, t, tuple(m[:4])) for t, m in enumerate(gains.tile_maps)]
    ok = total = 0
    for t, (by0, by1, bx0, bx1, _, _) in enumerate(gains.tile_maps):
        ys, xs = np.nonzero(gains.label[by0:by1, bx0:bx1] == t)
        zone = np.abs(blend.log_offset(t, ys + by0, xs + bx0)).max(axis=1) > 0
        ys, xs = ys[zone], xs[zone]
        cy, cx = ys + by0, xs + bx0
        turn = _sam(np.asarray(a[cy, :, cx], float), np.asarray(b[cy, :, cx], float))
        worst = np.zeros(cy.size)
        for u, (uy0, uy1, ux0, ux1, _, _) in enumerate(gains.tile_maps):
            if u == t:
                continue
            inb = (cy >= uy0) & (cy < uy1) & (cx >= ux0) & (cx < ux1)
            vu = np.full((cy.size, vals[u].shape[2]), np.nan)
            vu[inb] = vals[u][cy[inb] - uy0, cx[inb] - ux0]
            worst = np.fmax(worst, np.nan_to_num(_sam(vals[t][ys, xs], vu)))
        ok += int((turn <= worst + 0.5).sum())
        total += cy.size
    assert total > 0 and ok >= 0.99 * total


def test_blended_file_is_labelled_and_keeps_its_maps(tmp_path, stitched_patchy_hsi_run, patchy):
    model, blend = patchy
    run = _copy(stitched_patchy_hsi_run, tmp_path)
    files = write_corrected(load_run(run), model, blend)
    paths = corrected_paths(run, "HSI")
    assert files == {"mosaic": "HSI_pano_photocorr.bil", "preview": "HSI_pano_photocorr_rgb.png",
                     "blend": "HSI_pano_photocorr_blend.npz"}
    hdr = envi_io.read_hdr(paths["header"])
    assert hdr["description"][0].startswith("PHOTOMETRICALLY CORRECTED AND BLENDED (not lossless)")
    back = load_blend(run, "HSI", {"blend": {"applied": True}})
    ys, xs = (a.ravel() for a in np.mgrid[0:50, 0:50])
    np.testing.assert_array_equal(back.log_offset(0, ys, xs), blend.log_offset(0, ys, xs))
    write_corrected(load_run(run), model)                    # re-written without the blend
    assert not paths["blend"].exists()
    assert load_blend(run, "HSI", {"blend": {"applied": False}}) is None


def test_footprint_reproduces_and_inverts_the_blend(tmp_path, stitched_patchy_hsi_run, patchy):
    from eval_photometric import footprint
    model, blend = patchy
    ctx = load_run(_copy(stitched_patchy_hsi_run, tmp_path))
    write_corrected(ctx, model, blend)
    fp = footprint(ctx, model, blend)
    assert fp["violations"] == 0 and fp["pixels_checked"] > 0
    assert footprint(ctx, model)["violations"] > 0           # ignoring the maps is caught
    lossless, corr = np.asarray(ctx.pano()), np.asarray(ctx.pano_photocorr())
    by0, by1, bx0, bx1, ix, iy = ctx.tile_maps[1]
    ys, xs = np.nonzero(ctx.label[by0:by1, bx0:bx1] == 1)
    undo = corr[ys + by0, :, xs + bx0] * np.exp(model.log_gain(1, ix[ys, xs], iy[ys, xs])
                                                  + blend.log_offset(1, ys + by0, xs + bx0))
    np.testing.assert_allclose(undo, lossless[ys + by0, :, xs + bx0], rtol=1e-6)


def test_missing_maps_make_a_blended_correction_unusable(tmp_path, corrected_photo_hsi_run):
    run = _copy(corrected_photo_hsi_run, tmp_path)
    corrected_paths(run, "HSI")["blend"].unlink(missing_ok=True)
    rep = json.loads((run / "placement.json").read_text())
    rep["photometric"]["blend"] = {"applied": True, "file": "HSI_pano_photocorr_blend.npz"}
    (run / "placement.json").write_text(json.dumps(rep))
    assert "HSI_pano_photocorr_blend.npz" in photometric.corrected_problem(run, "HSI",
                                                                           rep["photometric"])
    assert photometric.valid_corrected_preview(run, "HSI") is None
    assert load_run(run).photometric_block() is None


def test_rotated_run_blend_matches_unrotated(tmp_path, stitched_patchy_hsi_run, patchy):
    model, _ = patchy
    flat = _copy(stitched_patchy_hsi_run, tmp_path, "flat")
    rot = _copy(stitched_patchy_hsi_run, tmp_path, "rot")
    _rotate_run(rot)
    for run in (flat, rot):
        ctx = load_run(run)
        write_corrected(ctx, model, compute_blend(ctx, model))
    a = np.asarray(envi_io.open_bil(corrected_paths(flat, "HSI")["mosaic"]))
    b = np.asarray(envi_io.open_bil(corrected_paths(rot, "HSI")["mosaic"]))
    np.testing.assert_array_equal(b, np.rot90(a, 1, axes=(0, 2)))


def test_nan_pixels_stay_nan_with_blend(tmp_path, stitched_patchy_hsi_run, patchy):
    model, blend = patchy
    run = _copy(stitched_patchy_hsi_run, tmp_path)
    lab = load_run(run).label                                # rotation_k is 0 here
    ys, xs = np.nonzero((lab[:, :-1] >= 0) & (lab[:, 1:] >= 0) & (lab[:, :-1] != lab[:, 1:]))
    y, x = int(ys[len(ys) // 2]), int(xs[len(xs) // 2])     # a seam pixel: inside an overlap
    hdr = envi_io.read_hdr(str(run / "HSI_pano.bil") + ".hdr")
    mm = np.memmap(run / "HSI_pano.bil", dtype=np.float32, mode="r+",
                   shape=(int(hdr["lines"]), int(hdr["bands"]), int(hdr["samples"])))
    mm[y, 0, x] = np.nan
    mm.flush()
    del mm
    write_corrected(load_run(run), model, blend)
    out = np.asarray(envi_io.open_bil(corrected_paths(run, "HSI")["mosaic"]))
    assert np.isnan(out[y, 0, x]) and np.all(np.isfinite(out[y, 1:, x]))
    assert np.isnan(out).sum() == 1
```

- [ ] **Step 3: Run them to verify they fail**

Run: `python3 -m pytest tests/test_photometric_apply.py -q -k "blend or tile_values or patchy"`
Expected: FAIL. `ImportError: cannot import name 'compute_blend'`.

- [ ] **Step 4: Implement the interfaces above.** Two existing tests change because
  `corrected_paths` now has a fourth path:
  - In `test_photometric_apply.py::test_write_corrected_files`, check that `mosaic`,
    `header` and `preview` exist and that `blend` does not.
  - In `test_photometric_cli.py::test_remove_corrected`, compare `removed` with
    `[p for p in paths.values() if p.exists()]` taken before removal, and assert at least
    3 of them.

- [ ] **Step 5: Run the apply, CLI and evaluate tests**

Run: `python3 -m pytest tests/test_photometric_apply.py tests/test_photometric_cli.py tests/test_eval_photometric.py -q`
Expected: PASS.
- If `test_blend_removes_the_seams` fails on its *first* assertion, the fixture's
  patches are too weak to show a seam. Raise `PATCH_TRUTH["std"]` to 0.2 and record the
  change.
- Any other failure is a code bug: debug it.

- [ ] **Step 6: Commit**

```bash
git add src/photometric.py src/eval_photometric.py src/eval_context.py tests/conftest.py \
        tests/test_photometric_apply.py tests/test_photometric_cli.py
git commit -m "feat(photometric): apply blend maps, sidecar file, exact rebuild in M8"
```

---

### Task 5: The command (version-3 block, `--no-blend`, evaluate)

**Files:**
- Modify: `src/photometric.py` (`run`, `main`, constants, block strings), `src/evaluate.py`
- Modify: `tests/conftest.py` (flicker fixture)
- Test: `tests/test_photometric_cli.py`, `tests/test_eval_photometric.py`

**Interfaces:**
- Consumes:
  - Task 2: `fit_line_gains`, `with_line_gains`, `cross_validate(..., lines=)`,
    `choose_line_term`, `LINE_*`.
  - Task 3: `photometric_blend.constants()`.
  - Task 4: `compute_blend`, `write_corrected(..., blend)`, `blend_record`,
    `load_blend`.
- Produces:
  - `run(out_dir, tiles_dir=None, ortho_path=None, status=None, blend=True)`.
  - CLI flag `--no-blend`.
  - Module strings: `MODEL_VERSION = 3`,
    `MODEL_NAME = "camera-field (linear + quadric) + tile-gain + scan-line gains, 2 spectral shapes"`.
  - `FORMULA = "corrected = captured * exp(-(sum_k (a[t][k] + c[k]·[u, v, u², uv, v²]) * s[k][band] + l[t](y) * sigma[band]) - o[t](p)[band])"`.
  - `GAUGE`: the version-2 text plus `"; scan-line profiles have zero mean and zero slope per tile"`.
  - Block keys added:
    - `"line_gains"`: the model's profile record when kept, plus `"kept"`, `"form"`,
      `"bin_lines"`, `"heldout_all_without"`, `"heldout_all_with": {form: value}`;
    - `"blend"`: from `blend_record`.
  - `_constants()` adds `LINE_BIN`, `LINE_SMOOTH`, `LINE_RIDGE`, `LINE_MIN_GAIN` and
    `photometric_blend.constants()`.

`run()` order, after the version-2 fit, the plausibility checks, the held-out check and
the benefit guard (unchanged):

1. `step("fitting scan-line gains")`. Cross-validate with each form in `LINE_FORMS`;
   `form = choose_line_term(cv, cv_lines)`.
2. If a form was chosen, refit the profiles on all blocks and attach them. If the model
   is then not `plausible`, drop them with the warning
   `"scan-line gains gave implausible gains; not used"`. Otherwise `cv = cv_lines[form]`.
3. If `blend`: `step("blending the overlaps")`, then `compute_blend(ctx, model)`. On any
   exception, warn
   `"blending failed (<Type>: <message>); wrote the gains-only correction"` and record
   the error.
4. `step("writing the corrected mosaic")` → `write_corrected(ctx, model, maps)`, then
   write the block.
5. Print one line for the line term:
   - kept: `"  scan-line gains: used (<form>), held-out <a>% -> <b>%"`;
   - dropped: `"  scan-line gains: not used (held-out <a>% -> <b>% at best)"`.

   And one for the blend: `"  blended the overlaps (sigma <s> px)"`.

`evaluate._photometric_metrics` passes `photometric.load_blend(ctx.out_dir, ctx.name, block)`
to `footprint`, inside its existing `try`.

- [ ] **Step 1: Add the flicker fixture to `tests/conftest.py`**
  - `FLICKER_TRUTH = {"tile": 1, "amplitude": 0.06, "period_lines": 64}`.
  - `write_hsi_fixture(..., flicker=None)` multiplies tile `flicker["tile"]` by
    `exp(amplitude * sin(2π · row / period_lines))` over its rows.
  - Session fixture `stitched_flicker_hsi_run`: PHOTO_TRUTH + FLICKER_TRUTH, prefix `HSI`.

- [ ] **Step 2: Write the failing tests.** In `tests/test_photometric_cli.py`, update the
  existing expectations:
  - `BLOCK_KEYS` gains `"line_gains"` and `"blend"`.
  - In `test_cli_corrects_run`:
    - `files` gains `"blend": "HSI_pano_photocorr_blend.npz"`;
    - add `assert block["version"] == 3 and block["blend"]["applied"] is True`;
    - add `assert block["line_gains"]["kept"] is False`;
    - add `assert c["BLEND_SIGMA"] == 8.0 and c["LINE_BIN"] == 8`.
  - In `test_stitch_reports_correction_and_evaluation_as_stages`, the step tuple becomes
    `("sampling", "fitting", "cross-validating", "scan-line", "blending", "writing")`.

  In `tests/test_eval_photometric.py::test_footprint_detects_tamper`, pass
  `photometric.load_blend(run, "HSI", ctx.report["photometric"])` as the third argument
  in both `footprint` calls, and import `photometric`.

  Then append:

```python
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


def test_scan_line_flicker_is_corrected_and_kept(tmp_path, stitched_flicker_hsi_run):
    block = photometric.run(_copy(stitched_flicker_hsi_run, tmp_path))
    lg = block["line_gains"]
    assert lg["kept"] is True and lg["form"] == "flat"
    assert lg["heldout_all_with"]["flat"] < (1 - photometric.LINE_MIN_GAIN) * lg["heldout_all_without"]
    model = PhotometricModel.from_dict(block)
    y_all = np.arange(TILE_H, dtype=float)
    truth = FLICKER_TRUTH["amplitude"] * np.sin(2 * np.pi * y_all / FLICKER_TRUTH["period_lines"])
    truth -= np.polyval(np.polyfit(y_all, truth, 1), y_all)    # the gauge: no mean, no slope
    y = y_all[8:-8]
    got = model.line_log_gain(1, y) - model.line_log_gain(0, y)  # tiles 0 and 1 share rows
    assert np.abs(got - truth[8:-8]).max() < 0.015


def test_line_term_is_dropped_without_flicker(tmp_path, stitched_photo_hsi_run):
    run = _copy(stitched_photo_hsi_run, tmp_path)
    lg = photometric.run(run)["line_gains"]
    assert lg["kept"] is False and "profiles" not in lg
    assert PhotometricModel.from_dict(_report(run)["photometric"]).lines is None


def test_implausible_line_gains_are_dropped(tmp_path, stitched_flicker_hsi_run, monkeypatch):
    run = _copy(stitched_flicker_hsi_run, tmp_path)
    real = photometric.plausible
    monkeypatch.setattr(photometric, "plausible",
                        lambda m, h, w: m.lines is None and real(m, h, w))
    block = photometric.run(run)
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
```

- [ ] **Step 3: Run them to verify they fail**

Run: `python3 -m pytest tests/test_photometric_cli.py tests/test_eval_photometric.py -q`
Expected: FAIL. For example, `test_cli_corrects_run` reports the block keys mismatch, and
`--no-blend` is an unrecognized argument.

- [ ] **Step 4: Implement `run`/`main`/strings/constants and the evaluate glue** as
  specified above.

- [ ] **Step 5: Run the whole suite**

Run: `python3 -m pytest -q -p no:cacheprovider`
Expected: PASS. All tests, including the GUI tests: the corrected view of
`corrected_photo_hsi_run` is now blended and still valid.

- [ ] **Step 6: Commit**

```bash
git add src/photometric.py src/evaluate.py tests/conftest.py tests/test_photometric_cli.py \
        tests/test_eval_photometric.py
git commit -m "feat(photometric): version 3 command: scan-line gains, blending, --no-blend"
```

---

### Task 6: Real artworks, chosen constants, docs and report

**Files:**
- Outside the repo:
  - `Runs/<date>_photometric-blend/` (copies, `measure_blend.py`, results);
  - `Reports/<date>_photometric-blend.md` (+ `.csv`, `.tex`, `figures/<date>/`);
  - a row in `Reports/README.md`.
- Repo: `README.md` (photometric section); `docs/specs/2026-12-03-photometric-design.md`
  (one pointer line under the title); `src/photometric_blend.py` only if the measured σ
  differs from 8.

**Interfaces:**
- Consumes: everything above. No new code interfaces.

- [ ] **Step 1: Prepare copies.** For each artwork in `PedroJose`, `Inmaculada` and
  `RamonCroke`, make four copies of `Runs/2026-12-06_photometric-tilt/<a>/`, leaving out
  `*_photocorr*` and keeping `evaluation/landmarks.json`:
  - `<a>_gains`;
  - `<a>_s4`, `<a>_s8`, `<a>_s16`.

- [ ] **Step 2: Run the variants under `/usr/bin/time -l`** and record the wall time and
  "maximum resident set size":
  - `python3 src/photometric.py --run <a>_gains --no-blend`;
  - for σ ∈ {4, 8, 16}: a two-line driver that sets
    `photometric_blend.BLEND_SIGMA = σ` and calls `photometric.main(["--run", dir])`.

  Then run `python3 src/evaluate.py --run <dir>` on all 12.
  Expected:
  - M1, M2 and M4 identical to the 2 Dec baseline, and M8 `violations == 0` on every
    variant;
  - Croke's block has `line_gains.kept == true`.

- [ ] **Step 3: Write and run `measure_blend.py`.** For each artwork and σ, against
  `<a>_gains`, using the band median of log(blended / gains-only) = −o (spec §6):
  - **Halo index:** p95 over strong-edge pixels in blend zones (top 5 % gradient of the
    gains-only 555–900 nm mean) of |o(p + 3n) − o(p − 3n)|, with n the gradient
    direction. Pass ≤ 0.02.
  - **Detail ratio:** Σ|Laplacian|² of blended / gains-only at 650 nm over blend-zone
    pixels. Pass within [0.95, 1.05].
  - **Plane:** the plane fit of −o over owned pixels gives corner factors. Pass within
    [0.98, 1.02].
  - **Zero outside overlaps:** max |o| beyond one grid cell from other footprints. Pass
    == 0.
  - **Spectral bound:** fraction of blend-zone pixels with SAM(blended, gains-only) ≤
    max over neighbours of SAM(smooth_t, smooth_u) + 0.5°. smooth = `tile_values`
    low-passed at σ by normalised convolution. Pass ≥ 0.99.
  - **Also report:** M5 corrected (≤ 1.5 target), sidecar MB and % of the mosaic,
    seconds and peak RSS against `provenance.peak_rss_mb`, and the line-term decision with
    its held-out numbers.

  Save `measure_blend.json` and print one table.

- [ ] **Step 4: Choose σ.** Take the lowest M5 among the σ that pass every check in Step 3
  and the time (≤ v2 + 120 s) and memory budgets.
  - If it is not 8, set `BLEND_SIGMA` to it, run
    `python3 -m pytest -q -p no:cacheprovider` (expected PASS), and commit
    `chore(photometric): blend sigma <σ> px, measured on the three artworks`.
  - If no σ passes, stop and report the table to the user. Do not loosen the checks.

- [ ] **Step 5: Figures.** Make version 2 (`Runs/2026-12-06_photometric-tilt`) vs
  version 3 crops at the lossless stretch: Croke's face, Pedro's gilded frame, and one
  Inmaculada seam. Then run `evaluate.py --summarize` on the chosen version-3 runs →
  `Reports/<date>_photometric-blend.csv/.tex`.

- [ ] **Step 6: Docs and report.**
  - **README:** the corrected mosaic is blended by default; `--no-blend` gives
    gains-only; there is a sidecar file; the scan-line term exists.
  - **Pointer line** in the 2026-12-03 spec: "Version 3 (blending, scan-line gains):
    see 2026-12-06-photometric-blending-design.md".
  - **Results note** `Reports/<date>_photometric-blend.md` for the PI, plus a README row.
    It covers what changed, the §6 table per artwork, the figures, the line-term
    decisions, cost, and what remains (e.g. Croke's face gloss if still visible).

- [ ] **Step 7: Commit the repo docs**

```bash
git add README.md docs/specs/2026-12-03-photometric-design.md
git commit -m "docs(photometric): blending and scan-line gains in the README"
```

---

### Task 6a: Engineering pass (added 2026-12-06 after the Task 6 stop)

The user chose to make the blend cheaper and to revise two acceptance checks, then
re-measure ("Do engineering pass", option A of the stop report). The algorithm, the
spec's checks for seams, spectra, plane, zero-outside, M8 and cost, and their thresholds
are unchanged.

**Profile (Pedro, σ = 8):**
- **Time:** 139 of 163 s went to full-resolution float64 Gaussian filtering. The 4σ
  fallback ran on every pair.
- **Memory:**
  - mapped tile pages stayed resident (+2.4 GB after sampling);
  - the write held the whole mosaic plus copies, in 1 M-pixel float64 batches.
- **Sidecar:** a few spectral components are not enough. 16 components still leave
  errors of 0.3–1.4 log units at some nodes (dark, noisy bands).

**Files:** `src/photometric_blend.py`, `src/photometric.py`, `src/modality.py`,
`src/envi_io.py`; tests in `tests/test_photometric_blend.py`,
`tests/test_photometric_apply.py`, `tests/test_modality.py`.

- [ ] **Step 1: Release mapped tile pages.** `EnviLoader.release(i=None)` re-opens the
  memory map of tile i (all tiles if None), so its pages leave the process; the data read
  afterwards is unchanged. `run` calls it after sampling; `compute_blend` calls it after
  each pair.
- [ ] **Step 2: Streamed write.**
  - `write_corrected` writes the corrected mosaic in blocks of `WRITE_ROWS` file rows.
  - Each block is read from the lossless file with plain reads (no memory map), un-rotated,
    corrected, rotated back and appended. The preview comes from the three RGB bands
    gathered along the way.
  - `envi_io.write_bil_header` writes the header for a file written this way.
  - Test: with small blocks, rotation 0–3 gives byte-identical files, and the peak traced
    allocation stays below a quarter of the mosaic's size.
- [ ] **Step 3: Coarse-grid robust smoothing.**
  - `robust_smooth` bins the weighted ratios and weights over `bin = grid_for(σ)` px and
    smooths the bins with σ_b = √(σ² − bin²/4)/bin (binning and bilinear read-back add
    about bin²/4). The fallback runs on the same bins.
  - Pixel residuals for the outlier round come from bilinear interpolation of the coarse
    result. float32 throughout. The same function and return value.
  - Tests: the existing behaviour tests, plus no Gaussian filtering at full resolution.
- [ ] **Step 4: Compact sidecar.**
  - Blend offsets are integer multiples of `BLEND_QUANTUM = 2**-12` log units (0.024 %),
    clipped to the int16 range. `blend_grids` returns maps already on that lattice, so what
    is stored is what is applied.
  - `save` writes int16 plane-predictor residuals (wrap-around) with zlib, and refuses grids
    off the lattice. `load` inverts them exactly.
  - Tests: lattice, exact round trip, size below a quarter of float32, off-lattice refusal.
- [ ] **Step 5: Re-measure** (Task 6 Steps 2–4 again on the same copies), with two checks
  of Step 3 replaced (user-approved):
  - **Halo → fringe index.** For each strong-edge pixel p (as before), gradient direction n,
    and side s = ±1:
    - near_s = the mean of ō over d = 1..⌈σ⌉ along s·n;
    - far_s = the mean over d = 2⌈σ⌉..3⌈σ⌉;
    - all points have the same owner as p.

    f(p) = max_s |near_s − far_s|. The reference is the same f at random blend-zone pixels
    ≥ 3σ from strong edges, with random directions. Pass: p95 at edges ≤ p95 elsewhere +
    0.01. The old index stays in the table for reference.
  - **Detail → log-domain.** Σ|∇² log v|² of blended / gains-only at 650 nm, over the blend
    zone minus seams, using pixels whose 3×3 neighbourhood is above FLOOR. Pass within
    [0.95, 1.05]. The linear ratio stays in the table for reference.

### Task 6b: Edge-aware smoothing (added 2026-12-07 after the second Task 6 stop)

The user chose option A of the second stop report ("Edge-aware (A)"): make the blend's
smoothing stop at strong edges, so each side keeps its own correction, and measure the
plane check over the painting only; then re-measure and choose σ. All thresholds are
unchanged.

**Finding (second stop).** Near a strong edge, each side took 0.5–0.64 of the other
side's correction (corr 0.72–0.83). The tiles' disagreement r differs by material (gilded
frame vs dark background), and a spatial-only normalised convolution mixes the two within
about σ px.

**Method: guided normalised convolution** (a local fit in the guide, after the guided
filter, adapted to weights and the coarse grid).
- Per bin and band, a Gaussian-weighted least-squares fit of the weighted pixels (weights
  m: valid, not a strong edge, not an outlier): r ~ a + c·g + p·u + q·v, with u, v the
  offset from the bin centre. The offset moments come from Gaussian-derivative filters of
  the same bin sums; the 3×3 centred system is solved in closed form.
  - The plane (p, q) keeps a smooth slope of r from being read as a step at a guide edge.
    Without it, a guide-only fit turns a slope β into a step of about 1.6·β·σ at every
    strong edge.
  - S(p) = a(p) + c(p)·g′(p), with a and c read back bilinearly.
- g′ is the pixel's guide clamped to the range of weighted guide values within 3σ (bin
  min/max, then a min/max filter), so masked cracks and highlights are not extrapolated.
- Where two materials meet, the fit passes through both and each side reads its own r.
  Where the guide is flat (var(g) ≪ `GUIDE_EPS`), c → 0.
- `GUIDE_EPS = 1e-4` log² units (a guide std of 1 %): at a 10 % step the leak is about 2 %
  of the step. `SLOPE_RIDGE = 0.01` of a full window's spread keeps thin slivers stable.
- Fallback (thin support): the plain normalised convolution at 4σ (c = 0), as before.
- The guide is the pair's existing one (log of the band mean of both tiles), centred on its
  median. Pixels without a guide get no weight, and the median.
- Cost: 14 filters per band and fitting round instead of 2, on the coarse grid. Measured on
  Pedro at σ = 4: blend 61 s, was 34 s.
- Rejected: a bilateral grid (range layers: about 10–30× the smoothing's time and memory);
  segment-wise smoothing (strong-edge masks rarely close, so it leaks around edge ends).
- Limit, by construction: the map is stored every grid_for(σ) = σ/2 px and applied
  bilinearly, so a step at an edge becomes a ramp of at most σ/2 px (was about 2σ).

**Plane check → over the painting.** Fit the plane of ō over owned pixels inside the ortho
reference's footprint (the ortho image's rectangle mapped into the mosaic with the run's
`pano_to_ortho_H`), and evaluate it at the corners of those pixels' bounding box. Pass
within [0.98, 1.02] (unchanged). On Pedro and Croke the footprint covers the whole mosaic,
so the check is as before; on Inmaculada it leaves out the backdrop (13 % of owned pixels).
The canvas-wide value stays in the table for reference.

**Files:** `src/photometric_blend.py`, `tests/test_photometric_blend.py`; outside the
repo, `Runs/2026-12-06_photometric-blend/measure_blend.py`.

- [ ] **Step 1: Failing tests** (`tests/test_photometric_blend.py`):
  - `test_smoothing_keeps_each_side_of_a_strong_edge`: dark/bright guide step with an r
    step (0 / 0.1) at the same place → |S − r| ≤ 0.01 at ≥ 2 px from the edge.
  - `test_blend_map_keeps_each_side_of_a_material_edge`: two tiles, a material edge across
    the overlap with material-dependent disagreement → in the stored map, on each side,
    |mean at 1..σ px − mean at 2σ..3σ px| ≤ 0.15 of the step.
  - `test_smoothing_does_not_extrapolate_at_a_masked_crack`: a thin dark crack next to the
    material edge → S at the crack within the two sides' r (± 0.005).
  - Guard: `test_smoothing_ignores_texture_the_tiles_agree_on`: textured guide, smooth r →
    no texture in S.
  - Update: Gaussian calls 6 → 30 (14 per fitting round, 2 for the plain fallback), each
    still ≤ 1/4 of the pixels.
- [ ] **Step 2: Implement** in `robust_smooth` (same signature and return value).
- [ ] **Step 3: Run** the blend tests, then `python3 -m pytest -q -p no:cacheprovider`.
- [ ] **Step 4: Commit** `feat(photometric): edge-aware (guided) smoothing of the tile difference`.
- [ ] **Step 5: Re-measure.** Plane check over the painting in `measure_blend.py`; re-run
  the 12 variants and Task 6 Steps 3–4 (choose σ, or stop and report).

---

### Task 6c: Back to the plain smoothing (added 2026-12-07 after the third Task 6 stop)

**Finding (third stop).** With the edge-aware smoothing the fringe index got worse on all
three artworks (σ = 4: Pedro 0.144, Inmaculada 0.104, Croke 0.089; plain 0.064, 0.105,
0.045). The worst spots of both methods are on the gilded frames. There the tiles disagree
by up to 2.7× (view-dependent sparkle: bright parts differ, dark parts do not); the guided
fit follows that brightness dependence, so the map near edges carries the frame's
structure. Inside the painting both look the same. With the plain smoothing and the plane
check over the painting, only the fringe index fails at σ = 4.

The user chose "Plain, σ = 4 (A)": the plain smoothing at σ = 4, with the fringe index
reported as a known limit (concentrated on the gilded frames, not visible in crops). All
other thresholds are unchanged, and the plane check stays over the painting.

- [ ] **Step 1: Revert** fbdc503 (the guided smoothing and its tests; history kept).
- [ ] **Step 2: σ = 4:** Task 6 Step 4's commit, with the CLI test's pinned value.
- [ ] **Step 3: Re-measure** the 9 blended variants with the reverted code
  (`VARIANTS="s4 s8 s16" run_variants.sh`, then `measure_blend.py`). The edge-aware runs'
  logs and table move to `v1_logs/6b/` first.
- [ ] **Step 4:** Task 6 Steps 5–7. The results note covers the fringe index as a known
  limit, the edge-aware attempt and the frame sparkle.
