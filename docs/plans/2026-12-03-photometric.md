# Optional Photometric Correction (`photometric`) Implementation Plan

> **Superseded in part (2026-12-06):** the camera field now has linear terms (u, v) fixed by a tilt gauge, so the field is 2 × 5, the block is `version: 2`, and the fallback is `no_camera_quadric` (the linear terms stay). See the spec, §1–§2 and "Calls made by Claude". The tasks below are the record of the original implementation.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an opt-in photometric correction for hyperspectral runs. It fits a shared camera-frame brightness pattern plus a gain per tile, along two shared spectral shapes, from the tile overlaps. It writes a clearly labelled corrected mosaic next to the untouched lossless one and stores every parameter in `placement.json`. `evaluate`, the CLI and the GUI learn about it.

**Architecture:** A separate step on a finished run folder, like `evaluate`. Five modules carry it:
- `photometric_model.py`: the pure model (parameters, log-gain, gauge, serialisation).
- `photometric.py`: overlap sampling, fit, guards, apply/write, CLI. It rebuilds geometry through the existing `eval_context.load_run`.
- `stitcher.py`: gains only an opt-in hook, a stale-file cleanup and a `limits` argument on `pseudo_rgb`.
- `eval_photometric.py`: the new metrics M7 and M8, wired into `evaluate`.
- `gui.py`: gets a checkbox and a "Lossless | Corrected" preview toggle.

**Tech Stack:** Python 3.11, numpy, OpenCV, tifffile, matplotlib (figures), PyQt6, pytest. No new dependency.

**Spec:** `docs/specs/2026-12-03-photometric-design.md` (approved 2026-12-03). Read it with this plan; § refers to it. The recon scripts that produced every constant below are in `Granada Internship/Runs/2026-12-03_photometry-recon/` (`recon_photometry.py`, `recon_shared.py`, `recon_spectral.py`). They are a working reference for sampling and the Kronecker solve.

**Branch:** `feature/photometric` (exists; the spec is committed as `4977eff`).

**Execution:** native (inline) execution with one final fresh review of the whole branch, the method the user chose for the evaluation plan.

## Global Constraints

- **Correction off:** stitch outputs stay bit-identical to today's, and `stitcher.pseudo_rgb(pano, b)` without `limits` returns exactly what it returns now.
- **Defaults and failures:** `--photometric` and the GUI checkbox default to **off**. A refusal or exception inside the photometric step is caught and logged and never fails a stitch.
- **Hyperspectral (ENVI) only.** Photo runs are refused with exactly: `photometric correction is implemented for hyperspectral (ENVI) runs only`.
- **The lossless mosaic is never modified.** The correction writes only these files:
  - `<name>_pano_photocorr.bil` + `.bil.hdr`; its ENVI `description` starts with `PHOTOMETRICALLY CORRECTED (not lossless)`;
  - `<name>_pano_photocorr_rgb.png`.
- **Geometry untouched:** every `placement.json` key except `"photometric"` is unchanged, and `eval_context.run_fingerprint` is unchanged.
- **Model:**
  - `log G_t(u,v,b) = Σ_{k=1..2} (a[t,k] + c[k,0]·u² + c[k,1]·u·v + c[k,2]·v²) · s[k,b]`;
  - `u = (x − cx)/ρ`, `v = (y − cy)/ρ`, with `cx = (w−1)/2`, `cy = (h−1)/2`, `ρ = hypot(w/2, h/2)` (x, y = tile sensor px);
  - corrected = captured × exp(−log G), computed in float64 and stored as float32.
- **Gauge:** the geometric mean of G over all tiles and all sensor pixel centres is exactly 1 in every band.
- **Constants**, frozen from the recon. They are module constants, not GUI-tunable, and any change needs the user's OK:
  - `BLOCK = 8`, `MARGIN = 6`, `BRIGHT = 0.01`, `FLOOR = 0.004` (both × reflectance scale factor);
  - `FLAT_KEEP = 0.5`, `MAX_BLOCKS_PER_PAIR = 1500`, `OUTLIER_FRAC = 0.10`;
  - `CV_CELL = 32`, `EVAL_OFFSET = 4`;
  - `N_SHAPES = 2`, `GAIN_RANGE = (1/3, 3.0)` (widened from (0.5, 2.0) by the user, 2026-12-05), `MIN_PAIRS = 2`, `MIN_BLOCKS = 200`;
  - regions `400-450, 455-550, 555-900, 905-1000` nm plus `all`.
- **Reproducibility:** all randomness is seeded; per-pair block subsampling uses `np.random.default_rng(1000 * i + j)`.
- **Modules:** new modules live flat in `src/`, import siblings by flat name, and are added to `hiddenimports` in `orthostitch.spec` in the same task. `tests/test_build_spec.py` fails otherwise.
- **Commits:** messages carry no Claude/Anthropic attribution (user rule).
- **iCloud:** before any git command that rewrites the working tree (checkout, merge, rebase), materialize offloaded files:
  `find .git -type f -flags +dataless | while read f; do cat "$f" >/dev/null; done`

## Review Focus

1. **NaN or ≤ 0 reflectance in tiles.** Dark or noisy bands on Croke hold such values. Expect a finite fit, NaN staying NaN in the corrected mosaic, and no NaN in any stored parameter. Test in Task 3 (`test_fit_ignores_nan_and_nonpositive`) and Task 4 (`test_nan_pixels_stay_nan`).
2. **A tile with no usable overlap blocks.** Expect amplitude 0 (the gauge mean), its name in the block's `warnings`, and no crash. Test in Task 3 (`test_unlinked_tile_gets_gauge_mean`).
3. **Rotated run (`rotation_k ≠ 0`).** Expect the corrected file rotated exactly like the lossless one. Test in Task 4 (`test_rotated_run_corrected_matches_unrotated`).
4. **Re-running `photometric` on an already corrected folder.** Expect the same files and parameters (deterministic) and the block replaced, not duplicated. Test in Task 5 (`test_rerun_is_idempotent`).
5. **Corrected file deleted while the block remains** (or the block made for another stitch). Expect evaluate to skip the corrected metrics with a warning and the GUI to keep "Corrected" disabled. Tests in Task 7 (`test_missing_corrected_file_skipped`) and Task 9 (`test_view_toggle_disabled_when_file_missing`).

---

### Task 1: The model (`photometric_model`)

**Files:**
- Create: `src/photometric_model.py`
- Modify: `orthostitch.spec` (hiddenimports + `'photometric_model'`)
- Test: `tests/test_photometric_model.py`

**Interfaces:**
- Produces:

```python
N_SHAPES = 2
MONOMIALS = ("u^2", "u*v", "v^2")
def sensor_norm(h: int, w: int) -> tuple[float, float, float]   # (cx, cy, rho)
def monomials(u: np.ndarray, v: np.ndarray) -> np.ndarray         # (n, 3): u², u·v, v²

@dataclass
class PhotometricModel:
    tiles: list[str]
    wavelengths: list[float]
    shapes: np.ndarray       # (2, n_bands)
    amplitudes: np.ndarray   # (n_tiles, 2)
    field: np.ndarray        # (2, 3); zeros when fitted without the camera field
    cx: float; cy: float; rho: float
    def log_gain(self, t: int, x: np.ndarray, y: np.ndarray) -> np.ndarray   # (n, n_bands) float64
    def to_dict(self) -> dict
    @classmethod
    def from_dict(cls, d: dict) -> "PhotometricModel"

def normalize_gauge(model: PhotometricModel, h: int, w: int) -> PhotometricModel
def gain_range(model: PhotometricModel, h: int, w: int, n: int = 9) -> tuple[float, float]
```

- `to_dict` keys:
  - `tiles`, `wavelengths`;
  - `spectral_shapes` (list of 2 lists);
  - `tile_amplitudes` (`{tile_name: [a1, a2]}`);
  - `camera_field` (2 × 3 list);
  - `normalisation` (`{"cx", "cy", "rho", "monomials": list(MONOMIALS)}`).
- `normalize_gauge`: for each k, subtract `mean_t a[t,k] + field[k] · m̄` from `a[:, k]`. Here `m̄` is the mean of `monomials` over all h × w pixel centres (x = 0..w−1, y = 0..h−1).
- `gain_range`: min and max of `exp(log_gain)` over all tiles, all bands and an n × n grid of sensor positions that includes the four corners.

- [ ] **Step 1: Write the failing tests** in `tests/test_photometric_model.py`:
  - `test_log_gain_matches_formula`. h = 512, w = 512, 2 tiles, 3 bands, `shapes = [[1, .5, .2], [0, 1, -1]]`, `amplitudes = [[.1, .02], [-.1, 0]]`, `field = [[-.2, .05, .3], [.01, 0, 0]]`. At pixel (x, y) = (0, 511) of tile 1, with `u = (0−255.5)/ρ`, `v = (511−255.5)/ρ`, `ρ = hypot(256, 256)`, assert `log_gain(1, [0], [511])` equals the hand-expanded sum to 1e-12.
  - `test_gauge_zero_mean`. After `normalize_gauge` on random parameters (seed 0), the mean of `log_gain` over both tiles and the full 512 × 512 pixel grid is < 1e-9 in absolute value for every band. The tile-to-tile differences are unchanged.
  - `test_dict_round_trip`. `from_dict(to_dict(m))` gives identical arrays, and `json.dumps(to_dict(m))` works (plain floats only).
  - `test_gain_range_includes_corners`. One band, 2 tiles, amplitudes all 0, `shapes = [[1], [0]]`, `field = [[0.5, 0, 0], [0, 0, 0]]`. `gain_range` returns `(1.0, exp(0.5·u_c²))`, where `u_c` is the corner u. The minimum comes from the grid's centre column, since n = 9 is odd.
- [ ] **Step 2: Run** `python -m pytest tests/test_photometric_model.py -v`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement** `src/photometric_model.py` per the Interfaces block, and add `'photometric_model'` to `hiddenimports`.
- [ ] **Step 4: Run** `python -m pytest tests/test_photometric_model.py tests/test_build_spec.py -v`. Expected: PASS.
- [ ] **Step 5: Commit** `feat(photometric): gain model, gauge and serialisation`.

### Task 2: Ground-truth fixture and overlap sampling

**Files:**
- Create: `src/photometric.py` (sampling part only)
- Modify:
  - `tests/conftest.py` (`write_hsi_fixture`, new truth helper and session fixture);
  - `src/modality.py` (`EnviLoader.reflectance_scale`);
  - `orthostitch.spec` (+ `'photometric'`).
- Test: `tests/test_photometric_fit.py`

**Interfaces:**
- Consumes: Task 1; `eval_context.load_run`, `RunContext.{loader, tile_maps, Hc, k, g, label}`; `stitcher.tile_source_coords`, `stitcher.select_bands`.
- Produces:

```python
# src/modality.py
EnviLoader.reflectance_scale -> float          # header "reflectance scale factor", default 1.0

# src/photometric.py
BLOCK, MARGIN, BRIGHT, FLOOR, FLAT_KEEP, MAX_BLOCKS_PER_PAIR, EVAL_OFFSET   # Global Constraints values
@dataclass
class Samples:
    mi: np.ndarray; mj: np.ndarray      # (N, n_bands) float64 block-mean spectra of tiles i and j
    ti: np.ndarray; tj: np.ndarray      # (N,) int tile indices, ti < tj
    xi: np.ndarray; yi: np.ndarray      # (N,) block centre in tile i sensor px (mean of continuous coords)
    xj: np.ndarray; yj: np.ndarray
    cy: np.ndarray; cx: np.ndarray      # (N,) block centre, pre-rotation canvas px
def sample_overlaps(ctx, offset: int = 0, flat_only: bool = True) -> Samples

# tests/conftest.py
PHOTO_TRUTH = {"amplitudes": [[0.15, 0.03], [-0.10, -0.02], [0.05, 0.0], [-0.12, 0.01]],
               "field": [[-0.25, 0.05, 0.20], [0.05, 0.0, -0.03]],
               "shapes": [[1.3, 1.2, 1.1, 1.0, 0.9, 0.8], [0.4, -0.2, 0.1, -0.3, 0.2, 0.0]]}
def truth_log_gain(t: int, x: np.ndarray, y: np.ndarray) -> np.ndarray   # (n, 6), TILE_H×TILE_W normalisation
def write_hsi_fixture(root, gains=None, photometric=None)                 # photometric: PHOTO_TRUTH-like dict
stitched_photo_hsi_run   # session fixture: HSI fixture corrupted with PHOTO_TRUTH, stitched (prefix HSI)
```

- **`truth_log_gain`** is computed with plain numpy, independently of `photometric_model`, from the formula in Global Constraints with `h, w = TILE_H, TILE_W`. `write_hsi_fixture(..., photometric=PHOTO_TRUTH)` multiplies each cropped tile by `exp(truth_log_gain)` over its full pixel grid before writing.
- **`sample_overlaps`**, per tile pair (i < j) whose `tile_maps` boxes intersect by ≥ 2·BLOCK in each direction (algorithm as §3 step 1, the recon's `collect`):
  - The block grid starts at the intersection box origin + `offset`.
  - A block is valid only if all 64 rounded source pixels of both tiles lie in `[MARGIN, size−1−MARGIN]`.
  - Gather the source spectra from `loader.cube(t)` by fancy indexing.
  - Bright: the mean over `select_bands` reg range is > `BRIGHT × reflectance_scale` in both tiles.
  - With `flat_only`, keep blocks whose max(CV_i, CV_j) ≤ the pair's `FLAT_KEEP` quantile.
  - Cap at `MAX_BLOCKS_PER_PAIR` with the seeded RNG.

- [ ] **Step 1: Write the failing tests** in `tests/test_photometric_fit.py`:
  - `test_samples_follow_truth(stitched_photo_hsi_run)`. For blocks where both tiles exceed FLOOR in every band, the median over blocks of |log(mi/mj) − (truth_log_gain(ti, xi, yi) − truth_log_gain(tj, xj, yj))| is < 0.01 per band. This pins the fixture, the sensor-coordinate convention and the sampler together.
  - `test_samples_inside_margins_and_deterministic`. All `xi, yi, xj, yj` lie in `[MARGIN, size−1−MARGIN]`, and two calls return identical arrays.
  - `test_eval_sampling_differs`. `sample_overlaps(ctx, offset=EVAL_OFFSET, flat_only=False)` has more blocks than the default call, and no (cy, cx) block centre is shared between the two samplings.
  - `test_reflectance_scale_read`. The fixture loader reports `1.0`.
- [ ] **Step 2: Run** `python -m pytest tests/test_photometric_fit.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** the fixture changes, `EnviLoader.reflectance_scale`, `Samples` and `sample_overlaps`, and add `'photometric'` to `hiddenimports`.
- [ ] **Step 4: Run** `python -m pytest tests/test_photometric_fit.py tests/test_build_spec.py -v`. Expected: PASS. Then run the full suite to confirm the fixture change broke nothing: `python -m pytest tests/ -q`.
- [ ] **Step 5: Commit** `feat(photometric): ground-truth HSI fixture and overlap block sampling`.

### Task 3: The fit, mismatch and cross-validation

**Files:**
- Modify: `src/photometric.py`
- Test: `tests/test_photometric_fit.py`

**Interfaces:**
- Consumes: Tasks 1–2.
- Produces:

```python
OUTLIER_FRAC, CV_CELL, N_SHAPES (re-exported), REGIONS   # REGIONS = {"400-450": (400, 450), "455-550": (455, 550),
                                                          #   "555-900": (555, 900), "905-1000": (905, 1000), "all": (0, inf)}
def fit(samples: Samples, h: int, w: int, tiles: list[str], wavelengths, use_field: bool = True,
        rows: np.ndarray | None = None, floor: float = FLOOR) -> tuple[PhotometricModel, dict]
    # info = {"shape_energy": [e1, e2], "unlinked_tiles": [names]}
def mismatch(samples: Samples, wavelengths, model: PhotometricModel | None = None,
             rows: np.ndarray | None = None, floor: float = FLOOR) -> dict
    # {"robust_sigma": {region: float | None}, "sam_median_deg": float | None,
    #  "sam_p90_deg": float | None, "n_blocks": int}
def cross_validate(samples, h, w, tiles, wavelengths, use_field: bool, floor: float = FLOOR) -> dict
    # {"before": mismatch-dict, "after": mismatch-dict}, both on pooled held-out rows
```

The fit algorithm (§3 steps 2–5; the recon's `solve`, `recon_shared.design` and `recon_spectral` show it working):

```
D[r,b] = log mi − log mj where both > floor (and finite), else invalid with D = 0 (never NaN × 0)
(ui, vi), (uj, vj) = block centres (xi, yi), (xj, yj) normalised with sensor_norm(h, w)
F (N × (T+3)): +1 at column ti, −1 at tj; columns T..T+2 = monomials(ui,vi) − monomials(uj,vj)
   (no field columns when use_field=False); gauge penalty P = 1e3·trace(A)/ncol · gᵀg, g = 1 on the T amplitude columns
Stage 1, per band b: weights W_b = valid[:,b] ∧ rows; θ_b = argmin ‖√W_b (D_b − F θ)‖² + penalty;
   drop the OUTLIER_FRAC largest |residual| among weighted rows if ≥ 50 of them, refit.  Θ = [θ_b] ((T+3) × B)
Stage 2: s = top N_SHAPES right singular vectors of Θ; flip each so Σ_b s[k,b] ≥ 0;
   shape_energy = σ_k² / Σσ²
Stage 3: Γ ((T+3) × 2) from A = Σ_b kron(Fᵀ W_b F, s_b s_bᵀ) + kron(P, I), rhs = Σ_b kron(Fᵀ W_b D_b, s_b);
   same outlier round on residuals D − F Γ s, refit.  amplitudes = Γ[:T], field = Γ[T:].T (zeros without field)
Then normalize_gauge. A tile with no weighted row in any band is "unlinked": set its amplitudes to the
   gauge mean (0 after normalisation) and list its name.
```

- **`mismatch`** compares `D` with `log_gain_i − log_gain_j` evaluated at the block centres (model None means zero).
  - Robust σ = 1.4826·MAD over valid (block, band) entries of each region.
  - The SAM uses blocks valid in all bands, comparing `mi·exp(−log_gain_i)` with `mj·exp(−log_gain_j)`, in degrees.
- **`cross_validate`**: `fold = ((cy // CV_CELL) + (cx // CV_CELL)) % 2 == 0`. Fit on each fold, evaluate on the other, and pool the held-out residuals and spectra before computing the statistics.

- [ ] **Step 1: Write the failing tests:**
  - `test_fit_recovers_truth(stitched_photo_hsi_run)`. On a 9 × 9 sensor grid for every tile, `r = model.log_gain − truth_log_gain`. After subtracting the per-band mean `κ_b` of r over tiles and grid, `max |r − κ| ≤ 0.02`.
  - `test_shapes_orthonormal_and_signed`. `shapes @ shapes.T ≈ I` (1e-9), and every `shapes[k].sum() ≥ 0`.
  - `test_cv_improves_on_corrupted`. `cross_validate(...)["after"]["robust_sigma"]["all"] < 0.5 × ["before"]["robust_sigma"]["all"]`, and after-SAM median < before-SAM median.
  - `test_fit_without_field_has_zero_field`. `use_field=False` gives `field == 0`.
  - `test_fit_ignores_nan_and_nonpositive` (Review Focus 1). Set `mi[:50, 0] = np.nan` and `mj[50:100, 1] = -0.01`. The fit is finite everywhere, and the recovery bound still holds at ≤ 0.03.
  - `test_unlinked_tile_gets_gauge_mean` (Review Focus 2). Drop every sample row involving tile 3. `fit` returns `info["unlinked_tiles"] == [names[3]]`, all parameters are finite, and tile 3's amplitudes are the gauge mean.
  - `test_band_without_data_gets_no_correction`. Make band 5 invalid in every block (mi[:, 5] = 0). `|shapes[:, 5]| < 1e-6`.
- [ ] **Step 2: Run** `python -m pytest tests/test_photometric_fit.py -v`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement** `fit`, `mismatch` and `cross_validate`.
- [ ] **Step 4: Run** `python -m pytest tests/test_photometric_fit.py -v`. Expected: PASS.
- [ ] **Step 5: Commit** `feat(photometric): low-rank spectral fit with camera-frame field and cross-validation`.

### Task 4: Applying the correction and writing the files

**Files:**
- Modify: `src/stitcher.py` (`pseudo_rgb`, new `pseudo_rgb_limits`); `src/photometric.py`
- Test: `tests/test_photometric_apply.py`, `tests/test_engine.py`

**Interfaces:**
- Consumes: Tasks 1–3; `RunContext.{pano(), label, tile_maps, rot_k, out_dir, name, loader.rgb_bands}`; `envi_io.read_hdr`, `envi_io.write_bil`.
- Produces:

```python
# src/stitcher.py
def pseudo_rgb_limits(pano, b_rgb) -> list[tuple[float, float]]   # today's per-channel (1, 99) percentiles of band > 0, else (0, 1)
def pseudo_rgb(pano, b_rgb, limits=None) -> np.ndarray              # limits=None: identical to today

# src/photometric.py
SUFFIX = "_photocorr"
def correct_pixels(model, values: np.ndarray, t: int, x: np.ndarray, y: np.ndarray) -> np.ndarray   # (n, B) float32
def corrected_paths(out_dir, name) -> dict[str, Path]   # {"mosaic": <name>_pano_photocorr.bil,
                                                        #  "header": ….bil.hdr, "preview": <name>_pano_photocorr_rgb.png}
def write_corrected(ctx, model) -> dict[str, str]       # writes the three files, returns {"mosaic": filename, "preview": filename}
```

- **`write_corrected`** works on the pre-rotation canvas:
  - For each tile, take its owned pixels (`label == t` in its box) and their rounded source `(ix, iy)` from `tile_maps`. Read the lossless values from `ctx.pano()` in chunks of 1,000,000 pixels and set them through `correct_pixels`. Holes stay 0.
  - Rotate with `np.rot90(out, ctx.rot_k, axes=(0, 2))`.
  - Write with `envi_io.write_bil`, using the lossless `<name>_pano.bil.hdr` as template. The description is exactly:
    `PHOTOMETRICALLY CORRECTED (not lossless). Model: camera-frame quadric + tile gain, 2 spectral shapes (photometric v1). Parameters: placement.json "photometric" block. Lossless mosaic: <name>_pano.bil`.
  - Preview: `pseudo_rgb(corrected_pre, rgb_bands, limits=pseudo_rgb_limits(lossless_pre, rgb_bands))`, rotated like the mosaic, written as BGR PNG.

- [ ] **Step 1: Write the failing tests:**
  - `test_pseudo_rgb_unchanged` (in `test_engine.py`). On a random float cube, the new `pseudo_rgb(p, b)` equals a verbatim copy of today's implementation kept in the test, and equals `pseudo_rgb(p, b, pseudo_rgb_limits(p, b))`.
  - `test_correct_pixels_formula`. Equals `(values.astype(float64) * exp(-model.log_gain(t, x, y))).astype(float32)` exactly.
  - `test_write_corrected_files(tmp_path, stitched_photo_hsi_run)`. On a copy:
    - the three files exist, and the header description starts with `PHOTOMETRICALLY CORRECTED (not lossless)`;
    - the wavelengths match the lossless header;
    - the lossless `.bil` bytes are unchanged (sha256 before/after);
    - every owned pixel equals `correct_pixels` of its lossless value, read back un-rotated.
  - `test_preview_uses_lossless_limits`. Recomputing `pseudo_rgb_limits` from the lossless file equals the limits used. Check it by regenerating the corrected preview from the corrected file with those limits: the result is byte-identical to the PNG on disk.
  - `test_nan_pixels_stay_nan` (Review Focus 1). Set one owned pixel of the copied lossless file to NaN in band 0. After `write_corrected`, that pixel is NaN only in band 0.
  - `test_rotated_run_corrected_matches_unrotated` (Review Focus 3). Build a rotated copy of the uncorrected run the way `stitched_rotated_run` does: rotate the `.bil` with `np.rot90(…, 1, axes=(0, 2))` via `envi_io`, rotate the PNGs, and set `rotation_k = 1` and `pano_to_ortho_H`. The corrected file of the rotated copy equals `np.rot90` of the unrotated copy's corrected file.
- [ ] **Step 2: Run** `python -m pytest tests/test_photometric_apply.py tests/test_engine.py -v`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement** `pseudo_rgb_limits`, the `limits` argument, `correct_pixels`, `corrected_paths` and `write_corrected`.
- [ ] **Step 4: Run** `python -m pytest tests/ -q`. Expected: all PASS. Existing stitch tests prove the default path is unchanged.
- [ ] **Step 5: Commit** `feat(photometric): apply the correction and write the labelled corrected mosaic`.

### Task 5: Guards, the `photometric` command and the `placement.json` block

**Files:**
- Modify: `src/photometric.py`
- Test: `tests/test_photometric_cli.py`

**Interfaces:**
- Consumes: Tasks 1–4; `eval_context.{load_run, RunError, run_fingerprint}`; `stitcher._version`.
- Produces:

```python
GAIN_RANGE, MIN_PAIRS, MIN_BLOCKS
class PhotometricRefused(Exception): ...
def plausible(model, h, w) -> bool                       # gain_range within GAIN_RANGE
def benefit_ok(cv: dict) -> bool                         # cv["after"]["robust_sigma"]["all"] < cv["before"]["robust_sigma"]["all"]
def remove_corrected(out_dir, name) -> list[Path]        # deletes the three files if present, returns what it removed
def valid_corrected_preview(out_dir, name) -> Path | None
    # preview path if placement.json has a "photometric" block whose run_fingerprint
    # equals run_fingerprint(report) AND the preview and mosaic files exist; else None
def run(out_dir, tiles_dir=None, ortho_path=None) -> dict   # returns the block; raises PhotometricRefused / RunError
def main(argv=None) -> int                                   # --run, --tiles, --ortho; 0 ok, 2 refused/RunError
```

- **`run`** follows §3 step 7 and §4. It passes `floor = FLOOR × ctx.loader.reflectance_scale` to `fit`, `cross_validate` and `mismatch`.
  1. Load the run. Refuse photo runs (exact message in Global Constraints).
  2. Sample the overlaps. Refuse below `MIN_PAIRS` distinct pairs or `MIN_BLOCKS` blocks, with message `too little overlap data (<n> pairs, <m> blocks)`.
  3. Fit with the camera field. If not `plausible`, refit without it (`fallback_used = "no_camera_field"`). If that's still not plausible, refuse with `implausible gains (range <lo>–<hi>, allowed 0.33–3.00)`.
  4. Run `cross_validate`. If `not benefit_ok`, refuse with `correction would not improve held-out consistency (<before>% -> <after>%)`.
  5. Call `write_corrected`.
  6. Build the block and write it into `placement.json` by atomic replace (`placement.json.tmp` + `os.replace`).
  7. Print a summary (see below).
  8. Return the block.
- **The block** = `model.to_dict()` plus:
  - `model`: `"camera-field-quadric + tile-gain, 2 spectral shapes"`, `version: 1`;
  - `run_fingerprint`;
  - `formula`: `corrected = captured * exp(-sum_k (a[t][k] + c[k]·[u², uv, v²]) * s[k][band])`;
  - `gauge`: `"geometric mean of G over tiles and sensor = 1 per band"`;
  - `files`, `fallback_used` (null | `"no_camera_field"`);
  - `warnings` (one per unlinked tile: `tile <name> has no usable overlap; gain left at the average`);
  - `diagnostics`: `cv`, `n_pairs`, `n_blocks`, `shape_energy`, `seconds`;
  - `date`, `orthostitch_version`.
- **The summary** prints these lines:
  - `photometric correction: held-out mismatch X% -> Y%`;
  - `inter-tile spectral angle A° -> B° (median)`;
  - `fallback: …` and each warning, when present.

- [ ] **Step 1: Write the failing tests** in `tests/test_photometric_cli.py`:
  - `test_cli_corrects_run(tmp_path, stitched_photo_hsi_run, capsys)`. `main(["--run", copy]) == 0`. The block exists with every key above and `run_fingerprint == load_run(copy).fingerprint`. Its CV after < before. `valid_corrected_preview(copy, "HSI")` is the preview path. stdout contains `held-out mismatch` and `inter-tile spectral angle`.
  - `test_geometry_untouched`. Every key except `"photometric"` is equal before and after, and so is the fingerprint.
  - `test_gauge_from_block`. Rebuild the model with `from_dict(block)`. The mean of `log_gain` over all tiles and the full TILE_H × TILE_W pixel grid is < 1e-6 in absolute value per band.
  - `test_photo_run_refused(tmp_path, stitched_png_run, capsys)`. Exit 2, the stderr message contains `hyperspectral (ENVI) runs only`, and no `_photocorr` file exists.
  - `test_old_run_needs_paths`. Remove `provenance` → exit 2, and stderr mentions `--tiles`.
  - `test_too_little_data_refused`. Monkeypatch `MIN_BLOCKS = 10**9` → exit 2 with `too little overlap data`, and no files.
  - `test_fallback_then_refusal`. Monkeypatch `plausible` to return False, True (in that order) → `fallback_used == "no_camera_field"` and field all zeros. Monkeypatch it to always return False → exit 2 with `implausible gains`, and no files.
  - `test_benefit_guard_refuses`. Monkeypatch `benefit_ok` to return False → exit 2 with `would not improve`, no files and no block.
  - `test_rerun_is_idempotent` (Review Focus 4). Run twice. The blocks are equal except `date` and `diagnostics.seconds`, the corrected `.bil` bytes are identical, and `placement.json` holds exactly one `"photometric"` key.
  - `test_remove_corrected`. Deletes the three files and returns their paths. A second call returns `[]`.
- [ ] **Step 2: Run** `python -m pytest tests/test_photometric_cli.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** the guards, `run`, `main`, `remove_corrected` and `valid_corrected_preview`, with the `if __name__ == "__main__": sys.exit(main())` entry point.
- [ ] **Step 4: Run** `python -m pytest tests/test_photometric_cli.py -v`. Expected: PASS.
- [ ] **Step 5: Commit** `feat(photometric): guarded photometric command storing parameters in placement.json`.

### Task 6: Stitch hook, stale-file cleanup and README

**Files:**
- Modify: `src/stitcher.py` (`stitch`, `main`); `README.md` (usage section next to `--evaluate`)
- Test: `tests/test_photometric_cli.py`

**Interfaces:**
- Consumes: Task 5 (`photometric.run`, `PhotometricRefused`, `remove_corrected`).
- Produces: `stitcher.stitch(..., evaluate=False, photometric=False)` and the CLI flag `--photometric`.
  - At the start of stage 6, call `photometric.remove_corrected(out_dir, name)` (lazy import) and print `  removed stale corrected mosaic: <file>` for each removed file.
  - After `placement.json` is written and **before** the evaluate hook, when `photometric`:
    - call `photometric.run(out_dir)`;
    - on `PhotometricRefused` print `  photometric correction not written: <message>`;
    - on any other exception print `  photometric correction failed (stitch outputs are complete):` and the traceback.
- README: a short "Photometric correction (optional, hyperspectral)" subsection. It covers both commands, the two output files, what is stored in `placement.json`, that the lossless mosaic is always written, and that photo modalities are not supported yet.

- [ ] **Step 1: Write the failing tests:**
  - `test_off_by_default(stitched_hsi_run)`. No `_photocorr` file and no `"photometric"` key.
  - `test_stitch_photometric_hook(tmp_path)`. A fresh corrupted HSI fixture, `stitch(..., photometric=True)` → corrected files and block present.
  - `test_stitch_survives_photometric_error(tmp_path, monkeypatch, capsys)`. Monkeypatch `photometric.run` to raise `RuntimeError` → the report is returned, all four lossless outputs exist, and stdout contains `photometric correction failed`.
  - `test_restitch_removes_stale_correction(tmp_path)`. Stitch with `photometric=True`, then stitch the same folder again without it → the `_photocorr` files are gone, there is no block, and stdout contains `removed stale corrected mosaic`.
  - `test_photometric_runs_before_evaluate(tmp_path, monkeypatch)`. Record the call order of `photometric.run` and `evaluate.run` with `photometric=True, evaluate=True` → `["photometric", "evaluate"]`.
- [ ] **Step 2: Run** `python -m pytest tests/test_photometric_cli.py -v`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement** the hook, the cleanup, the CLI flag and the README subsection.
- [ ] **Step 4: Run** `python -m pytest tests/ -q`. Expected: all PASS.
- [ ] **Step 5: Commit** `feat(stitcher): opt-in --photometric hook and stale corrected-mosaic cleanup`.

### Task 7: Evaluation of corrected runs (M5 corrected, M7, M8)

**Files:**
- Create: `src/eval_photometric.py`
- Modify:
  - `src/eval_context.py` (`photometric_block`, `pano_photocorr`);
  - `src/eval_spectra.py` (`seam_visibility(..., pano=None)`);
  - `src/evaluate.py` (metrics, CSV/TEX);
  - `orthostitch.spec` (+ `'eval_photometric'`).
- Test: `tests/test_eval_photometric.py`

**Interfaces:**
- Consumes: Tasks 1–5.
- Produces:

```python
# src/eval_context.py
RunContext.photometric_block(self) -> dict | None
    # the block if present, its run_fingerprint matches self.fingerprint AND the corrected mosaic exists;
    # otherwise None, printing "  warning: corrected mosaic ignored: <reason>" when a block or file exists
RunContext.pano_photocorr(self) -> np.ndarray    # corrected mosaic (H, bands, W), un-rotated memmap view

# src/eval_spectra.py
def seam_visibility(ctx, max_pairs=200_000, pano=None) -> dict   # pano=None -> ctx.pano(), as today

# src/eval_photometric.py
def consistency(ctx, model=None) -> dict
    # mismatch(sample_overlaps(ctx, offset=EVAL_OFFSET, flat_only=False), wavelengths, model,
    #          floor=FLOOR × ctx.loader.reflectance_scale) + {"in_sample": True}
def footprint(ctx, model) -> dict
    # {"sam_change_median_deg", "sam_change_p95_deg", "gain_min", "gain_max",
    #  "pixels_checked", "violations", "max_rel_err"}
```

- **`footprint`**, per owned pixel, chunked like M4:
  - the SAM between the lossless and corrected spectra;
  - `expected = correct_pixels(model, lossless, t, ix, iy)`;
  - `violations` = pixels where |corrected − expected| > 1e-6·|expected| in any band (NaN = NaN counts as equal);
  - the gain range from `gain_range`.
- **`evaluate.run`**, for HSI runs, adds:
  - `metrics["M7"] = {"lossless": consistency(ctx), "corrected": … | None, "held_out": block["diagnostics"]["cv"] | None}`;
  - with a valid block: `metrics["M5_photocorr"] = seam_visibility(ctx, pano=ctx.pano_photocorr())` and `metrics["M8"] = footprint(ctx, model)`;
  - otherwise both are `None`. Photo runs get `M7 = None`.
- **`FIELDS`** gains (in this order, empty when not applicable): `m5_photocorr_median_ratio`, `m7_lossless_all`, `m7_photocorr_all`, `m7_heldout_before_all`, `m7_heldout_after_all`, `m7_lossless_sam_median_deg`, `m7_photocorr_sam_median_deg`, `m8_sam_change_median_deg`, `m8_gain_min`, `m8_gain_max`, `m8_violations`.
- **`TEX_COLS`** gains `("M5 corr.", "m5_photocorr_median_ratio", 2)` after `M5 seam ratio`.
- **`_print_summary`** adds the M5-corrected line and the M7 before → after line when present.

- [ ] **Step 1: Write the failing tests** in `tests/test_eval_photometric.py`. First add a session fixture `corrected_photo_hsi_run` to `tests/conftest.py`: a copy of `stitched_photo_hsi_run` with `photometric.run` applied. Tasks 8 and 9 reuse it, and tests copy it before changing anything inside.
  - `test_evaluate_corrected_run`. `metrics.json` has `M5_photocorr`, `M7` (all three parts) and `M8`. `M8["violations"] == 0`. The corrected M7 all-σ is < the lossless one.
  - `test_seams_fade`. `M5_photocorr["median_ratio"] < M5["median_ratio"]` (the corrupted lossless), and it is ≤ `max(1.15 × m5_clean, m5_clean + 0.1)`, where `m5_clean` is M5 of `stitched_hsi_run`.
  - `test_footprint_detects_tamper`. Change one owned pixel of the corrected file by +1 % → `violations == 1`.
  - `test_uncorrected_run_still_evaluates(stitched_hsi_run)`. `M5_photocorr` and `M8` are None, `M7["lossless"]` is present, and the new CSV columns are empty.
  - `test_missing_corrected_file_skipped` (Review Focus 5). Delete `HSI_pano_photocorr.bil` → no crash, the corrected metrics are None, and stdout contains `corrected mosaic ignored`. The same holds with the file present but the block's `run_fingerprint` set to `"0123456789abcdef"`.
  - `test_summarize_mixes_runs`. `--summarize` over a corrected and an uncorrected run gives 2 rows, with `m5_photocorr_median_ratio` filled only for the corrected one.
- [ ] **Step 2: Run** `python -m pytest tests/test_eval_photometric.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** per the Interfaces block, and add `'eval_photometric'` to `hiddenimports`.
- [ ] **Step 4: Run** `python -m pytest tests/ -q`. Expected: all PASS (the existing evaluate tests too).
- [ ] **Step 5: Commit** `feat(evaluate): seam visibility, photometric consistency and correction footprint for corrected runs`.

### Task 8: Figures for corrected runs

**Files:**
- Modify: `src/eval_figures.py`, `src/evaluate.py` (the `make_figures` call)
- Test: `tests/test_eval_figures.py`

**Interfaces:**
- Consumes: Task 7.
- Produces:

```python
PHOTO_FIGURES = ("photometric_model.png", "photometric_seams.png")   # FIGURES (7) unchanged
def photometric_seam_picks(ctx, n=3) -> list[dict]
    # tile pairs that share a seam, ranked by the median |difference| across seam pixel pairs of the
    # lossless preview gray (post-rotation); each {"pair", "centre": (x, y), "mask_idx": (ia, ib), "step"}
def fig_photometric_model(ctx, model, path, plt) -> Path
    # panels: the 2 spectral shapes vs wavelength; exp(field_k) over the sensor (u, v) for k = 1, 2 (with colorbars);
    # tile amplitude a[:, 0] at tile centres on the mosaic layout
def fig_photometric_seams(ctx, path, plt) -> Path
    # 2 rows (lossless / corrected preview) × up to 3 seam crops from photometric_seam_picks
def make_figures(ctx, of, m1, landmarks, m2, m5, out_dir, m5_corr=None, model=None) -> list[Path]
    # seam_visibility.png overlays m5_corr ("corrected", second colour) when given;
    # writes PHOTO_FIGURES only when model is given
```

- [ ] **Step 1: Write the failing tests:**
  - `test_corrected_run_figures(corrected_photo_hsi_run, tmp_path)`. The figures dir equals `sorted(FIGURES + PHOTO_FIGURES)`.
  - The existing `test_all_figures_written` stays unchanged (uncorrected → exactly `FIGURES`).
  - `test_seam_picks_ranked`. The picks are sorted by descending `step`, and every centre lies on a seam between its pair.
- [ ] **Step 2: Run** `python -m pytest tests/test_eval_figures.py -v`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement**, and pass `m5_corr` and `model` from `evaluate.run`.
- [ ] **Step 4: Run** `python -m pytest tests/test_eval_figures.py tests/test_eval_photometric.py -v`. Expected: PASS.
- [ ] **Step 5: Commit** `feat(evaluate): photometric model and before/after seam figures`.

### Task 9: GUI checkbox and "Lossless | Corrected" view toggle

**Files:**
- Modify: `src/gui.py`, `src/modality.py` (`is_hyperspectral`)
- Test: `tests/test_gui_photometric.py` (offscreen Qt, as in `test_landmarks_tool.py`)

**Interfaces:**
- Consumes: Tasks 5–6 (`stitch(..., photometric=)`, `photometric.valid_corrected_preview`).
- Produces:

```python
# src/modality.py
def is_hyperspectral(tiles_dir) -> bool          # folder contains *.bil; never raises
# src/gui.py
Worker(bil, orth, out, name, params, evaluate=False, photometric=False)
ImageViewer.current_path: Path | None            # set by set_image
ImageViewer.add_bar_widget(widget) -> None       # inserted right after the caption
MainWindow.photo_chk                             # QCheckBox
MainWindow.view_lossless_btn, MainWindow.view_corrected_btn   # checkable QToolButtons, exclusive group
MainWindow.show_view(which: str) -> None         # "lossless" | "corrected"; swaps rgb_viewer's image only
MainWindow._refresh_views(out_dir: str, name: str) -> None    # called from _on_done
```

- **Checkbox:** `"Photometric correction (also writes a corrected mosaic)"`, placed next to "Evaluate after stitching". It is off and disabled until `_bil_changed` sees a hyperspectral folder. It is disabled and unchecked for other folders. Tooltip: `Hyperspectral only. Fits tile gains and a shared camera-frame pattern from the overlaps and writes <name>_pano_photocorr.bil; the lossless mosaic is always written too.`
- **View toggle:** `_refresh_views` enables "Corrected" only when `valid_corrected_preview` returns a path. It always selects "Lossless" after a run.

- [ ] **Step 1: Write the failing tests:**
  - `test_photometric_checkbox_follows_modality(qapp, tmp_path)`. Initially unchecked and disabled. Set `bil_edit` to an HSI fixture tiles folder → enabled. Set it to a PNG fixture folder → disabled and unchecked.
  - `test_worker_passes_flag(monkeypatch)`. Monkeypatch `gui.stitcher.stitch` to record its kwargs. `gui.Worker(…, photometric=True).run()` → the recorded `photometric is True`.
  - `test_view_toggle(qapp, corrected_photo_hsi_run)`. After `_refresh_views(str(run), "HSI")`: "Corrected" is enabled and "Lossless" is checked. `show_view("corrected")` → `rgb_viewer.current_path.name == "HSI_pano_photocorr_rgb.png"`, and the seam viewer's path is unchanged. `show_view("lossless")` → `HSI_pano_rgb.png`.
  - `test_view_toggle_disabled_when_file_missing` (Review Focus 5). With an uncorrected run, or a corrected copy whose preview was deleted, "Corrected" is disabled.
- [ ] **Step 2: Run** `python -m pytest tests/test_gui_photometric.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** per the Interfaces block.
- [ ] **Step 4: Run** `python -m pytest tests/ -q`. Expected: all PASS. The offscreen tests are the gate. The user checks the layout by eye in Task 10, when the real runs are viewed.
- [ ] **Step 5: Commit** `feat(gui): photometric correction checkbox and lossless/corrected view toggle`.

### Task 10: Real-data runs and results note

**Files:**
- Create:
  - `Granada Internship/Runs/<YYYY-MM-DD>_photometric/{PedroJose,Inmaculada,RamonCroke}/` (copies);
  - `Granada Internship/Reports/<YYYY-MM-DD>_photometric-results.md` (+ `.csv`, `.tex`, `figures/<YYYY-MM-DD>/`).
- Modify: `Granada Internship/Reports/README.md` (new row)

These are not code changes, so nothing is committed to the repo here. Use the execution date for `<YYYY-MM-DD>`.

- [ ] **Step 1: Copy** the three evaluated baselines into the dated folder. Copying downloads the iCloud-offloaded files (≈ 2.3 GB); confirm with `ls -lO` that no file is `dataless` afterwards. The originals in `Runs/2026-12-02/` must stay untouched.
- [ ] **Step 2: Correct** each copy: `python src/photometric.py --run <copy>`. Expected: exit 0 on all three, and the summary shows held-out mismatch falling (the recon predicts roughly 15→9 %, 11→6 %, 12→8 %). If any run is refused or falls back, **stop and report to the user** before going further. Do not change constants without their OK.
- [ ] **Step 3: Evaluate** each copy: `python src/evaluate.py --run <copy>`. Expected:
  - M4 still 0 mismatches;
  - M1/M2 identical to the 2026-12-02 baseline values (same geometry);
  - M8 violations 0;
  - `M5_photocorr` median below the baselines' 2.38 / 2.96 / 4.09, including at 400 nm.
- [ ] **Step 4: Summarize:** `python src/evaluate.py --summarize <three copies> --out "Reports/<date>_photometric-results.csv"` (this also writes the `.tex`).
- [ ] **Step 5: Write the results note.** Same structure as `2026-12-02_evaluation-results.md`:
  - a before/after table: M5 median and at 400 nm, M7 held-out before → after, inter-tile SAM before → after, M8 SAM change and gain range;
  - the three `photometric_model.png` figures side by side, noting whether the camera-frame saddles agree across artworks (same camera and session setup);
  - one worst-seam before/after crop per artwork;
  - the stated limits (seams fade but don't vanish; the room-light gradient stays).

  Copy the figures to `Reports/figures/<date>/` and add the README row.
- [ ] **Step 6: Update memory.** In `orthostitch-photometric-design`, record the status and headline numbers.

After Task 10, per the chosen execution method:
1. One fresh review of the whole branch (`superpowers:requesting-code-review`), fixing the important findings.
2. `superpowers:finishing-a-development-branch`.
3. Once merged and reported, remind the user of the release to-do (memory `orthostitch-release-todo`).
