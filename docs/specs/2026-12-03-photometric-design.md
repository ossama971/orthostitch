# Optional Photometric Correction (`photometric`) — Design

> Version 3 (blending, scan-line gains): see `2026-12-06-photometric-blending-design.md`.

Date: 2026-12-03
Status: draft for approval. Implementation plan: to follow in `docs/plans/`.

## Intent

OrthoStitch is being prepared for publication. Its original contribution is
**lossless, ortho-anchored stitching of hyperspectral (many-channel) tiles**.
The supervisors agreed on two additions. The first, a quantitative evaluation,
is done (`docs/specs/2026-11-29-evaluation-design.md`). This document covers the
second: an **optional photometric correction** that gives the tiles a uniform
look. You switch it on or off, and with it off nothing changes.

The evaluation set the "before" numbers. Seams are 2.4–4.1× more visible than
ordinary pixel-to-pixel texture (M5 median ratio: Pedro José 2.38, Inmaculada
2.96, Ramón Croke 4.09), with a ~16× spike at 400 nm. The correction must lower
this without touching geometry and without silently replacing the lossless
mosaic.

The literature (Goldman, TPAMI 2010; Hugin's photometric optimiser; PTGui's
"Optimize now") is a starting point, not a recipe. Measurements on our own data
(below) showed that their central assumptions don't hold here:
- lens vignetting is negligible on this camera;
- the response curve is not unknown: the HSI data are already linear reflectance;
- a gain per image per colour channel is the wrong shape for 121 bands.

What dominates instead is **one fixed brightness pattern in the camera frame,
shared by every snapshot**, plus a gain per tile. Both vary with wavelength
along **two shared spectral shapes**. That model, the explicit choice of the
unobservable reference level, and the lossless-preserving, invertible workflow
are the contribution's content for the paper.

## Goals

1. A separate **`photometric` step** that corrects a finished hyperspectral
   OrthoStitch run folder. It writes a clearly labelled corrected mosaic **next
   to** the lossless one and stores every parameter needed to reproduce or undo
   the correction.
2. An **on/off toggle in both the command line and the GUI**, off by default.
   - With it off, the outputs are bit-identical to today's and M4 passes.
   - With it on, both mosaics are written.
3. A **GUI view toggle** ("Lossless | Corrected") that switches the result
   preview between the two mosaics of a corrected run.
4. **Before/after measurement** with the existing `evaluate` command:
   - M5 seam visibility per band on both mosaics;
   - a new photometric-consistency metric (M7), including the spectral angle
     between overlapping tiles;
   - a report of how much the correction changed the spectra (M8).
5. Results on the three hyperspectral artworks, computed on copies of the
   evaluated baseline runs, and written up for the PI.

## Non-goals

- Photographic modalities (PNG/TIFF/JPG/NEF). They come later as a follow-up
  (user decision). The reasons:
  - NEF tiles are decoded to 8-bit gamma-encoded sRGB (`modality.py`), and
    PNG/JPG/TIFF are already processed, so "value × gain" doesn't hold.
  - A linear 16-bit NEF decode would be needed, but only for the correction,
    since the default lossless output must not change.
  - The DSLR needs its own overlap measurements (likely real lens vignetting).

  The model's form doesn't depend on the band count, so it carries over.
- A lens vignetting model (measured negligible, §Measurements).
- The additive gloss/flare offset (measured real but secondary; future work).
- A free gain field per tile.
- Flattening the room-light gradient that is fixed to the painting, or anchoring
  the level to the orthoimage. Overlaps cannot observe either. The ortho may later
  serve as an independent check, never as a fit target.
- Blending or feathering seams. Every output pixel still comes from exactly one
  source tile, with the same Voronoi seams.
- Any change to registration, geometry or the lossless mosaic.
- A GUI action to correct an existing folder without re-stitching. The command
  line covers that.

## Anti-goals (failure even if it "works")

- A corrected mosaic that replaces, overwrites, or could be mistaken for the
  lossless one.
- Any change to the default (correction off) outputs or to geometry (M1/M2).
- Hiding seams by bending spectra. Guarded by:
  - the two-shape spectral model;
  - reporting the inter-tile spectral angle (M7) and the spectral change the
    correction introduced (M8).
- A correction that makes things worse without saying so. Guarded by a
  cross-validated check: if held-out consistency doesn't improve, nothing is
  written.
- A photometric failure that fails a stitch.

## Constraints and facts

- **Data.** HSI tiles are ENVI BIL float32 **reflectance** (`reflectance scale
  factor = 1.0`), 512×512×121 bands at 400–1000 nm, one camera (serial
  100121-69).
  - Shutter (1.70 ms), gain (0) and frame rate are identical in every tile header
    of all three artworks, so exposure differences are not the cause.
  - The response is linear. Goldman's hardest unknown, the response curve, does
    not exist here.
- **Acquisition.** The camera moves on a gantry. The lamps (two types) stand on
  fixed tripods (setup photos in `Data/Medium/Retrato de Pedro José…/Fotos y
  vídeos`). The user confirms the lighting was fixed for all snapshots, so each
  snapshot sees the painting under different lighting relative to its own frame.
  The white reference was taken once per session.
- **Run folders** hold:
  - `placement.json`: per-tile homographies `homographies_T_H` (pre-rotation
    canvas), `distortion_k1_k2`, `rotation_k`, `canvas_before_rotation`,
    `pano_to_ortho_H` and `provenance`;
  - the lossless `<name>_pano.bil/.hdr`, `<name>_pano_rgb.png`, `seam_map.png`.
- **Geometry rebuild.** `eval_context.load_run` rebuilds canvas, labels and the
  rounded per-tile maps from `placement.json` with the stitcher's own code and
  checks the canvas matches. `eval_context.run_fingerprint` hashes the geometry.
  The photometric step reuses both.
- **iCloud.** The baseline run folders `Runs/2026-12-02/*` are partly offloaded
  ("dataless"). Reading them triggers a download. Disk space is no longer
  tight (254 GB free).

## Measurements (recon, 2026-12-03)

**Method.**
- **Sampling.** Every overlapping tile pair of the three evaluated runs.
  - Sample 8×8 canvas blocks that both tiles see, 6 px away from tile borders.
  - Use exactly the stitch's nearest-neighbour source pixels.
  - Keep the flattest half of the bright blocks (500–900 nm mean > 0.01).
- **Statistic.** Fit candidate gain models to the log ratio log Iᵢ − log Iⱼ per
  band and report the held-out mismatch:
  - robust σ = 1.4826·MAD;
  - 2-fold cross-validation on a 32-px canvas checkerboard.
- **Gauge.** Every model sets the overall level and the translation tilt by a
  sum-to-zero condition (Goldman 2010 §5.2).

Scripts and raw results: `Granada Internship/Runs/2026-12-03_photometry-recon/`.
Block-mean noise floor: 0.5 / 0.3 / 0.3 %.

**1. Spatial model** (held-out mismatch, all bands, band-shared gains):

| Model | Pedro | Inmaculada | Croke |
|---|---|---|---|
| none | 15.5 % | 10.6 % | 12.1 % |
| one gain per tile | 13.5 % | 8.2 % | 9.2 % |
| one gain per tile + shared radial lens vignetting* | 12.3 % | 8.0 % | 8.5 % |
| **one gain per tile + shared camera-frame quadric** | **9.8 %** | **6.9 %** | **7.9 %** |
| + shared camera-frame quartic instead | 9.6 % | 7.2 % | 7.7 % |
| free gain plane per tile | 9.4 % | 6.8 % | 6.5 % |

\* fitted with an extra outlier round; vignetting at the corners is ≈1 % (Pedro,
Inmaculada) and non-physical (rising, 1.09) on Croke.

- **The pattern is the same on all three paintings.** The shared camera-frame
  field is a saddle of about ±10–20 %. It is brighter at both ends of the scan
  (line) axis and darker at both ends of the slit (sample) axis. That's why an
  isotropic radial model finds nothing.
- **The free per-tile planes are this same effect in disguise.** Their slopes
  vary linearly with the tile's position in the mosaic. That is exactly how a
  shared camera-frame quadric shows up once the unobservable painting-frame part
  is removed. As free fields they imply implausible 0.2–3× swings inside one
  tile.
- **Physical cause:** the white reference was taken **once per session**
  (confirmed by the user, 2026-12-03) under the fixed lamps. Reflectance =
  raw / white, so the lamps' pattern on the white reference is imprinted on every
  snapshot in camera coordinates. Since each painting point lands at a different
  sensor position in each snapshot, the tiles disagree there.

**2. Spectral model** (spatial model: gain per tile + shared quadric):

| Option | 400–450 nm | 455–550 | 555–900 | 905–1000 | inter-tile spectral angle, median / p90 |
|---|---|---|---|---|---|
| none | 31 / 22 / 22 % | 21 / 17 / 15 % | 13 / 9 / 11 % | 14 / 8 / 10 % | 3.8° / 8.5°, 2.3° / 5.0°, 2.5° / 9.2° |
| one gain for all bands | 17 / 14 / 12 % | 11 / 9 / 8 % | 8.6 / 5.8 / 7.1 % | 10 / 6.5 / 8.3 % | unchanged |
| **two shared spectral shapes** | **12.5 / 8.3 / 10.2 %** | **9.6 / 7.1 / 7.1 %** | **8.0 / 5.0 / 6.5 %** | **8.9 / 3.8 / 6.7 %** | **2.6° / 5.7°, 1.3° / 3.6°, 2.0° / 5.0°** |
| every band free | 11.5 / 8.1 / 9.4 % | 9.2 / 6.8 / 7.0 % | 8.1 / 5.3 / 6.4 % | 8.7 / 3.8 / 6.5 % | 2.2° / 5.1°, 1.2° / 3.2°, 1.6° / 4.9° |

(Pedro / Inmaculada / Croke.)
- **The per-tile spectral gain is nearly rank-1.** The leading singular value
  holds 98 / 94 / 90 % of the energy, and two shapes hold > 99 %.
- **The leading shape is stronger in the blue and weaker in the NIR**
  (relative to 650 nm: 1.3–1.6 at 450 nm, 0.4–0.7 at 950 nm). That is
  consistent with a changing mix of two lamp types.
- **One gain for all bands cannot reduce the 2–4° spectral disagreement**
  between overlapping tiles at the same spot.

**3. Additive offset (gloss/flare).** Per pair, gain + offset beats gain alone
by 0.2–1.4 points. The offset is 0.003–0.02 reflectance and nearly flat between
550 and 850 nm. It is real but secondary: out of scope here (future work).

**4. Limits.**
- **About 5–9 % mismatch remains** with the best models, roughly 10× sensor
  noise (view-dependent gloss, finer lighting structure, sub-pixel
  misregistration on texture). Seams will fade, not vanish.
- **Overlaps can never observe two things** (Goldman §5.2):
  - the overall level of each band;
  - any brightness field fixed to the painting, such as the real room-light
    falloff.

## Approaches considered

| | Approach | Trade-off |
|---|---|---|
| **1 (chosen)** | Separate `photometric` step on a finished run folder (like `evaluate`). The stitch calls it at the end when the toggle is on. | The lossless code path is untouched, so the default stays bit-identical by construction. Existing runs (the evaluated baselines) can be corrected without re-stitching. Mirrors the tested evaluate design and is easy to test alone. Costs one reload of the tiles (seconds for HSI). |
| 2 | Inside `stitch()` after assembly, while the tiles are in memory | Slightly faster. Puts the correction into the lossless pipeline, can't correct existing runs, harder to test. |
| — (dropped) | Correct the tiles before stitching | Registration would run on altered images, which risks changing geometry (breaks M1/M2 unchanged). |

Literature, as used:
- **Goldman:** the image-formation view, the two-round outlier rejection, and
  the explicit scale/tilt ambiguity analysis that motivates our gauge.
- **Hugin:** the staged fit with plausibility checks and fallback, the
  half-diagonal radius normalisation, the robust loss and flat-sample preference.
- **PTGui** corrects vignetting, exposure, white balance and flare: we measured
  vignetting as negligible and flare as secondary, and 121 bands replace white
  balance.
- **Not used:** an EMoR response curve (the data are linear) and per-image
  radiance unknowns (the fit is pairwise, as in Hugin).

## Design

### 1. Model

For tile *t*, sensor pixel (*x*, *y*) and band *b* with wavelength λ_b:

- **Sensor coordinates** are normalised as in Hugin:
  - u = (x − cₓ)/ρ and v = (y − c_y)/ρ;
  - c = ((w−1)/2, (h−1)/2) is the tile centre (`stitcher.Geom.from_shape`);
  - ρ = √((w/2)² + (h/2)²) is the half-diagonal.
- **Gain:**

      log G_t(u, v, b) = Σ_{k=1..2} [ a_{t,k} + c_{k,1}·u + c_{k,2}·v + c_{k,3}·u² + c_{k,4}·u·v + c_{k,5}·v² ] · s_k[b]

- **Captured value** = true value × G. The **corrected value** = captured value / G.

| Parameter | Shape | Meaning |
|---|---|---|
| s_k | 2 × n_bands | shared spectral shapes, orthonormal over bands; sign fixed so that Σ_b s_k[b] ≥ 0 |
| a_{t,k} | n_tiles × 2 | per-tile amplitude of each shape |
| c_{k,·} | 2 × 5 | shared camera-frame pattern (u, v, u², uv, v²) for each shape |

- **No constant term in the field.** It is absorbed by a_{t,k}.
- **Linear terms are in the field, fixed by the tilt gauge (changed 2026-12-06).**
  Under translation a linear camera-frame term and tile gains that rise
  steadily across the mosaic fit the overlaps equally. Version 1 left the
  linear terms out (Goldman's choice, made for symmetric lens vignetting). That
  put the whole trend into the tile gains and so added a brightness ramp across
  every real mosaic: up to 1.4–1.7× at one end (§2, Calls made by Claude).
  Blocks written by version 1 hold a 2 × 3 field; it is read as the quadric with
  zero linear terms, so their corrected mosaics stay reproducible.
- **Quadric, not quartic.** The quartic overfits on Inmaculada (§Measurements 1).

### 2. Reference level (gauge) — user decision: tile average

Overlaps determine only ratios between tiles. The level is fixed so that **the
geometric mean of G over all tiles and all sensor pixels is exactly 1 in every
band**. For each k:

    mean_t a_{t,k} + mean_{sensor px} (c_{k,1}u² + c_{k,2}uv + c_{k,3}v²) = 0

So each band's average level across the tiles stays as captured, and no tile is
privileged (Goldman's geometric-mean exposure). The room-light gradient fixed
to the painting stays in the data: it isn't a seam, and overlaps cannot see it.

**Tilt gauge (2026-12-06).** Overlaps cannot see a brightness ramp across the
mosaic either. The fit therefore keeps the tile amplitudes free of any linear
trend over the tile layout, and the linear camera terms carry what the
overlaps say. The correction then never adds a ramp across the mosaic: the
large-scale brightness stays as captured, like the room-light gradient.
- The trend directions come from the samples themselves: for each tile, the
  (u, v) at which one fixed canvas point falls on its sensor (the tile-graph
  least-squares fit of the linear design columns). This handles tiles that are
  rotated against the canvas (Croke's are turned 180° from Pedro's).
- A direction in which the tiles hardly spread (`TILT_MIN_SPREAD` = 0.1 of the
  main one, e.g. across a single row) cannot show a linear term; that term is
  held at 0 instead.

### 3. Fit

1. **Samples.** For every tile pair whose canvas boxes (`tile_maps`) intersect:
   - take 8×8 canvas blocks where both tiles' **rounded** source pixels (the
     exact stitch maps) lie ≥ 6 px inside the tile;
   - per block, store each tile's mean spectrum and the block centre in each
     tile's (u, v);
   - keep blocks whose registration-range mean (`stitcher.select_bands`,
     500–900 nm) exceeds 0.01 × reflectance scale factor in both tiles; of
     those, keep the flattest half by within-block coefficient of variation;
   - cap at 1,500 blocks per pair (seeded RNG);
   - a (block, band) value enters the log only if both tiles exceed
     `FLOOR` = 0.004 × reflectance scale factor.
2. **Stage 1, per band** (Goldman's two rounds):
   - least squares on D_b = log Iᵢ − log Iⱼ with the design (+tile i, −tile j
     amplitudes; shared linear + quadric terms at (uᵢ, vᵢ) minus at (u_j, v_j))
     and the gauge rows of §2 (sum of the amplitudes; tilt);
   - drop the worst 10 % |residuals| of that band, refit.
3. **Stage 2.** SVD of the stage-1 parameter matrix (rows: amplitudes and field
   coefficients; columns: bands). s₁, s₂ = the top two right singular vectors.
4. **Stage 3.** Joint least squares of a and c with s fixed (the Kronecker normal
   equations, as in the recon), with the same outlier round.
5. **Gauge** (§2). Bands without any valid block get s_k[b] ≈ 0, i.e. no
   correction.
6. **Diagnostics.** The whole fit (stages 1–5) is repeated in a 2-fold spatial
   cross-validation (32-px canvas checkerboard). Recorded:
   - held-out mismatch before/after per region (400–450, 455–550, 555–900,
     905–1000 nm, all);
   - inter-tile spectral angle before/after (median, p90);
   - number of pairs and blocks, the energy captured by the two shapes, and
     timings.
7. **Guards** (Hugin-style plausibility, with fallback):
   - **Data.** At least 2 pairs and 200 blocks. A tile with no sampled pair gets
     amplitude 0 (the gauge mean) and is named in a warning.
   - **Plausibility.** G must lie in [1/3, 3] at every tile, sensor corner and
     band. If it doesn't, refit without the camera-frame quadric (gain per tile
     and the linear camera terms, with two shapes; fallback
     `no_camera_quadric`). If it still doesn't, refuse. The same fallback is
     used when the overlaps cannot see the quadric (`FIELD_MIN_CONDITION`).
   - **Benefit.** The held-out "all bands" mismatch after must be lower than
     before. If it isn't, refuse.
   - **Refusing** means no corrected files are written, a clear message is shown,
     and the CLI exits with code 2. The stitch outputs are always complete.

### 4. Apply and outputs

1. **Corrected values.** Read the lossless mosaic back (`RunContext.pano()`,
   pre-rotation view of the memmap). For every owned canvas pixel, take its tile
   `label` and its **rounded** source pixel from `tile_maps`, compute log G at that
   source pixel, and multiply the spectrum by exp(−log G).
   - Compute in float64, store float32, in row chunks.
   - Holes stay 0; NaN stays NaN.
2. **Mosaic file.** Rotate by `rotation_k` and write
   `<name>_pano_photocorr.bil/.hdr` with `envi_io.write_bil`, using the lossless
   header as template (wavelengths, units, reflectance scale factor). The header
   description starts with **"PHOTOMETRICALLY CORRECTED (not lossless)"**, then
   names the model and points to the `photometric` block of `placement.json`.
3. **Preview file.** `<name>_pano_photocorr_rgb.png`: pseudo-RGB with **the same
   per-channel stretch limits as the lossless preview**, so the two previews are
   directly comparable. `stitcher.pseudo_rgb` gains an optional `limits`
   argument; without it the output is unchanged.
4. **Parameters.** `placement.json` gains a `"photometric"` block, written by
   atomic replace (temp file + `os.replace`). It holds:
   - `model`: `"camera-field (linear + quadric) + tile-gain, 2 spectral shapes"`,
     `version: 2` (version 1, until 2026-12-05: quadric only);
   - `run_fingerprint`: the geometry this correction belongs to;
   - `formula`: `corrected = captured * exp(-sum_k (a[t][k] + c[k]·[u, v, u², uv, v²]) * s[k][band])`;
   - normalisation: centre, ρ, monomial order;
   - `wavelengths`, `spectral_shapes`, `tile_amplitudes` (by tile name),
     `camera_field`;
   - `gauge`: the level and tilt gauges of §2 in words;
   - `files`, `fallback_used`, `warnings`, `diagnostics` (step 6 of §3), `date`,
     `orthostitch_version`;
   - `constants`: the sampling, fit and guard constants the correction was made with.

   The step also prints a short summary to the log (and so to the GUI's progress
   panel): held-out mismatch before → after, inter-tile spectral angle before →
   after, fallback and warnings.

   Undoing the correction (captured = corrected × G) restores the data to float
   rounding (~1 part in 10⁷). The exact original always sits next to it.
5. **Re-running.** Running `photometric` again replaces the corrected files and
   the block.
6. **Staleness.** `stitch()` writes a fresh `placement.json` without the block.
   At the start of its output stage it also removes
   `<name>_pano_photocorr.bil`, `.bil.hdr` and `<name>_pano_photocorr_rgb.png` if
   present, and logs it. Readers (GUI, evaluate) use a corrected mosaic only when
   the block exists and its `run_fingerprint` matches the current geometry.

### 5. Command line

```
python src/photometric.py --run OUT_DIR [--tiles DIR] [--ortho PATH]   # correct a finished run
python src/stitcher.py ... --photometric [--evaluate]                  # stitch, correct, evaluate
```

- `stitch(..., photometric=False)` gains the flag.
- **Order:** stitch outputs → photometric → evaluate, so the evaluation sees both
  mosaics.
- **Failures:**
  - any exception or refusal in the photometric step is caught and logged, and
    the stitch is reported successful (as with `--evaluate`);
  - non-hyperspectral runs are refused with "photometric correction is
    implemented for hyperspectral (ENVI) runs only";
  - CLI exit codes: 0 done, 2 refused or unusable run.

### 6. GUI

- **Checkbox.** "Photometric correction (also writes a corrected mosaic)" sits
  next to "Evaluate after stitching". It is off by default and enabled only when
  the tiles folder is detected as hyperspectral. Its tooltip says the lossless
  mosaic is always written as well.
- **Worker.** Passes the flag to `stitch()`.
- **View toggle.** "Lossless | Corrected" in the pseudo-RGB viewer's bar.
  - "Corrected" is enabled only when a valid corrected preview exists
    (fingerprint match).
  - Switching swaps only the preview image. The seam map stays.
  - It shows **Lossless** by default.

### 7. Evaluation additions

`evaluate.run` detects a valid corrected mosaic and adds:

- **M5 on the corrected mosaic** (`M5_photocorr`, same function, per band +
  median ratio).
- **M7 photometric consistency**, for the lossless and, when present, the
  corrected data:
  - Per-band log ratio between overlapping tiles on the §3 block sampler.
    Evaluation uses all bright blocks (no flatness filter) and a grid offset by
    4 px from the fit grid.
  - Reported as robust σ per region plus the inter-tile spectral angle
    (median, p90).
  - Labelled in-sample. The held-out numbers come from the fit diagnostics in
    the `photometric` block, and `metrics.json` copies them.
- **M8 correction footprint:**
  - per-pixel spectral angle between corrected and lossless spectra (median,
    p95);
  - range of G;
  - a **reproducibility check**: every owned pixel of the corrected file equals
    lossless × exp(−log G) recomputed from the stored parameters, within float32
    rounding (report max relative error and violations).
- **Unchanged:** M1/M2/M3/M4 stay computed on the lossless data. M1/M2 are
  unaffected by construction, because geometry is untouched.
- **`metrics.csv` / `--summarize`** gain columns for M5 corrected, M7 lossless /
  corrected (all-bands σ, SAM median) and M8. They are empty for runs without a
  correction.
- **Figures:**
  - `seam_visibility.png` overlays the corrected curve (before/after);
  - new `photometric_model.png`: the two spectral shapes, the camera-frame field
    of each shape over the sensor, and per-tile amplitudes on the mosaic layout;
  - new `photometric_seams.png`: lossless vs corrected crops at the worst seams.

### 8. Real-data validation (not unit tests)

1. **Setup.** Copy `Runs/2026-12-02/{PedroJose,Inmaculada,RamonCroke}` to a new
   dated `Runs/` folder, so the evaluated baselines stay pristine. Then run
   `photometric` and `evaluate` there.
2. **Report:**
   - M5 before/after per band and median;
   - M7 held-out and in-sample;
   - M8;
   - the camera-field pattern compared across the three artworks (same camera
     and setup should give similar saddles; a transfer test applying one
     artwork's field to another is optional).
3. **Write-up.** A dated results note in `Reports/` with a README row, as for the
   evaluation.

### 9. Testing

Extend `tests/conftest.py::write_hsi_fixture` with an optional ground-truth
photometric corruption: per-tile amplitudes, a camera-frame quadric and two
spectral shapes over its 6 bands, applied to each cropped tile before writing.
The fixture's 2×2 grid gives 6 overlapping pairs. If that leaves the
camera-frame quadric poorly determined (notably its u·v term), the builder
switches the photometric tests to a 3×2 grid of crops.

| Test | Pass condition |
|---|---|
| Off by default | A stitch without the flag writes no `_photocorr` files and no `photometric` block. M4 passes. |
| Recovery | On the corrupted fixture, the corrected mosaic matches the uncorrupted scene up to the gauge factor (relative error ≤ 2 % on owned pixels away from tile borders). Recovered G matches the truth after gauge alignment. |
| Seams | M5 of the corrected mosaic ≈ M5 of an uncorrupted stitch, and clearly below the corrupted lossless M5. |
| Reproducibility | M8 check: corrected = lossless × exp(−log G) from stored parameters, 0 violations. |
| Gauge | The geometric mean of G over tiles and sensor = 1 per band (from the stored block). |
| Geometry untouched | Geometry keys and fingerprint of `placement.json` are identical before and after `photometric`. |
| Staleness | Re-stitching removes `_photocorr` files and the block. A fingerprint mismatch disables the GUI toggle and evaluate's corrected metrics. |
| Refusals | Photo run → clear message, exit 2. Forced implausible fit (monkeypatched) → fallback, then refusal; no files written. Held-out guard → refusal. |
| Isolation | A photometric exception during `stitch(..., photometric=True)` leaves a complete, successful stitch. |
| GUI (offscreen Qt) | Checkbox present, off, disabled for photo folders. View toggle disabled without a corrected preview, enabled with one, and swaps the preview path. |
| Evaluate | A corrected run adds M5_photocorr, M7 (both) and M8. An uncorrected run still evaluates with empty new columns. `--summarize` mixes both. |

## Decisions by the user (2026-12-03)

- **Spectral model: two shared spectral shapes** (low-rank), not one gain for
  all bands nor every band free.
- **Reference level: tile average** (geometric mean over tiles and sensor = 1
  per band), not a reference tile or the ortho.
- **Output: both files** when on. The lossless mosaic is always written, and
  the corrected one sits next to it with its own preview. The GUI gets a
  "Lossless | Corrected" view toggle.
- **Architecture: a separate step** on a finished run folder, called by the
  stitch when the toggle is on.
- **Scope: hyperspectral only.** The GUI checkbox is enabled only for
  hyperspectral folders, and photographic modalities are a follow-up
  (see Non-goals for why).
- **Acquisition fact:** the white reference was taken once per session, which
  explains the shared camera-frame pattern.
- **Plausibility guard widened to 1/3–3× (2026-12-05).** On real data the
  original 0.5–2× guard rejected the camera-frame model on Pedro José: its
  darkest tile reaches G = 0.42 at 400 nm, at a sensor edge covered by overlaps
  (the per-band recon already put that tile at 0.58 in the blue). With the
  field, held-out mismatch is 8.2 % vs 11.5 % without it, so the cross-validated
  benefit check is the main safety net and the range only stops wild fits.
- From the request:
  - off by default, bit-identical when off;
  - corrected output clearly labelled, parameters stored;
  - geometry untouched;
  - toggle in CLI and GUI;
  - before/after with `evaluate` (M5 per band + spectral fidelity);
  - hyperspectral first;
  - feature branch; no Claude attribution in commits.

## Calls made by Claude (open to correction)

- **Tilt gauge (2026-12-06), after the user's report** that one end of every
  corrected mosaic (the right on Pedro José and Inmaculada, the forehead side on
  Croke) looked blown out. Measured on the version-1 outputs:
  - a straight ramp across the canvas explained 66–79 % of the whole correction
    map, worth 0.69–1.43× (Pedro), 0.79–1.29× (Inmaculada) and 0.79–1.28×
    (Croke) between corners at 650 nm;
  - on the lossless mosaic, Pedro's gilded frame and Inmaculada's backdrop show
    no matching steps; Inmaculada's backdrop even gained a 0.3 log step at a
    seam where the lossless one is continuous;
  - in camera coordinates the ramp points the same way on all three artworks
    (along sensor +y), although Croke's tiles are rotated 180° on the canvas
    against the other two. A room-light effect would point anywhere; one fixed
    to the camera belongs in the camera pattern.

  Fix: linear camera terms plus the tilt gauge (§1, §2). The overlaps are fitted
  as well as before; only the unobservable ramp is no longer invented. If wrong
  (a real exposure drift that rose steadily across the scan), that ramp would
  stay in the corrected mosaic, as it is in the lossless one.

- **Spatial model:** gain per tile + one shared camera-frame quadric. The
  following are left out:
  - free per-tile gain fields (they fit the overlaps but imply non-physical
    0.2–3× swings inside a tile; Croke would gain ~1.4 points);
  - lens vignetting (negligible);
  - the additive gloss/flare offset (secondary).
- **Fixed constants** (`photometric.py` module constants, recorded in the block,
  not GUI-tunable):
  - two spectral shapes;
  - field degree 2;
  - sampling constants from the recon (8 px blocks, 6 px margin, flattest half,
    1,500 blocks per pair, FLOOR 0.004);
  - guard range [1/3, 3] (widened from [0.5, 2.0] by the user on 2026-12-05; see
    Decisions).
- **The cross-validated benefit guard refuses to write a correction that
  doesn't help.** It doesn't write one anyway with a warning.
- **Parameters live in `placement.json`**, as the request suggested, written
  atomically. `stitch()` deletes stale `_photocorr` files of the same name.
- **The corrected preview reuses the lossless preview's stretch limits.**
- **GUI:** the view toggle defaults to Lossless.
- **Evaluation naming:**
  - M7 = photometric consistency (in-sample in `evaluate`, held-out from the
    fit);
  - M8 = correction footprint and reproducibility check.
- **Real-data runs go to copies** of the baseline run folders, never the
  baselines themselves.
- **Builder check** was done by Claude reading as the builder (no separate
  reviewer agent), as for the evaluation spec.

## Left to the builder

- module split (e.g. `src/photometric.py` for fit/apply and an
  `eval_photometric.py` for M7/M8);
- function names;
- figure styling;
- exact CSV column names;
- GUI widget placement within the existing cards.
