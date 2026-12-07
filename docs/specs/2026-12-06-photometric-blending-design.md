# Design: seamless blending for the photometric correction (version 3)

Status: approved by the user 2026-12-06 · branch `feature/photometric`
Builds on: `docs/specs/2026-12-03-photometric-design.md` (versions 1–2).

> Scan-line slopes and the stripe check (2026-12-07): see `2026-12-07-scanline-slopes-design.md`.

## 1. Intent

The user wants the corrected mosaic of a hyperspectral artwork to **look like one
photograph**: no visible tile edges, no tile-to-tile shifts in brightness or colour.
In the user's words (2026-12-06): it should look consistent and smooth even if the
spectra are modified, as long as each spectrum keeps its overall shape; changes to
fine details are acceptable.

### Why the current correction cannot get there

Version 2 learns how each snapshot's brightness and colour were distorted and undoes
it. After it, overlapping tiles still disagree by 9.2 / 5.0 / 7.2 % (Pedro José /
Inmaculada / Ramón Croke, 555–900 nm, all blocks), about 20× the sensor noise.
Measured on 2026-12-06 (scripts in the session scratchpad):

- **Not a shared camera pattern.** Cubic and quartic camera-frame terms explain nothing
  more.
- **Not an additive glare offset.** Adding one per tile pair removes at most 0.4 points.
- **Patchy.** The leftover is correlated over about 30–60 px (correlation 0.5–0.6 at
  32 px, ~0 at 128 px). It is 1.5–2× larger on textured areas, and on Pedro it is
  largest on the bright gilded frame (18 %). Likely causes: varnish and gold reflecting
  differently from each camera position, and small local misalignments (M1 median
  0.47 px, p95 1.9 px).
- **One modelable exception: scan-line flicker on Croke.** A gain per tile and per
  8-line band of the sensor's line axis (y, the pushbroom scan/time axis) cuts Croke's
  held-out mismatch from 7.2 % to 5.0 %. Pedro (9.2 → 8.8 %) and Inmaculada
  (5.0 → 5.2 %) don't show it.

Because the leftover changes from spot to spot, it cannot be predicted from the camera.
It can only be **hidden where the tiles meet**.

## 2. Goals, non-goals, anti-goals

**Goals**
1. Tile edges are not visible in the corrected mosaic of the three artworks at normal
   viewing. M5 (seam visibility) of the corrected mosaic drops clearly below version 2
   (1.94 / 2.14 / 2.32); target ≤ 1.5 on all three.
2. Each pixel's spectrum keeps its overall shape: in the blended zones a pixel moves at
   most as far as the two tiles there disagree (§4.3).
3. Croke's scan-line flicker is corrected; artworks without flicker are left as they are.
4. Everything stays reproducible and invertible from the lossless mosaic plus stored
   parameters (the user's original requirement for the correction).

**Non-goals**
- Moving the seams (approach C) or spreading corrections through whole tiles
  (approach B).
- Gradient-domain (Poisson) stitching.
- Modelling gloss physically; acquisition changes (cross-polarised light, more overlap,
  a white reference per position) belong in the report as advice only.
- Photographic modalities; any change to the lossless mosaic or the geometry.
- New GUI controls.

**Anti-goals** (failure even if the seams vanish)
- Blur or double edges in fine detail inside the overlaps.
- Halos (bright/dark fringes) along strong edges, e.g. the gilded frame.
- Any brightness change across the mosaic at large scale. The blend is local to the
  overlaps; the version-2 tilt fix must stay intact.
- Spectral shapes bent beyond the two tiles' own disagreement.
- Losing the gains-only correction for spectral work.

## 3. Constraints (unchanged from versions 1–2 unless stated)

- Optional and off by default; hyperspectral (ENVI) only; never fails the stitch.
- The lossless mosaic is never modified. The corrected one is clearly labelled.
- Geometry untouched (M1/M2), M4 passes.
- Toggle in CLI and GUI (existing `--photometric` / checkbox); the GUI's
  Lossless | Corrected view (which keeps zoom and pan) shows the new result.
- Memory: stay below the stitch's own peak (≈ 4–4.6 GB on these artworks). Time: at most
  about two extra minutes per artwork on this machine.
- Feature branch; no Claude/Anthropic attribution in commits.

## 4. Design

### 4.1 Pipeline

The photometric step becomes:

1. Sample overlaps and fit the version-2 model (unchanged).
2. **Scan-line gains** (§4.2): fit a per-tile profile along the line axis on what
   version 2 leaves; keep it only if it helps on held-out data.
3. Guards (data, plausibility, benefit) as in version 2, applied to the full gain model.
4. **Blend** (§4.3): compute each tile's smooth blend map and write the corrected mosaic.
5. Store everything (§4.4) and print the summary.

Progress sub-steps gain "fitting scan-line gains" and "blending the overlaps".

### 4.2 Scan-line gains

Model (version 3):

    log G_t(x, y, b) = Σ_k [a_{t,k} + c_k · m(u, v)] · s_k[b]  +  ℓ_t(y) · σ[b]

- ℓ_t(y): one profile per tile along the sensor's line axis y (ENVI BIL lines = scan
  order). Piecewise linear over bins of `LINE_BIN` = 8 lines (measured), smoothed by a
  second-difference penalty.
- **Gauge per tile:** zero mean and zero linear slope over the lines. Constant and slope
  already belong to the tile amplitude and to the shared camera terms; letting the
  profiles carry them would reopen the tilt ambiguity fixed in version 2.
- Lines with no overlap data get ℓ = 0 (ridge), i.e. no correction there.
- σ[b]: achromatic (1 in every band) by default; the first spectral shape s_1 if the
  held-out check prefers it. The builder measures both; the choice is recorded.
- **Fit:** a second stage on the residual log ratios of the version-2 training blocks.
  A joint refit is the builder's call if it measurably helps.
- **Keep rule:** keep the profiles only if the 2-fold held-out "all" mismatch improves
  by at least `LINE_MIN_GAIN` (relative; starting value 5 %, set by measurement). In
  each fold both stages (version-2 model, then profiles) are refitted on the training
  half only. The decision and both numbers are stored. Expected: kept on Croke, dropped
  on Inmaculada, Pedro borderline.
- The plausibility guard covers the line term: G range is checked at every line bin,
  not only on the 9 × 9 sensor grid, which would miss a single flickering bin.

### 4.3 Blending the overlaps (approach A)

Principle: **fine detail always comes from the tile that owns the pixel (as in the
lossless mosaic); only the smooth brightness/colour difference between overlapping
tiles is faded across the overlap.**

For every tile t, on its canvas box (`tile_maps`):

1. **Gains-corrected canvas image** C_t(p, b): the tile's own rounded source pixel
   (exactly what the lossless mosaic would show if t owned p), multiplied by
   exp(−log G_t). Footprint F_t = canvas pixels whose source pixel lies inside tile t.
2. **Feather weights** w_t(p) = distance from p to the edge of F_t (distance transform),
   normalised over the tiles covering p: W_t = w_t / Σ_u w_u. The fade therefore spans
   the whole overlap (most overlaps are 150–250 px wide; the narrowest are 26–71 px).
3. **Smooth pair difference** for every overlapping pair (t, u), per band:
   r_tu = log C_t − log C_u on pixels where both are valid. Then
   S[r_tu] = a **robust, edge-aware smoothing** at scale `BLEND_SIGMA` px.
   - Pixels at strong edges (where 0.5–2 px misalignments create spikes), below `FLOOR`,
     NaN, or outliers are given no weight.
   - Normalised convolution keeps the result defined everywhere in the overlap; it falls
     back to a wider scale where support is thin.
   - This is what prevents halos: misalignment spikes never enter the blend.
4. **Blend map** of tile t: o_t(p, b) = Σ_{u≠t} W_u(p) · S[r_tu](p, b). It is 0 wherever
   t is the only tile, and fades to 0 at the edge of every overlap. What is applied is
   the stored coarse grid, bilinearly interpolated (§4.4). Pixels more than one grid
   cell from any overlap are therefore exactly the gains-only values; within one cell
   of an overlap edge the interpolated map is already fading to 0.
5. **Corrected pixel** at p owned by t (label):
   corrected = lossless × exp(−log G_t(ix, iy) − o_t(p)).

Why this works: on both sides of any seam the smooth level equals the weighted consensus
of the tiles there. For two tiles the remaining step across the seam is exactly
r − S[r], the fine-scale difference only. Seams vanish wherever the seam lies, and the
large-scale brightness is untouched because each overlap is handled on its own (no
chaining across the mosaic).

Spectra: a pixel's spectrum is the owner's measured spectrum times a smooth factor that
moves it towards the neighbours' spectra at the same spot. Its shape cannot move further
than the tiles' own disagreement there (checked, §6).

`BLEND_SIGMA`: chosen by measurement on the three artworks from {4, 8, 16} px, starting
at 8 (below the 30–60 px scale of the leftover patches). It trades seam removal (M5)
against halo risk.

**Gains-only output:** `photometric.py --run DIR --no-blend` writes the version-2-style
correction (with the line term if kept). The block records `blend.applied`. No GUI
control: the GUI always blends.

**Failure of the blend** (an exception in steps 1–5): write the gains-only correction,
record `blend.applied: false` with a warning, and print it. The gains-only result is a
valid correction on its own.

### 4.4 Outputs and parameters

- `<name>_pano_photocorr.bil/.hdr`: header description starts "PHOTOMETRICALLY CORRECTED
  AND BLENDED (not lossless)" when blended. It must keep the existing
  "PHOTOMETRICALLY CORRECTED" prefix, which `corrected_problem` checks.
- `<name>_pano_photocorr_rgb.png`: unchanged (lossless stretch).
- **New sidecar `<name>_pano_photocorr_blend.npz`:** the blend maps o_t of every tile on
  a coarse canvas grid over its box.
  - The corrected file is computed from **exactly** what is stored (bilinear
    interpolation of the grid is part of the definition). Corrected = lossless ×
    exp(−log G − o) is then reproducible and invertible from the lossless mosaic +
    block + sidecar alone.
  - Grid spacing ≤ `BLEND_SIGMA`/2. A compact spectral representation (e.g. a few
    components) is allowed if what is stored is what is applied. Target size: a few
    percent of the mosaic.
- `placement.json` → `photometric` block, `version: 3`:
  - `line_gains` {axis, bin, spectral form, profiles by tile, kept, held-out numbers};
  - `blend` {applied, method, sigma, grid, robust-smoothing settings, sidecar file,
    summary stats};
  - new constants in `constants`.
  - Version-1/2 blocks still read (no line gains, no blend).
- **Housekeeping:** re-stitch and re-run remove the sidecar with the other corrected
  files. A blended block whose sidecar is missing or damaged makes the corrected mosaic
  "unusable" (GUI toggle off, evaluate skips it with a warning), as for a damaged
  mosaic today.

## 5. Approaches considered

Picked by the user: **A, blend across the overlaps** (2026-12-06).

| Approach | Why not chosen |
|---|---|
| B: spread the leftover into each tile with smooth per-tile maps | Changes brightness deep inside tiles; the maps can add up to a large-scale drift (the version-1 problem); more complex and slower. |
| C: re-route seams through agreeing areas, short fade | Seams still show where two tiles disagree across the whole overlap; most complex. Can be added later if a seam through a face still shows. |

Within A (my call):
- **Plain feathering** of the full signal would blur and double fine detail (0.5–2 px
  misalignments). Rejected.
- **A full Laplacian-pyramid blend** (Burt & Adelson; enblend) would also work, but its
  coarse levels still mix misalignment spikes into halos, and it is more machinery.
- **Robust two-band blending** of the smooth difference only (above) gives the same
  seam removal while keeping fine detail and avoiding halos by construction. Chosen.

## 6. Measurement and acceptance

On the three artworks (copies of the 2 Dec stitches, as for versions 1–2):

| Check | Pass condition |
|---|---|
| Seams | M5 of the corrected mosaic ≤ 1.5 on all three and clearly below version 2; previews show no tile edges (user's judgement on the before/after figures). |
| Spectral shape | In blend zones, the angle between blended and gains-only spectrum ≤ the angle between the overlapping tiles' smooth spectra there (+0.5° tolerance) for ≥ 99 % of pixels. "Smooth spectra" = each tile's gains-corrected values low-passed at `BLEND_SIGMA`. Report median/p95 of the total change vs lossless (M8). |
| Fine detail | Detail is only rescaled by the smooth blend factor, never smoothed: high-frequency energy (e.g. Laplacian) of blended / gains-only in blend zones within ±5 % in aggregate, and per pixel equal to the blend factor up to rounding. |
| Halos | A halo measure along strong edges inside overlaps (defined by the builder) shows no fringes. Report it; zoomed figure on Pedro's frame. |
| No large-scale change | log(blended / gains-only) has no plane component across the canvas (corner factors within ±2 %) and is 0 outside overlaps. |
| Reproducible / invertible | M8 rebuilds every owned pixel from lossless + block + sidecar within the existing tolerance (0 violations) and recovers the lossless values. |
| Line gains | Croke: held-out mismatch improves (≈ 7.2 → ≈ 5 %) and the term is kept; dropped where it doesn't help. |
| Unchanged | M1, M2, M4 identical; lossless file untouched; `--no-blend` matches version 2 (+ line term). |
| Cost | Extra time ≤ ~2 min per artwork; peak memory below the stitch's own. |

The gains-only comparison mosaics come from `--no-blend` runs on separate copies.
Results go to a dated note in `Reports/` with a README row: before/after previews
(version 2 vs 3, zoomed on Croke's face, Pedro's frame and an Inmaculada seam) and the
table above.

## 7. Testing (synthetic fixture)

Extend the HSI fixture with:
- patchy per-tile multiplicative differences in the overlaps (a few smooth bumps of
  ~40 px per tile);
- a scan-line flicker profile on one tile;
- a sharp high-contrast edge crossing an overlap with a 1 px misalignment.

Tests:
1. Blending removes seam steps: M5 of the fixture close to 1.
2. Pixels covered by one tile, more than one grid cell from any overlap, are exactly the
   gains-only values.
3. No halo at the misaligned edge.
4. Spectral-shape bound holds.
5. The sidecar reproduces the file exactly and inverts to the lossless values.
6. The flicker profile is recovered and kept; on a flicker-free fixture it is dropped.
7. `--no-blend` output equals the version-2 formula.
8. NaN and holes behave as today.
9. Stale sidecar removal; a missing sidecar disables the corrected view.
10. Version-2 blocks still load.
11. Progress messages include the two new sub-steps.

## 8. Left to the builder

- The robust smoothing method and its thresholds (edge mask, outlier rounds, fallback
  scale).
- `BLEND_SIGMA` from {4, 8, 16} by measurement; grid spacing and sidecar format; any
  spectral compression.
- `LINE_BIN`, smoothing weight, achromatic vs first-shape, `LINE_MIN_GAIN`, and
  whether to refit jointly.
- Chunking (bands/tiles) to meet the memory bound; metric names for the new checks.
- Fixture details.

## 9. Calls made by Claude (open to correction)

- **Settled in the builder check** (done by Claude reading the doc cold):
  - refit both stages per fold for the line-term keep rule;
  - gain range checked at every line bin;
  - exact gains-only values only beyond one grid cell from an overlap;
  - definition of the tiles' smooth spectra;
  - fine detail is rescaled, not smoothed (checked in aggregate and per pixel);
  - gains-only comparisons come from `--no-blend` copies.

- **Blending is part of the existing correction.** The GUI's Corrected view shows it;
  `--no-blend` (CLI only) gives the gains-only version for spectral work. Proposed with
  A.
- **The scan-line term is included, gated by a held-out check.** Proposed with A.
- **Sidecar file**, so the blended result stays reproducible and invertible from the
  lossless mosaic; storing nothing would force re-reading every tile to check or undo it.
- **Robust two-band blending** rather than plain feathering or a full pyramid (§5).
- **Halos are treated as a failure,** not a trade-off.
- **If the blend fails, the gains-only correction is written** with a warning, instead
  of nothing.
