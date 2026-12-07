# Scan-line term: per-tile slopes and a stripe check — Design

Date: 2026-12-07
Status: approved in conversation on 2026-12-07 (design as proposed; the stripe check gates the
term, option A). The gate's statistic was refined by a prototype; see Approaches.
Builds on: `2026-12-06-photometric-blending-design.md` §4.2 (scan-line gains).

## Why

The scan-line term models lamp flicker during the pushbroom scan. It fits a smooth brightness
profile along each tile's sensor rows and is kept only if the held-out mismatch between tiles
drops by at least 5 %. Today each tile's profile must have zero mean and zero slope. Under that
gauge the term was dropped on all three artworks (held-out without → best with):

- Pedro: 8.4 → 10.7 %;
- Inmaculada: 4.7 → 6.3 %;
- Croke: 6.6 → 6.3 %.

Only the slope common to all tiles is the same thing as the camera-frame field's linear v-term;
the tiles' own slopes are observable from the overlaps. With only the common slope pinned, the
held-out mismatch improves past the keep rule on all three:

- Croke: 6.61 → 4.73 %;
- Pedro: 8.42 → 7.19 %;
- Inmaculada: 4.71 → 4.43 %.

The user's goal: the corrected mosaic should look like one large photograph.

## Goals, non-goals, anti-goals

- **Goal:** each tile's scan-line profile may have its own slope; the slope common to all tiles
  stays with the camera pattern.
- **Goal:** a stripe check that gates the term.
- **Non-goals:** no change to the gain model, the blending, σ, the sidecar, or the GUI.
- **Anti-goal:** stripes or ramps painted across a tile by a profile learned from something local
  in one overlap (gloss, a misregistered edge).

## The risk the check addresses

The keep rule's held-out test uses a 32 px checkerboard of overlap blocks. A local patch in one
overlap (view-dependent gloss, a sheen ramp) is present in both halves, so the test confirms it.
A row profile, however, applies to the tile's whole rows, so it paints the patch across the tile.

The prototype (synthetic layouts of the test suite, 1 % noise) shows the case: a ramp that only
one neighbour sees improves the checkerboard test by 38 %.

## Approaches

- **Gate or report** (asked): A, the check gates the term (chosen by the user), or B, it is only
  reported.
- **Which check** (builder, prototyped):
  - "No neighbour pair may get worse" (first proposal): rejected. When a pair is held out, an edge
    tile's profile must be extrapolated, and pairs that already agree well get large relative
    changes. On real drift, pair 7-8 went 0.41 → 1.13 %.
  - Per-tile scores (each tile's held-out pairs pooled): rejected. A pair mixes two tiles, so the
    score marks correct corner tiles as worse (−20 %, −12 %) and the sheen tile as good (+34 %).
  - Pooled leave-one-pair-out with the gain model kept fixed: rejected. The strip ramp passed
    (+28 %): the shared camera terms compromise with the local ramp, and the profiles "repair"
    that compromise in a way that carries over to the other pair.
  - **Chosen: pooled leave-one-pair-out, refitting the gain model and the profiles without each
    pair.** Prototype, held-out gain with the profiles:

    | Case | Gain | Outcome |
    | --- | --- | --- |
    | Real per-tile drift | +51 % | kept |
    | True flicker | +51 % | kept |
    | Strip ramp seen by one neighbour | −1 % | rejected |
    | Sheen ramp on one side of a centre / edge tile | −3 / −4 % | rejected |
    | Gloss bump on an edge tile | −3 % | rejected |

## Design

1. **Gauge.** Each tile's interpolated profile has zero mean over its sensor rows (as now). The
   tiles' slopes are free, but their average over the tiles is zero. The soft penalties change
   accordingly (a mean penalty per tile, plus a penalty on the sum of the slopes over tiles),
   followed by the exact gauge: subtract each tile's mean and the common slope.
2. **Stripe check** for a scan-line form f, "each neighbour pair held out in turn":
   - For every overlapping pair with at least `STRIPE_MIN_BLOCKS` = 30 blocks, refit the gain
     model and the profiles (form f) on all other blocks.
   - Collect that pair's residuals with and without the profiles.
   - Pool the residuals over all pairs and compare the robust mismatch (all bands), exactly as
     `cross_validate` does.
   - The fit is the run's own (the same `use_field` as its cross-validation).
3. **Keep rule.** A form is kept only if:
   - its checkerboard held-out mismatch is at least `LINE_MIN_GAIN` (5 %) below the mismatch
     without profiles (as now), and
   - its stripe check is too.

   Among such forms the one with the lowest checkerboard mismatch is kept; otherwise there is no
   term. The stripe check runs only for forms that pass the first test.
4. **Record and print.** The block's `line_gains` gets `stripe_check`: per form checked, the
   pooled held-out mismatch without/with, the number of pairs, the worst pair (tile names) and
   its mismatch without/with. The command prints one line, and the GUI log shows the step.
5. **Constants.** `STRIPE_MIN_BLOCKS = 30` is added to the block's `constants`.
6. **Cost.** On the artworks, one gain fit takes 0.17–0.33 s and one profile fit 0.04 s. With
   26–37 pairs that is about 6–14 s per checked form.

## Known limits

- **Pooled, not per tile.** A mix of real drift on most tiles and a local sheen on one tile
  passes (prototype: +51 %); that one tile keeps a wrong ramp. The worst pair is recorded so it
  can be seen.
- **Rows that only one neighbour sees cannot be confirmed.** A profile feature there gains
  nothing in the stripe check (it cannot help a pair it was not fitted on), so it counts against
  the gate rather than for it.

## Acceptance

- **Tests:**
  - per-tile drift is followed (fails with today's gauge);
  - the gauge is exact (zero mean per tile, zero common slope, slopes free);
  - the stripe check confirms real drift and rejects the strip ramp, while the checkerboard test
    accepts that ramp;
  - it rejects a one-sided sheen;
  - the keep rule needs both tests;
  - the command records the check and drops the term when it fails;
  - existing tests stay green.
- **Real artworks** (fresh copies, default command):
  - per form: checkerboard held-out without/with, the stripe check, kept or not;
  - per-tile slopes;
  - M5 against the 2026-12-06 σ = 4 runs;
  - M8 violations = 0, M1/M2/M4 identical;
  - time.

  Where the term is kept, crops show no visible stripes or ramps. Otherwise stop and report.
- **Report:** a dated note in `Reports/` with a README row.

## Left to the builder

- **Names:** of the helper that lists the forms passing the first test, and of the result keys
  (they follow `line_gains`' existing `heldout_all_without/with`).
- **Pair key:** how a pair's blocks are selected (unordered tile pair).
- **Tolerances:** if a fixture shows that `STRIPE_MIN_BLOCKS` or the test values don't separate
  the cases, decide with numbers and record a ruling.

## Outcome (2026-12-07)

- **Real artworks:** the term was kept on none.
  - Inmaculada: rejected by the stripe check.
  - Pedro and Croke: passed both held-out tests, but the profiles (±20–50 %, peaks up to
    +120 %) failed the plausibility range. The old gauge gave profiles of the same size.
    Report: `Reports/2026-12-07_scanline-slopes.md`.
- **Final review:** found that the zero mean per tile, taken over *all* rows, lets the fit
  swing the end rows that no overlap block sees.
  - A kept synthetic drift gets ±35–45 % errors at the end rows of edge tiles.
  - On Croke this produced the +122 % spike. Without it, Croke's profiles would pass every
    check while still swinging ±26 % inside the tiles.
- **User decision ("Opt-in (A)"):** the scan-line term is opt-in (`run(..., scan_lines=True)`,
  `--scan-lines`), with the per-tile slopes and the stripe check behind the switch. The
  end-row swing is a known limit of the switched-on term.
- **Review fixes:**
  - the stored gauge text;
  - the stripe check skips pairs that are a tile's only link to the rest (`pairs_skipped`);
  - README wording.
