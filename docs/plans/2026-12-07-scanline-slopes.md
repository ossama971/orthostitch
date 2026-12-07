# Scan-line term: per-tile slopes and a stripe check — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let each tile's scan-line profile carry its own slope (only the slope common to all
tiles stays pinned), and keep the term only if a stripe check (each neighbour pair held out in
turn) also confirms it.

**Architecture:** `fit_line_gains` changes its gauge. A new `stripe_check` refits the gain model
and the profiles without each neighbour pair and pools the held-out residuals like
`cross_validate`. `choose_line_term` requires both held-out tests. `run()` records the check in
`line_gains`.

**Tech Stack:** Python 3, numpy, scipy.sparse, pytest.

**Spec:** `docs/specs/2026-12-07-scanline-slopes-design.md` (builds on
`docs/specs/2026-12-06-photometric-blending-design.md` §4.2).

## Global Constraints

- Branch `feature/scanline-slope` (cut from `feature/photometric`).
- Commit messages carry no Claude/Anthropic attribution (no `Co-Authored-By`, no "Generated
  with" lines).
- The repo is on the iCloud-synced Desktop. Before any git operation that rewrites files, run:
  `find .git -type f -flags +dataless | while read f; do cat "$f" >/dev/null; done`.
- The first keep test is unchanged: the checkerboard held-out mismatch must drop by at least
  `LINE_MIN_GAIN` = 0.05. The stripe check uses the same threshold.
- `STRIPE_MIN_BLOCKS` = 30. Pairs with fewer blocks are not held out, but are still used for
  fitting.
- The stripe check refits with the run's own `use_field` (the same as its cross-validation), and
  runs only for forms that pass the first test.
- Stored profiles keep their format; old blocks (no `stripe_check`) still read.
- No change to the gain model, blending, σ, sidecar or GUI.
- Optional, hyperspectral only, never fails the stitch; the lossless mosaic is never modified.
- Anything written for the PI goes to `Granada Internship/Reports/` as a dated markdown file
  with a row in its README.

## Review Focus

1. **A run that fell back to no camera-frame quadric** (`use_field` False): the stripe check must
   refit with that setting. Task 2: `test_stripe_check_refits_with_the_runs_field_setting`.
2. **Too few checkable pairs** (two tiles, tiny overlaps): pairs below `STRIPE_MIN_BLOCKS` are not
   held out; with none left the check has no numbers and the term is not kept. Task 2:
   `test_stripe_check_holds_out_only_pairs_with_enough_blocks` and the `None` case in
   `test_choose_line_term_needs_both_held_out_tests`.
3. **A form that passes the checkerboard test but not the stripe check, next to one that passes
   both:** the one passing both is kept. Task 2: `test_choose_line_term_needs_both_held_out_tests`.
4. **Mixed real and local effects** (a known limit): the pooled check passes, and the worst pair
   is recorded so it can be seen. Task 2 records it; Task 3 reports it per artwork.
5. **Time on mosaics with many tiles:** linear in the number of pairs (one gain fit and one
   profile fit each). Task 3 measures it.

---

### Task 1: Per-tile slopes in the scan-line fit

**Files:**
- Modify: `src/photometric.py` (`fit_line_gains`: penalties, exact gauge, docstring)
- Test: `tests/test_photometric_fit.py`, `tests/test_photometric_cli.py`
  (`test_scan_line_flicker_is_corrected_and_kept`: its truth's gauge)

**Interfaces:**
- Produces: `fit_line_gains(samples, model, h, rows=None, floor=FLOOR, form="flat",
  bin_lines=None) -> np.ndarray (n_tiles, n_nodes)`. The signature is unchanged. Each tile's
  profile has zero mean over rows 0..h−1, and the tiles' slopes average to zero.

- [ ] **Step 1: Write the failing tests** (in `tests/test_photometric_fit.py`, scan-line
  section). Replace `test_line_gains_have_zero_mean_and_slope_per_tile` with the second test
  below.

```python
DRIFT_SLOPES = np.array([0.08, -0.05, 0.0, 0.06, 0.02, -0.07, 0.04, 0.0, -0.03])
NAMES9 = [f"t{i}" for i in range(9)]


def _drift(t, x, y):
    """Achromatic brightness drift along each tile's scan (sensor rows), its own slope per tile."""
    t, y = np.asarray(t), np.asarray(y, float)
    return np.outer(DRIFT_SLOPES[t] * (y - 255.5) / 511.0, np.ones(SHAPE.size))


def test_line_gains_follow_per_tile_drift():
    s = _seen_through(_layout_samples(GRID3), _drift)
    model, _ = fit(s, 512, 512, NAMES9, WL4)
    before = mismatch(s, WL4, model)["robust_sigma"]["all"]
    lined = with_line_gains(model, fit_line_gains(s, model, 512, form="flat"), "flat")
    assert before > 0.015 and mismatch(s, WL4, lined)["robust_sigma"]["all"] < 0.5 * before


def test_line_gains_have_zero_mean_per_tile_and_no_common_slope():
    s = _seen_through(_layout_samples(GRID3), _drift)
    model, _ = fit(s, 512, 512, NAMES9, WL4)
    lines = fit_line_gains(s, model, 512, form="flat")
    y = np.arange(512.0)
    slopes = []
    for t in range(9):
        p = _profile(lines, t, y)
        assert abs(p.mean()) < 1e-10
        slopes.append(np.polyfit(y, p, 1)[0])
    assert abs(np.mean(slopes)) < 1e-12 and np.ptp(slopes) * 511 > 0.05
```

  In `tests/test_photometric_cli.py::test_scan_line_flicker_is_corrected_and_kept`, the truth now
  keeps its slope. The difference of two tiles' profiles is no longer slope-free, so:

  `truth -= truth.mean()    # the gauge: no mean per tile (the two tiles' slopes differ)`

- [ ] **Step 2: Run them to verify they fail**

  Run: `python3 -m pytest -q -p no:cacheprovider tests/test_photometric_fit.py -k "drift or common_slope"`

  Expected: 2 FAIL. Prototype under today's gauge: mismatch 1.79 → 1.60 %, not < 0.90 %; and
  every slope is 0.

- [ ] **Step 3: Implement the gauge in `fit_line_gains`**
  - Drop the per-tile slope penalty from `per_tile`.
  - Add `1e3 * outer(s_all, s_all)` with `s_all = np.tile(c_slope, T)` to
    `np.kron(np.eye(T), per_tile)` (both scaled by `m` in `solve`).
  - Exact gauge: subtract each tile's mean, and from every tile the mean over tiles of
    `(yc @ (B @ lines[t])) / (yc @ yc)` times `nodes_c`.
  - Docstring: the slope common to all tiles is the camera-frame field's linear v-term; the
    tiles' own slopes are observable.

- [ ] **Step 4: Run the scan-line tests**

  Run: `python3 -m pytest -q -p no:cacheprovider tests/test_photometric_fit.py tests/test_photometric_cli.py -k "line or flicker or drift or slope"`

  Expected: PASS. This includes `test_line_gains_explain_scan_line_flicker`,
  `test_line_gains_stay_small_without_flicker` (< 0.005) and the command-level flicker test
  (corr > 0.98, max error < 0.03).

- [ ] **Step 5: Commit**

```bash
git add src/photometric.py tests/test_photometric_fit.py tests/test_photometric_cli.py
git commit -m "feat(photometric): per-tile scan-line slopes, only the common slope pinned"
```

### Task 2: Stripe check gating the term

**Files:**
- Modify: `src/photometric.py`:
  - `STRIPE_MIN_BLOCKS`, `stripe_check`, `line_candidates`;
  - `choose_line_term(cv_without, cv_with, stripe)`;
  - `run()`, `_constants`.
- Test: `tests/test_photometric_fit.py`, `tests/test_photometric_cli.py`

**Interfaces:**
- Consumes: Task 1's `fit_line_gains`; `fit`, `with_line_gains`, `_residuals`, `_stats`.
- Produces:
  - `STRIPE_MIN_BLOCKS = 30`.
  - `stripe_check(samples, h, w, tiles, wavelengths, use_field, form, floor=FLOOR) -> dict`,
    with keys:
    - `heldout_all_without`, `heldout_all_with` (pooled robust mismatch, all bands; `None`
      when no pair is checkable);
    - `pairs` (int);
    - `worst_pair` (`[name, name]` or `None`, the largest increase), with
      `worst_pair_without` and `worst_pair_with`.
  - `line_candidates(cv_without, cv_with) -> list[str]`: the forms whose checkerboard mismatch is
    ≥ `LINE_MIN_GAIN` below, best first.
  - `choose_line_term(cv_without, cv_with, stripe) -> str | None`. `stripe` is
    `{form: stripe_check result}`. It returns the first candidate whose stripe check also
    improves by ≥ `LINE_MIN_GAIN`.
  - The block's `line_gains["stripe_check"] = {form: result}` for each checked form.
    `"STRIPE_MIN_BLOCKS"` goes into `constants`.

- [ ] **Step 1: Write the failing tests** (`tests/test_photometric_fit.py`). Replace
  `test_choose_line_term_keeps_only_clear_gains` with the first test below.

```python
from photometric import STRIPE_MIN_BLOCKS, line_candidates, stripe_check  # noqa: E402

STRIP3 = [(0, 0), (350, 0), (700, 0)]


def _noisy(s, sd=0.01, seed=3):
    rng = np.random.default_rng(seed)
    return replace(s, mi=s.mi * np.exp(rng.normal(0, sd, s.mi.shape)),
                   mj=s.mj * np.exp(rng.normal(0, sd, s.mj.shape)))


def _one_side_ramp(tile, side):
    """A sheen ramp along the rows that `tile` sees on one side of its sensor only."""
    def log_gain(t, x, y):
        t, x, y = np.asarray(t), np.asarray(x, float), np.asarray(y, float)
        on = (t == tile) & ((x < 170) if side == "left" else (x > 340))
        return np.outer(np.where(on, 0.12 * (y - 255.5) / 511.0, 0.0), np.ones(SHAPE.size))
    return log_gain


def _gain(r):
    return (r["heldout_all_without"] - r["heldout_all_with"]) / r["heldout_all_without"]


def test_choose_line_term_needs_both_held_out_tests():
    cv = lambda a: {"after": {"robust_sigma": {"all": a}}}  # noqa: E731
    sc = lambda b, a: {"heldout_all_without": b, "heldout_all_with": a}  # noqa: E731
    assert LINE_MIN_GAIN == 0.05 and STRIPE_MIN_BLOCKS == 30
    both = {"flat": cv(0.090), "shape1": cv(0.094)}
    assert line_candidates(cv(0.100), {"flat": cv(0.097), "shape1": cv(0.094)}) == ["shape1"]
    assert line_candidates(cv(0.100), both) == ["flat", "shape1"]
    assert choose_line_term(cv(0.100), both, {"flat": sc(0.1, 0.09), "shape1": sc(0.1, 0.09)}) == "flat"
    assert choose_line_term(cv(0.100), both, {"flat": sc(0.1, 0.097), "shape1": sc(0.1, 0.09)}) == "shape1"
    assert choose_line_term(cv(0.100), both, {"flat": sc(0.1, 0.097), "shape1": sc(None, None)}) is None
    assert choose_line_term(cv(0.100), {"flat": cv(0.097)}, {"flat": sc(0.1, 0.05)}) is None


def test_stripe_check_confirms_real_drift():
    s = _noisy(_seen_through(_layout_samples(GRID3), _drift))
    r = stripe_check(s, 512, 512, NAMES9, WL4, True, "flat")
    assert r["pairs"] == 20 and _gain(r) > 0.25                     # prototype: +51 %


def test_stripe_check_rejects_a_ramp_only_one_neighbour_sees():
    s = _noisy(_seen_through(_layout_samples(STRIP3), _one_side_ramp(0, "right")))
    names = ["t0", "t1", "t2"]
    cv0 = cross_validate(s, 512, 512, names, WL4, True)["after"]["robust_sigma"]["all"]
    cv1 = cross_validate(s, 512, 512, names, WL4, True, lines="flat")["after"]["robust_sigma"]["all"]
    assert (cv0 - cv1) / cv0 > LINE_MIN_GAIN                        # the checkerboard is fooled
    assert _gain(stripe_check(s, 512, 512, names, WL4, True, "flat")) < LINE_MIN_GAIN


def test_stripe_check_rejects_a_sheen_on_one_side_of_a_tile():
    s = _noisy(_seen_through(_layout_samples(GRID3), _one_side_ramp(4, "left")))
    assert _gain(stripe_check(s, 512, 512, NAMES9, WL4, True, "flat")) < 0


def test_stripe_check_holds_out_only_pairs_with_enough_blocks(monkeypatch):
    s = _seen_through(_layout_samples(FLICKER_LAYOUT), _flicker)
    counts = np.unique(np.minimum(s.ti, s.tj) * 100 + np.maximum(s.ti, s.tj), return_counts=True)[1]
    monkeypatch.setattr(photometric, "STRIPE_MIN_BLOCKS", int(counts.min()) + 1)
    assert stripe_check(s, 512, 512, NAMES4, WL4, True, "flat")["pairs"] == counts.size - 1
    monkeypatch.setattr(photometric, "STRIPE_MIN_BLOCKS", int(counts.max()) + 1)
    r = stripe_check(s, 512, 512, NAMES4, WL4, True, "flat")
    assert r["pairs"] == 0 and r["heldout_all_with"] is None and r["worst_pair"] is None


def test_stripe_check_refits_with_the_runs_field_setting(monkeypatch):
    s = _seen_through(_layout_samples(FLICKER_LAYOUT), _flicker)
    seen, real = [], photometric.fit
    monkeypatch.setattr(photometric, "fit", lambda *a, **kw: seen.append(a[5]) or real(*a, **kw))
    stripe_check(s, 512, 512, NAMES4, WL4, False, "flat")
    assert seen and not any(seen)
```

  In `tests/test_photometric_cli.py`:
  - `test_cli_corrects_run`: add `assert c["STRIPE_MIN_BLOCKS"] == 30`.
  - `test_scan_line_flicker_is_corrected_and_kept`: add
    `sc = lg["stripe_check"]["flat"]`, then
    `assert sc["pairs"] >= 4 and sc["heldout_all_with"] < (1 - photometric.LINE_MIN_GAIN) * sc["heldout_all_without"]`.
  - New test:

```python
def test_line_term_needs_the_stripe_check(tmp_path, stitched_flicker_hsi_run, monkeypatch):
    run = _copy(stitched_flicker_hsi_run, tmp_path)
    flat = {"heldout_all_without": 0.05, "heldout_all_with": 0.05, "pairs": 4,
            "worst_pair": None, "worst_pair_without": None, "worst_pair_with": None}
    monkeypatch.setattr(photometric, "stripe_check", lambda *a, **kw: dict(flat))
    block = photometric.run(run)
    assert block["line_gains"]["kept"] is False and "flat" in block["line_gains"]["stripe_check"]
    assert PhotometricModel.from_dict(block).lines is None
```

- [ ] **Step 2: Run them to verify they fail**

  Run: `python3 -m pytest -q -p no:cacheprovider tests/test_photometric_fit.py tests/test_photometric_cli.py -k "stripe or choose_line or flicker or cli_corrects"`

  Expected: FAIL (ImportError for `stripe_check`, `line_candidates`, `STRIPE_MIN_BLOCKS`).

- [ ] **Step 3: Implement**
  - Constants: `STRIPE_MIN_BLOCKS = 30` next to the `LINE_*` constants.
  - `stripe_check`:
    - Pair id per block: `np.minimum(ti, tj) * n_tiles + np.maximum(ti, tj)`.
    - `_, valid, ci, cj = _residuals(samples, None, floor)`.
    - For every pair with ≥ `STRIPE_MIN_BLOCKS` blocks:
      - `model, _ = fit(samples, h, w, tiles, wavelengths, use_field, rows=~m, floor=floor)`;
      - the profiles from `fit_line_gains(..., rows=~m, form=form)`;
      - the pair's rows of `_residuals` without and with the profiles go into two pooled arrays.
    - `_stats(...)["robust_sigma"]["all"]` over the held-out blocks, both ways.
    - The worst pair is the largest increase of its own robust mismatch.
  - `line_candidates` and the new `choose_line_term` as above.
  - `run()`:
    - after `cv_lines`, take `candidates = line_candidates(cv, cv_lines)`;
    - if any, `step("checking the scan-line gains for stripes (each neighbour pair held out)")`;
    - `stripe = {f: stripe_check(samples, h, w, tiles, wl, fallback is None, f, floor=floor) for f in candidates}`;
    - `form = choose_line_term(cv, cv_lines, stripe)`;
    - `lines_info["stripe_check"] = stripe`;
    - the "used" / "not used" lines add `stripe check A -> B (n pairs)` for the form shown.
  - `_constants`: add `"STRIPE_MIN_BLOCKS"`.

- [ ] **Step 4: Run the tests, then the whole suite**

  Run: the Step 2 command, then `python3 -m pytest -q -p no:cacheprovider`

  Expected: PASS. Suite at HEAD before this plan: 209 passed.

- [ ] **Step 5: Commit**

```bash
git add src/photometric.py tests/test_photometric_fit.py tests/test_photometric_cli.py
git commit -m "feat(photometric): stripe check (each neighbour pair held out) gates the scan-line term"
```

### Task 3: Real artworks, docs and report

**Files:**
- Outside the repo:
  - `Runs/2026-12-07_scanline-slopes/`: copies, `run.sh`, `measure_slopes.py`, `make_figures.py`;
  - `Reports/<date>_scanline-slopes.md` (+ `figures/<date>/`, a row in `Reports/README.md`).
- Repo:
  - `README.md` (the scan-line bullet of the photometric section);
  - `docs/specs/2026-12-06-photometric-blending-design.md` (one pointer line under the title).

**Interfaces:**
- Consumes: Tasks 1–2 (the block's `line_gains`, with `stripe_check`). No new code interfaces.

- [ ] **Step 1: Prepare copies.** For PedroJose, Inmaculada and RamonCroke, copy
  `Runs/2026-12-06_photometric-tilt/<a>/` to `Runs/2026-12-07_scanline-slopes/<a>/`. Leave out
  `*_photocorr*` and keep `evaluation/landmarks.json`.

- [ ] **Step 2: Run** under `/usr/bin/time -l`: `python3 src/photometric.py --run <dir>` (default:
  blended, σ = 4), then `python3 src/evaluate.py --run <dir>`.

  Expected:
  - M1, M2 and M4 identical to `Runs/2026-12-06_photometric-blend/<a>_s4`;
  - M8 `violations == 0`;
  - the log prints the stripe-check line for every checked form.

- [ ] **Step 3: Write and run `measure_slopes.py`.** Per artwork:
  - checkerboard held-out without, and with each form;
  - the stripe check for each checked form (pooled without/with, pairs, worst pair);
  - kept and form;
  - per-tile slope over the tile height in %, from the stored profiles (linear fit over rows
    0..h−1), when kept;
  - M5 corrected against `<a>_s4` (2026-12-06, term dropped) and lossless;
  - M8;
  - seconds and peak RSS against `<a>_s4`.

  Save `measure_slopes.json` and print one table.

- [ ] **Step 4: Figures.**
  - Where the term is kept: each tile's profile along its rows.
  - Crops of lossless | v3 without the term (`<a>_s4`) | v3 with it, at the tile with the
    largest profile range, at the lossless stretch.
  - If a stripe or ramp is visible where the term was kept, stop and report to the user.

- [ ] **Step 5: Docs and report.**
  - README bullet: each tile's profile may carry its own slope (the common one belongs to the
    camera pattern). It is kept only if it improves the held-out agreement on held-out patches
    and on held-out neighbours (the stripe check).
  - Spec pointer: `> Scan-line slopes and the stripe check: see
    2026-12-07-scanline-slopes-design.md.`
  - Results note for the PI with a README row. It covers:
    - what changed and why (the prototype table);
    - the per-artwork table;
    - the figures;
    - the known limits (pooled check; rows one neighbour sees);
    - cost.

- [ ] **Step 6: Commit the repo docs**

```bash
git add README.md docs/specs/2026-12-06-photometric-blending-design.md
git commit -m "docs(photometric): per-tile scan-line slopes and the stripe check"
```

---

### Final review fixes (user decision 2026-12-07: "Opt-in (A)")

- **Scan-line term opt-in.**
  - `run(..., scan_lines=False)` and `--scan-lines`. When off, `line_gains` records
    `tried: false` and the term is not fitted.
  - Tests: `test_scan_line_term_is_off_by_default`. The flicker test goes through
    `--scan-lines`; the other scan-line tests pass `scan_lines=True`.
- **Stored gauge text:** `GAUGE` says the slopes average to zero over the tiles
  (`test_cli_corrects_run`).
- **Stripe check skips pairs that are a tile's only link to the rest**, recorded as
  `pairs_skipped` (`test_stripe_check_skips_pairs_that_would_cut_a_tile_off`). The strip-ramp
  test now checks the gate: the term is not kept.
- **README:** opt-in, pooled check, known limit (rows no overlap sees).
