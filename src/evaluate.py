"""Evaluate a finished OrthoStitch run: metrics M1-M6, landmarks, figures.

    python src/evaluate.py --run OUT_DIR [--tiles DIR] [--ortho PATH]
                           [--landmarks keep|auto|FILE] [--n-landmarks 20]
                           [--mm-per-px X] [--no-figures]
    python src/evaluate.py --summarize RUN_DIR [RUN_DIR ...] --out table.csv

Writes OUT_DIR/evaluation/{metrics.json, metrics.csv, landmarks.json, figures/}.
Never modifies the stitch outputs.
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_context import RunError, load_run, run_fingerprint
from eval_ortho import (auto_landmarks, landmarks_match_run, load_landmarks, ortho_frame,
                        save_landmarks, similarity, tre)

STALE = ("{what} was made for a different stitch of this folder "
         "(re-stitched since); {action}")
from eval_overlap import overlap_alignment
from eval_spectra import lossless_exhaustive, seam_visibility

# one flat CSV row per run; mm columns always present (empty without a scale)
FIELDS = (
    "artwork", "modality_bands", "tiles", "anchored_tiles", "hole_pct", "k1", "k2",
    "internal_pair_rms_px", "ortho_overlay_rms_px", "total_seconds", "peak_rss_mb",
    "m1_n_patches", "m1_n_failed", "m1_median_px", "m1_rms_px", "m1_p95_px",
    "m1_median_mm", "m1_rms_mm", "m1_p95_mm",
    "m2_n_total", "m2_n_accepted", "m2_mean_px", "m2_sd_px", "m2_median_px", "m2_max_px",
    "m2_mean_pct_diag", "m2_sd_pct_diag", "m2_mean_mm", "m2_sd_mm",
    "m3_nmi", "m3_ncc", "m4_pixels_checked", "m4_mismatches", "m4_bit_exact",
    "m5_median_ratio", "landmark_source", "mm_per_px",
    # optional photometric correction (hyperspectral; empty when not applicable)
    "m5_photocorr_median_ratio", "m7_lossless_all", "m7_photocorr_all",
    "m7_heldout_before_all", "m7_heldout_after_all", "m7_lossless_sam_median_deg",
    "m7_photocorr_sam_median_deg", "m8_sam_change_median_deg", "m8_gain_min",
    "m8_gain_max", "m8_violations",
)


def resolve_scale(out_dir, mm_per_px=None, fingerprint=None):
    """mm per pano px: explicit argument > evaluation/scale.json > None.

    With a fingerprint, a scale.json saved for another stitch is ignored."""
    if mm_per_px:
        return float(mm_per_px)
    f = Path(out_dir) / "evaluation" / "scale.json"
    if f.is_file():
        data = json.loads(f.read_text())
        if fingerprint is not None and data.get("run_fingerprint") != fingerprint:
            print("  warning: " + STALE.format(what="evaluation/scale.json",
                                               action="mm not reported; set the scale again"))
            return None
        v = data.get("mm_per_px")
        return float(v) if v else None
    return None


def _run_facts(ctx):
    """M6: facts recorded by the stitcher."""
    rep = ctx.report
    prov = rep.get("provenance") or {}
    w, h = rep["canvas_before_rotation"]
    return {"artwork": rep["artwork"], "modality_bands": rep.get("modality_bands"),
            "tiles": len(rep["tiles"]), "anchored_tiles": len(rep.get("anchored_tiles", [])),
            "hole_pct": 100.0 * rep.get("hole_pixels", 0) / (w * h),
            "k1": rep["distortion_k1_k2"][0], "k2": rep["distortion_k1_k2"][1],
            "internal_pair_rms_px": rep.get("global_rms_px"),
            "ortho_overlay_rms_px": rep.get("ortho_overlay_rms_px"),
            "stage_seconds": prov.get("stage_seconds"), "total_seconds": prov.get("total_seconds"),
            "peak_rss_mb": prov.get("peak_rss_mb")}


def _mm(v, s):
    return None if v is None or s is None else v * s


def flatten(metrics):
    """One flat row (FIELDS order) for metrics.csv and the summary table."""
    r, m1, m2 = metrics["run"], metrics["M1"]["global"], metrics["M2"]
    s = metrics["mm_per_px"]
    row = {k: r.get(k) for k in ("artwork", "modality_bands", "tiles", "anchored_tiles",
                                 "hole_pct", "k1", "k2", "internal_pair_rms_px",
                                 "ortho_overlay_rms_px", "total_seconds", "peak_rss_mb")}
    row.update({f"m1_{k}": m1.get(k) for k in ("n_patches", "n_failed", "median_px",
                                               "rms_px", "p95_px")})
    row.update({"m1_median_mm": _mm(m1.get("median_px"), s), "m1_rms_mm": _mm(m1.get("rms_px"), s),
                "m1_p95_mm": _mm(m1.get("p95_px"), s)})
    row.update({f"m2_{k}": m2.get(k) for k in ("n_total", "n_accepted", "mean_px", "sd_px",
                                               "median_px", "max_px", "mean_pct_diag",
                                               "sd_pct_diag")})
    row.update({"m2_mean_mm": _mm(m2.get("mean_px"), s), "m2_sd_mm": _mm(m2.get("sd_px"), s),
                "m3_nmi": metrics["M3"]["nmi"], "m3_ncc": metrics["M3"]["ncc"],
                "m4_pixels_checked": metrics["M4"]["pixels_checked"],
                "m4_mismatches": metrics["M4"]["mismatches"],
                "m4_bit_exact": metrics["M4"]["bit_exact"],
                "m5_median_ratio": metrics["M5"]["median_ratio"],
                "landmark_source": metrics["landmark_source"], "mm_per_px": s})
    row.update(_photometric_columns(metrics))
    return {k: row.get(k) for k in FIELDS}


def _get(d, *keys):
    """d[k1][k2]... or None when any level is missing / None."""
    for k in keys:
        if not isinstance(d, dict) or d.get(k) is None:
            return None
        d = d[k]
    return d


def _photometric_columns(metrics):
    m7, m8 = metrics.get("M7"), metrics.get("M8")
    return {"m5_photocorr_median_ratio": _get(metrics, "M5_photocorr", "median_ratio"),
            "m7_lossless_all": _get(m7, "lossless", "robust_sigma", "all"),
            "m7_photocorr_all": _get(m7, "corrected", "robust_sigma", "all"),
            "m7_heldout_before_all": _get(m7, "held_out", "before", "robust_sigma", "all"),
            "m7_heldout_after_all": _get(m7, "held_out", "after", "robust_sigma", "all"),
            "m7_lossless_sam_median_deg": _get(m7, "lossless", "sam_median_deg"),
            "m7_photocorr_sam_median_deg": _get(m7, "corrected", "sam_median_deg"),
            "m8_sam_change_median_deg": _get(m8, "sam_change_median_deg"),
            "m8_gain_min": _get(m8, "gain_min"), "m8_gain_max": _get(m8, "gain_max"),
            "m8_violations": _get(m8, "violations")}


def _photometric_metrics(ctx):
    """M5 on the corrected mosaic, M7 and M8 (design §7). Photo runs: all None."""
    if ctx.loader.wavelengths is None:
        return None, None, None, None
    from eval_photometric import consistency, eval_samples, footprint
    from photometric_model import PhotometricModel
    samples = eval_samples(ctx)
    m7 = {"lossless": consistency(ctx, samples=samples), "corrected": None, "held_out": None}
    block = ctx.photometric_block()
    if block is None:
        return None, m7, None, None
    try:
        model = PhotometricModel.from_dict(block)
        corrected = consistency(ctx, model, samples=samples)
        from photometric import load_blend
        blend = load_blend(ctx.out_dir, ctx.name, block)
        m5c, m8 = seam_visibility(ctx, pano=ctx.pano_photocorr()), footprint(ctx, model, blend)
    except Exception as e:                 # a damaged correction must not sink the evaluation
        print(f"  warning: corrected mosaic ignored: {type(e).__name__}: {e}")
        return None, m7, None, None
    m7["corrected"] = corrected
    m7["held_out"] = block["diagnostics"]["cv"]
    return m5c, m7, m8, model


def _write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: "" if r.get(k) is None else r[k] for k in FIELDS})


def _pick_landmarks(ctx, of, ev_dir, landmarks, n):
    lm_path = ev_dir / "landmarks.json"
    if landmarks not in ("keep", "auto"):
        return load_landmarks(landmarks, of)
    if landmarks == "keep" and lm_path.is_file():
        lms, src = load_landmarks(lm_path, of)
        if src in ("manual", "mixed"):
            if landmarks_match_run(lm_path, ctx.fingerprint):
                return lms, src
            print("  warning: " + STALE.format(what="evaluation/landmarks.json",
                                               action="using automatic landmarks"))
    return auto_landmarks(ctx, of, n), "auto"


def run(out_dir, tiles_dir=None, ortho_path=None, landmarks="keep", n_landmarks=20,
        mm_per_px=None, figures=True):
    """Evaluate one run folder; writes evaluation/ and returns the metrics."""
    ctx = load_run(out_dir, tiles_dir, ortho_path)
    ev = Path(out_dir) / "evaluation"
    ev.mkdir(exist_ok=True)
    of = ortho_frame(ctx)
    lms, source = _pick_landmarks(ctx, of, ev, landmarks, n_landmarks)
    save_landmarks(ev / "landmarks.json", lms, of, source, fingerprint=ctx.fingerprint)
    m1 = overlap_alignment(ctx)
    m2 = tre(ctx, of, lms)
    m5 = seam_visibility(ctx)
    m5c, m7, m8, model = _photometric_metrics(ctx)
    scale = resolve_scale(out_dir, mm_per_px, ctx.fingerprint)
    m1_json = {k: v for k, v in m1.items() if k != "points"}
    m1_json["n_points"] = len(m1["points"])
    metrics = {"run": _run_facts(ctx), "M1": m1_json, "M2": m2, "M3": similarity(ctx, of),
               "M4": lossless_exhaustive(ctx), "M5": m5, "M5_photocorr": m5c, "M7": m7,
               "M8": m8, "landmark_source": source,
               "mm_per_px": scale, "run_fingerprint": ctx.fingerprint,
               "config": {"n_landmarks": n_landmarks, "ortho_long_side": of.long_side,
                          "m1": m1["config"], "m2": {"template": 41, "min_ncc": 0.6,
                                                     "ambiguity": 0.9},
                          "m3": {"bins": 64, "frac": 0.10}}}
    (ev / "metrics.json").write_text(json.dumps(metrics, indent=2))
    _write_csv(ev / "metrics.csv", [flatten(metrics)])
    if figures:
        from eval_figures import make_figures
        make_figures(ctx, of, m1, lms, m2, m5, ev / "figures", m5_corr=m5c, model=model)
    _print_summary(metrics)
    return metrics


def _fmt(v, nd=2):
    return "n/a" if v is None else f"{v:.{nd}f}"


def _pct(v):
    return _fmt(None if v is None else 100 * v, 1)


def _print_summary(m):
    g, t = m["M1"]["global"], m["M2"]
    print(f"evaluation of {m['run']['artwork']}:")
    print(f"  M1 overlap alignment: median {_fmt(g['median_px'])} px, p95 {_fmt(g['p95_px'])} px"
          f" ({g['n_patches']} patches)")
    print(f"  M2 landmark TRE: {_fmt(t['mean_px'])} ± {_fmt(t['sd_px'])} px"
          f" ({_fmt(t['mean_pct_diag'], 3)} % diag), {t['n_accepted']}/{t['n_total']}"
          f" landmarks ({m['landmark_source']})")
    print(f"  M3 similarity: NMI {_fmt(m['M3']['nmi'], 3)}, NCC {_fmt(m['M3']['ncc'], 3)}")
    print(f"  M4 losslessness: {m['M4']['mismatches']} mismatches in "
          f"{m['M4']['pixels_checked']} pixels")
    print(f"  M5 seam visibility: median ratio {_fmt(m['M5']['median_ratio'])}")
    if m.get("M5_photocorr"):
        print(f"  M5 seam visibility, corrected mosaic: median ratio "
              f"{_fmt(m['M5_photocorr']['median_ratio'])}")
    m7 = m.get("M7") or {}
    if m7.get("lossless"):
        line = (f"  M7 photometric consistency: {_pct(m7['lossless']['robust_sigma']['all'])}"
                " % mismatch")
        if m7.get("corrected"):
            line += f" -> {_pct(m7['corrected']['robust_sigma']['all'])} % corrected"
        print(line + " (in-sample)")
    if m.get("M8"):
        print(f"  M8 correction footprint: spectral change "
              f"{_fmt(m['M8']['sam_change_median_deg'])}° median, gain "
              f"{_fmt(m['M8']['gain_min'])}–{_fmt(m['M8']['gain_max'])}, "
              f"{m['M8']['violations']} reproducibility violations")


TEX_COLS = (("Artwork", "artwork", None), ("Bands", "modality_bands", None),
            ("Tiles", "tiles", None), ("Anchored", "anchored_tiles", None),
            ("M1 median (px)", "m1_median_px", 2), ("M2 TRE (px)", "m2_mean_px", 2),
            ("M2 sd (px)", "m2_sd_px", 2), ("M2 (\\% diag)", "m2_mean_pct_diag", 3),
            ("M3 NMI", "m3_nmi", 3), ("M4 mismatches", "m4_mismatches", None),
            ("M5 seam ratio", "m5_median_ratio", 2), ("M5 corr.", "m5_photocorr_median_ratio", 2),
            ("Time (s)", "total_seconds", 1))


def summarize(run_dirs, out_csv):
    """Combine evaluated runs into one CSV (+ LaTeX table next to it)."""
    rows = []
    for d in run_dirs:
        f = Path(d) / "evaluation" / "metrics.csv"
        if not f.is_file():
            raise RunError(f"{d} has not been evaluated yet (no evaluation/metrics.csv)")
        rows.append(next(csv.DictReader(f.open())))
        done = json.loads((Path(d) / "evaluation" / "metrics.json").read_text())
        now = run_fingerprint(json.loads((Path(d) / "placement.json").read_text()))
        if done.get("run_fingerprint") != now:
            print(f"warning: evaluation of {d} is stale (the folder was re-stitched after "
                  "it was evaluated); re-run evaluate on it")
    out_csv = Path(out_csv)
    _write_csv(out_csv, rows)

    def cell(r, key, nd):
        v = r.get(key, "")
        if v in ("", None) or nd is None:
            return str(v).replace("_", "\\_")
        return f"{float(v):.{nd}f}"

    lines = ["\\begin{tabular}{l" + "r" * (len(TEX_COLS) - 1) + "}", "\\hline",
             " & ".join(c[0] for c in TEX_COLS) + " \\\\", "\\hline"]
    lines += [" & ".join(cell(r, k, nd) for _, k, nd in TEX_COLS) + " \\\\" for r in rows]
    lines += ["\\hline", "\\end{tabular}"]
    out_tex = out_csv.with_suffix(".tex")
    out_tex.write_text("\n".join(lines) + "\n")
    return out_csv, out_tex


def main(argv=None):
    ap = argparse.ArgumentParser(description="Evaluate a finished OrthoStitch run")
    ap.add_argument("--run", help="stitch output folder (contains placement.json)")
    ap.add_argument("--tiles", help="tiles folder (overrides the run's provenance)")
    ap.add_argument("--ortho", help="ortho image (overrides the run's provenance)")
    ap.add_argument("--landmarks", default="keep",
                    help="keep (default: saved manual/mixed set, else auto) | auto | FILE")
    ap.add_argument("--n-landmarks", type=int, default=20)
    ap.add_argument("--mm-per-px", type=float, help="physical scale of the mosaic")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--summarize", nargs="+", metavar="RUN_DIR",
                    help="combine evaluated runs into one table")
    ap.add_argument("--out", help="output CSV for --summarize")
    args = ap.parse_args(argv)
    try:
        if args.summarize:
            if not args.out:
                ap.error("--summarize needs --out table.csv")
            csv_p, tex_p = summarize(args.summarize, args.out)
            print(f"wrote {csv_p} and {tex_p}")
            return 0
        if not args.run:
            ap.error("give --run OUT_DIR or --summarize RUN_DIR ... --out table.csv")
        run(args.run, args.tiles, args.ortho, args.landmarks, args.n_landmarks,
            args.mm_per_px, figures=not args.no_figures)
        return 0
    except RunError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
