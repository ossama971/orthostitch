"""Paper figures for an evaluated run (matplotlib, Agg backend, 200 dpi).

Every figure is always written, with a short note in place of data that is
missing (e.g. no measurable overlaps), so a run's figure set is complete.
Coordinates: M1 points are pre-rotation canvas px and are rotated here to the
post-rotation frame of the preview on disk.
"""

from pathlib import Path

import cv2
import numpy as np

FIGURES = ("landmarks.png", "tre_vectors.png", "overlap_error_map.png",
           "ortho_checkerboard.png", "ortho_curtain.png", "seam_crops.png",
           "seam_visibility.png")
# written only for runs with a valid photometric correction
PHOTO_FIGURES = ("photometric_model.png", "photometric_seams.png")
DPI = 200
ARROW_GAIN = 20                       # error vectors drawn x20


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _rot_pts(pts, k, shape_pre):
    """Pre-rotation (x, y) -> post-rotation (x, y) under np.rot90(img, k)."""
    pts = np.asarray(pts, float).reshape(-1, 2).copy()
    h, w = shape_pre
    for _ in range(k % 4):
        x, y = pts[:, 0].copy(), pts[:, 1].copy()
        pts[:, 0], pts[:, 1] = y, (w - 1) - x
        h, w = w, h
    return pts


def _save(fig, plt, path):
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def _note(ax, text):
    ax.text(0.5, 0.5, text, ha="center", va="center", transform=ax.transAxes, fontsize=9)


def _warped_pano(ctx, of):
    """Pano gray in the ortho frame, its valid mask and the valid bbox."""
    gray = cv2.cvtColor(ctx.rgb(), cv2.COLOR_RGB2GRAY)
    oh, ow = of.gray.shape
    warped = cv2.warpPerspective(gray, of.H, (ow, oh), flags=cv2.INTER_LINEAR)
    valid = cv2.warpPerspective((ctx.label_post() >= 0).astype(np.uint8), of.H, (ow, oh),
                                flags=cv2.INTER_NEAREST) > 0
    ys, xs = np.nonzero(valid)
    box = (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1) if ys.size else (0, oh, 0, ow)
    return warped, valid, box


def fig_landmarks(ctx, of, landmarks, path, plt):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 6))
    a.imshow(ctx.rgb())
    b.imshow(of.gray, cmap="gray")
    for l in landmarks:
        x, y = l["pano_xy"]
        c = "lime" if l["accepted"] else "red"
        a.plot(x, y, "o", ms=5, mfc="none", mec=c, mew=1.2)
        a.annotate(str(l.get("id", "")), (x, y), color=c, fontsize=6, xytext=(3, 3),
                   textcoords="offset points")
        if l["accepted"]:
            qx, qy = l["ortho_xy"]
            b.plot(qx, qy, "o", ms=5, mfc="none", mec="lime", mew=1.2)
            b.annotate(str(l.get("id", "")), (qx, qy), color="lime", fontsize=6,
                       xytext=(3, 3), textcoords="offset points")
    n_acc = sum(l["accepted"] for l in landmarks)
    a.set_title(f"mosaic: {n_acc} accepted (green), {len(landmarks) - n_acc} rejected (red)",
                fontsize=9)
    b.set_title("orthoimage: matched positions", fontsize=9)
    if not landmarks:
        _note(a, "no landmark candidates")
    for ax in (a, b):
        ax.axis("off")
    return _save(fig, plt, path)


def fig_tre_vectors(ctx, landmarks, m2, path, plt):
    fig, ax = plt.subplots(figsize=(7, 8))
    ax.imshow(ctx.rgb())
    by_id = {l.get("id"): l for l in landmarks}
    for p in m2.get("per_landmark", []):
        x, y = by_id[p["id"]]["pano_xy"]
        dx, dy = p["err_xy_px"]
        ax.annotate("", xy=(x + ARROW_GAIN * dx, y + ARROW_GAIN * dy), xytext=(x, y),
                    arrowprops=dict(arrowstyle="->", color="yellow", lw=1.2))
        ax.plot(x, y, "o", ms=3, color="yellow")
    if m2.get("mean_px") is None:
        _note(ax, "no accepted landmarks")
        title = "landmark TRE: n/a"
    else:
        title = (f"landmark TRE {m2['mean_px']:.2f} ± {m2['sd_px']:.2f} px "
                 f"({m2['mean_pct_diag']:.3f} % of diagonal), n = {m2['n_accepted']}; "
                 f"vectors ×{ARROW_GAIN}")
    ax.set_title(title, fontsize=9)
    ax.axis("off")
    return _save(fig, plt, path)


def fig_overlap_map(ctx, m1, path, plt):
    fig, ax = plt.subplots(figsize=(7, 8))
    ax.imshow((ctx.rgb() * 0.45).astype(np.uint8))
    pts = m1.get("points", [])
    if pts:
        arr = np.asarray(pts, float)
        xy = _rot_pts(arr[:, :2], ctx.rot_k, ctx.label.shape)
        vmax = max(1.0, float(np.percentile(arr[:, 2], 99)))
        sc = ax.scatter(xy[:, 0], xy[:, 1], c=arr[:, 2], s=10, cmap="viridis", vmin=0, vmax=vmax)
        fig.colorbar(sc, ax=ax, fraction=0.04, label="residual shift between overlapping tiles (px)")
        g = m1["global"]
        ax.set_title(f"overlap alignment: median {g['median_px']:.2f} px, "
                     f"p95 {g['p95_px']:.2f} px ({g['n_patches']} patches)", fontsize=9)
    else:
        _note(ax, "no measurable overlap patches")
        ax.set_title("overlap alignment: n/a", fontsize=9)
    ax.axis("off")
    return _save(fig, plt, path)


def fig_checkerboard(ctx, of, path, plt, squares=8):
    warped, valid, (y0, y1, x0, x1) = _warped_pano(ctx, of)
    comp = of.gray.copy()
    sy, sx = max(1, (y1 - y0) // squares), max(1, (x1 - x0) // squares)
    yy, xx = np.mgrid[0:comp.shape[0], 0:comp.shape[1]]
    tiles = (((yy - y0) // sy + (xx - x0) // sx) % 2 == 0) & valid
    comp[tiles] = warped[tiles]
    fig, ax = plt.subplots(figsize=(7, 8))
    ax.imshow(comp[y0:y1, x0:x1], cmap="gray")
    ax.set_title(f"checkerboard: mosaic / orthoimage ({squares}×{squares})", fontsize=9)
    ax.axis("off")
    return _save(fig, plt, path)


def fig_curtain(ctx, of, path, plt, splits=(0.25, 0.5, 0.75)):
    warped, valid, (y0, y1, x0, x1) = _warped_pano(ctx, of)
    fig, axes = plt.subplots(1, len(splits), figsize=(4 * len(splits), 5.5))
    for ax, s in zip(axes, splits):
        cut = int(x0 + s * (x1 - x0))
        comp = of.gray.copy()
        right = valid.copy()
        right[:, :cut] = False
        comp[right] = warped[right]
        ax.imshow(comp[y0:y1, x0:x1], cmap="gray")
        ax.axvline(cut - x0, color="yellow", lw=1)
        ax.set_title(f"ortho | mosaic at {int(s * 100)} %", fontsize=9)
        ax.axis("off")
    return _save(fig, plt, path)


def _seam_mask(lab, ia, ib):
    """Pixels of tile ia that touch tile ib (4-neighbourhood)."""
    lb = lab == ib
    near = np.zeros_like(lb)
    near[1:] |= lb[:-1]
    near[:-1] |= lb[1:]
    near[:, 1:] |= lb[:, :-1]
    near[:, :-1] |= lb[:, 1:]
    return (lab == ia) & near


def seam_crop_picks(ctx, m1):
    """Worst / median / best tile pairs by M1 median shift, among pairs that
    actually share a seam in the mosaic, each with a seam-centre point
    (post-rotation px). Fewer than three when fewer pairs share seams."""
    names = ctx.loader.names
    lab = ctx.label_post()
    cands = []
    for pair, v in m1.get("per_pair", {}).items():
        if v.get("median_px") is None:
            continue
        ia, ib = names.index(v["a"]), names.index(v["b"])
        ys, xs = np.nonzero(_seam_mask(lab, ia, ib))
        if ys.size == 0:
            continue
        k = len(ys) // 2                         # a seam pixel, not a centroid off the seam
        order = np.lexsort((xs, ys))
        cands.append({"pair": pair, "median_px": v["median_px"],
                      "centre": (int(xs[order[k]]), int(ys[order[k]])), "mask_idx": (ia, ib)})
    cands.sort(key=lambda c: -c["median_px"])
    if not cands:
        return []
    idx = list(dict.fromkeys([0, len(cands) // 2, len(cands) - 1]))
    labels = ("worst", "median", "best") if len(idx) == 3 else ("worst", "best")[:len(idx)]
    return [{**cands[i], "which": w} for w, i in zip(labels, idx)]


def fig_seam_crops(ctx, m1, path, plt, size=160):
    picks = seam_crop_picks(ctx, m1)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4))
    rgb = ctx.rgb()
    lab = ctx.label_post()
    for ax in axes:
        ax.axis("off")
    if not picks:
        _note(axes[1], "no measurable seams")
    for ax, p in zip(axes, picks):
        cx, cy = p["centre"]
        h2 = size // 2
        y0, x0 = max(cy - h2, 0), max(cx - h2, 0)
        crop = rgb[y0:y0 + size, x0:x0 + size].copy()
        seam = _seam_mask(lab, *p["mask_idx"])[y0:y0 + size, x0:x0 + size]
        overlay = crop.copy()
        overlay[seam] = (255, 0, 0)
        ax.imshow(cv2.addWeighted(crop, 0.5, overlay, 0.5, 0), interpolation="nearest")
        ax.set_title(f"{p['which']}: {p['pair']}, median shift {p['median_px']:.2f} px "
                     "(seam in red)", fontsize=8)
    return _save(fig, plt, path)


def _m5_curve(m5):
    rows = [r for r in m5.get("per_band", []) if r["ratio"] is not None]
    wl = [r["wavelength_nm"] for r in rows]
    x = wl if rows and all(w is not None for w in wl) else [r["band"] for r in rows]
    return x, [r["ratio"] for r in rows], bool(rows) and x is wl


def fig_seam_visibility(ctx, m5, path, plt, m5_corr=None):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x, y, is_wl = _m5_curve(m5)
    if x:
        label = "lossless" if m5_corr else None
        ax.plot(x, y, "-o", ms=3, color="tab:blue", label=label)
        title = f"seam visibility (1 = invisible); median {m5['median_ratio']:.2f}"
        if m5_corr:
            xc, yc, _ = _m5_curve(m5_corr)
            ax.plot(xc, yc, "-o", ms=3, color="tab:orange", label="photometrically corrected")
            ax.legend(fontsize=8)
            title += f" -> {m5_corr['median_ratio']:.2f} corrected"
        ax.axhline(1.0, ls="--", color="gray", lw=1)
        ax.set_xlabel("wavelength (nm)" if is_wl else "channel")
        ax.set_ylabel("seam step / texture step")
        ax.set_title(title, fontsize=9)
    else:
        _note(ax, "no seams to measure")
    return _save(fig, plt, path)


def photometric_seam_picks(ctx, n=3):
    """Tile pairs sharing a seam, ranked by the median |grey step| across their
    seam in the lossless preview (post-rotation), worst first; each with a
    seam pixel as centre."""
    gray = cv2.cvtColor(ctx.rgb(), cv2.COLOR_RGB2GRAY).astype(np.float64)
    lab = ctx.label_post()
    steps = {}
    for la, lb, ga, gb in ((lab[:, :-1], lab[:, 1:], gray[:, :-1], gray[:, 1:]),
                           (lab[:-1, :], lab[1:, :], gray[:-1, :], gray[1:, :])):
        m = (la >= 0) & (lb >= 0) & (la != lb)
        a, b = np.minimum(la[m], lb[m]), np.maximum(la[m], lb[m])
        d = np.abs(ga[m] - gb[m])
        for key in set(zip(a.tolist(), b.tolist())):
            sel = (a == key[0]) & (b == key[1])
            steps.setdefault(key, []).append(d[sel])
    names = ctx.loader.names
    picks = []
    for (ia, ib), parts in steps.items():
        ys, xs = np.nonzero(_seam_mask(lab, ia, ib))
        if ys.size == 0:
            continue
        order = np.lexsort((xs, ys))
        k = order[len(ys) // 2]
        picks.append({"pair": f"{names[ia]}-{names[ib]}", "centre": (int(xs[k]), int(ys[k])),
                      "mask_idx": (ia, ib), "step": float(np.median(np.concatenate(parts)))})
    picks.sort(key=lambda p: -p["step"])
    return picks[:n]


def fig_photometric_model(ctx, model, path, plt, wavelengths=(450.0, 650.0)):
    """Spectral shapes; the shared camera-frame gain over the sensor at two
    wavelengths; each tile's gain at its sensor centre on the mosaic layout."""
    import stitcher
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.2), layout="constrained")
    wl = np.asarray(model.wavelengths, float)
    for k, s in enumerate(model.shapes):
        axes[0].plot(wl, s, "-", label=f"shape {k + 1}")
    axes[0].axhline(0, color="gray", lw=0.8)
    axes[0].set_xlabel("wavelength (nm)")
    axes[0].set_title("shared spectral shapes (unit length)", fontsize=9)
    axes[0].legend(fontsize=8)
    h, w = ctx.loader.shape
    gx, gy = np.meshgrid(np.linspace(0, w - 1, 64), np.linspace(0, h - 1, 64))
    field = np.exp(model.field_log_gain(gx, gy))                    # (64*64, bands)
    bands = [int(np.argmin(np.abs(wl - lam))) for lam in wavelengths]
    lo, hi = float(field[:, bands].min()), float(field[:, bands].max())
    lim = max(abs(np.log(lo)), abs(np.log(hi)), 1e-3)
    for ax, b in zip(axes[1:3], bands):
        im = ax.imshow(field[:, b].reshape(gx.shape), cmap="coolwarm", extent=(0, w, h, 0),
                       vmin=float(np.exp(-lim)), vmax=float(np.exp(lim)))
        fig.colorbar(im, ax=ax, fraction=0.046, label="gain")
        ax.set_title(f"camera-frame gain at {wl[b]:.0f} nm (sensor px)", fontsize=9)
    ax = axes[3]
    ax.imshow((ctx.rgb() * 0.45).astype(np.uint8))
    centre = np.float32([ctx.g.c])
    pts = np.array([stitcher.project(ctx.Hc[t], stitcher.undistort_pts(centre, ctx.k, ctx.g))[0]
                    for t in range(len(model.tiles))])
    xy = _rot_pts(pts, ctx.rot_k, ctx.label.shape)
    b = bands[-1]
    gains = np.exp(model.amplitudes @ model.shapes[:, b])            # field is 0 at the centre
    lim = max(float(np.abs(np.log(gains)).max()), 1e-3)
    sc = ax.scatter(xy[:, 0], xy[:, 1], c=gains, cmap="coolwarm", s=120, edgecolors="white",
                    norm=_log_norm(lim))
    fig.colorbar(sc, ax=ax, fraction=0.046, label=f"gain at {wl[b]:.0f} nm")
    ax.set_title("per-tile gain at its sensor centre", fontsize=9)
    ax.axis("off")
    return _save(fig, plt, path)


def _log_norm(lim):
    from matplotlib.colors import LogNorm
    return LogNorm(vmin=float(np.exp(-lim)), vmax=float(np.exp(lim)))


def fig_photometric_seams(ctx, path, plt, size=160):
    """Lossless (top) vs corrected (bottom) preview crops at the seams with
    the largest lossless brightness step."""
    import photometric
    picks = photometric_seam_picks(ctx)
    corr = cv2.imread(str(photometric.corrected_paths(ctx.out_dir, ctx.name)["preview"]))
    rows = [("lossless", ctx.rgb()),
            ("corrected", None if corr is None else cv2.cvtColor(corr, cv2.COLOR_BGR2RGB))]
    fig, axes = plt.subplots(2, 3, figsize=(12, 8.4))
    for ax in axes.ravel():
        ax.axis("off")
    if not picks:
        _note(axes[0, 1], "no seams to show")
    for c, p in enumerate(picks):
        cx, cy = p["centre"]
        y0, x0 = max(cy - size // 2, 0), max(cx - size // 2, 0)
        for r, (label, img) in enumerate(rows):
            if img is None:
                _note(axes[r, c], "corrected preview missing")
                continue
            axes[r, c].imshow(img[y0:y0 + size, x0:x0 + size], interpolation="nearest")
            axes[r, c].set_title(f"{label}: {p['pair']}", fontsize=8)
    return _save(fig, plt, path)


def make_figures(ctx, of, m1, landmarks, m2, m5, out_dir, m5_corr=None, model=None):
    """Write the seven evaluation figures into out_dir (plus PHOTO_FIGURES when
    a photometric correction `model` is given); returns their paths."""
    plt = _plt()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    f = {n: out_dir / n for n in FIGURES}
    paths = [fig_landmarks(ctx, of, landmarks, f["landmarks.png"], plt),
             fig_tre_vectors(ctx, landmarks, m2, f["tre_vectors.png"], plt),
             fig_overlap_map(ctx, m1, f["overlap_error_map.png"], plt),
             fig_checkerboard(ctx, of, f["ortho_checkerboard.png"], plt),
             fig_curtain(ctx, of, f["ortho_curtain.png"], plt),
             fig_seam_crops(ctx, m1, f["seam_crops.png"], plt),
             fig_seam_visibility(ctx, m5, f["seam_visibility.png"], plt, m5_corr)]
    if model is not None:
        paths += [fig_photometric_model(ctx, model, out_dir / PHOTO_FIGURES[0], plt),
                  fig_photometric_seams(ctx, out_dir / PHOTO_FIGURES[1], plt)]
    else:                                     # figures of an earlier correction are stale
        for name in PHOTO_FIGURES:
            (out_dir / name).unlink(missing_ok=True)
    return paths
