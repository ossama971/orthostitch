"""The photometric gain model of OrthoStitch's optional correction.

For tile t, sensor pixel (x, y) and band b:

    log G_t(u, v, b) = sum_k (a[t, k] + c[k] . [u, v, u^2, u v, v^2]) * s[k, b]
                       + l_t(y) * sigma[b]

with u = (x - cx) / rho, v = (y - cy) / rho, (cx, cy) the tile centre and rho
the half-diagonal (Hugin's normalisation). Captured value = true value * G,
so the corrected value is captured * exp(-log G).

  s[k]     shared spectral shapes (2 x n_bands)
  a[t, k]  per-tile amplitude of each shape
  c[k]     shared camera-frame pattern of each shape, linear + quadric (the
           pattern a white reference taken once under fixed lamps imprints on
           every snapshot)
  l_t(y)   optional scan-line profile of tile t along the sensor rows (the
           pushbroom scan/time axis), piecewise linear between nodes every
           `line_bin` rows; sigma = 1 in every band ("flat") or s[0] ("shape1")

Overlaps fix only ratios between tiles; `normalize_gauge` sets the level so the
geometric mean of G over all tiles and all sensor pixels is 1 in every band.
They cannot separate the linear terms from tile gains that rise steadily across
the mosaic either; the fit settles that by keeping the tile gains free of any
such trend (photometric.py, tilt gauge).
"""

from dataclasses import dataclass, replace

import numpy as np

N_SHAPES = 2
MONOMIALS = ("u", "v", "u^2", "u*v", "v^2")
N_LINEAR = 2               # the first N_LINEAR monomials are the linear terms
LINE_FORMS = ("flat", "shape1")


def line_nodes(h, bin_lines):
    """Sensor rows of the scan-line nodes: 0, bin, 2 bin, ..., the last >= h - 1."""
    return np.arange(int(np.ceil((h - 1) / bin_lines)) + 1) * bin_lines


def line_interp(y, n_nodes, bin_lines):
    """(i0, f): piecewise-linear interpolation of sensor rows y between node i0
    (weight 1 - f) and node i0 + 1 (weight f)."""
    pos = np.asarray(y, float).ravel() / bin_lines
    i0 = np.clip(np.floor(pos).astype(int), 0, n_nodes - 2)
    return i0, np.clip(pos - i0, 0.0, 1.0)


def sensor_norm(h, w):
    """(cx, cy, rho): the tile centre in sensor px and the half-diagonal."""
    return (w - 1) / 2.0, (h - 1) / 2.0, float(np.hypot(w / 2.0, h / 2.0))


def monomials(u, v):
    """(n, 5) camera-field monomials u, v, u^2, u*v, v^2."""
    u = np.asarray(u, float).ravel()
    v = np.asarray(v, float).ravel()
    return np.stack([u, v, u * u, u * v, v * v], axis=1)


@dataclass
class PhotometricModel:
    tiles: list
    wavelengths: list
    shapes: np.ndarray       # (K, n_bands)
    amplitudes: np.ndarray   # (n_tiles, K)
    field: np.ndarray        # (K, 5) as MONOMIALS; (K, 3) = quadric only, read as (K, 5)
    cx: float
    cy: float
    rho: float
    lines: np.ndarray = None  # (n_tiles, n_nodes) scan-line log profiles; None = no line term
    line_bin: int = 8         # sensor rows between line nodes
    line_form: str = "flat"   # spectral form of the line term, one of LINE_FORMS

    def __post_init__(self):
        f = np.asarray(self.field, float)
        if f.shape[1] == len(MONOMIALS) - N_LINEAR:      # written before 2026-12-06
            f = np.hstack([np.zeros((f.shape[0], N_LINEAR)), f])
        self.field = f
        if self.lines is not None:
            self.lines = np.asarray(self.lines, float)
        if self.line_form not in LINE_FORMS:
            raise ValueError(f"unknown scan-line form {self.line_form!r}")

    def coefficients(self, t, x, y):
        """(n, K) per-shape coefficients a[t] + field . monomials at sensor px."""
        u = (np.asarray(x, float).ravel() - self.cx) / self.rho
        v = (np.asarray(y, float).ravel() - self.cy) / self.rho
        return self.amplitudes[t][None, :] + monomials(u, v) @ self.field.T

    def line_log_gain(self, t, y):
        """(n,) scan-line profile l_t at sensor rows y (zeros without a line term)."""
        y = np.asarray(y, float).ravel()
        if self.lines is None:
            return np.zeros(y.size)
        i0, f = line_interp(y, self.lines.shape[1], self.line_bin)
        return (1.0 - f) * self.lines[t, i0] + f * self.lines[t, i0 + 1]

    def line_spectrum(self):
        """(n_bands,) spectral form sigma of the line term."""
        if self.line_form == "flat":
            return np.ones(self.shapes.shape[1])
        return self.shapes[0].copy()

    def log_gain(self, t, x, y):
        """(n, n_bands) log G of tile t at sensor px (x, y), float64."""
        g = self.coefficients(t, x, y) @ self.shapes
        if self.lines is not None:
            g = g + np.outer(self.line_log_gain(t, y), self.line_spectrum())
        return g

    def field_log_gain(self, x, y):
        """(n, n_bands) the shared camera-frame part of log G at sensor px
        (x, y), the same for every tile (0 at the sensor centre)."""
        u = (np.asarray(x, float).ravel() - self.cx) / self.rho
        v = (np.asarray(y, float).ravel() - self.cy) / self.rho
        return (monomials(u, v) @ self.field.T) @ self.shapes

    def to_dict(self):
        d = {
            "tiles": list(self.tiles),
            "wavelengths": [float(w) for w in self.wavelengths],
            "spectral_shapes": self.shapes.tolist(),
            "tile_amplitudes": {name: self.amplitudes[i].tolist()
                                for i, name in enumerate(self.tiles)},
            "camera_field": self.field.tolist(),
            "normalisation": {"cx": float(self.cx), "cy": float(self.cy),
                              "rho": float(self.rho), "monomials": list(MONOMIALS)},
        }
        if self.lines is not None:
            d["line_gains"] = {"axis": "sensor_y", "bin_lines": int(self.line_bin),
                               "form": self.line_form,
                               "profiles": {name: self.lines[i].tolist()
                                            for i, name in enumerate(self.tiles)}}
        return d

    @classmethod
    def from_dict(cls, d):
        n = d["normalisation"]
        tiles = list(d["tiles"])
        extra = {}
        lg = d.get("line_gains") or {}
        if "profiles" in lg:                       # a kept scan-line term (version 3)
            extra = {"lines": np.asarray([lg["profiles"][t] for t in tiles], float),
                     "line_bin": int(lg["bin_lines"]), "line_form": lg["form"]}
        return cls(tiles=tiles, wavelengths=[float(w) for w in d["wavelengths"]],
                   shapes=np.asarray(d["spectral_shapes"], float),
                   amplitudes=np.asarray([d["tile_amplitudes"][t] for t in tiles], float),
                   field=np.asarray(d["camera_field"], float),
                   cx=float(n["cx"]), cy=float(n["cy"]), rho=float(n["rho"]), **extra)


def _mean_monomials(model, h, w):
    """Mean of the monomials over all h x w sensor pixel centres (separable)."""
    u = (np.arange(w, dtype=float) - model.cx) / model.rho
    v = (np.arange(h, dtype=float) - model.cy) / model.rho
    return np.array([np.mean(u), np.mean(v), np.mean(u * u), np.mean(u) * np.mean(v),
                     np.mean(v * v)])


def normalize_gauge(model, h, w):
    """Copy of the model with the geometric mean of G over all tiles and all
    sensor pixels equal to 1 in every band."""
    shift = model.amplitudes.mean(axis=0) + model.field @ _mean_monomials(model, h, w)
    return replace(model, tiles=list(model.tiles), wavelengths=list(model.wavelengths),
                   shapes=model.shapes.copy(), amplitudes=model.amplitudes - shift[None, :],
                   field=model.field.copy(),
                   lines=None if model.lines is None else model.lines.copy())


def gain_range(model, h, w, n=9):
    """(min, max) of G over all tiles, all bands and an n x n sensor grid that
    includes the four corners, plus every scan-line node row (a single
    flickering line falls between the grid rows)."""
    rows = np.linspace(0, h - 1, n)
    if model.lines is not None:
        nodes = np.arange(model.lines.shape[1]) * model.line_bin
        rows = np.union1d(rows, np.minimum(nodes, h - 1))
    gx, gy = np.meshgrid(np.linspace(0, w - 1, n), rows)
    lo, hi = np.inf, -np.inf
    for t in range(len(model.tiles)):
        g = model.log_gain(t, gx, gy)
        lo, hi = min(lo, float(g.min())), max(hi, float(g.max()))
    return float(np.exp(lo)), float(np.exp(hi))
