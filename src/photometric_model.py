"""The photometric gain model of OrthoStitch's optional correction.

For tile t, sensor pixel (x, y) and band b:

    log G_t(u, v, b) = sum_k (a[t, k] + c[k] . [u, v, u^2, u v, v^2]) * s[k, b]

with u = (x - cx) / rho, v = (y - cy) / rho, (cx, cy) the tile centre and rho
the half-diagonal (Hugin's normalisation). Captured value = true value * G,
so the corrected value is captured * exp(-log G).

  s[k]     shared spectral shapes (2 x n_bands)
  a[t, k]  per-tile amplitude of each shape
  c[k]     shared camera-frame pattern of each shape, linear + quadric (the
           pattern a white reference taken once under fixed lamps imprints on
           every snapshot)

Overlaps fix only ratios between tiles; `normalize_gauge` sets the level so the
geometric mean of G over all tiles and all sensor pixels is 1 in every band.
They cannot separate the linear terms from tile gains that rise steadily across
the mosaic either; the fit settles that by keeping the tile gains free of any
such trend (photometric.py, tilt gauge).
"""

from dataclasses import dataclass

import numpy as np

N_SHAPES = 2
MONOMIALS = ("u", "v", "u^2", "u*v", "v^2")
N_LINEAR = 2               # the first N_LINEAR monomials are the linear terms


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

    def __post_init__(self):
        f = np.asarray(self.field, float)
        if f.shape[1] == len(MONOMIALS) - N_LINEAR:      # written before 2026-12-06
            f = np.hstack([np.zeros((f.shape[0], N_LINEAR)), f])
        self.field = f

    def coefficients(self, t, x, y):
        """(n, K) per-shape coefficients a[t] + field . monomials at sensor px."""
        u = (np.asarray(x, float).ravel() - self.cx) / self.rho
        v = (np.asarray(y, float).ravel() - self.cy) / self.rho
        return self.amplitudes[t][None, :] + monomials(u, v) @ self.field.T

    def log_gain(self, t, x, y):
        """(n, n_bands) log G of tile t at sensor px (x, y), float64."""
        return self.coefficients(t, x, y) @ self.shapes

    def field_log_gain(self, x, y):
        """(n, n_bands) the shared camera-frame part of log G at sensor px
        (x, y), the same for every tile (0 at the sensor centre)."""
        u = (np.asarray(x, float).ravel() - self.cx) / self.rho
        v = (np.asarray(y, float).ravel() - self.cy) / self.rho
        return (monomials(u, v) @ self.field.T) @ self.shapes

    def to_dict(self):
        return {
            "tiles": list(self.tiles),
            "wavelengths": [float(w) for w in self.wavelengths],
            "spectral_shapes": self.shapes.tolist(),
            "tile_amplitudes": {name: self.amplitudes[i].tolist()
                                for i, name in enumerate(self.tiles)},
            "camera_field": self.field.tolist(),
            "normalisation": {"cx": float(self.cx), "cy": float(self.cy),
                              "rho": float(self.rho), "monomials": list(MONOMIALS)},
        }

    @classmethod
    def from_dict(cls, d):
        n = d["normalisation"]
        tiles = list(d["tiles"])
        return cls(tiles=tiles, wavelengths=[float(w) for w in d["wavelengths"]],
                   shapes=np.asarray(d["spectral_shapes"], float),
                   amplitudes=np.asarray([d["tile_amplitudes"][t] for t in tiles], float),
                   field=np.asarray(d["camera_field"], float),
                   cx=float(n["cx"]), cy=float(n["cy"]), rho=float(n["rho"]))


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
    return PhotometricModel(tiles=list(model.tiles), wavelengths=list(model.wavelengths),
                            shapes=model.shapes.copy(),
                            amplitudes=model.amplitudes - shift[None, :],
                            field=model.field.copy(), cx=model.cx, cy=model.cy,
                            rho=model.rho)


def gain_range(model, h, w, n=9):
    """(min, max) of G over all tiles, all bands and an n x n sensor grid that
    includes the four corners."""
    gx, gy = np.meshgrid(np.linspace(0, w - 1, n), np.linspace(0, h - 1, n))
    lo, hi = np.inf, -np.inf
    for t in range(len(model.tiles)):
        g = model.log_gain(t, gx, gy)
        lo, hi = min(lo, float(g.min())), max(hi, float(g.max()))
    return float(np.exp(lo)), float(np.exp(hi))
