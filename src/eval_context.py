"""Load a finished OrthoStitch run for evaluation.

Rebuilds the run's geometry (canvas, ownership labels, per-tile maps) from
placement.json with the same code the stitcher used, so every metric works on
exactly the pixel assignment that produced the written mosaic.

Frames: "pre-rotation" = the canvas the mosaic was assembled on (label,
tile_maps, Hc); "post-rotation" = the files on disk after the final rot90 that
matches the ortho (rgb preview, pano_to_ortho_H).
"""

import contextlib
import io
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import envi_io
import modality
import stitcher


def run_fingerprint(report):
    """Short hash of a stitch's geometry: changes whenever the folder is
    re-stitched, so evaluation files can be tied to the mosaic they describe."""
    import hashlib
    key = json.dumps([report.get("homographies_T_H"), report.get("canvas_before_rotation"),
                      report.get("rotation_k", 0), report.get("pano_to_ortho_H")],
                     sort_keys=True)
    return hashlib.sha1(key.encode()).hexdigest()[:16]


class RunError(Exception):
    """A run folder that cannot be evaluated (message says what to do)."""


@dataclass
class RunContext:
    out_dir: Path
    report: dict
    name: str
    tiles_dir: Path
    ortho_path: Path
    loader: object
    g: stitcher.Geom
    k: np.ndarray
    Hc: list            # tile -> canvas homographies, pre-rotation
    label: np.ndarray   # (H, W) int16, pre-rotation, -1 = hole
    tile_maps: list     # as stitcher.build_maps
    rot_k: int

    @property
    def fingerprint(self):
        return run_fingerprint(self.report)

    @property
    def pano_path(self):
        bil = self.out_dir / f"{self.name}_pano.bil"
        return bil if bil.exists() else self.out_dir / f"{self.name}_pano.tif"

    def pano(self):
        """Written mosaic as (H, bands, W), un-rotated to the pre-rotation
        canvas. BIL stays a lazy memmap view."""
        p = self.pano_path
        if p.suffix == ".bil":
            arr = envi_io.open_bil(p)
        else:
            import tifffile
            img = tifffile.imread(str(p))
            arr = img[:, None, :] if img.ndim == 2 else np.transpose(img, (0, 2, 1))
        return np.rot90(arr, -self.rot_k, axes=(0, 2))

    def rgb(self):
        """<name>_pano_rgb.png as RGB uint8 (post-rotation)."""
        img = cv2.imread(str(self.out_dir / f"{self.name}_pano_rgb.png"), cv2.IMREAD_COLOR)
        if img is None:
            raise RunError(f"preview missing: {self.out_dir / (self.name + '_pano_rgb.png')}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def label_post(self):
        """Ownership labels rotated like the files on disk."""
        return np.rot90(self.label, self.rot_k)

    def photometric_block(self):
        """The placement.json "photometric" block if it was made for this stitch
        and its corrected mosaic exists; otherwise None (with a warning when a
        correction is present but unusable)."""
        import photometric                       # lazy: photometric imports this module
        block = self.report.get("photometric")
        mosaic = photometric.corrected_paths(self.out_dir, self.name)["mosaic"]
        reason = None
        if block is None:
            if mosaic.exists():
                reason = f"{mosaic.name} has no parameters in placement.json"
        elif block.get("run_fingerprint") != self.fingerprint:
            reason = "it was made for a different stitch of this folder"
        else:
            reason = photometric.corrected_problem(self.out_dir, self.name, block)
        if reason:
            print(f"  warning: corrected mosaic ignored: {reason}")
            return None
        return block

    def pano_photocorr(self):
        """The corrected mosaic as (H, bands, W), un-rotated memmap view."""
        import photometric
        path = photometric.corrected_paths(self.out_dir, self.name)["mosaic"]
        if not path.is_file():
            raise RunError(f"corrected mosaic missing: {path}")
        return np.rot90(envi_io.open_bil(path), -self.rot_k, axes=(0, 2))


def load_run(out_dir, tiles_dir=None, ortho_path=None):
    """Rebuild a RunContext from an OrthoStitch output folder.

    tiles_dir / ortho_path override the paths recorded in the run's
    provenance; they are required for runs made before provenance existed."""
    out_dir = Path(out_dir)
    pj = out_dir / "placement.json"
    if not pj.is_file():
        raise RunError(f"no placement.json in {out_dir}; is this an OrthoStitch output folder?")
    report = json.loads(pj.read_text())
    prov = report.get("provenance") or {}
    tiles_dir = tiles_dir or prov.get("tiles_dir")
    ortho_path = ortho_path or prov.get("ortho_path")
    if not tiles_dir or not ortho_path:
        raise RunError("this run has no provenance record (made by an older OrthoStitch); "
                       "pass --tiles and --ortho")
    tiles_dir, ortho_path = Path(tiles_dir), Path(ortho_path)
    if not tiles_dir.is_dir():
        raise RunError(f"tiles folder not found: {tiles_dir}")
    if not ortho_path.is_file():
        raise RunError(f"ortho image not found: {ortho_path}")

    loader = modality.make_loader(tiles_dir)
    if list(loader.names) != list(report["tiles"]):
        raise RunError(f"tiles in {tiles_dir} ({loader.names}) do not match this run "
                       f"({report['tiles']})")
    h, w = loader.shape
    g = stitcher.Geom.from_shape(h, w)
    k = np.asarray(report["distortion_k1_k2"], float)
    Hs = [np.asarray(report["homographies_T_H"][t], float) for t in loader.names]
    with contextlib.redirect_stdout(io.StringIO()):          # build_maps prints the canvas
        label, tile_maps, canvas, T = stitcher.build_maps(Hs, k, (h, w), g)
    if [canvas[1], canvas[0]] != list(report["canvas_before_rotation"]):
        raise RunError(f"rebuilt canvas {canvas[1]}x{canvas[0]} differs from the run's "
                       f"{report['canvas_before_rotation']}; placement.json and tiles disagree")
    return RunContext(out_dir=out_dir, report=report, name=report["artwork"],
                      tiles_dir=tiles_dir, ortho_path=ortho_path, loader=loader, g=g, k=k,
                      Hc=[T @ H for H in Hs], label=label, tile_maps=tile_maps,
                      rot_k=int(report.get("rotation_k", 0)))
