"""Print-ready STLs from BodyParts3D organ meshes (millimetres, 1:1).

Per organ:

1. drop loose fragments (parts under ``--min-part-frac`` of the surface area;
   the right inguinal ligament has 62 of them, all small);
2. repair: merge vertices, drop degenerate / duplicate faces, fix winding and
   normals, fill small holes; the result must be watertight;
3. coarse meshes (median edge over ``--max-edge-mm``, e.g. the bladder at 2.4 mm)
   are subdivided, then smoothed (Taubin, volume-preserving) so the print has
   no flat facets; the maximum and RMS deviation from the original surface are
   reported (``--no-smooth`` keeps the faceted shape of the simulation);
4. thin-wall check: wall thickness sampled by inward rays; the fraction under
   ``--min-wall-mm`` is reported. With ``--thicken-mm R``, organs with thin
   walls are grown outward by R everywhere (signed distance on a voxel grid,
   then marching cubes): every wall gains 2 R, every outer size R per side.
   For filament printers (0.4 mm nozzle: about 0.8–1 mm minimum wall) use
   R = 0.25 or so. The grown STL is the shape to print and to simulate;
   the photogrammetric ground truth is the print itself anyway;
5. optional cut (``--cut FMA:AXIS:LO:HI``, body frame, mm; LO or HI may be
   empty): keeps the slab LO..HI along x, y or z, closed by flat faces. For
   long organs of which the endoscope sees only a part (the psoas);
6. pose for printing: centred, thinnest principal axis along z, resting on
   z = 0; a cut organ stands on its (larger) cut face instead, which needs no
   support (``--keep-frame`` keeps the BodyParts3D body frame). The transform
   from the original frame is saved.

Outputs in ``-o``, per organ: ``<name>_<FMA>_print.stl`` (print pose) and
``<name>_<FMA>_body.stl`` (the same mesh in the BodyParts3D body frame, mm: a
drop-in replacement for the source STL in the simulation, so the simulated and
printed shapes are the same); ``print_report.json``.

Needs trimesh (``uv sync --extra eval``), rtree (thickness rays, deviations),
scikit-image (``--thicken-mm``) and manifold3d (``--cut``). Until they are in
the ``eval`` extra, ``--with`` adds them for one run.

Usage:
    PYTHONPATH= uv run --with rtree --with scikit-image --with manifold3d \\
        python scripts/print_organs.py STL_DIR FMA15900 FMA16586 FMA22342 \\
        -o runs/print_organs_tapp --cut FMA22342:z::850 [--thicken-mm 0.25]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh


def names(stl_dir: Path) -> dict[str, str]:
    """FMA id -> English name from BodyParts3D's parts list, if present."""
    f = stl_dir / "parts_list_e.txt"
    out = {}
    if f.exists():
        for line in f.read_text(errors="replace").splitlines()[1:]:
            t = line.split("\t")
            if len(t) >= 2:
                out[t[0].strip('"')] = t[1].strip().strip('"')
    return out


def keep_main_parts(m: trimesh.Trimesh, min_frac: float):
    parts = m.split(only_watertight=False)
    area = np.array([p.area for p in parts])
    keep = area >= min_frac * area.sum()
    kept = trimesh.util.concatenate([p for p, k in zip(parts, keep, strict=True) if k])
    return kept, int(len(parts)), int((~keep).sum()), float(area[~keep].sum() / area.sum())


def repair(m: trimesh.Trimesh) -> trimesh.Trimesh:
    m.merge_vertices()
    m.update_faces(m.nondegenerate_faces())
    m.update_faces(m.unique_faces())
    m.remove_unreferenced_vertices()
    trimesh.repair.fix_winding(m)
    trimesh.repair.fix_inversion(m)
    trimesh.repair.fix_normals(m)
    trimesh.repair.fill_holes(m)
    return m


def surface_deviation(ref: trimesh.Trimesh, m: trimesh.Trimesh, n: int = 20000):
    """(max, rms) distance [mm] from points on m to the surface of ref."""
    pts, _ = trimesh.sample.sample_surface(m, n, seed=0)
    _, d, _ = trimesh.proximity.closest_point(ref, pts)
    return float(d.max()), float(np.sqrt((d**2).mean()))


def wall_thickness(m: trimesh.Trimesh, n: int = 4000) -> np.ndarray:
    """Wall thickness [mm] at random surface points: inward ray to the far side."""
    pts, fi = trimesh.sample.sample_surface(m, n, seed=0)
    nrm = m.face_normals[fi]
    eps = 1e-3 * float(np.median(m.edges_unique_length))
    loc, ri, _ = m.ray.intersects_location(pts - nrm * eps, -nrm, multiple_hits=False)
    return np.linalg.norm(loc - pts[ri], axis=1)


def thicken(
    m: trimesh.Trimesh, r: float, max_voxels: float = 3e7
) -> tuple[trimesh.Trimesh, float, float]:
    """Grow the solid outward by r [mm]: (new mesh, voxel pitch, level shift) [mm].

    Signed distance to the surface on a voxel grid (exact Euclidean distance
    transform of the filled voxelization), contoured by marching cubes. The
    voxelization counts every voxel the surface touches as inside, which
    biases the offset by a fraction of a pitch: the first contour is measured
    against the original surface and the level shifted by the mean error,
    once. The pitch is r / 3, coarser if the grid would exceed ``max_voxels``.
    """
    from scipy import ndimage
    from skimage import measure

    ext = m.extents + 2 * r + 1.0
    pitch = max(r / 3, float(np.prod(ext) / max_voxels) ** (1 / 3))
    pad = int(np.ceil(2 * r / pitch)) + 3
    vox = m.voxelized(pitch).fill()
    inside = np.pad(vox.matrix, pad)
    sdf = np.where(
        inside,
        -ndimage.distance_transform_edt(inside) * pitch,
        ndimage.distance_transform_edt(~inside) * pitch,
    )
    origin = vox.transform[:3, 3] - pad * pitch

    def contour(level):
        verts, faces, _, _ = measure.marching_cubes(sdf, level=level, spacing=(pitch,) * 3)
        out = trimesh.Trimesh(verts + origin, faces[:, ::-1], process=True)
        trimesh.repair.fix_normals(out)
        return out

    out = contour(r)
    pts, _ = trimesh.sample.sample_surface(out, 20000, seed=1)
    _, d, _ = trimesh.proximity.closest_point(m, pts)
    shift = float(np.mean(d)) - r
    return contour(r - shift), pitch, shift


def print_pose(m: trimesh.Trimesh) -> np.ndarray:
    """4x4: centre, thinnest principal axis along z, lowest point at z = 0."""
    c = m.vertices.mean(0)
    _, _, vt = np.linalg.svd(m.vertices - c, full_matrices=False)
    R = vt[[0, 1, 2]]  # longest -> x, middle -> y, thinnest -> z
    if np.linalg.det(R) < 0:
        R[2] *= -1
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = -R @ c
    z0 = (m.vertices @ R.T + T[:3, 3])[:, 2].min()
    T[2, 3] -= z0
    return T


def parse_cut(spec: str) -> tuple[str, int, float | None, float | None]:
    """'FMA22342:z::850' -> ('FMA22342', 2, None, 850.0)."""
    try:
        fma, ax, lo, hi = spec.split(":")
        axis = "xyz".index(ax.lower())
    except ValueError:
        raise SystemExit(f"--cut {spec!r}: expected FMA:AXIS:LO:HI, AXIS in x/y/z") from None
    lo_ = float(lo) if lo else None
    hi_ = float(hi) if hi else None
    if lo_ is None and hi_ is None or (lo_ is not None and hi_ is not None and lo_ >= hi_):
        raise SystemExit(f"--cut {spec!r}: give LO, HI or both, LO below HI")
    return fma, axis, lo_, hi_


def cut(m: trimesh.Trimesh, axis: int, lo, hi) -> tuple[trimesh.Trimesh, np.ndarray, dict]:
    """Keep the slab lo..hi [mm] along axis; returns (mesh, outward normal of the
    larger cut face, report)."""
    blo, bhi = m.bounds[0] - 1.0, m.bounds[1] + 1.0
    if lo is not None:
        blo[axis] = lo
    if hi is not None:
        bhi[axis] = hi
    out = m.intersection(trimesh.creation.box(bounds=[blo, bhi]), engine="manifold")
    if not len(out.faces):
        raise SystemExit("--cut leaves nothing of the organ")
    faces = {}
    for v, sgn in ((lo, -1.0), (hi, 1.0)):
        if v is None:
            continue
        on = (np.abs(out.face_normals[:, axis] - sgn) < 1e-6) & (
            np.abs(out.triangles_center[:, axis] - v) < 1e-3
        )
        n = np.zeros(3)
        n[axis] = sgn
        faces[float(out.area_faces[on].sum())] = n
    area = max(faces)
    rep = {
        "axis": "xyz"[axis],
        "lo_mm": lo,
        "hi_mm": hi,
        "kept_volume_frac": float(out.volume / m.volume) if m.is_volume else None,
        "cut_face_area_mm2": area,
    }
    return out, faces[area], rep


def cut_face_pose(m: trimesh.Trimesh, n_out: np.ndarray) -> np.ndarray:
    """4x4: the cut face (outward normal n_out) down on z = 0, centred in xy."""
    T = trimesh.geometry.align_vectors(n_out, [0, 0, -1])
    v = trimesh.transform_points(m.vertices, T)
    c = (v.min(0) + v.max(0)) / 2
    T[:3, 3] -= [c[0], c[1], v[:, 2].min()]
    return T


def process(stl: Path, name: str, a: argparse.Namespace) -> tuple[trimesh.Trimesh, dict]:
    m = trimesh.load(stl, force="mesh")
    rep: dict = {"source": str(stl), "name": name}
    rep["input"] = {
        "faces": int(len(m.faces)),
        "watertight": bool(m.is_watertight),
        "edge_median_mm": float(np.median(m.edges_unique_length)),
    }
    orig = m.copy()
    m, n_parts, n_drop, area_drop = keep_main_parts(m, a.min_part_frac)
    rep["parts"] = {"total": n_parts, "dropped": n_drop, "dropped_area_frac": area_drop}
    m = repair(m)
    edge = float(np.median(m.edges_unique_length))
    if edge > a.max_edge_mm:
        while np.median(m.edges_unique_length) > a.max_edge_mm:
            m = m.subdivide()
        if not a.no_smooth:
            trimesh.smoothing.filter_taubin(m, iterations=a.smooth_iter)
        dmax, drms = surface_deviation(orig, m)
        rep["refine"] = {
            "smoothed": not a.no_smooth,
            "edge_median_mm": float(np.median(m.edges_unique_length)),
            "max_dev_mm": dmax,
            "rms_dev_mm": drms,
        }
    # cut after smoothing, so the cut face stays flat with a sharp edge
    n_cut = None
    if stl.stem in a.cuts:
        m, n_cut, rep["cut"] = cut(m, *a.cuts[stl.stem][1:])
    if not m.is_watertight:
        rep["warning"] = "not watertight after repair: check in the slicer"

    def walls(mesh):
        t = wall_thickness(mesh)
        return {
            "p5": float(np.percentile(t, 5)),
            "p50": float(np.percentile(t, 50)),
            f"frac_under_{a.min_wall_mm:g}": float((t < a.min_wall_mm).mean()),
        }

    try:
        rep["wall_mm"] = walls(m)
    except ImportError:
        rep["wall_mm"] = "skipped: rtree missing (run with --with rtree)"
    thin = isinstance(rep["wall_mm"], dict) and rep["wall_mm"]["p5"] < a.min_wall_mm
    if a.thicken_mm > 0 and thin:
        before = m
        m, pitch, shift = thicken(m, a.thicken_mm)
        pts, _ = trimesh.sample.sample_surface(m, 20000, seed=0)
        _, dist, _ = trimesh.proximity.closest_point(before, pts)
        rep["thicken"] = {
            "r_mm": a.thicken_mm,
            "voxel_mm": pitch,
            "level_shift_mm": shift,
            "dist_to_unthickened_mm": {
                "mean": float(dist.mean()),
                "min": float(dist.min()),
                "max": float(dist.max()),
            },
            "wall_mm_before": rep["wall_mm"],
        }
        rep["wall_mm"] = walls(m)
    body = m.copy()
    if a.keep_frame:
        T = np.eye(4)
    elif n_cut is not None:
        T = cut_face_pose(m, n_cut)
    else:
        T = print_pose(m)
    m.apply_transform(T)
    rep["transform_from_bodyparts3d_mm"] = T.tolist()
    rep["output"] = {
        "faces": int(len(m.faces)),
        "watertight": bool(m.is_watertight),
        "extent_mm": sorted(float(v) for v in m.extents),
        "volume_cm3": float(m.volume / 1e3) if m.is_watertight else None,
    }
    return m, body, rep


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("stl_dir", type=Path, help="folder with FMA*.stl (BodyParts3D, mm)")
    ap.add_argument("fma", nargs="+", help="FMA ids (file stems), e.g. FMA21964 FMA15900")
    ap.add_argument("-o", "--out", type=Path, default=Path("runs/print_organs"))
    ap.add_argument("--min-part-frac", type=float, default=0.01, help="drop parts below")
    ap.add_argument("--max-edge-mm", type=float, default=1.0, help="refine coarser meshes")
    ap.add_argument("--smooth-iter", type=int, default=10, help="Taubin iterations")
    ap.add_argument("--no-smooth", action="store_true", help="subdivide only (keep facets)")
    ap.add_argument("--min-wall-mm", type=float, default=1.0, help="thin-wall threshold")
    ap.add_argument(
        "--thicken-mm",
        type=float,
        default=0.0,
        help="grow organs with walls under --min-wall-mm outward by this (0: off)",
    )
    ap.add_argument("--keep-frame", action="store_true", help="keep the BodyParts3D frame")
    ap.add_argument(
        "--cut",
        action="append",
        default=[],
        metavar="FMA:AXIS:LO:HI",
        help="keep the slab LO..HI mm along AXIS (body frame) of organ FMA, e.g. FMA22342:z::850",
    )
    a = ap.parse_args()
    a.cuts = {c[0]: c for c in map(parse_cut, a.cut)}
    if unknown := set(a.cuts) - set(a.fma):
        raise SystemExit(f"--cut for organs not in the list: {sorted(unknown)}")

    a.out.mkdir(parents=True, exist_ok=True)
    nm = names(a.stl_dir)
    report = []
    for fma in a.fma:
        stl = a.stl_dir / f"{fma}.stl"
        name = nm.get(fma, nm.get(fma.removesuffix("nsn"), fma))
        m, body, rep = process(stl, name, a)
        slug = name.replace(",", "").replace(" ", "_")
        out = a.out / f"{slug}_{fma}_print.stl"
        m.export(out)
        body.export(a.out / f"{slug}_{fma}_body.stl")
        rep["file"] = str(out)
        rep["file_body_frame"] = str(a.out / f"{slug}_{fma}_body.stl")
        report.append(rep)
        o, p = rep["output"], rep["parts"]
        line = (
            f"{name} ({fma}): {' x '.join(f'{v:.1f}' for v in o['extent_mm'])} mm, "
            f"watertight {o['watertight']}, dropped {p['dropped']} of {p['total']} parts"
        )
        if "refine" in rep:
            r = rep["refine"]
            line += f", refined (dev max {r['max_dev_mm']:.2f} / rms {r['rms_dev_mm']:.2f} mm)"
        if "cut" in rep:
            c = rep["cut"]
            line += f", cut {c['axis']} {c['lo_mm']}..{c['hi_mm']} mm (stands on the cut face)"
        if "thicken" in rep:
            t = rep["thicken"]
            line += f", thickened +{t['r_mm']:g} mm (voxel {t['voxel_mm']:.3f} mm)"
        if isinstance(rep["wall_mm"], dict):
            w = rep["wall_mm"]
            frac = w[f"frac_under_{a.min_wall_mm:g}"]
            line += f", wall p5 {w['p5']:.1f} mm ({frac:.0%} under {a.min_wall_mm:g} mm)"
        print(line)
        if "warning" in rep:
            print(f"  WARNING {rep['warning']}")
    (a.out / "print_report.json").write_text(json.dumps(report, indent=1))
    print(f"wrote {len(report)} STL + print_report.json to {a.out}/")


if __name__ == "__main__":
    main()
