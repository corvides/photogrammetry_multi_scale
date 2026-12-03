"""Seated joints between two printed organs that touch (e.g. ligament on hip bone).

Works on the output of ``print_organs.py`` (STLs in print pose + the transforms
back to the BodyParts3D body frame). In the body frame:

1. contact patches: where the part (ligament) touches or overlaps the base
   (hip bone), clustered into joints (the ligament has two: iliac spine and
   pubic tubercle);
2. matching faces: the base is subtracted from the part, so each end of the
   part is the negative of the bone surface it rests on (no overlap left);
3. seats: a low rim on the base around each end's footprint (``--rim-h-mm``
   high, ``--rim-w-mm`` wide, ``--gap-mm`` clearance). The end drops into its
   outlined seat, which fixes it sideways; glue holds it. (Pins do not fit:
   the ligament's ends are thin flaps, 0.7–2.3 mm thick along the bone
   normal.)

Outputs in ``-o``: both parts back in print pose (``*_joined_print.stl``), the
assembly in the body frame (``assembly_body_frame.stl``, for the simulation),
and ``join_report.json`` (joints: centres in the body frame and in each
part's print frame, patch sizes, end thickness, distance between the joints).

Needs trimesh, rtree, manifold3d (booleans) and scikit-image (offsets, via
``print_organs.thicken``); until they are in the ``eval`` extra, ``--with``
adds them for one run.

Usage:
    PYTHONPATH= uv run --with rtree --with manifold3d --with scikit-image \\
        python scripts/join_organs.py runs/print_organs --part ligament --base "hip bone"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.cluster.hierarchy import fcluster, linkage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from print_organs import thicken  # noqa: E402


def load_body(d: Path, report: list[dict], key: str):
    hits = [r for r in report if key.lower() in r["name"].lower()]
    if len(hits) != 1:
        raise SystemExit(f"'{key}' matches {len(hits)} organs in {d}/print_report.json")
    r = hits[0]
    T = np.array(r["transform_from_bodyparts3d_mm"])
    m = trimesh.load(r["file"], force="mesh")
    m.apply_transform(np.linalg.inv(T))
    return m, T, r


def signed_distance(base, pts, chunk=2000):
    """> 0 inside base."""
    return np.concatenate(
        [
            trimesh.proximity.signed_distance(base, pts[i : i + chunk])
            for i in range(0, len(pts), chunk)
        ]
    )


def first_hit(mesh, origin, direction):
    loc, _, _ = mesh.ray.intersects_location([origin], [direction], multiple_hits=False)
    return float(np.linalg.norm(loc[0] - origin)) if len(loc) else 0.0


def crop(m, centre, half):
    box = trimesh.creation.box(extents=[2 * half] * 3)
    box.apply_translation(centre)
    return m.intersection(box, engine="manifold")


def seat_rim(part, base, p, n, half, gap, rim_w, rim_h, sink=0.2):
    """Ring on the base surface around the part's footprint near p.

    The ring reaches ``sink`` below the bone surface (bone shifted along -n),
    so the union overlaps instead of touching: coincident surfaces leave
    slivers that break watertightness once written to STL (float32).
    """
    end = crop(part, p, half)
    bone = crop(base, p, half + rim_h + 2)
    outer, _, _ = thicken(end, gap + rim_w)
    inner, _, _ = thicken(end, gap)
    above, _, _ = thicken(bone, rim_h)
    ring = outer.difference(inner, engine="manifold")
    sunk = bone.copy()
    sunk.apply_translation(-n * sink)
    layer = above.difference(sunk, engine="manifold")
    # keep away from the crop box faces (the part continues past them)
    inside = trimesh.creation.box(extents=[2 * (half - 1.0)] * 3)
    inside.apply_translation(p)
    return ring.intersection(layer, engine="manifold").intersection(inside, engine="manifold")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n")[0], formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    ap.add_argument("dir", type=Path, help="print_organs.py output (with print_report.json)")
    ap.add_argument("--part", required=True, help="organ resting on the base (name substring)")
    ap.add_argument("--base", required=True, help="organ it rests on (name substring)")
    ap.add_argument("-o", "--out", type=Path, help="output dir (default DIR/joined)")
    ap.add_argument("--contact-mm", type=float, default=0.5, help="gap still counted as contact")
    ap.add_argument("--gap-mm", type=float, default=0.15, help="clearance between end and rim")
    ap.add_argument("--rim-w-mm", type=float, default=0.8, help="rim width (2 lines of 0.4 mm)")
    ap.add_argument("--rim-h-mm", type=float, default=0.6, help="rim height above the bone")
    ap.add_argument("--margin-mm", type=float, default=4.0, help="crop margin around a patch")
    a = ap.parse_args()
    out = a.out or a.dir / "joined"
    out.mkdir(parents=True, exist_ok=True)

    report = json.loads((a.dir / "print_report.json").read_text())
    part, Tp, rp = load_body(a.dir, report, a.part)
    base, Tb, rb = load_body(a.dir, report, a.base)

    # 1. contact patches on the part, clustered into joints
    V = part.vertices[:: max(1, len(part.vertices) // 20_000)]
    V = V[np.all((V > base.bounds[0] - 2) & (V < base.bounds[1] + 2), axis=1)]
    sd = signed_distance(base, V)
    near = sd > -a.contact_mm
    C, sdC = V[near], sd[near]
    if len(C) < 10:
        raise SystemExit("the two organs do not touch: no joint to make")
    lab = fcluster(linkage(C, "single"), t=5.0, criterion="distance")
    joints = []
    for k in np.unique(lab):
        P = C[lab == k]
        if len(P) < 10:
            continue
        _, _, fi = trimesh.proximity.closest_point(base, P)
        n = base.face_normals[fi].mean(0)
        n /= np.linalg.norm(n)
        p = trimesh.proximity.closest_point(base, [P.mean(0)])[0][0]
        joints.append({"p": p, "n": n, "patch": P, "overlap": float(sdC[lab == k].max())})
    print(f"{len(joints)} joints between {rp['name']} and {rb['name']}")

    # 2. matching faces: no overlap, the part's ends take the bone's shape
    part = part.difference(base, engine="manifold")

    # 3. seats on the base
    rows = []
    for j, J in enumerate(joints):
        p, n = J["p"], J["n"]
        half = float(np.ptp(J["patch"], 0).max()) / 2 + a.margin_mm
        rim = seat_rim(part, base, p, n, half, a.gap_mm, a.rim_w_mm, a.rim_h_mm)
        if len(rim.faces):
            base = base.union(rim, engine="manifold")
        rows.append(
            {
                "joint": j,
                "centre_body_mm": p.tolist(),
                "normal_body": n.tolist(),
                "centre_part_print_mm": trimesh.transform_points([p], Tp)[0].tolist(),
                "centre_base_print_mm": trimesh.transform_points([p], Tb)[0].tolist(),
                "patch_span_mm": np.ptp(J["patch"], 0).tolist(),
                "overlap_removed_mm": J["overlap"],
                "end_thickness_mm": first_hit(part, p + n * 0.05, n),
                "rim_volume_mm3": float(rim.volume) if len(rim.faces) else 0.0,
            }
        )
    spacing = None
    if len(rows) == 2:
        spacing = float(
            np.linalg.norm(np.subtract(rows[0]["centre_body_mm"], rows[1]["centre_body_mm"]))
        )

    # outputs: parts in print pose, assembly in the body frame
    trimesh.util.concatenate([part, base]).export(out / "assembly_body_frame.stl")
    files = {}
    for m, T, r_ in ((part, Tp, rp), (base, Tb, rb)):
        mm = m.copy()
        mm.apply_transform(T)
        f = out / Path(r_["file"]).name.replace("_print.stl", "_joined_print.stl")
        mm.export(f)
        # STL stores float32: vertices a hair apart can collapse into zero-area
        # triangles (seen at the rims); drop them on the reloaded mesh, rewrite
        back = trimesh.load(f)
        back.update_faces(back.nondegenerate_faces())
        back.update_faces(back.unique_faces())
        back.remove_unreferenced_vertices()
        back.merge_vertices()
        back.export(f)
        ok = bool(trimesh.load(f).is_volume)
        files[r_["name"]] = {"file": str(f), "watertight": ok}
    rep = {
        "part": rp["name"],
        "base": rb["name"],
        "gap_mm": a.gap_mm,
        "rim_w_mm": a.rim_w_mm,
        "rim_h_mm": a.rim_h_mm,
        "joints": rows,
        "joint_spacing_mm": spacing,
        "files": files,
        "assembly_body_frame": str(out / "assembly_body_frame.stl"),
    }
    (out / "join_report.json").write_text(json.dumps(rep, indent=1))
    for x in rows:
        print(
            f"  joint {x['joint']}: patch {' x '.join(f'{v:.0f}' for v in x['patch_span_mm'])} mm, "
            f"end {x['end_thickness_mm']:.1f} mm thick, overlap removed "
            f"{x['overlap_removed_mm']:.2f} mm, rim {x['rim_volume_mm3']:.1f} mm3"
        )
    if spacing:
        print(f"  joints {spacing:.1f} mm apart (centre to centre)")
    for name, f in files.items():
        print(f"  {name}: {f['file']} (watertight {f['watertight']})")
    print(f"wrote {out}/")


if __name__ == "__main__":
    main()
