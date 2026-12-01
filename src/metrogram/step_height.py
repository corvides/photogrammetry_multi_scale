"""Step-height evaluation (``metrogram evaluate step-height``).

Gauge blocks (singles or wrung stacks) stand on a flat datum (a granite plate);
a scale target lies on the same datum and gives the board frame (``markers``).
On a point cloud in that frame (sparse ``points_metric.ply`` or dense
``dense_points.ply``) this stage:

1. finds the datum level: the z level with the most support at the datum and at
   every expected top height (both z directions are tried: ChArUco's z points
   into the board, AprilGrid's out of it);
2. fits the datum plane (RANSAC, then least squares with MAD clipping);
3. finds the tops, highest level first: points near each expected height,
   clustered in xy, matched to the layout items (by ``xy_m`` if given, else by
   increasing x); a border is dropped and a plane fitted to each top;
4. refits the datum without the block footprints, and reports each height as
   the mean distance of the top points to the datum plane;
5. regresses measured heights h on certified lengths L: h = a L + b
   (a - 1: depth-scale error, b: offset), and fits a quadratic surface to the
   datum residuals (sag: bowl or dome).

Every threshold derives from the artefact, none is in absolute units: the
height window is a fraction of the smallest gap between levels (datum
included), the top border and the datum exclusion scale with the block section.

Assumptions: the board lies on the datum (parallel within a few degrees), so
the board's z axis is close to the datum normal. A board thinner than the
height window is fitted as part of the datum (paper print: negligible bias);
exclude it (``exclude_xy_m``) otherwise.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from metrogram import ply
from metrogram.config import StepHeightArtefact


@dataclass
class StepHeightSettings:
    window_rel: float = 1 / 3  # height window: x smallest gap between levels
    edge_margin_rel: float = 0.1  # top border dropped: x smallest block width
    footprint_grow_rel: float = 0.5  # datum keeps out of footprints grown by x width
    min_points: int = 10  # per top (sparse clouds are thin)
    max_tilt_deg: float = 10.0  # datum / top normals vs the board z axis
    ransac_iters: int = 300
    ransac_max_points: int = 50_000
    clip_sigma: float = 3.5  # MAD clipping of plane residuals
    seed: int = 0
    temperature_c: float | None = None  # block lengths are scaled to it if given
    exclude_xy_m: list[tuple[float, float, float, float]] = field(default_factory=list)


@dataclass
class Item:
    label: str
    blocks: list[str]
    length_m: float  # certified, at the measurement temperature if given
    u_m: float
    top_section_m: tuple[float, float]  # measuring face of the top block
    foot_section_m: tuple[float, float]  # largest section in the stack
    xy_m: tuple[float, float] | None


def layout_items(art: StepHeightArtefact, layout: str, temperature_c=None) -> list[Item]:
    if layout not in art.layouts:
        raise ValueError(f"{art.name}: no layout '{layout}' (have {sorted(art.layouts)})")
    k = 1.0
    if temperature_c is not None and art.thermal_expansion_per_K:
        k += art.thermal_expansion_per_K * (temperature_c - art.reference_temperature_c)
    out = []
    for it in art.layouts[layout]:
        bs = [art.block(b) for b in it.stack]
        out.append(
            Item(
                label="+".join(it.stack),
                blocks=list(it.stack),
                length_m=k * sum(b.length_m for b in bs),
                u_m=math.sqrt(sum(b.u_m**2 for b in bs)),
                top_section_m=bs[-1].section_m,
                foot_section_m=max((b.section_m for b in bs), key=lambda s: s[0] * s[1]),
                xy_m=it.xy_m,
            )
        )
    return out


# --------------------------------------------------------------------------- geometry


def _plane_lsq(P):
    c = P.mean(0)
    _, _, Vt = np.linalg.svd(P - c, full_matrices=False)
    n = Vt[2]
    return c, (n if n[2] >= 0 else -n)


def robust_plane(P, thr, s: StepHeightSettings, rng):
    """(centre, unit normal with n_z > 0, inlier mask, residuals) of a plane in P.

    RANSAC (normal within ``max_tilt_deg`` of z, inlier band ``thr``), then
    least squares with MAD clipping until the inliers stop changing.
    """
    if len(P) < 3:
        raise ValueError("fewer than 3 points for a plane")
    S = P if len(P) <= s.ransac_max_points else P[rng.choice(len(P), s.ransac_max_points, False)]
    cos_max = math.cos(math.radians(s.max_tilt_deg))
    best, best_n = None, -1
    for _ in range(s.ransac_iters):
        i = rng.choice(len(S), 3, replace=False)
        n = np.cross(S[i[1]] - S[i[0]], S[i[2]] - S[i[0]])
        nn = np.linalg.norm(n)
        if nn == 0 or abs(n[2]) / nn < cos_max:
            continue
        n /= nn
        cnt = np.count_nonzero(np.abs((S - S[i[0]]) @ n) < thr)
        if cnt > best_n:
            best, best_n = (S[i[0]], n), cnt
    if best is None:
        raise ValueError(f"no plane within {s.max_tilt_deg} deg of the board z axis")
    inl = np.abs((P - best[0]) @ best[1]) < thr
    c, n, r = best[0], best[1], (P - best[0]) @ best[1]
    for _ in range(30):
        if inl.sum() < 3:
            raise ValueError("plane fit lost its inliers")
        c, n = _plane_lsq(P[inl])
        r = (P - c) @ n
        sig = 1.4826 * np.median(np.abs(r[inl]))
        new = np.abs(r) <= max(s.clip_sigma * sig, 1e-9 * thr)
        if np.array_equal(new, inl):
            break
        inl = new
    return c, n, inl, r


@dataclass
class Rect:
    """Oriented rectangle in xy (axes: rows are unit vectors)."""

    centre: np.ndarray
    axes: np.ndarray
    half: np.ndarray

    def contains(self, xy, grow=0.0):
        d = (xy - self.centre) @ self.axes.T
        return np.all(np.abs(d) <= self.half + grow, axis=1)

    def corners(self):
        sx, sy = self.half
        loc = np.array([[-sx, -sy], [sx, -sy], [sx, sy], [-sx, sy]])
        return self.centre + loc @ self.axes


def fit_rect(xy) -> Rect:
    c = xy.mean(0)
    _, _, Vt = np.linalg.svd(xy - c, full_matrices=False)
    d = (xy - c) @ Vt.T
    lo, hi = np.percentile(d, 1, axis=0), np.percentile(d, 99, axis=0)
    return Rect(c + ((lo + hi) / 2) @ Vt, Vt, (hi - lo) / 2)


def _clusters(xy, cell):
    """Connected components of the occupied cells (8-connected, one-cell bridge)."""
    lo = xy.min(0)
    ij = np.floor((xy - lo) / cell).astype(np.int64)
    shape = ij.max(0) + 1
    if shape[0] * shape[1] > 16_000_000:
        raise ValueError("top candidates spread too widely (outliers?): use exclude_xy")
    occ = np.zeros(shape, bool)
    occ[ij[:, 0], ij[:, 1]] = True
    occ = ndimage.binary_dilation(occ, np.ones((3, 3), bool))
    lab, _ = ndimage.label(occ, np.ones((3, 3), bool))
    return lab[ij[:, 0], ij[:, 1]]


def datum_level(z, heights, w):
    """(z of the datum, up sign): the level with most support at 0 and at every height.

    Score = sum over levels of log(1 + points within +-w/2): a candidate must be
    backed by all levels, not only by a large flat area (table, board).
    """
    best = (-1.0, 0.0, 1)
    levels = np.concatenate([[0.0], np.asarray(heights, float)])
    for sign in (1, -1):
        zs = np.sort(sign * z)
        lo, hi = np.percentile(zs, [0.1, 99.9])
        for zc in np.arange(lo, hi + w / 4, w / 4):
            a = np.searchsorted(zs, zc + levels - w / 2)
            b = np.searchsorted(zs, zc + levels + w / 2)
            score = float(np.log1p(b - a).sum())
            if score > best[0]:
                best = (score, float(zc), sign)
    _, zc, sign = best
    zs = sign * z
    near = np.abs(zs - zc) < w / 2
    return float(np.median(zs[near])) * sign, sign


def _quad_sag(xy, r):
    """Quadratic surface fitted to datum residuals: (sag, 'bowl' | 'dome', coefficients)."""
    u = xy - xy.mean(0)
    A = np.column_stack([np.ones(len(u)), u, u[:, 0] ** 2, u[:, 0] * u[:, 1], u[:, 1] ** 2])
    coef, *_ = np.linalg.lstsq(A, r, rcond=None)
    q = A[:, 3:] @ coef[3:]
    # the quadratic part alone, with its own best plane removed (tilt is not sag)
    qq = q - A[:, :3] @ np.linalg.lstsq(A[:, :3], q, rcond=None)[0]
    shape = "bowl" if coef[3] + coef[5] > 0 else "dome"
    return float(qq.max() - qq.min()), shape, coef.tolist()


# --------------------------------------------------------------------------- main


def evaluate(P: np.ndarray, art: StepHeightArtefact, layout: str, s: StepHeightSettings):
    """Report dict, per-point labels (-1 other, 0 datum, k+1 item k), plot data."""
    rng = np.random.default_rng(s.seed)
    P = np.asarray(P, float)
    items = layout_items(art, layout, s.temperature_c)
    warnings: list[str] = []
    levels = sorted({round(it.length_m, 9) for it in items})
    gmin = float(np.min(np.diff([0.0, *levels])))
    w = s.window_rel * gmin
    width = min(min(it.top_section_m) for it in items)
    edge = s.edge_margin_rel * width
    xy = P[:, :2]

    keep = np.ones(len(P), bool)
    for x0, y0, x1, y1 in s.exclude_xy_m:
        keep &= ~((xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1))

    # 1-2. coarse datum: level, then plane (z flipped to "up" if needed)
    z_d, up = datum_level(P[keep, 2], levels, w)
    Pu = P * np.array([1.0, 1.0, up])  # z up: tops above the datum
    near = keep & (np.abs(Pu[:, 2] - up * z_d) < w)
    if near.sum() < 3 * s.min_points:
        raise ValueError("datum not found (too few points near the datum level)")
    c, n, _, _ = robust_plane(Pu[near], w / 10, s, rng)
    h = (Pu - c) @ n

    # 3. tops, highest level first; each found top masks its footprint below
    found: dict[int, dict] = {}
    rects: list[tuple[Rect, float]] = []
    for H in reversed(levels):
        ks = [k for k, it in enumerate(items) if round(it.length_m, 9) == H]
        cand = keep & (np.abs(h - H) < w)
        for r, g in rects:
            cand &= ~r.contains(xy, g)
        idx = np.flatnonzero(cand)
        if len(idx) < s.min_points:
            warnings.append(f"no top found at {H * 1e3:g} mm")
            continue
        lab = _clusters(xy[idx], width / 4)
        ids, counts = np.unique(lab, return_counts=True)
        big = [i for i, _ in sorted(zip(ids, counts, strict=True), key=lambda t: -t[1])]
        cl = [idx[lab == i] for i in big if np.count_nonzero(lab == i) >= s.min_points]
        cl = cl[: len(ks)]  # the largest clusters; smaller ones are noise or edges
        if len(cl) < len(ks):
            warnings.append(f"{len(cl)} of {len(ks)} tops found at {H * 1e3:g} mm")
        cents = np.array([xy[c_].mean(0) for c_ in cl]).reshape(-1, 2)
        if cl and all(items[k].xy_m is not None for k in ks):
            cost = np.linalg.norm(
                np.array([items[k].xy_m for k in ks])[:, None, :] - cents[None], axis=2
            )
            rows, cols = linear_sum_assignment(cost)
            pairs = [(ks[i], cl[j]) for i, j in zip(rows, cols, strict=True)]
        else:
            if len(ks) > 1 and cl:
                warnings.append(
                    f"equal heights at {H * 1e3:g} mm without xy_m: matched by increasing x"
                )
            by_x = np.lexsort((cents[:, 1], cents[:, 0])) if len(cl) else []
            pairs = [(ks[i], cl[j]) for i, j in zip(range(len(cl)), by_x, strict=False)]
        for k, pts in pairs:
            it = items[k]
            rect = fit_rect(xy[pts])
            inner = pts[rect.contains(xy[pts], -edge)]
            grow = s.footprint_grow_rel * min(it.foot_section_m)
            rects.append((rect, grow))
            if len(inner) < s.min_points:
                warnings.append(f"{it.label}: {len(inner)} points inside the top border")
                continue
            ct, nt, inl, rt = robust_plane(Pu[inner], w / 10, s, rng)
            found[k] = {"idx": inner[inl], "n": nt, "res": rt[inl], "rect": rect}
            if it.xy_m is not None:
                off = float(np.linalg.norm(rect.centre - np.array(it.xy_m)))
                if off > max(it.top_section_m):
                    warnings.append(
                        f"{it.label}: top found {off * 1e3:.1f} mm from its xy_m (check layout)"
                    )

    # 4. final datum, without the footprints
    dm = keep & (np.abs(h) < w)
    for r, g in rects:
        dm &= ~r.contains(xy, g)
    didx = np.flatnonzero(dm)
    c, n, inl, r = robust_plane(Pu[didx], w / 10, s, rng)
    didx, rd = didx[inl], r[inl]
    hf = (Pu - c) @ n
    sag, shape, quad = _quad_sag(xy[didx], rd)

    labels = np.full(len(P), -1, np.int32)
    labels[didx] = 0
    rows = []
    for k, it in enumerate(items):
        row = {"label": it.label, "blocks": it.blocks, "length_mm": it.length_m * 1e3}
        row["u_length_um"] = it.u_m * 1e6
        if k not in found:
            rows.append({**row, "found": False})
            continue
        f = found[k]
        labels[f["idx"]] = k + 1
        hv = hf[f["idx"]]
        hm = float(hv.mean())
        cos = abs(float(f["n"] @ n))
        rows.append(
            {
                **row,
                "found": True,
                "height_mm": hm * 1e3,
                "err_um": (hm - it.length_m) * 1e6,
                "std_um": float(hv.std()) * 1e6,
                "sem_um": float(hv.std() / math.sqrt(len(hv))) * 1e6,
                "n_points": int(len(hv)),
                "tilt_to_datum_deg": math.degrees(math.acos(min(1.0, cos))),
                "top_flatness_rms_um": float(np.sqrt((f["res"] ** 2).mean())) * 1e6,
                "centre_xy_mm": (f["rect"].centre * 1e3).tolist(),
                "top_size_mm": sorted((2 * f["rect"].half * 1e3).tolist()),
            }
        )

    # 5. regression and level-to-level steps
    ok = [x for x in rows if x["found"]]
    L = np.array([x["length_mm"] for x in ok]) * 1e-3
    hm = np.array([x["height_mm"] for x in ok]) * 1e-3
    reg: dict = {"n_items": len(ok), "n_levels": len(set(np.round(L, 9)))}
    if reg["n_levels"] >= 2:
        A = np.column_stack([L, np.ones_like(L)])
        (a, b), *_ = np.linalg.lstsq(A, hm, rcond=None)
        res = hm - A @ np.array([a, b])
        reg.update({"a": float(a), "a_minus_1_ppm": (a - 1) * 1e6, "b_um": b * 1e6})
        reg["residuals_um"] = (res * 1e6).tolist()
        if len(ok) > 2:
            s2 = float(res @ res) / (len(ok) - 2)
            cov = s2 * np.linalg.inv(A.T @ A)
            reg["se_a_ppm"] = math.sqrt(cov[0, 0]) * 1e6
            reg["se_b_um"] = math.sqrt(cov[1, 1]) * 1e6
            reg["corr_ab"] = float(cov[0, 1] / math.sqrt(cov[0, 0] * cov[1, 1]))
    else:
        reg["note"] = "fewer than 2 distinct lengths: no slope / offset split (see err_um)"
    steps = []
    by_level: dict[float, list[float]] = {}
    for x in ok:
        by_level.setdefault(round(x["length_mm"], 6), []).append(x["height_mm"])
    lv = sorted(by_level)
    for lo_, hi_ in zip(lv[:-1], lv[1:], strict=True):
        dmeas = float(np.mean(by_level[hi_]) - np.mean(by_level[lo_]))
        steps.append(
            {
                "from_mm": lo_,
                "to_mm": hi_,
                "measured_mm": dmeas,
                "err_um": (dmeas - (hi_ - lo_)) * 1e3,
            }
        )

    # datum plane in the board frame (z at the board origin: about -/+ board thickness)
    nb = n * np.array([1.0, 1.0, up])
    cb = c * np.array([1.0, 1.0, up])
    z0 = float(cb[2] - (nb[0] * (0 - cb[0]) + nb[1] * (0 - cb[1])) / nb[2])
    datum = {
        "n_points": int(len(didx)),
        "rms_um": float(np.sqrt((rd**2).mean())) * 1e6,
        "pv_um": float(rd.max() - rd.min()) * 1e6,
        "p99_abs_um": float(np.percentile(np.abs(rd), 99)) * 1e6,
        "sag_um": sag * 1e6,
        "shape": shape,
        "quadratic_coef": quad,
        "normal_board": nb.tolist(),
        "tilt_to_board_z_deg": math.degrees(math.acos(min(1.0, abs(float(nb[2]))))),
        "z_at_board_origin_mm": z0 * 1e3,
        "up_is_board": "+z" if up > 0 else "-z",
    }
    report = {
        "artefact": art.name,
        "lengths_certified": art.lengths_certified,
        "layout": layout,
        "n_points": int(len(P)),
        "temperature_c": s.temperature_c,
        "height_window_mm": w * 1e3,
        "datum": datum,
        "items": rows,
        "steps": steps,
        "regression": reg,
        "settings": asdict(s),
        "warnings": warnings,
    }
    plot = {
        "datum_xy": xy[didx],
        "datum_res": rd,
        "rects": [f["rect"] for f in found.values()],
    }
    return report, labels, plot


def load_cloud(path: str | Path) -> tuple[np.ndarray, Path]:
    """Points (N, 3) from a PLY, or from a dense / markers output dir."""
    path = Path(path)
    if path.is_dir():
        for name in ("dense_points.ply", "points_metric.ply"):
            if (path / name).exists():
                path = path / name
                break
        else:
            raise ValueError(f"{path}: no dense_points.ply or points_metric.ply")
    v = ply.read_vertices(path)
    return np.column_stack([v["x"], v["y"], v["z"]]).astype(np.float64), path


_COLORS = [(230, 97, 1), (94, 60, 153), (27, 158, 119), (217, 95, 2), (231, 41, 138)]


def write(report, labels, plot, P, out: Path, meta: dict) -> None:
    from metrogram import plots

    out.mkdir(parents=True, exist_ok=True)
    report = {**meta, **report}
    (out / "step_height_report.json").write_text(json.dumps(report, indent=1))
    rgb = np.full((len(P), 3), 170, np.uint8)
    rgb[labels == 0] = (70, 130, 180)
    for k in range(1, labels.max() + 1):
        rgb[labels == k] = _COLORS[(k - 1) % len(_COLORS)]
    ply.write_points(
        out / "step_height_points.ply",
        P,
        rgb,
        comment="metrogram step-height: blue datum, coloured tops, grey unused",
    )
    plots.step_height(report, plot, out / "step_height.png")


def summary(r: dict) -> str:
    d = r["datum"]
    lines = [
        f"step height: {r['artefact']} layout {r['layout']} "
        f"({'certified' if r['lengths_certified'] else 'NOMINAL'} lengths)",
        f"  datum: {d['n_points']} pts, RMS {d['rms_um']:.1f} um, PV {d['pv_um']:.1f} um, "
        f"sag {d['sag_um']:.1f} um ({d['shape']}), up = board {d['up_is_board']}",
    ]
    for x in r["items"]:
        if not x["found"]:
            lines.append(f"  {x['label']:>10}: L {x['length_mm']:.4f} mm  NOT FOUND")
            continue
        lines.append(
            f"  {x['label']:>10}: L {x['length_mm']:.4f} mm  h {x['height_mm']:.4f} mm  "
            f"h-L {x['err_um']:+.1f} um  (std {x['std_um']:.1f}, n {x['n_points']})"
        )
    g = r["regression"]
    if "a" in g:
        se = f" (se {g['se_a_ppm']:.0f} ppm / {g['se_b_um']:.1f} um)" if "se_a_ppm" in g else ""
        lines.append(
            f"  h = a L + b: a - 1 = {g['a_minus_1_ppm']:+.0f} ppm, b = {g['b_um']:+.1f} um{se}"
        )
    else:
        lines.append(f"  regression: {g['note']}")
    lines += [f"  WARNING {w}" for w in r["warnings"]]
    return "\n".join(lines)
