"""Stereo calibration of a camera pair (e.g. a stereo endoscope) from a planar target.

Inputs: the two eyes as two videos (or two image folders with the same file
names), the target, and each eye's intrinsics from ``metrogram calibrate``.

1. Frame offset (videos only): the two streams may not start on the same frame
   (CV2005 + MEDIRECO: 808 vs 806 frames in one clip). The offset is the lag
   that best correlates the frame-to-frame brightness changes of the two
   videos; a sync event at the start (light off/on) makes it unambiguous. It
   is estimated on each half of the recording too: different values mean the
   streams drift, and pairing by one offset is then wrong.
2. Pairing: right frame = left frame + lag. Only frames where the board is
   still in both eyes are used (median corner motion per frame under
   ``still_px``), so a sync error of a frame or two does not matter; one pair
   per still segment (the one with the most common corners).
3. ``cv2.stereoCalibrate`` with the intrinsics fixed (default) on the corners
   seen by both eyes; views with an error above ``reject_factor`` x the median
   are rejected in rounds. Every ``1/holdout_frac``-th pair is held out.
4. Rectification (``cv2.stereoRectify``) and two checks on the held-out pairs:
   the vertical disparity of rectified corners (0 for a perfect calibration),
   and the board triangulated in 3D against its known geometry (RMS and scale
   error: tests the baseline, i.e. the metric depth).

Geometry reported: baseline, which side the second camera is on, rotation
between the eyes split into vergence (about y), pitch (x) and roll (z), where
the optical axes cross (converged rig), and the principal-point difference
(a horizontal image shift makes a parallel rig look converged).

Conventions: OpenCV. x1 = R x0 + T maps left-camera coordinates to the right
camera's; metres.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

from metrogram.geometry import umeyama
from metrogram.sources import Source
from metrogram.targets import BoardDetector


@dataclass
class StereoSettings:
    stride: int = 2  # detect on every n-th frame
    lag: int | None = None  # right index - left index; None = estimate (videos)
    max_lag: int = 120  # frames searched each way
    still_px: float = 0.5  # max median corner motion per frame for a still view
    min_points: int = 12  # corners common to both eyes
    max_pairs: int = 60
    holdout_frac: float = 0.2
    reject_factor: float = 3.0
    max_reject_rounds: int = 5
    refine_intrinsics: bool = False


@dataclass
class Intrinsics:
    K: np.ndarray
    dist: np.ndarray
    size: tuple[int, int]
    model: str
    source: str

    @classmethod
    def load(cls, path: str | Path) -> Intrinsics:
        d = yaml.safe_load(Path(path).read_text())
        if d.get("kind") != "calibration":
            raise ValueError(f"{path}: not a calibration.yaml from 'metrogram calibrate'")
        return cls(
            np.array(d["opencv"]["K"], float),
            np.array(d["opencv"]["dist"], float),
            (int(d["image_size"]["width"]), int(d["image_size"]["height"])),
            d["model"],
            str(path),
        )


# ---------------------------------------------------------------- frame offset


def brightness(source: Source, size: int = 64) -> np.ndarray:
    """Mean grey level of every frame (downscaled), for the lag search."""
    out = []
    for fr in source.frames(stride=1):
        g = cv2.resize(fr.gray, (size, size), interpolation=cv2.INTER_AREA)
        out.append(float(g.mean()))
    return np.array(out)


def _lag_scores(a: np.ndarray, b: np.ndarray, max_lag: int) -> tuple[np.ndarray, np.ndarray]:
    """Correlation of the brightness changes, a[i] with b[i + lag]."""
    da, db = np.diff(a), np.diff(b)
    lags = np.arange(-max_lag, max_lag + 1)
    sc = np.full(len(lags), np.nan)
    for k, L in enumerate(lags):
        i0, i1 = max(0, -L), min(len(da), len(db) - L)
        if i1 - i0 < 20:
            continue
        x, y = da[i0:i1], db[i0 + L : i1 + L]
        if x.std() > 0 and y.std() > 0:
            sc[k] = float(np.corrcoef(x, y)[0, 1])
    return lags, sc


def estimate_lag(a: np.ndarray, b: np.ndarray, max_lag: int) -> dict:
    """Best lag (right index = left index + lag) on the whole series and per half."""

    def best(x, y):
        lags, sc = _lag_scores(x, y, max_lag)
        if np.all(np.isnan(sc)):
            return None, None, None
        k = int(np.nanargmax(sc))
        rest = np.delete(sc, range(max(0, k - 2), k + 3))
        second = float(np.nanmax(rest)) if np.any(~np.isnan(rest)) else None
        return int(lags[k]), float(sc[k]), second

    lag, peak, second = best(a, b)
    h = min(len(a), len(b)) // 2
    lag1, peak1, _ = best(a[:h], b[:h])
    lag2, peak2, _ = best(a[h:], b[h:])
    rep = {
        "lag": lag,
        "peak_corr": peak,
        "second_corr": second,
        "lag_first_half": lag1,
        "lag_second_half": lag2,
        "n_frames": [len(a), len(b)],
        "warnings": [],
    }
    if lag is None or peak is None or peak < 0.5:
        rep["warnings"].append(
            "weak frame-offset estimate (no clear brightness event): record a sync event "
            "(light off/on) or give --lag"
        )
    elif second is not None and second > 0.8 * peak:
        rep["warnings"].append(f"ambiguous frame offset (second peak {second:.2f} vs {peak:.2f})")
    if lag1 is not None and lag2 is not None and lag1 != lag2:
        rep["warnings"].append(
            f"frame offset differs between halves ({lag1} vs {lag2}): the streams drift; "
            "pairs far from the sync event may be mismatched (still views limit the damage)"
        )
    return rep


# ------------------------------------------------------------------- pairing


def scan(source: Source, detector: BoardDetector, stride: int, log=None) -> dict:
    """index -> Detection, plus the image size."""
    dets, size = {}, None
    for fr in source.frames(stride=stride):
        if size is None:
            size = fr.gray.shape[::-1]
        d = detector.detect(fr.gray)
        if d is not None and len(d) >= 4:
            dets[fr.index] = d
    if log:
        print(f"  {source.description}: {len(dets)} frames with detections", file=log)
    return {"dets": dets, "size": size}


def _motion(d0, d1) -> float | None:
    """Median displacement of the common corners between two detections [px]."""
    common, i0, i1 = np.intersect1d(d0.point_ids, d1.point_ids, return_indices=True)
    if len(common) < 4:
        return None
    return float(np.median(np.linalg.norm(d0.img[i0] - d1.img[i1], axis=1)))


def still_frames(dets: dict, stride: int, still_px: float) -> set[int]:
    """Frames whose detections barely move with respect to both scanned neighbours."""
    out = set()
    for i, d in dets.items():
        ms = [_motion(d, dets[j]) for j in (i - stride, i + stride) if j in dets]
        ms = [m for m in ms if m is not None]
        if len(ms) == 2 and max(ms) / stride <= still_px:
            out.add(i)
    return out


@dataclass
class Pair:
    left: int
    right: int
    obj: np.ndarray
    img_l: np.ndarray
    img_r: np.ndarray
    status: str = "train"  # train | holdout | rejected
    rms_px: tuple[float, float] | None = None


def make_pairs(left: dict, right: dict, lag: int, s: StereoSettings, stills=True) -> list[Pair]:
    dl, dr = left["dets"], right["dets"]
    if stills:
        sl, sr = still_frames(dl, s.stride, s.still_px), still_frames(dr, s.stride, s.still_px)
    else:
        sl, sr = set(dl), set(dr)
    cand = []
    for i in sorted(sl):
        j = i + lag
        if j not in sr:
            continue
        a, b = dl[i], dr[j]
        common, ia, ib = np.intersect1d(a.point_ids, b.point_ids, return_indices=True)
        if len(common) >= s.min_points:
            cand.append(Pair(i, j, a.obj[ia], a.img[ia], b.img[ib]))
    if not stills:
        segments = [[p] for p in cand]
    else:  # one pair per still segment (consecutive scanned frames)
        segments: list[list[Pair]] = []
        for p in cand:
            if segments and p.left - segments[-1][-1].left <= s.stride:
                segments[-1].append(p)
            else:
                segments.append([p])
    pairs = [
        max(seg, key=lambda p: (len(p.obj), -abs(p.left - seg[len(seg) // 2].left)))
        for seg in segments
    ]
    if len(pairs) > s.max_pairs:
        keep = np.linspace(0, len(pairs) - 1, s.max_pairs).round().astype(int)
        pairs = [pairs[k] for k in np.unique(keep)]
    if s.holdout_frac > 0 and len(pairs) >= 10:
        step = max(2, int(round(1 / s.holdout_frac)))
        for k in range(step // 2, len(pairs), step):
            pairs[k].status = "holdout"
    return pairs


# --------------------------------------------------------------- calibration


@dataclass
class StereoResult:
    K1: np.ndarray
    d1: np.ndarray
    K2: np.ndarray
    d2: np.ndarray
    R: np.ndarray
    T: np.ndarray
    E: np.ndarray
    F: np.ndarray
    size: tuple[int, int]
    rms_px: float
    pairs: list[Pair]
    rect: dict
    report: dict


def _rectified(p: Pair, K1, d1, K2, d2, R1, R2, P1, P2):
    ul = cv2.undistortPoints(p.img_l.reshape(-1, 1, 2), K1, d1, R=R1, P=P1).reshape(-1, 2)
    ur = cv2.undistortPoints(p.img_r.reshape(-1, 1, 2), K2, d2, R=R2, P=P2).reshape(-1, 2)
    return ul, ur


def _board_check(p: Pair, ul, ur, P1, P2) -> dict:
    """Triangulate the corners (rectified left frame) and fit the board geometry."""
    X = cv2.triangulatePoints(P1, P2, ul.T.astype(np.float64), ur.T.astype(np.float64))
    X = (X[:3] / X[3]).T
    sim = umeyama(p.obj, X, with_scale=True)
    rigid = umeyama(p.obj, X, with_scale=False)
    res = X - (p.obj @ rigid.R.T + rigid.t)
    return {
        "scale_ppm": (sim.scale - 1) * 1e6,
        "rms_mm": float(np.sqrt((res**2).sum(1).mean()) * 1e3),
        "distance_m": float(np.linalg.norm(X.mean(0))),
    }


def _stats(v) -> dict:
    v = np.asarray(v, float)
    if not len(v):
        return {}
    return {
        "n": int(len(v)),
        "median": float(np.median(v)),
        "rms": float(np.sqrt((v**2).mean())),
        "p95": float(np.percentile(np.abs(v), 95)),
    }


def geometry(R: np.ndarray, T: np.ndarray, K1, K2) -> dict:
    """Baseline, side, vergence / pitch / roll, axis crossing, principal-point shift."""
    T = T.ravel()
    C = -R.T @ T  # right camera centre in the left camera frame
    axis = R.T @ np.array([0.0, 0.0, 1.0])  # right optical axis in the left frame
    rv = cv2.Rodrigues(R)[0].ravel()
    out = {
        "baseline_mm": float(np.linalg.norm(T) * 1e3),
        "right_centre_in_left_mm": (C * 1e3).tolist(),
        "second_camera_is_on_the": "right" if C[0] > 0 else "left",
        "rotation_deg": float(np.degrees(np.linalg.norm(rv))),
        # small-angle split of the rotation (Rodrigues vector components)
        "vergence_deg_about_y": float(np.degrees(rv[1])),
        "pitch_deg_about_x": float(np.degrees(rv[0])),
        "roll_deg_about_z": float(np.degrees(rv[2])),
        "principal_point_diff_px": {
            "cx_left_minus_right": float(K1[0, 2] - K2[0, 2]),
            "cy_left_minus_right": float(K1[1, 2] - K2[1, 2]),
        },
    }
    # where the right optical axis crosses the left one (x = 0) in the xz plane
    if abs(axis[0]) > 1e-9:
        t = -C[0] / axis[0]
        z = C[2] + t * axis[2]
        out["axes_cross_at_m"] = float(z) if t > 0 and z > 0 else None
    else:
        out["axes_cross_at_m"] = None
    out["rig"] = (
        "converged (optical axes cross in front)"
        if out["axes_cross_at_m"]
        else "parallel or diverging axes"
    )
    # disparity at infinity in raw (unrectified) pixels, from vergence and pp shift
    fx = float(K1[0, 0])
    out["raw_disparity_at_infinity_px"] = float(
        fx * np.tan(-np.radians(out["vergence_deg_about_y"])) + (K1[0, 2] - K2[0, 2])
    )
    return out


def calibrate(
    pairs: list[Pair], L: Intrinsics, Rt: Intrinsics, s: StereoSettings, log=sys.stderr
) -> StereoResult:
    if L.size != Rt.size:
        raise ValueError(f"image sizes differ: left {L.size}, right {Rt.size}")
    flags = cv2.CALIB_FIX_INTRINSIC
    if s.refine_intrinsics:
        flags = cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_K3
    crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 200, 1e-10)
    K1, d1, K2, d2 = L.K.copy(), L.dist.copy(), Rt.K.copy(), Rt.dist.copy()
    for rnd in range(s.max_reject_rounds + 1):
        train = [p for p in pairs if p.status == "train"]
        if len(train) < 5:
            raise ValueError(f"only {len(train)} usable stereo pairs; need at least 5")
        rms, K1, d1, K2, d2, R, T, E, F, _, _, per = cv2.stereoCalibrateExtended(
            [p.obj.reshape(-1, 1, 3).astype(np.float32) for p in train],
            [p.img_l.reshape(-1, 1, 2) for p in train],
            [p.img_r.reshape(-1, 1, 2) for p in train],
            L.K.copy(),
            L.dist.copy(),
            Rt.K.copy(),
            Rt.dist.copy(),
            L.size,
            np.eye(3),
            np.zeros((3, 1)),
            flags=flags,
            criteria=crit,
        )
        per = np.asarray(per).reshape(-1, 2)
        for p, e in zip(train, per, strict=True):
            p.rms_px = (float(e[0]), float(e[1]))
        worst = per.max(1)
        thresh = s.reject_factor * float(np.median(worst))
        bad = [p for p, w in zip(train, worst, strict=True) if w > thresh]
        if log:
            print(
                f"  round {rnd}: {len(train)} pairs, RMS {rms:.3f} px, {len(bad)} above "
                f"{thresh:.3f} px",
                file=log,
            )
        if not bad or rnd == s.max_reject_rounds:
            break
        for p in sorted(bad, key=lambda p: -max(p.rms_px))[: max(1, len(train) // 10)]:
            p.status = "rejected"

    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(K1, d1, K2, d2, L.size, R, T, alpha=0)
    checks = {}
    for status in ("train", "holdout"):
        dy, scale, rmsb, dist = [], [], [], []
        for p in pairs:
            if p.status != status:
                continue
            ul, ur = _rectified(p, K1, d1, K2, d2, R1, R2, P1, P2)
            dy.append(ur[:, 1] - ul[:, 1])
            b = _board_check(p, ul, ur, P1, P2)
            scale.append(b["scale_ppm"])
            rmsb.append(b["rms_mm"])
            dist.append(b["distance_m"])
        if dy:
            checks[status] = {
                "n_pairs": len(dist),
                "rectified_dy_px": _stats(np.concatenate(dy)),
                "board_scale_ppm": _stats(scale),
                "board_rms_mm": _stats(rmsb),
                "distance_m": {"min": float(min(dist)), "max": float(max(dist))},
            }
    geo = geometry(R, T, K1, K2)
    warnings = []
    h = checks.get("holdout")
    if h is None:
        warnings.append("no holdout pairs (fewer than 10): no independent check")
    else:
        if h["rectified_dy_px"]["p95"] > 1.0:
            warnings.append(
                f"held-out rectified vertical disparity p95 {h['rectified_dy_px']['p95']:.2f} px "
                "> 1 px: stereo geometry or intrinsics not consistent"
            )
        if abs(h["board_scale_ppm"]["median"]) > 2000:
            warnings.append(
                f"held-out board scale off by {h['board_scale_ppm']['median']:.0f} ppm: "
                "baseline or focal length wrong (or the board's square size)"
            )
    n_rej = sum(p.status == "rejected" for p in pairs)
    report = {
        "rms_px": float(rms),
        "n_pairs": {k: sum(p.status == k for p in pairs) for k in ("train", "holdout", "rejected")},
        "intrinsics_fixed": not s.refine_intrinsics,
        "geometry": geo,
        "checks": checks,
        "rectification": {
            "alpha": 0,
            "roi_left": [int(v) for v in roi1],
            "roi_right": [int(v) for v in roi2],
            "rectified_fx_px": float(P1[0, 0]),
            "depth_per_px_disparity_at_10cm_mm": float(
                0.1**2 / (P1[0, 0] * np.linalg.norm(T)) * 1e3
            ),
        },
        "warnings": warnings,
    }
    if n_rej:
        report["rejected_pairs"] = [[p.left, p.right] for p in pairs if p.status == "rejected"]
    rect = {"R1": R1, "R2": R2, "P1": P1, "P2": P2, "Q": Q}
    return StereoResult(
        K1, d1.ravel(), K2, d2.ravel(), R, T, E, F, L.size, float(rms), pairs, rect, report
    )


def run(
    left: Source,
    right: Source,
    detector: BoardDetector,
    L: Intrinsics,
    Rt: Intrinsics,
    s: StereoSettings,
    log=sys.stderr,
) -> StereoResult:
    videos = left.video is not None and right.video is not None
    lag_rep: dict = {"lag": s.lag, "given": s.lag is not None}
    if videos and s.lag is None:
        if log:
            print("estimating the frame offset from brightness changes", file=log)
        lag_rep = estimate_lag(brightness(left), brightness(right), s.max_lag)
        lag_rep["given"] = False
        if lag_rep["lag"] is None:
            raise ValueError("cannot estimate the frame offset: give --lag")
    lag = int(lag_rep["lag"] or 0)
    if not videos:
        if len(left) != len(right):
            raise ValueError(f"{len(left)} left vs {len(right)} right images: pair them by name")
        s = StereoSettings(**{**s.__dict__, "stride": 1})
    if log:
        print(f"frame offset: right = left {lag:+d}", file=log)
    a = scan(left, detector, s.stride, log)
    b = scan(right, detector, s.stride, log)
    for side, sc, cal in (("left", a, L), ("right", b, Rt)):
        if sc["size"] != cal.size:
            raise ValueError(f"{side} images are {sc['size']}, its calibration is {cal.size}")
    pairs = make_pairs(a, b, lag, s, stills=videos)
    if log:
        print(f"  {len(pairs)} stereo pairs (still in both eyes, common corners)", file=log)
    res = calibrate(pairs, L, Rt, s, log)
    res.report["frame_offset"] = lag_rep
    res.report["warnings"] = lag_rep.get("warnings", []) + res.report["warnings"]
    return res


# ---------------------------------------------------------------------- output


def _m(a) -> list:
    return np.asarray(a, float).round(9).tolist()


def write(res: StereoResult, out: Path, meta: dict) -> list[Path]:
    import json

    out.mkdir(parents=True, exist_ok=True)
    g = res.report["geometry"]
    data = {
        "kind": "stereo_calibration",
        **meta,
        "convention": "OpenCV; x_right = R x_left + T; metres; pixel centres at integers",
        "image_size": {"width": res.size[0], "height": res.size[1]},
        "left": {"K": _m(res.K1), "dist": _m(res.d1)},
        "right": {"K": _m(res.K2), "dist": _m(res.d2)},
        "R": _m(res.R),
        "T": _m(res.T.ravel()),
        "E": _m(res.E),
        "F": _m(res.F),
        "rectification": {k: _m(v) for k, v in res.rect.items()},
        "baseline_mm": round(g["baseline_mm"], 4),
        "rms_px": round(res.rms_px, 4),
        "frame_offset": res.report.get("frame_offset", {}).get("lag"),
    }
    p1 = out / "stereo.yaml"
    p1.write_text(yaml.safe_dump(data, sort_keys=False, default_flow_style=None, width=100))
    rep = {**meta, **res.report}
    rep["pairs"] = [
        {"left": p.left, "right": p.right, "n": len(p.obj), "status": p.status, "rms_px": p.rms_px}
        for p in res.pairs
    ]
    p2 = out / "stereo_report.json"
    p2.write_text(json.dumps(rep, indent=1))
    return [p1, p2]


def summary(res: StereoResult) -> str:
    r = res.report
    g = r["geometry"]
    n = r["n_pairs"]
    cross = g["axes_cross_at_m"]
    pp = g["principal_point_diff_px"]["cx_left_minus_right"]
    lines = [
        f"stereo: {n['train']} pairs ({n['holdout']} held out, {n['rejected']} rejected), "
        f"RMS {r['rms_px']:.3f} px",
        f"  baseline {g['baseline_mm']:.3f} mm, "
        f"second camera on the {g['second_camera_is_on_the']}",
        f"  rotation {g['rotation_deg']:.3f} deg: vergence {g['vergence_deg_about_y']:+.3f}, "
        f"pitch {g['pitch_deg_about_x']:+.3f}, roll {g['roll_deg_about_z']:+.3f} deg",
        "  axes cross at "
        + (f"{cross * 100:.1f} cm" if cross else "no point in front")
        + f"; principal points differ by {pp:+.1f} px (x); "
        f"raw disparity at infinity {g['raw_disparity_at_infinity_px']:+.1f} px",
    ]
    for k in ("train", "holdout"):
        c = r["checks"].get(k)
        if c:
            lines.append(
                f"  {k}: rectified |dy| p95 {c['rectified_dy_px']['p95']:.3f} px, board scale "
                f"{c['board_scale_ppm']['median']:+.0f} ppm, board RMS "
                f"{c['board_rms_mm']['median']:.3f} mm ({c['n_pairs']} pairs, "
                f"{c['distance_m']['min'] * 100:.0f}-{c['distance_m']['max'] * 100:.0f} cm)"
            )
    fo = r.get("frame_offset", {})
    if fo.get("lag") is not None:
        lines.append(
            f"  frame offset {fo['lag']:+d}"
            + (
                ""
                if fo.get("given")
                else f" (corr {fo.get('peak_corr', 0):.2f}, halves "
                f"{fo.get('lag_first_half')} / {fo.get('lag_second_half')})"
            )
        )
    lines += [f"  WARNING {w}" for w in r["warnings"]]
    return "\n".join(lines)
