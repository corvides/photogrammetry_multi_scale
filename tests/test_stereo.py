"""Stereo calibration on synthetic renders of a ChArUco board seen by a known rig.

The rig mimics the CV2005 as far as it is known: 1480 x 1006 px, fx about 1970,
board at 10-13 cm, a 5 mm baseline, converged by 1.5 deg, and a principal-point
shift between the eyes.
"""

import json

import cv2
import numpy as np
import pytest
import yaml
from synthetic_scene import Quad, render

from metrogram import stereo
from metrogram.cli import main
from metrogram.config import load_config
from metrogram.targets import charuco_board

SIZE = (1480, 1006)
K1 = np.array([[1970.0, 0, 740.0], [0, 1970.0, 503.0], [0, 0, 1]])
K2 = np.array([[1965.0, 0, 728.0], [0, 1965.0, 505.0], [0, 0, 1]])
BASELINE = 0.005
VERGENCE_DEG = 1.5
PPM = 20000.0  # board rendering: 3.5 mm squares = 70 px

TARGET = "configs/targets/charuco_endoscope_80mm.yaml"


def _ry(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def _rx(deg):
    a = np.radians(deg)
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


R_RIG = _ry(VERGENCE_DEG)  # right axis turned towards the left one: converged
T_RIG = -R_RIG @ np.array([BASELINE, 0, 0])


@pytest.fixture(scope="module")
def board():
    t = load_config(TARGET)
    b = charuco_board(t)
    W = int(round(t.squares_x * t.square_size_m * PPM))
    H = int(round(t.squares_y * t.square_size_m * PPM))
    img = b.generateImage((W, H), marginSize=0, borderBits=1)
    quad = Quad(np.zeros(3), np.array([W / PPM, 0, 0]), np.array([0, H / PPM, 0]), img, True)
    return t, quad


def poses(n=16, seed=0):
    """Board poses in the left camera frame: tilts up to 30 deg, 10-13 cm, spread."""
    rng = np.random.default_rng(seed)
    c = np.array([0.03325, 0.0175, 0])  # board centre
    out = []
    for _ in range(n):
        Rb = _rx(rng.uniform(-30, 30)) @ _ry(rng.uniform(-30, 30))
        target = np.array([rng.uniform(-0.012, 0.012), rng.uniform(-0.008, 0.008)])
        z = rng.uniform(0.10, 0.13)
        out.append((Rb, np.array([*target, z]) - Rb @ c))
    return out


def render_pair(quad, Rb, tb):
    left = render([quad], K1, Rb, tb, SIZE)
    right = render([quad], K2, R_RIG @ Rb, R_RIG @ tb + T_RIG, SIZE)
    return left, right


def write_calib(path, K):
    d = {
        "kind": "calibration",
        "model": "OPENCV",
        "image_size": {"width": SIZE[0], "height": SIZE[1]},
        "opencv": {"K": K.tolist(), "dist": [0.0] * 5},
    }
    path.write_text(yaml.safe_dump(d))
    return path


def test_lag_estimate_and_drift():
    rng = np.random.default_rng(1)
    a = 100 + np.cumsum(rng.normal(0, 1, 600))
    a[200:205] -= 60  # sync event: light off
    b = np.concatenate([np.full(3, a[0]), a])[:598]  # right starts 3 frames late
    r = stereo.estimate_lag(a, b, 40)
    assert r["lag"] == 3 and r["lag_first_half"] == 3 and r["lag_second_half"] == 3
    assert not r["warnings"]
    # one frame dropped in the right stream halfway: the halves disagree
    b2 = np.delete(b, 400)
    r2 = stereo.estimate_lag(a, b2, 40)
    assert r2["lag_first_half"] != r2["lag_second_half"]
    assert any("drift" in w for w in r2["warnings"])


def test_geometry_of_a_converged_rig():
    g = stereo.geometry(R_RIG, T_RIG, K1, K2)
    assert g["baseline_mm"] == pytest.approx(5.0)
    assert g["second_camera_is_on_the"] == "right"
    assert g["vergence_deg_about_y"] == pytest.approx(VERGENCE_DEG)
    # axes cross where the 1.5 deg toe-in meets the left axis: B / tan(1.5 deg)
    assert g["axes_cross_at_m"] == pytest.approx(BASELINE / np.tan(np.radians(1.5)), rel=1e-3)
    d_inf = 1970 * np.tan(np.radians(-1.5)) + (740 - 728)
    assert g["raw_disparity_at_infinity_px"] == pytest.approx(d_inf)
    parallel = stereo.geometry(np.eye(3), np.array([-BASELINE, 0, 0]), K1, K1)
    assert parallel["axes_cross_at_m"] is None


@pytest.mark.slow
def test_stereo_calibration_from_image_folders(board, tmp_path):
    t, quad = board
    dl, dr = tmp_path / "L", tmp_path / "R"
    dl.mkdir()
    dr.mkdir()
    for k, (Rb, tb) in enumerate(poses(16)):
        left, right = render_pair(quad, Rb, tb)
        cv2.imwrite(str(dl / f"p{k:02d}.png"), left)
        cv2.imwrite(str(dr / f"p{k:02d}.png"), right)
    cl, cr = write_calib(tmp_path / "l.yaml", K1), write_calib(tmp_path / "r.yaml", K2)
    out = tmp_path / "stereo"
    argv = ["calibrate-stereo", str(dl), str(dr), "-t", TARGET, "-o", str(out)]
    assert main([*argv, "--left-calib", str(cl), "--right-calib", str(cr), "-q"]) == 0
    rep = json.loads((out / "stereo_report.json").read_text())
    g = rep["geometry"]
    assert g["baseline_mm"] == pytest.approx(5.0, abs=0.05)
    assert g["vergence_deg_about_y"] == pytest.approx(VERGENCE_DEG, abs=0.05)
    assert abs(g["pitch_deg_about_x"]) < 0.05 and abs(g["roll_deg_about_z"]) < 0.05
    assert g["second_camera_is_on_the"] == "right"
    assert rep["n_pairs"]["holdout"] >= 2
    h = rep["checks"]["holdout"]
    assert h["rectified_dy_px"]["p95"] < 0.3
    assert abs(h["board_scale_ppm"]["median"]) < 1000
    # depth noise, not a calibration error: at 11 cm and B = 5 mm one px of disparity is
    # Z^2 / (fx B) = 1.2 mm, so the ~0.1 px corner noise of the renders gives ~0.12 mm
    assert h["board_rms_mm"]["median"] < 0.25
    st = yaml.safe_load((out / "stereo.yaml").read_text())
    assert st["kind"] == "stereo_calibration"
    assert np.array(st["rectification"]["P2"]).shape == (3, 4)


@pytest.mark.slow
def test_stereo_from_videos_with_offset(board, tmp_path):
    """Two videos, the right one starting 2 frames late; held poses with motion between,
    a dark sync frame at the start. Only still frames are paired."""
    t, quad = board
    lag = 2
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    vl = cv2.VideoWriter(str(tmp_path / "L.avi"), fourcc, 30, SIZE, False)
    vr = cv2.VideoWriter(str(tmp_path / "R.avi"), fourcc, 30, SIZE, False)
    frames_l, frames_r = [], []
    ps = poses(12, seed=3)
    for k, (Rb, tb) in enumerate(ps):
        left, right = render_pair(quad, Rb, tb)
        if k == 0:  # sync: a dark frame
            frames_l += [left // 4]
            frames_r += [right // 4]
        frames_l += [left] * 6
        frames_r += [right] * 6
        if k + 1 < len(ps):  # one moving frame between poses
            Rn, tn = ps[k + 1]
            a, b = render_pair(quad, Rn, (tb + tn) / 2)
            frames_l.append(a)
            frames_r.append(b)
    frames_r = [frames_r[0]] * lag + frames_r  # right stream starts late
    for f in frames_l:
        vl.write(f)
    for f in frames_r:
        vr.write(f)
    vl.release()
    vr.release()
    cl, cr = write_calib(tmp_path / "l.yaml", K1), write_calib(tmp_path / "r.yaml", K2)
    out = tmp_path / "stereo_v"
    argv = ["calibrate-stereo", str(tmp_path / "L.avi"), str(tmp_path / "R.avi"), "-t", TARGET]
    argv += ["--left-calib", str(cl), "--right-calib", str(cr), "-o", str(out), "--stride", "1"]
    assert main([*argv, "-q"]) == 0
    rep = json.loads((out / "stereo_report.json").read_text())
    assert rep["frame_offset"]["lag"] == lag
    assert sum(rep["n_pairs"].values()) == len(ps)  # one pair per held pose
    assert rep["geometry"]["baseline_mm"] == pytest.approx(5.0, abs=0.1)
    assert rep["geometry"]["vergence_deg_about_y"] == pytest.approx(VERGENCE_DEG, abs=0.1)
