"""Synthetic end-to-end test: render an AprilGrid through a known camera, recover K."""

from pathlib import Path

import cv2
import numpy as np
import pytest
from synthetic_scene import canvas_to_board, render_board

from metrogram import calibration, calibration_io
from metrogram.config import load_config
from metrogram.sources import Source
from metrogram.targets import AprilGridDetector

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
SIZE = (1280, 960)
K_TRUE = np.array([[1000.0, 0, 642.0], [0, 1000.0, 478.0], [0, 0, 1]])


@pytest.fixture(scope="module")
def target():
    return load_config(CONFIGS / "targets/aprilgrid_6x6_acrylic.yaml")


def synth_views(t, n=16, seed=1):
    rng = np.random.default_rng(seed)
    canvas = render_board(t)
    A = canvas_to_board(t)
    w, h = t.extent_m
    center = np.array([w / 2, h / 2, 0])
    imgs = []
    for _ in range(n):
        rx, ry, rz = np.deg2rad(rng.uniform([-35, -35, -20], [35, 35, 20]))
        R, _ = cv2.Rodrigues(np.array([np.pi + rx, ry, rz]))  # board faces the camera
        dist = rng.uniform(0.45, 0.8)
        shift = rng.uniform([-0.12, -0.08], [0.12, 0.08])
        t_vec = np.array([shift[0], shift[1], dist]) - R @ center
        Hb = K_TRUE @ np.column_stack([R[:, 0], R[:, 1], t_vec])  # board -> image
        # Supersample 4x then area-downsample: a plain perspective warp from a much
        # finer canvas aliases the tag edges and biases the detected corners.
        ss = 4
        S = np.diag([ss, ss, 1.0])
        # pixel-center alignment: big pixel (ss*u + (ss-1)/2) -> small pixel u
        T = np.array([[1, 0, (ss - 1) / 2], [0, 1, (ss - 1) / 2], [0, 0, 1]])
        big = cv2.warpPerspective(
            canvas,
            T @ S @ Hb @ A,
            (SIZE[0] * ss, SIZE[1] * ss),
            flags=cv2.INTER_LINEAR,
            borderValue=128,
        )
        img = cv2.resize(big, SIZE, interpolation=cv2.INTER_AREA)
        img = cv2.GaussianBlur(img, (0, 0), 0.6)
        img = np.clip(img + rng.normal(0, 2.0, img.shape), 0, 255).astype(np.uint8)
        imgs.append(img)
    return imgs


def test_tag_corner_order(target):
    det = AprilGridDetector(target)
    s = target.tag_size_m
    # 180° rotation: OpenCV corners 0..3 = BR, BL, TL, TR of the tag (verified on the real board)
    np.testing.assert_allclose(
        det.tag_corners(0)[:, :2], [[s, 0], [0, 0], [0, s], [s, s]], atol=1e-12
    )
    p = target.pitch_m
    np.testing.assert_allclose(det.tag_corners(7)[1, :2], [p, p])  # row 1, col 1, BL corner


def test_synthetic_calibration(target, tmp_path):
    for i, img in enumerate(synth_views(target)):
        cv2.imwrite(str(tmp_path / f"view_{i:02d}.png"), img)
    src = Source(tmp_path)
    s = calibration.CalibrationSettings(model="OPENCV", min_points=16, max_views=60)
    res = calibration.run(src, AprilGridDetector(target), s, log=None)

    assert res.image_size == SIZE
    assert res.K[0, 0] == pytest.approx(1000.0, rel=5e-3)
    assert res.K[1, 1] == pytest.approx(1000.0, rel=5e-3)
    assert res.K[0, 2] == pytest.approx(642.0, abs=3.0)
    assert res.K[1, 2] == pytest.approx(478.0, abs=3.0)
    assert np.abs(res.dist[:4]).max() < 0.02
    assert res.train_rms_px < 0.3  # ~0.2 px: residual rendering quantization
    assert res.holdout_rms_px is not None and res.holdout_rms_px < 0.3

    params = res.colmap_params()
    assert params[2] == pytest.approx(res.K[0, 2] + 0.5)  # COLMAP pixel-center shift

    out = tmp_path / "out"
    calibration_io.write(res, s, out, {"source": "synthetic"})
    for f in ("calibration.yaml", "camchain_kalibr.yaml", "report.json", "coverage.png"):
        assert (out / f).exists()
    st = res.stats["holdout"]
    assert st["n_outlier_views"] == 0 and st["core_rms_px"] == pytest.approx(res.holdout_rms_px)
    assert res.blur["enabled"] and res.blur["median_edge_px"] < 3.0


def test_edge_width_measures_blur(target):
    det = AprilGridDetector(target)
    img = synth_views(target, n=1, seed=3)[0]
    sharp = det.detect(img)
    blurred = det.detect(cv2.GaussianBlur(img, (0, 0), 3.0))
    assert sharp is not None and blurred is not None
    assert np.median(blurred.edge_px) > 2 * np.median(sharp.edge_px)


def _view(key, edge):
    n = len(edge)
    z = np.zeros((n, 3), np.float32)
    return calibration.View(
        key, 0, z, z[:, :2].copy(), np.arange(n), 1.0, np.zeros(5), np.array(edge)
    )


def test_blur_filter_drops_blurred_tags():
    views = [_view("a", [1.5] * 8), _view("b", [1.6] * 4 + [6.0] * 4), _view("c", [1.4] * 8)]
    info = calibration.filter_blur(views, calibration.CalibrationSettings())
    assert info["threshold_px"] == pytest.approx(3.0)  # floor > 2 x median (1.5)
    assert [v.n_points for v in views] == [8, 4, 8] and views[1].n_blurred == 4
    off = calibration.filter_blur(views, calibration.CalibrationSettings(blur_rel=0))
    assert off == {"enabled": False}


def test_error_stats_isolate_outlier_view():
    views = [_view(k, [1.0] * 4) for k in "abcd"]
    res = []
    for v, e in zip(views, [0.5, 0.6, 0.5, 8.0], strict=True):
        v.rms_px = e
        res.append(np.column_stack([np.zeros((4, 2)), np.full(4, e), np.zeros(4)]))
    st = calibration.error_stats(views, res, core_px=1.8)
    assert st["outlier_views"] == ["d"]
    assert st["core_rms_px"] == pytest.approx(np.sqrt((0.25 + 0.36 + 0.25) / 3))
    assert st["rms_px"] > 3.5  # plain RMS dominated by the one bad view
    assert st["view_rms_median_px"] == pytest.approx(0.55)


def test_pose_features_finite_for_close_partial_view():
    """A close, tilted view of part of a large board: the full outline projects
    past the vanishing line; the descriptor must fall back to the visible part."""
    import cv2
    import numpy as np

    from metrogram.calibration import _pose_features

    K = np.array([[6000, 0, 2736], [0, 6000, 1824], [0, 0, 1.0]])
    g = np.mgrid[0:6, 0:4].T.reshape(-1, 2) * 0.012
    obj = np.c_[g, np.zeros(len(g))]
    img, _ = cv2.projectPoints(obj, np.array([1.0, 0, 0]), np.array([0, 0, 0.15]), K, None)
    f = _pose_features(obj, img[:, 0], np.array([[0, 0], [0.24, 0.6]]), (5472, 3648))
    assert np.all(np.isfinite(f))
