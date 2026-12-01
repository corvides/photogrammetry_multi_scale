"""Step-height evaluation on synthetic clouds of known geometry.

The scene: a granite plate (datum) with a known bowl, a 3 mm board lying on it
(the board frame's z = 0 is its top), gauge blocks standing on the plate whose
reconstructed heights carry a known depth-scale error and offset, block sides, a
table far below, and outliers. Everything is built in a datum frame (z up),
then put in the board frame (optional small tilt, optional ChArUco z-into-board).
"""

import json

import numpy as np
import pytest

from metrogram import ply, step_height
from metrogram.cli import main
from metrogram.config import ConfigError, load_config

SEC = (0.009, 0.035)
ART = """\
kind: artefact
type: step_height
name: synth
datum: {type: plane, size_m: [0.1, 0.1], flatness_m: 2.3e-6}
thermal_expansion_per_K: 1.0e-5
blocks:
  - {id: 20a, length_m: 0.0200000, section_m: [0.009, 0.035]}
  - {id: 20b, length_m: 0.0200050, section_m: [0.009, 0.035]}
  - {id: 25a, length_m: 0.0250000, section_m: [0.009, 0.035]}
  - {id: 25b, length_m: 0.0249980, section_m: [0.009, 0.035]}
layouts:
  S45:
    - {stack: [25a, 20a], xy_m: [0.015, 0.060]}
    - {stack: [20b], xy_m: [0.036, 0.060]}
    - {stack: [25b], xy_m: [0.057, 0.060]}
  D:
    - {stack: [20a], xy_m: [0.052, 0.060]}
    - {stack: [25a], xy_m: [0.031, 0.060]}
    - {stack: [20b], xy_m: [0.010, 0.060]}
    - {stack: [25b], xy_m: [0.073, 0.060]}
"""


def _grid(x0, x1, y0, y1, step):
    x, y = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step))
    return np.column_stack([x.ravel(), y.ravel()])


def synth(
    items,  # [(length_m, (cx, cy))]
    a=1.0,
    b=0.0,
    bowl_m=0.0,
    noise_m=20e-6,
    step=0.0004,
    thick=0.003,
    tilt_rad=(0.0, 0.0),
    z_into_board=False,
    seed=1,
):
    rng = np.random.default_rng(seed)
    hw, hl = SEC[0] / 2, SEC[1] / 2
    plate = _grid(-0.02, 0.08, -0.02, 0.08, step)
    board = (-0.015, 0.068, -0.009, 0.031)  # acrylic piece lying on the plate

    def in_box(p, x0, x1, y0, y1):
        return (p[:, 0] >= x0) & (p[:, 0] <= x1) & (p[:, 1] >= y0) & (p[:, 1] <= y1)

    free = ~in_box(plate, *board)
    for _, (cx, cy) in items:
        free &= ~in_box(plate, cx - hw, cx + hw, cy - hl, cy + hl)
    d = plate[free]
    r2 = ((d - 0.03) ** 2).sum(1) / 0.05**2  # bowl: 0 at the centre, bowl_m at 50 mm
    parts = [np.column_stack([d, bowl_m * r2])]
    g = plate[in_box(plate, *board)]
    parts.append(np.column_stack([g, np.full(len(g), thick)]))
    for L, (cx, cy) in items:
        H = a * L + b
        top = _grid(cx - hw, cx + hw, cy - hl, cy + hl, step / 2)
        parts.append(np.column_stack([top, np.full(len(top), H)]))
        zs = np.arange(0.0005, H, step * 2)  # sides (only x faces: enough clutter)
        ys = np.arange(cy - hl, cy + hl, step * 2)
        for x in (cx - hw, cx + hw):
            Y, Z = np.meshgrid(ys, zs)
            parts.append(np.column_stack([np.full(Y.size, x), Y.ravel(), Z.ravel()]))
    t = _grid(-0.1, 0.2, -0.1, 0.2, step * 8)
    parts.append(np.column_stack([t, np.full(len(t), -0.05)]))  # table under the plate
    P = np.vstack(parts)
    P[:, 2] += rng.normal(0, noise_m, len(P))
    out = rng.uniform([-0.05, -0.05, -0.06], [0.12, 0.12, 0.06], (len(P) // 100, 3))
    P = np.vstack([P, out])
    # datum frame -> board frame: board top at z = 0, optional tilt
    tx, ty = tilt_rad
    Rx = np.array([[1, 0, 0], [0, np.cos(tx), -np.sin(tx)], [0, np.sin(tx), np.cos(tx)]])
    Ry = np.array([[np.cos(ty), 0, np.sin(ty)], [0, 1, 0], [-np.sin(ty), 0, np.cos(ty)]])
    P = P @ (Ry @ Rx).T - [0, 0, thick]
    if z_into_board:
        P[:, 2] *= -1
    return P


@pytest.fixture
def art(tmp_path):
    f = tmp_path / "art.yaml"
    f.write_text(ART)
    return load_config(f)


def _scene(art, layout, **kw):
    items = step_height.layout_items(art, layout)
    return synth([(it.length_m, it.xy_m) for it in items], **kw)


@pytest.mark.parametrize("z_into_board", [False, True], ids=["z_up", "charuco_z_down"])
def test_recovers_scale_and_offset(art, z_into_board):
    a, b = 1.001, 20e-6
    P = _scene(art, "S45", a=a, b=b, tilt_rad=(0.004, -0.003), z_into_board=z_into_board)
    rep, labels, _ = step_height.evaluate(P, art, "S45", step_height.StepHeightSettings())
    assert rep["datum"]["up_is_board"] == ("-z" if z_into_board else "+z")
    assert rep["datum"]["z_at_board_origin_mm"] == pytest.approx(
        3.0 if z_into_board else -3.0, abs=0.02
    )
    for x in rep["items"]:
        assert x["found"]
        L = x["length_mm"] * 1e-3
        assert x["err_um"] == pytest.approx(((a - 1) * L + b) * 1e6, abs=3.0), x["label"]
    g = rep["regression"]
    assert g["n_levels"] == 3
    assert g["a_minus_1_ppm"] == pytest.approx(1000, abs=60)
    assert g["b_um"] == pytest.approx(20, abs=3)
    assert rep["datum"]["rms_um"] == pytest.approx(20, abs=2)
    assert rep["datum"]["sag_um"] < 3
    # level to level (20.005 -> 24.998 -> 45 mm): the offset cancels, the scale does not
    assert [x["to_mm"] for x in rep["steps"]] == pytest.approx([24.998, 45.0])
    for x in rep["steps"]:
        assert x["err_um"] == pytest.approx((a - 1) * (x["to_mm"] - x["from_mm"]) * 1e3, abs=3)
    assert (labels == 0).sum() > 10_000 and set(np.unique(labels)) == {-1, 0, 1, 2, 3}


@pytest.mark.parametrize("bowl_um, shape", [(15, "bowl"), (-15, "dome")])
def test_datum_sag(art, bowl_um, shape):
    P = _scene(art, "S45", bowl_m=bowl_um * 1e-6, noise_m=5e-6)
    rep, _, _ = step_height.evaluate(P, art, "S45", step_height.StepHeightSettings())
    # synthetic bowl: bowl_um at 50 mm from (30, 30) mm, about 2x that in the plate
    # corners; the sag is the range of the quadratic part without its best plane
    assert rep["datum"]["shape"] == shape
    assert 10 < rep["datum"]["sag_um"] < 2.5 * abs(bowl_um)


def test_equal_heights_matched_by_position(art):
    # 20a and 20b differ by 5 um (certificate): a swap would show as +-5 um errors
    P = _scene(art, "D", noise_m=5e-6)
    rep, _, _ = step_height.evaluate(P, art, "D", step_height.StepHeightSettings())
    for x in rep["items"]:
        assert abs(x["err_um"]) < 1.0, x
    assert not rep["warnings"]
    for x, (xy) in zip(rep["items"], [(52, 60), (31, 60), (10, 60), (73, 60)], strict=True):
        assert x["centre_xy_mm"] == pytest.approx(xy, abs=0.5)


def test_thermal_scaling(art):
    items = step_height.layout_items(art, "S45", temperature_c=25.0)
    assert items[0].length_m == pytest.approx(0.045 * (1 + 5e-5))


def test_sparse_cloud(art):
    # SfM-like density: a few hundred points per top, 30 um noise
    P = _scene(art, "S45", step=0.0025, noise_m=30e-6)
    s = step_height.StepHeightSettings()
    rep, _, _ = step_height.evaluate(P, art, "S45", s)
    assert all(x["found"] for x in rep["items"])
    assert all(abs(x["err_um"]) < 10 for x in rep["items"])


def test_cli_writes_outputs(art, tmp_path):
    P = _scene(art, "S45", a=1.0005)
    cloud = tmp_path / "dense_points.ply"
    ply.write_points(cloud, P)
    cfg = tmp_path / "art.yaml"
    out = tmp_path / "eval"
    assert (
        main(
            ["evaluate", "step-height", str(tmp_path), "-a", str(cfg), "-l", "S45", "-o", str(out)]
        )
        == 0
    )
    rep = json.loads((out / "step_height_report.json").read_text())
    assert rep["cloud"].endswith("dense_points.ply")
    assert rep["regression"]["a_minus_1_ppm"] == pytest.approx(500, abs=80)
    assert (out / "step_height.png").stat().st_size > 10_000
    assert ply.read_header(out / "step_height_points.ply")[0]["vertex"] == len(P)


@pytest.mark.parametrize("block, msg", [("99z", "unknown block ids"), ("25a", "blocks used twice")])
def test_layout_validation(tmp_path, block, msg):
    line = "    - {stack: [20b], xy_m: [0.036, 0.060]}"
    f = tmp_path / "bad.yaml"
    f.write_text(ART.replace(line, line.replace("20b", block)))
    with pytest.raises(ConfigError, match=msg):
        load_config(f)


def test_unknown_layout(art):
    with pytest.raises(ValueError, match="no layout 'X'"):
        step_height.layout_items(art, "X")
