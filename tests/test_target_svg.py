"""Printable ChArUco SVG: same geometry as OpenCV's board, detectable, mm units."""

import numpy as np
import pytest

from metrogram.config import CharucoTarget
from metrogram.target_svg import charuco_svg, parse_page, rasterize
from metrogram.targets import CharucoDetector

T = CharucoTarget(
    name="t", squares_x=7, squares_y=5, square_size_m=0.012, marker_size_m=0.009,
    dictionary="DICT_5X5_1000",
)  # fmt: skip


def test_svg_units_and_size():
    s = charuco_svg(T, page="a4")
    assert 'width="297mm" height="210mm" viewBox="0 0 297 210"' in s
    n_markers = 7 * 5 // 2  # the top-left square is black: 17 markers
    assert s.count('fill-rule="evenodd"') == n_markers  # one path per marker


def test_rasterized_board_is_detected_at_nominal_positions():
    k, m = 8.0, 12.0  # px per mm, quiet-zone margin [mm]
    img = rasterize(T, k, margin_mm=m)
    d = CharucoDetector(T).detect(img)
    assert d is not None and len(d) == (7 - 1) * (5 - 1)
    pred = (d.obj[:, :2] * 1e3 + m) * k - 0.5
    assert np.abs(pred - d.img).max() < 0.25


def test_custom_page_and_fit():
    s = charuco_svg(T, page="150x120", caption="short")
    assert 'width="150mm" height="120mm"' in s
    s = charuco_svg(T, page="fit", margin_mm=5, caption="none")
    # 84 mm board: a 60 mm scale bar + gap and label (15.6 mm) fit within it
    assert 'width="94mm"' in s and ">60 mm</text>" in s
    with pytest.raises(ValueError, match="does not fit"):
        charuco_svg(T, page="80x60")
    with pytest.raises(ValueError, match="use a4"):
        parse_page("b5")
    assert parse_page("A3") == (420.0, 297.0) and parse_page("fit") is None


def test_first_id_keeps_boards_apart():
    """Two boards with disjoint id ranges in one image: each detector finds only its own."""
    from dataclasses import replace

    g = replace(T, name="g", squares_x=10, squares_y=3, first_id=600)
    a, b = rasterize(T, 6.0, margin_mm=12.0), rasterize(g, 6.0, margin_mm=12.0)
    img = np.full((max(a.shape[0], b.shape[0]), a.shape[1] + b.shape[1]), 255, np.uint8)
    img[: a.shape[0], : a.shape[1]] = a
    img[: b.shape[0], a.shape[1] :] = b
    assert len(CharucoDetector(T).detect(img)) == 6 * 4
    assert len(CharucoDetector(g).detect(img)) == 9 * 2
    assert "ids 600-614" in charuco_svg(g, page="fit", caption="short")
    with pytest.raises(ValueError, match="do not fit"):
        CharucoDetector(replace(T, first_id=990))


def test_ring_marks_centred_and_harmless():
    """Ring marks: drawn in the SVG, centred where the YAML says, corners unaffected."""
    from dataclasses import replace

    from metrogram.target_svg import auto_ring_spacing_mm, marker_bit_mm, ring_marks

    s_mm = auto_ring_spacing_mm(84.0, marker_bit_mm(T))  # 84 mm board -> 100 mm
    assert s_mm == 100.0
    t = replace(T, ring_spacing_m=s_mm / 1e3)
    svg = charuco_svg(t, page="fit", caption="short")
    assert svg.count("<circle") == 2 * 4 and "rings 100 mm" in svg
    k, m = 8.0, 15.0  # rings 8 mm outside the board, 3.8 mm radius
    img = rasterize(t, k, margin_mm=m)
    d = CharucoDetector(t).detect(img)
    assert d is not None and len(d) == 6 * 4
    (c0, c1), radii, w = ring_marks(t)
    for c in (c0, c1):  # centroid of the dark pixels around each ring
        p = (np.asarray(c) + m) * k - 0.5
        r = int((radii[-1] + w) * k) + 2
        x0, y0 = int(p[0]) - r, int(p[1]) - r
        win = 255.0 - img[y0 : y0 + 2 * r + 1, x0 : x0 + 2 * r + 1]
        yy, xx = np.mgrid[: win.shape[0], : win.shape[1]]
        q = np.array([(win * xx).sum(), (win * yy).sum()]) / win.sum() + [x0, y0]
        assert np.abs(q - p).max() < 0.05  # px
    with pytest.raises(ValueError, match="overlap the board"):
        ring_marks(replace(T, ring_spacing_m=0.090))
    with pytest.raises(ValueError, match="larger than the board"):
        replace(T, ring_spacing_m=0.080)
