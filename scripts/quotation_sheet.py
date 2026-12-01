"""Quotation spreadsheet for the acrylic shop (English / Traditional Chinese).

One row per piece: description, PDF, piece to cut (the PDF page, rounded up to
the whole mm), pattern area, black square size, smallest printed detail (marker
cell or ring line), thickness, quantity, remarks; notes on material and
printing below. Sizes are read from the target YAMLs and the PDFs, so the
sheet follows any redesign: edit ``ROWS`` (pieces, thickness, quantity) and
rerun.

Needs ``pdfinfo`` (poppler-utils) and openpyxl, which is not a project
dependency (``--with`` adds it for this run only).

Usage:
    PYTHONPATH= uv run --with openpyxl python scripts/quotation_sheet.py \\
        [--pdf-dir docs/targets] [-o docs/targets/quotation_targets.xlsx]
"""

from __future__ import annotations

import argparse
import math
import re
import subprocess
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

from metrogram.config import load_config
from metrogram.target_svg import marker_bit_mm, ring_size_mm

FINE = "Fine print, please state achievable resolution\n精細印刷，請說明可達解析度"

# description (en \n zh), target name (YAML and PDF), thickness [mm], quantity, remarks
ROWS = [
    (
        "Large calibration board (phantom scale)\n大型校正板（仿體尺度）",
        "charuco_large_phantom",
        8,
        1,
        "",
    ),
    ("Scale gauge 100 mm, copy A\n比例量規 100 mm，A 片", "charuco_gauge_100mm_a", 5, 1, ""),
    ("Scale gauge 100 mm, copy B\n比例量規 100 mm，B 片", "charuco_gauge_100mm_b", 5, 1, ""),
    ("Scale gauge 50 mm, copy A\n比例量規 50 mm，A 片", "charuco_gauge_50mm_a", 3, 1, ""),
    ("Scale gauge 50 mm, copy B\n比例量規 50 mm，B 片", "charuco_gauge_50mm_b", 3, 1, ""),
    ("Endoscope calibration board\n內視鏡校正板", "charuco_endoscope_80mm", 5, 1, FINE),
    (
        "Macro calibration board\n微距校正板",
        "charuco_macro_0p3_1x",
        5,
        1,
        FINE + "; flatness critical, please state it\n；平面度要求高，請註明",
    ),
]

HEAD = [
    "#",
    "Board description\n板件說明",
    "PDF file\nPDF 檔名",
    "Piece to cut W × H (mm)\n裁切尺寸 寬 × 高 (mm)",
    "Pattern area W × H (mm)\n圖案區域 寬 × 高 (mm)",
    "Black square size (mm)\n黑色方塊尺寸 (mm)",
    "Smallest printed detail (mm)\n最小印刷細節 (mm)",
    "Thickness (mm)\n厚度 (mm)",
    "Quantity\n數量",
    "Remarks\n備註",
]

NOTES = [
    "Material: opaque white matte acrylic (not translucent / opal), same as our current board.  "
    "材質：不透光白色霧面壓克力（非半透明／乳白透光），與目前使用的板相同。",
    "Print: black, on the FRONT face (not reverse-printed), no gloss varnish or laminate.  "
    "印刷：黑色，印於正面（非背印），不上亮光漆、不覆膜。",
    "Print the PDFs at 100 % scale, as vectors, no fit-to-page or rescaling.  "
    "PDF 請以 100% 原尺寸向量輸出，勿縮放或「符合頁面」。",
    "Pattern area: the checkerboard only (without margin, rings, scale bar and text). Black "
    "squares: the plain black squares of the checkerboard; the white squares hold smaller "
    "black-bordered codes.  圖案區域：僅棋盤格（不含白邊、圓環、比例尺與文字）。黑色方塊："
    "棋盤格中的實心黑色方塊；白色方塊內為較小的黑框編碼圖案。",
    "Smallest printed detail: the finest line or gap (code cells, ring lines).  "
    "最小印刷細節：最細的線條或間隙（編碼格、圓環線條）。",
    "Please quote: flatness, ink-spread compensation, measurement of the ring-centre distances "
    "(optional), and which disinfectants (e.g. alcohol) the acrylic and print tolerate.  "
    "請報價並說明：平面度、墨點擴張補償、圓環中心距量測（選項），以及壓克力與印刷可耐受的消毒劑（如酒精）。",
]


def pdf_size_mm(pdf: Path) -> tuple[int, int]:
    """PDF page size in mm, rounded up to the whole mm."""
    out = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True, check=True).stdout
    m = re.search(r"Page size:\s+([\d.]+) x ([\d.]+) pts", out)
    if not m:
        raise RuntimeError(f"{pdf}: no page size in pdfinfo output")
    w, h = (float(v) / 72 * 25.4 for v in m.groups())
    return math.ceil(w - 1e-6), math.ceil(h - 1e-6)


def _g(x: float) -> str:
    return f"{x:.3f}".rstrip("0").rstrip(".")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pdf-dir", default="docs/targets", type=Path)
    ap.add_argument("--configs", default="configs/targets", type=Path)
    ap.add_argument("-o", "--out", default="docs/targets/quotation_targets.xlsx", type=Path)
    args = ap.parse_args()

    wb = Workbook()
    ws = wb.active
    ws.title = "Quotation 報價"
    thin = Side(style="thin", color="808080")
    box = Border(left=thin, right=thin, top=thin, bottom=thin)
    wrap = Alignment(wrap_text=True, vertical="center")

    ws.append(HEAD)
    for c in ws[1]:
        c.font = Font(bold=True)
        c.fill = PatternFill("solid", fgColor="D9E1F2")
        c.alignment = wrap
        c.border = box
    ws.row_dimensions[1].height = 45
    for i, (desc, name, thick, qty, remarks) in enumerate(ROWS, 1):
        t = load_config(args.configs / f"{name}.yaml")
        w, h = pdf_size_mm(args.pdf_dir / f"{name}.pdf")
        bw, bh = (v * 1e3 for v in t.extent_m)
        sq = _g(t.square_size_m * 1e3)
        bit = marker_bit_mm(t)
        smallest = min(bit, ring_size_mm(bit)[1]) if t.ring_spacing_m else bit
        ws.append(
            [i, desc, f"{name}.pdf", f"{w} × {h}", f"{_g(bw)} × {_g(bh)}", f"{sq} × {sq}",
             _g(smallest), thick, qty, remarks]
        )  # fmt: skip
        for c in ws[ws.max_row]:
            c.alignment = wrap
            c.border = box
        ws.row_dimensions[ws.max_row].height = 45

    ws.append([])
    ws.append(["", "Notes 備註"])
    ws.cell(ws.max_row, 2).font = Font(bold=True)
    for note in NOTES:
        ws.append(["", note])
        r = ws.max_row
        ws.merge_cells(start_row=r, start_column=2, end_row=r, end_column=len(HEAD))
        ws.cell(r, 2).alignment = Alignment(wrap_text=True, vertical="top")
        ws.row_dimensions[r].height = 32
    for col, width in zip("ABCDEFGHIJ", (4, 36, 30, 20, 20, 18, 18, 12, 10, 36), strict=True):
        ws.column_dimensions[col].width = width

    args.out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(args.out)
    print(f"wrote {args.out} ({len(ROWS)} pieces)")


if __name__ == "__main__":
    main()
