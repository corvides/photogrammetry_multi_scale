"""Command-line entry point: ``metrogram <subcommand>``."""

from __future__ import annotations

import argparse
import sys

from metrogram import __version__
from metrogram.config import ConfigError, Device, describe, load_config


def _cmd_check_config(args: argparse.Namespace) -> int:
    status = 0
    for path in args.paths:
        try:
            print(describe(load_config(path)))
        except (ConfigError, OSError) as e:
            print(f"ERROR {e}", file=sys.stderr)
            status = 1
    return status


def _cmd_target_svg(args: argparse.Namespace) -> int:
    from pathlib import Path

    from metrogram.config import CharucoTarget
    from metrogram.target_svg import charuco_svg

    target = load_config(args.target)
    if not isinstance(target, CharucoTarget):
        raise ConfigError(f"{args.target}: only ChArUco targets can be generated so far")
    out = Path(args.out or f"{target.name}.svg")
    try:
        svg = charuco_svg(target, page=args.page, margin_mm=args.margin, caption=args.caption)
    except ValueError as e:
        raise ConfigError(str(e)) from None
    out.write_text(svg)
    print(f"wrote {out} (print at 100 %, then measure and update square_size_m)")
    return 0


def _cmd_target_design(args: argparse.Namespace) -> int:
    from pathlib import Path

    from metrogram.target_design import design_charuco

    device = load_config(args.device)
    if not isinstance(device, Device):
        raise ConfigError(f"{args.device} is not a device config")
    if args.gsd_um is not None:
        gsd = args.gsd_um * 1e-6
    elif args.distance is None:
        raise ConfigError("give --distance (with or without --fx) or --gsd-um")
    elif args.fx is not None:
        gsd = args.distance / args.fx
    else:
        gsd = device.gsd_m(args.distance)
    try:
        d = design_charuco(
            args.name,
            (device.sensor.width_px, device.sensor.height_px),
            gsd,
            fill=args.fill,
            aspect=args.aspect,
            squares_short=args.squares_short,
            marker_ratio=args.marker_ratio,
            dictionary=args.dictionary,
            min_bit_px=args.min_bit_px,
            min_bit_mm=args.min_bit_mm,
            step_mm=args.step_mm,
            first_id=args.first_id,
            rings=args.rings,
        )
    except ValueError as e:
        raise ConfigError(str(e)) from None
    print(d.summary())
    if args.out:
        out = Path(args.out)
        if out.exists() and not args.force:
            raise ConfigError(f"{out} exists (use --force to overwrite)")
        note = f"Setup: {device.name}, " + (
            f"GSD {args.gsd_um:g} um/px given."
            if args.gsd_um is not None
            else f"distance {args.distance:g} m" + (f", fx {args.fx:g} px." if args.fx else ".")
        )
        out.write_text(d.yaml(note))
        print(f"wrote {out}; next: metrogram target-svg {out} --page fit")
    return 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    from pathlib import Path

    from metrogram import calibration, calibration_io
    from metrogram.sources import Source
    from metrogram.targets import make_detector

    target = load_config(args.target)
    device = load_config(args.device) if args.device else None
    if device is not None and not isinstance(device, Device):
        raise ConfigError(f"{args.device} is not a device config")
    model = args.model or (device.colmap_model if device else "OPENCV")
    s = calibration.CalibrationSettings(
        model=model,
        stride=args.stride,
        min_points=args.min_points,
        sharpness_rel=args.sharpness_rel,
        max_views=args.max_views,
        holdout_frac=args.holdout,
        reject_factor=args.reject_factor,
        blur_rel=args.blur_rel,
        blur_floor_px=args.blur_floor_px,
        corner_refine=args.corner_refine,
        seed=args.seed,
    )
    source = Source(args.source)
    log = None if args.quiet else sys.stderr
    res = calibration.run(source, make_detector(target, args.corner_refine), s, log=log)
    if device is not None and res.image_size != (device.sensor.width_px, device.sensor.height_px):
        res.warnings.append(
            f"image size {res.image_size} != sensor {device.sensor.width_px}x"
            f"{device.sensor.height_px} of device '{device.name}' (video crop/scaling?): "
            "this calibration is only valid for this capture mode"
        )
    out = Path(args.out or f"runs/calib/{Path(args.source).stem}_{model.lower()}")
    meta = {
        "source": str(args.source),
        "device": device.name if device else None,
        "target": target.name,
        "focus_note": args.focus_note,
    }
    calibration_io.write(res, s, out, meta, source, save_frames=args.save_frames)
    print(calibration_io.summary(res))
    print(f"outputs in {out}/")
    return 0


def _cmd_calibrate_stereo(args: argparse.Namespace) -> int:
    from pathlib import Path

    from metrogram import stereo
    from metrogram.sources import Source
    from metrogram.targets import make_detector

    target = load_config(args.target)
    s = stereo.StereoSettings(
        stride=args.stride,
        lag=args.lag,
        max_lag=args.max_lag,
        still_px=args.still_px,
        min_points=args.min_points,
        max_pairs=args.max_pairs,
        holdout_frac=args.holdout,
        reject_factor=args.reject_factor,
        refine_intrinsics=args.refine_intrinsics,
    )
    L = stereo.Intrinsics.load(args.left_calib)
    R = stereo.Intrinsics.load(args.right_calib)
    log = None if args.quiet else sys.stderr
    res = stereo.run(Source(args.left), Source(args.right), make_detector(target), L, R, s, log)
    out = Path(args.out or f"runs/calib/stereo_{Path(args.left).stem}")
    meta = {
        "left": str(args.left),
        "right": str(args.right),
        "left_calibration": L.source,
        "right_calibration": R.source,
        "target": target.name,
    }
    stereo.write(res, out, meta)
    print(stereo.summary(res))
    print(f"outputs in {out}/")
    return 0


def _cmd_extract_frames(args: argparse.Namespace) -> int:
    import json
    from pathlib import Path

    from metrogram import frames

    out = Path(args.out or f"data/frames/{Path(args.video).stem}")
    info = frames.extract(
        args.video,
        out,
        n=args.n,
        sharpness_rel=args.sharpness_rel,
        log=None if args.quiet else sys.stderr,
    )
    (out.parent / f"{out.name}_frames.json").write_text(json.dumps(info, indent=1))
    print(
        f"wrote {info['n_written']} frames to {out}/ "
        f"({info['n_segments_skipped_blurry']} segments skipped as blurry)"
    )
    return 0


def _cmd_sfm(args: argparse.Namespace) -> int:
    from pathlib import Path

    from metrogram import sfm
    from metrogram.config import Preset

    preset = load_config(args.preset)
    if not isinstance(preset, Preset):
        raise ConfigError(f"{args.preset} is not a preset config")
    camera = None
    if args.calibration:
        camera = sfm.CameraSpec.from_calibration(args.calibration)
    elif args.device:
        device = load_config(args.device)
        if not isinstance(device, Device):
            raise ConfigError(f"{args.device} is not a device config")
        files = sfm._list_images(Path(args.images))
        w, h = sfm._image_size(files[0])
        camera = sfm.CameraSpec.from_device(device, w, h)
    refine = args.refine_intrinsics or camera is None or not args.calibration
    s = sfm.settings_from_preset(preset, refine_intrinsics=refine)
    if args.matcher:
        s.matcher = args.matcher
    out = Path(args.out or f"runs/sfm/{Path(args.images).name}_{preset.name}")
    res = sfm.run(args.images, out, camera, s, log=None if args.quiet else sys.stderr)
    print(sfm.summary(res))
    print(f"outputs in {out}/ (model in {res.out_dir})")
    return 0


def _cmd_markers(args: argparse.Namespace) -> int:
    import json
    from pathlib import Path

    import pycolmap

    from metrogram import markers
    from metrogram.targets import make_detector

    run_dir = Path(args.sfm)
    report = run_dir / "sfm_report.json"
    if report.exists():
        info = json.loads(report.read_text())
        model_dir, image_dir = Path(info["out_dir"]), Path(info["image_dir"])
    else:  # a bare COLMAP model directory
        model_dir, image_dir = run_dir, None
    if args.images:
        image_dir = Path(args.images)
    if image_dir is None:
        raise ValueError("no sfm_report.json found: pass --images")
    target = load_config(args.target)
    detector = make_detector(target)
    s = markers.MarkerSettings(
        check_every=args.check_every,
        max_reproj_px=args.max_reproj_px,
        min_views=args.min_views,
    )
    rec = pycolmap.Reconstruction(str(model_dir))
    res = markers.run(rec, image_dir, detector, s, log=None if args.quiet else sys.stderr)
    out = Path(args.out or run_dir / "markers")
    meta = {"sfm_model": str(model_dir), "image_dir": str(image_dir), "target": target.name}
    markers.write(res, rec, detector, s, out, meta)
    print(markers.summary(res))
    print(f"outputs in {out}/ (PLY: points_metric, cameras, board_frame, markers)")
    return 0


def _cmd_view(args: argparse.Namespace) -> int:
    from pathlib import Path

    import numpy as np

    from metrogram import viewer

    layers = viewer.load(args.paths)
    for ly in layers:
        n = len(ly.points())
        print(f"  {ly.name}: {'mesh' if ly.is_mesh else 'points'}, {n} vertices")
    if args.crop == "none":
        lo, hi = viewer.roi(layers, args.margin)
    elif args.crop == "auto":
        lo, hi = viewer.roi(layers, args.margin)
        viewer.crop(layers, lo, hi)
    else:
        v = [float(x) for x in args.crop.split(",")]
        if len(v) != 6:
            raise ValueError("--crop needs xmin,ymin,zmin,xmax,ymax,zmax (metres)")
        lo, hi = np.array(v[:3]), np.array(v[3:])
        viewer.crop(layers, lo, hi)
    if args.frame_from:
        ref = viewer.load([args.frame_from])
        lo, hi = viewer.roi(ref, args.margin)
    print(f"  framing box {np.round(lo, 3)} .. {np.round(hi, 3)} m")
    if args.show:
        viewer.show(layers, title=" + ".join(ly.name for ly in layers))
        return 0
    if args.azimuths:
        az = [float(x) for x in args.azimuths.split(",")]
    else:
        az = [360.0 * i / args.views for i in range(args.views)]
    el = [float(x) for x in args.elevs.split(",")] if args.elevs else [args.elev]
    if len(el) == 1:
        el *= len(az)
    first = Path(args.paths[0])
    out = Path(args.out or (first if first.is_dir() else first.parent) / "views")
    base = first.name if first.is_dir() else first.stem
    files = viewer.turntable(
        layers, out, base, lo, hi, az, el, (args.width, args.height), args.zoom, args.point_size
    )
    print(f"wrote {len(files)} views to {out}/")
    return 0


def _cmd_dense(args: argparse.Namespace) -> int:
    import json
    from pathlib import Path

    from metrogram import dense
    from metrogram.config import Preset

    mdir = Path(args.markers)
    rep = json.loads((mdir / "markers_report.json").read_text())
    image_dir = Path(args.images or rep["image_dir"])
    extent = rep.get("board_extent_m")
    if extent is None and (mdir / "board_frame.ply").exists():  # older markers runs
        from metrogram import ply

        v = ply.read_vertices(mdir / "board_frame.ply")
        z0 = abs(v["z"]) < 1e-3
        extent = [
            [float(v["x"][z0].min()), float(v["y"][z0].min())],
            [float(v["x"][z0].max()), float(v["y"][z0].max())],
        ]
    preset = load_config(args.preset)
    if not isinstance(preset, Preset):
        raise ConfigError(f"{args.preset} is not a preset config")
    s = dense.settings_from_preset(preset)
    if args.no_texture:
        s.texture = False
    out = Path(args.out or mdir.parent / f"dense_{preset.name}")
    res = dense.run(
        mdir / "sparse_metric", image_dir, out, s, extent, log=None if args.quiet else sys.stderr
    )
    print(dense.summary(res))
    print(f"outputs in {out}/ ; view: metrogram view {out}/mesh.ply {mdir}")
    return 0


def _cmd_evaluate_step_height(args: argparse.Namespace) -> int:
    from pathlib import Path

    from metrogram import step_height
    from metrogram.config import StepHeightArtefact

    art = load_config(args.artefact)
    if not isinstance(art, StepHeightArtefact):
        raise ConfigError(f"{args.artefact} is not a step-height artefact config")
    excl = []
    for e in args.exclude_xy:
        v = [float(x) for x in e.split(",")]
        if len(v) != 4:
            raise ValueError("--exclude-xy needs xmin,ymin,xmax,ymax (metres, board frame)")
        excl.append(tuple(v))
    s = step_height.StepHeightSettings(
        min_points=args.min_points,
        edge_margin_rel=args.edge_margin_rel,
        max_tilt_deg=args.max_tilt_deg,
        temperature_c=args.temperature_c,
        exclude_xy_m=excl,
    )
    P, cloud = step_height.load_cloud(args.cloud)
    report, labels, plot = step_height.evaluate(P, art, args.layout, s)
    out = Path(args.out or cloud.parent / f"step_height_{cloud.stem}_{args.layout}")
    meta = {"cloud": str(cloud), "artefact_config": str(args.artefact)}
    step_height.write(report, labels, plot, P, out, meta)
    print(step_height.summary(report))
    print(f"outputs in {out}/ (step_height_report.json, step_height.png, step_height_points.ply)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="metrogram", description=__doc__)
    p.add_argument("--version", action="version", version=f"metrogram {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("check-config", help="validate and summarize config files")
    c.add_argument("paths", nargs="+")
    c.set_defaults(func=_cmd_check_config)

    c = sub.add_parser(
        "calibrate",
        help="intrinsic calibration from a planar target (video, image dir, or RAW)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    c.add_argument("source", help="video file, directory of images/RAW, or single image")
    c.add_argument("-t", "--target", required=True, help="target config YAML")
    c.add_argument("-d", "--device", help="device config YAML (default model, sanity checks)")
    c.add_argument(
        "-m",
        "--model",
        choices=sorted(calibration_models()),
        help="camera model (COLMAP naming); default: device's colmap_model or OPENCV",
    )
    c.add_argument("-o", "--out", help="output dir (default runs/calib/<source>_<model>)")
    c.add_argument("--stride", type=int, default=1, help="use every n-th video frame / image")
    c.add_argument("--max-views", type=int, default=60, help="views kept after pose selection")
    c.add_argument("--min-points", type=int, default=24, help="min target points per view")
    c.add_argument(
        "--sharpness-rel", type=float, default=0.5, help="drop views below this x median sharpness"
    )
    c.add_argument("--holdout", type=float, default=0.2, help="fraction of views held out")
    c.add_argument(
        "--reject-factor", type=float, default=3.0, help="reject views above this x median RMS"
    )
    c.add_argument(
        "--blur-rel",
        type=float,
        default=2.0,
        help="drop tags whose edge width > this x the scan median (0 = off; AprilGrid only)",
    )
    c.add_argument(
        "--blur-floor-px", type=float, default=3.0, help="never drop tags sharper than this [px]"
    )
    c.add_argument(
        "--corner-refine",
        choices=["full", "lines", "none"],
        default="full",
        help="AprilGrid corners: full = edge lines + X-junction step, lines = edge-line "
        "intersections only, none = coarse OpenCV corners (blur filter off)",
    )
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--focus-note", default="", help="focus setting/distance, stored in output")
    c.add_argument("--save-frames", action="store_true", help="write annotated used frames")
    c.add_argument("-q", "--quiet", action="store_true")
    c.set_defaults(func=_cmd_calibrate)

    c = sub.add_parser(
        "calibrate-stereo",
        help="stereo calibration (baseline, rotation, rectification) of two calibrated eyes",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    c.add_argument("left", help="left eye: video, or image folder (same file names as right)")
    c.add_argument("right", help="right eye: video, or image folder")
    c.add_argument("-t", "--target", required=True, help="target config YAML")
    c.add_argument("--left-calib", required=True, help="calibration.yaml of the left eye")
    c.add_argument("--right-calib", required=True, help="calibration.yaml of the right eye")
    c.add_argument("-o", "--out", help="output dir (default runs/calib/stereo_<left>)")
    c.add_argument("--lag", type=int, help="right frame = left frame + LAG (default: estimate)")
    c.add_argument("--max-lag", type=int, default=120, help="frame offsets searched each way")
    c.add_argument("--stride", type=int, default=2, help="detect on every n-th video frame")
    c.add_argument(
        "--still-px", type=float, default=0.5, help="max corner motion per frame for a still view"
    )
    c.add_argument("--min-points", type=int, default=12, help="min corners seen by both eyes")
    c.add_argument("--max-pairs", type=int, default=60)
    c.add_argument("--holdout", type=float, default=0.2, help="fraction of pairs held out")
    c.add_argument(
        "--reject-factor", type=float, default=3.0, help="reject pairs above this x median error"
    )
    c.add_argument(
        "--refine-intrinsics",
        action="store_true",
        help="refine both eyes' intrinsics in the stereo fit (default: fixed)",
    )
    c.add_argument("-q", "--quiet", action="store_true")
    c.set_defaults(func=_cmd_calibrate_stereo)

    c = sub.add_parser(
        "target-svg",
        help="write a printable SVG (mm units) of a ChArUco target config",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    c.add_argument("target", help="target config YAML (type: charuco)")
    c.add_argument("-o", "--out", help="output SVG (default <target name>.svg)")
    c.add_argument(
        "--page",
        default="a4",
        help="a4, a3, letter (landscape), WxH in mm (e.g. 300x200), or fit "
        "(page = board + margins + caption)",
    )
    c.add_argument("--margin", type=float, default=8.0, help="white margin around [mm]")
    c.add_argument(
        "--caption",
        choices=["full", "short", "none"],
        default="full",
        help="text under the scale bar (short / none for small boards)",
    )
    c.set_defaults(func=_cmd_target_svg)

    c = sub.add_parser(
        "target-design",
        help="size a ChArUco target for a camera + working distance (writes a target YAML)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    c.add_argument("--device", required=True, help="device config YAML (sensor size)")
    c.add_argument("--name", required=True, help="target name (YAML name, SVG caption)")
    c.add_argument("--distance", type=float, help="working distance [m] (sensor to board)")
    c.add_argument(
        "--fx", type=float, help="calibrated focal length [px] (else the nominal lens focal)"
    )
    c.add_argument("--gsd-um", type=float, help="GSD [um/px], instead of --distance")
    c.add_argument("--fill", type=float, default=0.6, help="board size / field of view")
    c.add_argument("--aspect", choices=["sensor", "square"], default="sensor")
    c.add_argument("--squares-short", type=int, default=10, help="squares on the short side")
    c.add_argument("--marker-ratio", type=float, default=0.75, help="marker / square size")
    c.add_argument("--dictionary", default="DICT_5X5_1000")
    c.add_argument("--min-bit-px", type=float, default=6.0, help="marker bit in the image")
    c.add_argument(
        "--min-bit-mm", type=float, default=0.8, help="marker bit on the print (print process)"
    )
    c.add_argument("--step-mm", type=float, default=0.5, help="square size rounding")
    c.add_argument(
        "--first-id",
        type=int,
        default=0,
        help="first marker id (boards seen together need disjoint id ranges)",
    )
    c.add_argument(
        "--rings",
        action="store_true",
        help="add concentric ring marks left and right of the board (scale check)",
    )
    c.add_argument("-o", "--out", help="write the target YAML here (else print only)")
    c.add_argument("--force", action="store_true", help="overwrite --out")
    c.set_defaults(func=_cmd_target_design)

    c = sub.add_parser(
        "extract-frames",
        help="pick sharp, evenly spread frames from a video (for SfM)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    c.add_argument("video")
    c.add_argument("-n", type=int, default=120, help="number of frames (segments)")
    c.add_argument("-o", "--out", help="output dir (default data/frames/<video>)")
    c.add_argument("--sharpness-rel", type=float, default=0.5)
    c.add_argument("-q", "--quiet", action="store_true")
    c.set_defaults(func=_cmd_extract_frames)

    c = sub.add_parser(
        "sfm",
        help="sparse reconstruction (COLMAP) with calibrated or self-calibrated intrinsics",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    c.add_argument("images", help="directory of images (PNG/JPEG/TIFF/RAW)")
    cam = c.add_mutually_exclusive_group()
    cam.add_argument("-c", "--calibration", help="calibration.yaml from 'metrogram calibrate'")
    cam.add_argument("-d", "--device", help="device config: nominal focal, self-calibration")
    c.add_argument("-p", "--preset", default="configs/presets/cpu-fast.yaml")
    c.add_argument(
        "--refine-intrinsics",
        action="store_true",
        help="let bundle adjustment refine focal length and distortion (always on without -c)",
    )
    c.add_argument("--matcher", choices=["exhaustive", "sequential"], help="override preset")
    c.add_argument("-o", "--out", help="output dir (default runs/sfm/<images>_<preset>)")
    c.add_argument("-q", "--quiet", action="store_true")
    c.set_defaults(func=_cmd_sfm)

    c = sub.add_parser(
        "markers",
        help="metric scale + board frame from the target seen in the SfM images",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    c.add_argument("sfm", help="SfM run dir (with sfm_report.json) or a COLMAP model dir")
    c.add_argument("-t", "--target", required=True, help="target config YAML")
    c.add_argument("--images", help="image dir (default: from sfm_report.json)")
    c.add_argument(
        "--check-every",
        type=int,
        default=4,
        help="hold out every n-th tag/cell as check points (0: none)",
    )
    c.add_argument("--max-reproj-px", type=float, default=2.0)
    c.add_argument("--min-views", type=int, default=3)
    c.add_argument("-o", "--out", help="output dir (default <sfm>/markers)")
    c.add_argument("-q", "--quiet", action="store_true")
    c.set_defaults(func=_cmd_markers)

    c = sub.add_parser(
        "view",
        help="render PLY layers (files or output dirs) as a Z-up turntable, or --show",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    c.add_argument("paths", nargs="+", help=".ply files and/or dirs (all *.ply in a dir)")
    c.add_argument("--show", action="store_true", help="interactive window instead of PNGs")
    c.add_argument(
        "--crop",
        default="auto",
        help="auto (box around board/markers, else 1-99%% of points), none, "
        "or xmin,ymin,zmin,xmax,ymax,zmax in metres; cameras/board never cropped",
    )
    c.add_argument("--margin", type=float, default=0.5, help="auto box growth (x box size)")
    c.add_argument("--frame-from", help="take framing from this PLY/dir (fixed viewpoint)")
    c.add_argument("--views", type=int, default=6)
    c.add_argument("--azimuths", help="explicit azimuths in deg, e.g. 0,90,180")
    c.add_argument("--elev", type=float, default=35.0, help="deg; 90 = top view")
    c.add_argument("--elevs", help="explicit elevations, paired with --azimuths")
    c.add_argument("--zoom", type=float, default=1.9, help="distance / framing radius")
    c.add_argument("--point-size", type=float, default=2.0)
    c.add_argument("--width", type=int, default=1280)
    c.add_argument("--height", type=int, default=960)
    c.add_argument("-o", "--out", help="output dir (default <first path>/views)")
    c.set_defaults(func=_cmd_view)

    c = sub.add_parser(
        "dense",
        help="dense cloud + mesh (+ texture) with OpenMVS, metric, board frame",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    c.add_argument("markers", help="markers output dir (with sparse_metric/)")
    c.add_argument("-p", "--preset", default="configs/presets/cpu-fast.yaml")
    c.add_argument("--images", help="image dir (default: from markers_report.json)")
    c.add_argument("--no-texture", action="store_true")
    c.add_argument("-o", "--out", help="output dir (default <sfm run>/dense_<preset>)")
    c.add_argument("-q", "--quiet", action="store_true")
    c.set_defaults(func=_cmd_dense)

    c = sub.add_parser("evaluate", help="accuracy against reference artefacts")
    ev = c.add_subparsers(dest="evaluation", required=True)
    e = ev.add_parser(
        "step-height",
        help="gauge-block heights above a flat datum (depth scale, offset, datum sag)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    e.add_argument(
        "cloud",
        help="PLY in the board frame (metres), or a dense / markers output dir "
        "(dense_points.ply, else points_metric.ply)",
    )
    e.add_argument("-a", "--artefact", required=True, help="artefact config YAML (step_height)")
    e.add_argument("-l", "--layout", required=True, help="layout name in the artefact config")
    e.add_argument(
        "--temperature-c", type=float, help="block temperature: lengths scaled from 20 C"
    )
    e.add_argument(
        "--exclude-xy",
        action="append",
        default=[],
        help="xmin,ymin,xmax,ymax [m], board frame: ignore this region (repeatable)",
    )
    e.add_argument("--min-points", type=int, default=10, help="min points per top")
    e.add_argument(
        "--edge-margin-rel",
        type=float,
        default=0.1,
        help="top border dropped, x smallest block width",
    )
    e.add_argument("--max-tilt-deg", type=float, default=10.0, help="datum normal vs board z axis")
    e.add_argument(
        "-o", "--out", help="output dir (default <cloud dir>/step_height_<cloud>_<layout>)"
    )
    e.set_defaults(func=_cmd_evaluate_step_height)
    return p


def calibration_models():
    from metrogram.calibration import MODELS

    return MODELS


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ConfigError, ValueError, OSError, RuntimeError) as e:
        print(f"ERROR {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
