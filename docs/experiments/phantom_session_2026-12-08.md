# Phantom session, Tuesday 2026-12-08: calibrations, step heights, printed organs

Status: plan, written 2026-12-04, revised the same day after reading the Isaac
Sim repo's `phantom_verification/PROCEDURE_2026-12-08.md` (written 12-03; §10
lists where the two differ). Context: metric photogrammetry of phantoms for
MIS / RAS (minimally invasive and robot-assisted surgery). The printed organs
come from the TAPP (transabdominal preperitoneal inguinal hernia repair) scene
of the Isaac Sim study (`../../ITRI/bdl/IsaacSim_STAR_MVS/`), so the same
meshes exist in simulation and as objects.

Order of the day. Endoscope time is the scarce resource and the R6 work can be
repeated anywhere, so the endoscope comes first and the step heights last:

1. **Before anything:** printed scale of the boards (ring spacings), if not
   measured yet.
2. **Texture**: a 5 min endoscope clip of the bare ligament (texture test P3,
   §6.2), then ink the three study organs (sponge and ink pad, markers);
   ink dries in seconds.
3. **Endoscope calibration** (`charuco_endoscope_80mm`, stereo).
4. **R6 calibration** at the 40 cm focus setting (`charuco_large_phantom`).
5. **Printed organs, R6**: the ground-truth scan of the scene.
6. **Printed organs, endoscope**: same scene, nothing moved; then a short R6
   re-check.
7. **Closing calibrations**: R6 40 cm (same focus), endoscope (short set).
8. **Step heights**: endoscope run (optional, only possible here), then the R6
   runs of `step_height.md` (30 cm focus, its own calibrations). If time runs
   short, the R6 step heights move to another day.

The R6 is used temporarily, for validation only (README §5).

## 1. Goals of the day

- Intrinsics and stereo extrinsics of the endoscope, and R6 intrinsics, at the
  exact settings used for the captures, bracketed by a closing calibration.
- **Ground truth of the printed scene** (R6): each organ's pose on the board
  and its visible shape.
- **Endoscope data of the same scene**, in a frame that can be tied to the R6
  ground truth, for the simulation's predictions P1–P5 (Isaac Sim worklog
  2026-12-02) and the endoscope's own accuracy.
- Step-height data (R6, and the endoscope if time allows).

## 2. What we know about the CV2005 (from the 2026-11-30 clip)

From the Isaac Sim worklogs of 2026-12-02 and 12-03 and
`phantom_verification/README.md` there:

| Fact | Value | Consequence for Tuesday |
|---|---|---|
| Recorded stream | two files (L, R) from the MEDIRECO recorder, 1920 × 1080 at 60 fps, H.264 at about 4.8 Mbps (0.04 bit per pixel) | heavy compression: the highest bitrate available, or 30 fps at a higher bitrate (the hospital is checking) |
| Active image | 1480 × 1006 px inside the frame (x 220–1699, y 56–1061); the rest is black or console overlay | nothing to do for calibration (no corners there); mask it for dense matching |
| L / R synchronization | 808 vs 806 frames in a 13.4 s clip; measured 2026-12-04 (`stereo.estimate_lag`): offset **0 frames**, the same in all four quarters of the clip (brightness correlation 0.60, next best 0.30): the streams start together, the right one stops 2 frames earlier | probably synchronized by the recorder, but not guaranteed for every recording: still **hold still** for every pose, and a sync event per recording (§4.1) |
| Field | about 15 cm wide at 20 cm (vendor, approximate), so fx about 1970 px over 1480 px, HFOV about 41° | pinhole model with distortion (`OPENCV`), not fisheye |
| Focus / depth of field | sharp from about 10 to 20 cm | work at 10–12 cm (below) |
| Stereo geometry | not rectified (vertical disparity about 3.9 px); converged or digitally shifted (disparity offset about −54 px); the files are **not** swapped (12-03 §6) | the stereo calibration measures which: vergence of about 1.6° in R, or a principal-point difference of about 54 px |
| Baseline | unknown (4–6 mm plausible) | comes out of the stereo calibration |
| Console "1X" indicator | meaning unknown (digital zoom?) | photograph the console at calibration and at capture: it must read the same |

**Working distance.** Ground sampling distance (GSD) is Z / fx:

| Z | GSD | Field (1480 px) | Endoscope board marker bit (0.375 mm) | Board squares (3.5 mm) | 50 mm gauge bit (0.8 mm) |
|---|---|---|---|---|---|
| 10 cm | 51 µm/px | 75 × 51 mm | 7.4 px | 69 px | 15.7 px |
| 12 cm | 61 µm/px | 90 × 61 mm | 6.2 px | 58 px | 13.1 px |
| 14 cm | 71 µm/px | 105 × 72 mm | 5.3 px | 49 px | 11.3 px |
| 16 cm | 81 µm/px | 120 × 82 mm | 4.6 px | 43 px | 9.9 px |
| 20 cm | 101 µm/px | 150 × 102 mm | 3.7 px | 35 px | 7.9 px |

A *marker bit* is one cell of an ArUco marker's code grid (a marker is 5 × 5
cells plus a one-cell black border); the bit is the smallest printed detail
the detector must resolve. OpenCV needs about 4 px per bit, more with the
compression. So the endoscope board is reliable to about 14 cm, marginal at
16 cm and probably lost at 20 cm.

**Calibrate at 10, 12 and 14 cm, and try 16 cm** (keep it if the board is
still detected: more depth variety helps). **Capture at 10–12 cm**: inside the
calibrated range, and depth precision improves as Z² (Isaac Sim worklog
2026-12-02 §4).

## 3. Equipment checklist

| Item | Block | Check before Tuesday |
|---|---|---|
| Canon R6 + RF 35 mm, tripod, remote release | 4–8 | batteries, card space for RAW (about 30 MB each, about 500 images) |
| `charuco_large_phantom` (8 mm acrylic) | 4, 7 | ring spacing measured, `square_size_m` updated (YAML says nominal) |
| `charuco_endoscope_80mm` (5 mm acrylic) | 3, 7 | print quality of the 0.375 mm bits under a magnifier; ring spacing measured |
| AprilGrid 6 × 6 (acrylic, 350 mm) | 5–6 | floor and frame of the organ scene (§6.1) |
| `charuco_gauge_50mm_a`, `_b` | 5–6, 8 | arrived? ring spacing measured |
| `charuco_gauge_100mm_a`, `_b` | 5 | optional (R6 scale check) |
| Granite plate, 4 zirconia blocks | 5–6, 8 | certificate values into `steps_zirconia_set1.yaml` |
| Printed hip bone, bladder, psoas (white) | 2, 5–6 | |
| Texture: solvent ink pad for non-porous surfaces (StazOn type), coarse sponge, permanent markers (ultra-fine and fine), gloves, scrap paper | 2 | buy before Tuesday |
| Sublimating matte spray | 8 | for the block tops and granite (not for the prints, §6.2) |
| Thermometer-hygrometer | all | |
| Caliper | 1 | checked on a gauge block |
| Endoscope on the RAS arm (holds still), MEDIRECO recorder | 2, 3, 6, 7 | bitrate setting; free space; L and R both recording |
| Sync aid: a small torch, or the scope light | 3, 6 | |
| Board stand (or the arm moves the scope around a fixed board) | 3 | |

## 4. Calibrations

### 4.1 Endoscope (stereo)

- Settings: light intensity and camera-head settings as they will be at
  capture; write them down, photograph the console ("1X"). If the camera head
  has a focus control, set it for 10–12 cm and don't touch it again. Don't
  re-seat the scope between calibration and capture.
- Recorder: same settings as for the capture; both eyes recording.
- **Sync event** at the start (and end) of every recording: one sharp change
  both eyes see, e.g. the scope light or a torch off for half a second.
  `calibrate-stereo` finds the frame offset from it and checks that the
  offset is the same at the end (no drift).
- The arm holds the scope still; the board is moved and **held still for about
  2 s per pose**, or the board stays on its stand and the arm moves the scope
  between poses. Only frames where the board is still in both eyes are used,
  so a frame or two of sync error does not matter.
- About 40 poses: at 10, 12, 14 (and 16) cm; tilts of 20–40° about both axes;
  the board in every region of the image, corners included. Parallel views
  alone cannot separate focal length and distance.
- Glare: the light is coaxial. If the board saturates in the centre, lower the
  light or tilt more.
- Closing set (block 7): about 15 poses.

Processing (implemented 2026-12-04):

```
metrogram calibrate L.mp4 -t configs/targets/charuco_endoscope_80mm.yaml -m OPENCV -o runs/calib/cv2005_L
metrogram calibrate R.mp4 -t configs/targets/charuco_endoscope_80mm.yaml -m OPENCV -o runs/calib/cv2005_R
metrogram calibrate-stereo L.mp4 R.mp4 -t configs/targets/charuco_endoscope_80mm.yaml \
    --left-calib runs/calib/cv2005_L/calibration.yaml \
    --right-calib runs/calib/cv2005_R/calibration.yaml -o runs/calib/cv2005_stereo
```

`calibrate-stereo` reports: baseline, which side the right camera is on,
vergence / pitch / roll between the eyes, where the optical axes cross,
principal-point difference, raw disparity at infinity (the 12-03
discriminator: toe-in shows as vergence, a digital shift as a principal-point
difference), and two independent checks on held-out pairs: rectified vertical
disparity, and the board triangulated in 3D against its known geometry (scale
error in ppm: it tests the baseline, i.e. metric depth). Outputs
`stereo.yaml` (K, dist, R, T, E, F, rectification) and `stereo_report.json`.

### 4.2 R6

Two focus settings over the day: **40 cm** for the organ scene (depth of field
for objects up to 10–14 cm tall) and **30 cm** for the step heights
(`step_height.md` §3.4). Each: manual focus, then don't touch it; IS and IBIS
off; RAW; f/16; README §7.6 (40–80 images, tilts of 20–40°, a few rolls, the
board in every part of the image). The RF 35 mm focuses by wire and loses the
position over a power cycle: **do not switch the camera off** between a
calibration and its capture and closing calibration.

## 5. Step heights (block 8)

R6: as in `step_height.md` (layout S45, 30 cm, f/16, three runs, optional
layout D), with its own calibrations at 30 cm.

Endoscope (optional, and only possible at the hospital): layout S45 at
10–12 cm. The plate (100 mm) is larger than the field (75–90 mm): blocks in
the centre, a 50 mm gauge partly in view. Depth accuracy of the endoscope on
known heights, the axis that matters most for MIS / RAS.

## 6. The printed organs (blocks 2, 5, 6)

### 6.1 What goes in the scene (targets and gauges)

The scene must give, for **both** cameras: a metric frame, an independent
scale check, and something common to the two, so that the endoscope result can
be put in the R6 ground-truth frame.

| Item | Where | Role for the R6 (40 cm) | Role for the endoscope (10–12 cm) |
|---|---|---|---|
| **AprilGrid 350 mm**, lying flat, the floor of the scene | under the organs | frame and scale (`markers -t aprilgrid`): the organs cover the centre, the outer tags stay visible | none: its 50 mm tags are too large for a 75–90 mm field (the same failure as the R6 at 15 cm, README §7.6) |
| **`charuco_gauge_50mm_a` and `_b`**, close to the organs, where the endoscope will look; one raised (on a 25 mm block or a small stand) | next to the organs | check lengths; their corners are located in the AprilGrid frame by the R6 reconstruction | the **link** to the R6 frame (their corners are known from the R6 scan) and the endoscope's scale check (marker bits 13–16 px, table in §2) |
| `charuco_gauge_100mm_a` | at the edge of the grid | scale check over a longer span | usually out of the field |
| A 25 mm zirconia block (sprayed, speckled), standing | next to the bladder | known height: depth check | known height in an endoscope view of real organs |
| The three organs | centre | ground truth of shape and pose | the measurement |

Why two gauges, one raised: corners in a single plane leave the
endoscope-to-R6 transform poorly determined in tilt; a raised gauge adds
height. If the gauges have not arrived, `charuco_endoscope_80mm` can take
their place after the endoscope calibration (the R6 sees its 0.375 mm bits as
5.4 px at 40 cm: close views only).

Without the cradle (not designed yet): lay the organs flat and stable on the
grid, a few centimetres apart, the bladder wedged if it rocks. The R6 scan
records their poses; the simulation places the design meshes at the
registered poses.

### 6.2 Texture of the prints (they are white)

The prints stay at the hospital until Tuesday: texturing happens on the day,
so it must dry in seconds. Hence ink, not paint.

- **Measured on the user's photo** (2026-12-04, phone, 1108 × 1477 JPEG,
  organ pixels at least 7 px from the edges): bladder median local std
  **0.69** (86 % of pixels under 2), the two rods 2.1 and 2.3, the wood table
  7.7. The bladder is in the failing bin; the rods are marginal only thanks
  to their print lines. Texture is needed, the bladder first.
- **Matte spray will not help.** Sublimating scanning spray makes a surface
  uniformly matte white: it removes reflections, and the texture with them.
  It is for the shiny step-height blocks.
- **Target:** dark dots of about **0.3–0.8 mm**, irregular, 20–40 % coverage.
  The speckle rule of digital image correlation is 3–5 px per dot: 0.15–0.3
  mm for the endoscope at 10–12 cm (51–61 µm/px), 0.2–0.35 mm for the R6 at
  40 cm (70 µm/px); somewhat larger dots still match. Ink adds nothing
  measurable to the shape.
- **Fastest: a solvent ink pad and a sponge.** A permanent ink pad made for
  non-porous surfaces (StazOn type: dries in seconds on plastic) and a piece
  of coarse sponge (sea sponge, or packing foam torn to an irregular face):
  press lightly on the pad, test on paper until it leaves a fine irregular
  speckle, then dab the organ, turning it. Minutes per organ. A water-based
  stamp pad would smear on PLA.
- **With markers** (alcohol-based permanent, ultra-fine about 0.3 mm and fine
  about 0.7 mm tips): tap dots, varying size and spacing, and fill larger
  areas with **small random curved squiggles** (loops of 2–5 mm in all
  directions), which cover ground much faster than single dots. **No straight
  lines and no regular pattern**: a straight stroke along the image's
  horizontal (the stereo search direction) matches equally well anywhere
  along itself, and a repeated pattern gives false matches. Dots alone at
  this density are about 10 000 per 100 cm²: too slow for the hip bone
  (about 530 cm²); use markers to fill the gaps the sponge leaves.
- **Priorities if time is short:** the faces the endoscope will look at
  (anterior side, as in the simulation), then the faces the R6 sees from
  above and the sides. The undersides are not seen: skip them.
- Check with `texture_check.py` on a close-up (phone) photo of the textured
  print, cropped to the organ: median above 5, ideally 10–20. The phone
  number is a hint (sharpening, noise reduction, a different scale); the
  endoscope frame is the test that counts.
- Keep the **ligament bare**: it is not in the study set, so it serves as
  the bare-print test piece (P3): a short endoscope clip of it before
  anything else (block 2), then the texture test on a frame:

  ```
  python3 ../../ITRI/bdl/IsaacSim_STAR_MVS/phantom_verification/texture_check.py frame.png
  ```

- For later prints: **marble PLA** (fine dark particles inside the plastic;
  avoid glitter filaments, they sparkle), a laser-printed speckle on
  **water-slide decal paper** (known, repeatable pattern, 10–20 µm, creases
  on strong curvature), or a projector.

### 6.2b Exposure: white prints clip easily

The photo looks overexposed on the bladder but is not quite clipped: grey
level median 228, 99th percentile 237 (of 255), no pixel clipped in all three
channels; only the blue channel reaches 250 or more, on 5 % of the bladder
(its bluish cast). It looks washed out because the surface is uniform and the
phone's tone curve compresses the highlights. On Tuesday the risk is real:

- **Endoscope:** a white object at 10 cm under the coaxial light is the
  brightest thing in the field. Check a frame before each capture: no large
  saturated patches on the organs (`texture_check.py` prints `sat%`: aim
  under 1 %). Lower the scope light if the console allows; the dark texture
  also lowers the mean brightness. Note the light level: it must be the same
  for calibration and capture if auto-exposure is not available.
- **R6:** expose for the white prints, not for the scene average: highlight
  warning (blinkies) on, histogram on, the prints at about 80–90 % of the
  range in the preview. RAW keeps about one stop of headroom above the JPEG
  preview, which the preview does not show; do not use it as a margin.
- **Light:** diffuse (no direct lamp or sun on the prints), so that no face
  of a white organ is far brighter than the rest.

### 6.3 R6 ground truth (block 5)

- 40 cm focus, f/16, RAW, tripod; light diffuse and constant.
- Rings at about 15°, 40° and 65° elevation, plus top views, 8–10° azimuth
  steps, 120–150 images (README §5). Every image shows part of the grid.
- Each organ's sides must be seen: the 15° ring matters here.
- Nothing touches the scene from here to the end of block 6.
- **Not today:** full-shape scans of each organ including its underside
  (print against design mesh; the Isaac procedure §4b). The prints are rigid,
  so that can be done any day in the lab.

### 6.4 Endoscope capture (block 6)

- Position the arm and the scope **without touching the table**.
- 10–12 cm from the organ surfaces; same settings as the calibration ("1X",
  light, recorder).
- Sync event at the start and end of each recording.
- Per organ, a sweep of still poses (the arm holds each about 2 s), with a
  gauge in the field in part of them. Approach directions resembling the
  simulation's sweep (scope 30°, from the anterior side) make the comparison
  with P1–P2 direct. The hip bone (214 mm) and psoas (112 mm) need several
  poses each; the bladder nearly fits one view.
- Then **a short R6 re-check**: about 20 images at the 40 cm setting. If
  anything moved, it shows against the first scan.

## 7. Logging sheet (per block)

Time, temperature, humidity; camera settings (R6: focus setting, f-number,
shutter, ISO; endoscope: light level, "1X", recorder bitrate and fps); file
names; what is in the scene; anything moved or touched. Data in
`data/raw/2026-12-08/<block>/`, one folder per calibration set and per
capture. Measured ring spacings in a `target_scale.txt`.

## 8. Processing afterwards

| Step | Command | Status |
|---|---|---|
| Endoscope, each eye | `metrogram calibrate` (on the video) | exists |
| Endoscope, stereo | `metrogram calibrate-stereo` (frame offset, still pairs, R / T, rectification, checks) | exists (2026-12-04, synthetic tests) |
| R6 calibrations | `metrogram calibrate` | exists |
| R6 organ scene | `sfm` → `markers -t aprilgrid` → `dense` | exists |
| R6 step heights | `sfm` → `markers` → `dense` → `evaluate step-height` | exists (synthetic tests) |
| Endoscope stereo depth | rectify with `stereo.yaml`, then a matcher with a disparity window straddling zero | the Isaac repo's `stereo_depth.py` (`--auto-disp`, negative `min_disp`, 12-03) |
| Endoscope frames for SfM | pairs of still frames at the measured offset | to add (same pairing as `calibrate-stereo`) |
| Gauges as check lengths, several targets per run | `evaluate` | planned |
| Design mesh to scan registration (per organ, rigid) | `evaluate register` | planned |
| Endoscope result to R6 ground truth | gauge corners, then ICP on the organs | planned |

None of the missing steps changes how Tuesday's data must be captured.

## 9. Open points before Tuesday

- Ring spacings of the boards and gauges measured? (otherwise block 1.)
- MEDIRECO bitrate (the hospital is checking).
- Isaac Sim side: the 2026-12-02 predictions used the full 368 mm psoas; the
  print is the cut segment (body z up to 850 mm, the part the simulated scope
  sees). Re-run the budget on the `*_body.stl` meshes of
  `runs/print_organs_tapp/`.

## 10. Differences with the Isaac repo's procedure (`PROCEDURE_2026-12-08.md`)

Both were written for this day; this one is newer. Points where they differ,
and why:

| Topic | Isaac procedure (12-03) | Here | Reason |
|---|---|---|---|
| Endoscope calibration distances | 10, 13, 16, 20 cm | 10, 12, 14, try 16 | the board's 0.375 mm bits are 3.7 px at 20 cm: below the detection limit |
| 50 mm gauges | "10 × 3" | 7 × 3 squares of 7.5 mm (52.5 × 22.5 mm) | `configs/targets/charuco_gauge_50mm_a.yaml` |
| `_a` / `_b` gauges | "two strips a certified distance apart on one piece?" | two separate copies with different marker IDs, each its own length standard | README §7.1 (ID ranges) |
| Endoscope board marker length | "not stated, likely 2.625 mm" | 2.625 mm (`marker_size_m: 0.002625`), legacy pattern off, both in the YAML | the YAML is the source of truth; the pipeline reads it |
| "Which stream is the left eye" | to confirm by the sign of `t_x` (files thought swapped) | not swapped (12-03 §6, retracted); the stereo report states the side anyway | |
| Matte spray on the prints | listed as a texture treatment | does not add texture; dark speckle instead | spray only removes reflections |
| Organ captures | per organ, DSLR orbit including the underside | one scene, all organs, R6 then endoscope, nothing moved, gauges as link | ties the endoscope data to the R6 frame; full-shape scans another day |
| Order | scope first, DSLR droppable | same, step heights last | agreed |
