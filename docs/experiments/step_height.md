# Step-height experiment: ceramic gauge blocks on a granite plate (DRAFT)

Status: draft, revised 2026-11-25 (blocks ordered, granite grade known).
`evaluate step-height` and the artefact config (sections 6 and 7) are
implemented and tested on synthetic clouds only; no real capture yet.

Context: metric photogrammetry of phantoms for MIS / RAS. Depth along the
viewing direction is the hardest axis for photogrammetry, and the one that
matters for surgical depth perception. A flat calibration board cannot test
it. This experiment does: known heights, certified to a fraction of a µm,
measured by the whole pipeline (`calibrate` → `sfm` → `markers` → `dense` →
`evaluate`).

## 1. Questions

1. **Height accuracy:** how far are the reconstructed step heights from the
   certified block lengths, sparse (SfM points) and dense (OpenMVS)?
2. **Depth scale:** is the scale along z the same as the in-plane scale set
   by the target? (Slope of measured vs certified heights.)
3. **Offset:** is there a constant height bias? The synthetic dense test
   showed a +0.30 mm upward bias of the board (README §9, item 3).
4. **Flatness of a flat surface:** does the reconstructed granite plane bow?
   A bowl or dome over 100 mm points at distortion-model errors (k2 was
   poorly determined on the 12 cm paper test, README §7.4).
5. **Repeatability:** the spread over independent repeats, and between the
   two blocks of each length.

## 2. Equipment

| Item | Role | Requirement |
|---|---|---|
| Granite plate 100 × 100 mm, grade 00 | datum plane | DIN 876 grade 00: flatness about 2.3 µm over the plate |
| Ceramic (zirconia) gauge blocks: 2 × 20 mm, 2 × 25 mm (9 × 35 mm section) | known heights | calibration certificate; certified lengths go in the artefact YAML |
| `charuco_gauge_50mm_a` (3 mm acrylic, 83 × 40 mm) | scale and board frame for `markers` | ring spacing measured (shop, lab, or caliper on same-side ring edges) |
| `charuco_large_phantom` (8 mm acrylic) | camera calibration | |
| Canon R6 + RF 35 mm | camera (temporary, for validation) | RAW, IS / IBIS off, focus locked |
| Tripod + ball head | stable shots | |
| Projector (requested) | texture on the block tops and the granite | see 3.3 |
| Sublimating matte scanning spray | diffuse surface for the projected pattern | evaporates without residue in hours |
| Thermometer-hygrometer | log | |
| Lint-free wipes, gloves | handling, wringing | no oil needed with ceramic |

The acrylic pieces are expected before the blocks, so the fallback of the
first draft (paper print for calibration, a block for scale) should not be
needed.

## 3. Setup

### 3.1 Heights available

Four blocks give these levels above the granite:

- singles: 20 and 25 mm (two of each);
- wrung stacks: 20 + 25 = 45 mm, also 40 (20 + 20) and 50 (25 + 25). Clean
  lapped zirconia faces wring without oil; the wringing film adds well
  under 0.1 µm.

The two lengths alone (0, 20, 25) leave the depth scale and the offset
strongly correlated: 5 mm between the two lengths is too short a lever.
The 45 mm stack doubles the range and separates them. Blocks cannot lie on
a side as a lower level: only the measuring length is certified.

### 3.2 Layouts (top view of the granite plate)

**Layout S45 (main):** stack 20 + 25, single 20, single 25. Levels 0, 20, 25
and 45 mm in one capture.

```
 +---------------------------------------------+  granite 100 x 100
 |   [45]     [20]     [25]                    |  blocks standing,
 |   9x35     9x35     9x35                    |  long side along y,
 |   20+25                                     |  about 12 mm apart
 |                                             |
 |  +---------------------------------------+  |
 |  |  charuco_gauge_50mm_a  (83 x 40)      |  |  gauge lying flat
 |  +---------------------------------------+  |
 +---------------------------------------------+
```

**Layout D (optional):** the four blocks as singles, 20, 25, 20, 25. The two
blocks of each length must measure the same: their difference isolates
position-dependent errors (distortion, bowing) from height errors.

- Blocks stand on a measuring face, so the certified length is the height.
  Clean both faces and the granite; no wringing on the granite (it is not
  lapped for it). Dust under a block is the main contact error: a few µm
  if clean.
- The 45 mm stack on a 9 mm face is stable but top-heavy: keep the tripod
  and the cable clear of it. A fall chips zirconia and granite edges.
- Leave at least 5 mm of bare granite around each block, so the datum
  plane is seen next to every step.
- The gauge gives the scale and the board frame; its thickness does not
  matter, because heights are measured from the granite plane, not from
  the gauge.

### 3.3 Surface and texture

The lapped block tops are mirror-like, zirconia is slightly translucent,
and a grade 00 plate is usually black granite: none of the three gives
passive photogrammetry anything reliable to match. The plan:

1. **Sublimating matte spray** (cyclododecane-type scanning spray) on the
   block tops and the granite: a thin white diffuse layer, a few µm,
   similar on the tops and the datum, so it mostly cancels in the height
   difference. It evaporates in a few hours without residue: no cleaning
   of the blocks or the granite. Apply it in the lab.
2. **Projected random pattern** on top of it, for the texture. The
   projector stays fixed relative to the plate during the whole capture, so
   the pattern behaves like printed texture; only the camera moves.
3. Without a projector: **speckle powder** (toner or fine dark powder,
   dusted lightly) on the sprayed surface. Particles are 5–10 µm and land
   on the tops and the datum alike.

Spray alone is not enough: it removes the reflections and the texture with
them.

**Projector requirements** (to request one):

| Property | Requirement | Why |
|---|---|---|
| Native resolution | at least 1920 × 1080 **native** | many small projectors accept a 1080p input but show 854 × 480 or less |
| Pixel shifting (4K "XPR") | none | the image wobbles between sub-frames and blurs the speckle |
| Minimum image size | short side 120–150 mm, in focus at 30–50 cm | covers the plate with margin at about 0.11–0.14 mm per projector pixel; most home projectors cannot focus that close: look at pico or DLP evaluation modules (e.g. TI LightCrafter) |
| Brightness | 100–500 lm is plenty | small area |
| Settings | keystone, digital zoom, image enhancement, eco dimming and sleep **off**; 1:1 pixel mapping from the computer | any rescaling smooths or aliases the pattern |
| Mount | rigid stand or arm, not touching the plate | pattern must not move relative to the object |

**What to project:** one static binary (pure black / white) random speckle
image at the projector's native resolution: dots of 2–3 projector pixels,
about 50 % fill, no regular grid or stripes (repeated patterns cause false
matches). On the object that gives speckles of about 0.25–0.4 mm, i.e. 5–8
camera pixels at 30 cm (52 µm/px): the size dense matching works best
with. Binary pixels also avoid the grey-level dithering of DLP projectors;
expose at 1/30 s or longer (tripod) so each shot integrates several
refresh cycles, and project white only (no colour sequence artefacts). A
small script can generate the image once the projector's resolution is
known.

Projector position: about 15–20° off vertical, so the blocks cast short
shadows (shadowed granite is untextured); the near-vertical camera views
come from the other side. Warm the projector up for 30 min (thermal drift
of the optics moves the pattern). Stability check: two shots from a fixed
tripod position, one before and one after the capture; the pattern must
not move between them.

### 3.4 Camera and focus

- Use the **30 cm focus setting**: GSD about 52 µm/px, field about
  285 × 190 mm (README §7.5). The first draft used 20 cm; at 20 cm the
  depth of field cannot hold the oblique views (below).
- **Depth of field is the binding constraint.** In an oblique view the
  plate itself spans most of the depth: at 45° elevation a 100 mm plate
  covers about 70 mm along the line of sight, more than the 45 mm stack.
  With a blur limit of 4 px (26 µm) at the edges of the depth of field:

  | Focus setting | f/11 | f/16 |
  |---|---|---|
  | 20 cm | about 18 mm | about 27 mm |
  | 30 cm | about 41 mm | about 59 mm |

  So: 30 cm, f/16, focus on the plate centre about 15 mm above the granite;
  views from 45° elevation upward. Diffraction at f/16 is about 3.7 px
  (Airy disc); check sharpness on one test image at f/13 and f/16 before
  the capture.
- **Calibrate in the same session, focus untouched.** The RF 35 mm focuses
  by wire, and the focus position after a power cycle is not guaranteed.
  Calibrate with the large acrylic board at the start, capture the blocks,
  and calibrate again at the end: the two calibrations bound the drift. At
  30 cm the board (264 × 193 mm) is about the size of the field: partial
  views are fine with ChArUco.
- Exposure: ISO 800 or lower, 1/30 s or longer on the tripod (projector);
  RAW.

## 4. Capture protocol

1. Log the temperature and humidity; let blocks and plate settle in the
   room for 30 min after handling (wring the stack before that).
2. Projector on and warmed up; first stability shot.
3. Calibration set (board, same focus), as in README §7.6.
4. Spray the block tops and the granite (thin, even); place the gauge on
   the plate after spraying, so it is not covered.
5. Block set, from the tripod:
   - 2 rings of 12 azimuths (every 30°) at about 45° and 65° elevation,
     plus 4 near-vertical views: about 28 images;
   - every image shows the gauge (at least part of it) and the block tops;
   - no grazing views: the block sides are not measured;
   - avoid the projector's shadow on the scene from the camera or tripod.
6. Second stability shot; second calibration set (same focus).
7. **Repeats:** 3 runs of layout S45. Between runs, re-wring the stack,
   re-place the blocks in a different order and turn the plate by 90°, so
   that position-dependent errors and height-dependent errors separate.
   Optionally one run of layout D.

## 5. Processing (existing commands)

```
metrogram calibrate data/raw/step_DATE_calib_a -t configs/targets/charuco_large_phantom.yaml \
    -d configs/devices/canon_r6_rf35macro.yaml -o runs/calib/step_DATE_a   # and _calib_b
metrogram sfm data/raw/step_DATE_run1 -c runs/calib/step_DATE_a/calibration.yaml -o runs/sfm/step_DATE_run1
metrogram markers runs/sfm/step_DATE_run1 -t configs/targets/charuco_gauge_50mm_a.yaml \
    -o runs/markers/step_DATE_run1
metrogram dense runs/markers/step_DATE_run1 -o runs/dense/step_DATE_run1
```

`markers` writes `sparse_metric/` in the gauge's board frame (metres);
`dense` works from it. Both the sparse and the dense clouds go to
`evaluate`:

```
metrogram evaluate step-height runs/dense/step_DATE_run1 \
    -a configs/artefacts/steps_zirconia_set1.yaml -l S45 --temperature-c 21.5
metrogram evaluate step-height runs/markers/step_DATE_run1 \
    -a configs/artefacts/steps_zirconia_set1.yaml -l S45 --temperature-c 21.5
```

## 6. Analysis (`evaluate step-height`)

On a point cloud in the board frame (sparse or dense):

1. **Datum plane:** the datum level is the z level with the most support
   at the datum and at every expected top height (both z directions: the
   ChArUco z axis points into the board, so the tops have negative z).
   Points of the granite top, outside the block footprints, are fitted by
   RANSAC, then least squares with MAD clipping.
   Report the residual RMS and peak-to-valley, and fit a quadratic surface
   to the residuals: its sag over 100 mm is the bowl / dome.
2. **Block tops:** highest level first, points within a window of each
   expected height (a third of the smallest gap between levels: ±1.7 mm
   here), split into connected clusters in xy; each cluster matched to an
   item of the layout by its approximate position (`xy_m`, 7), else by
   increasing x. A found top masks its footprint for the lower levels (the
   block sides). Drop a border of 0.1 × the block width (0.9 mm: chamfers,
   mixed pixels). Fit a plane.
3. **Height** of each item: mean signed distance of its top points to the
   datum plane. Also the tilt between the two normals and the flatness RMS
   of the top. Top-to-top differences (25 − 20, 45 − 25) as a check that
   does not use the datum.
4. **Regression** of measured heights h on certified lengths L, with the
   datum as the level 0: h = a · L + b. Report a − 1 (depth-scale error,
   ppm), b (offset, µm), the residuals (non-linearity), and each item's
   h − L. With layout D only (levels 0, 20, 25), report h − L and fix a = 1:
   a and b are not separable there.
5. **Uncertainty of the reference:** block lengths (certificate values,
   about ±0.1 µm; stack: sum plus wringing film, under 0.1 µm), contact and
   dust (±2–5 µm), granite flatness (grade 00, ±1–2 µm locally), texture
   layer (spray, ±3–5 µm), temperature (zirconia 10 ppm/K: under 1 µm for
   2 K on 45 mm). Total about ±7 µm, well under the expected errors (0.5 px
   at 30 cm is 26 µm).
6. **Report** (`step_height_report.json`): per item h, L, h − L, spread,
   tilt, top flatness, point count, centre; level-to-level steps; datum
   RMS, PV and sag (bowl / dome) and its z at the board origin (about minus
   the gauge thickness: a sanity check); a, b, their standard errors and
   correlation; temperature. Plus `step_height.png` (h − L vs L with the
   fit, datum residual map in cell means) and `step_height_points.ply`
   (datum blue, tops coloured). Combining runs is left to a later step.

Hypotheses to test, not claims: sparse heights within about 30 µm (0.6 px
at 52 µm/px) and dense within about 75 µm, no significant depth-scale error
(a − 1 under 0.1 %, i.e. 45 µm on the stack: just resolvable), datum sag
under 30 µm.

## 7. Artefact config

`configs/artefacts/steps_zirconia_set1.yaml` (nominal lengths until the
certificate arrives). A config kind of its own, strict like the others. The
certified blocks are permanent; the layouts describe what stands on the
plate in a run (`evaluate step-height --layout S45`). In short:

```yaml
kind: artefact
type: step_height
name: steps_zirconia_set1
datum: {type: plane, size_m: [0.100, 0.100], flatness_m: 2.3e-6}
thermal_expansion_per_K: 1.0e-5
lengths_certified: false   # true once length_m holds the certificate values
blocks:            # certified length, measuring face, uncertainty
  - {id: 20a, length_m: 0.020, section_m: [0.009, 0.035], u_m: 1.0e-7}
  - ...
layouts:           # stack: block ids, bottom first; xy_m: approximate centre in
                   # the gauge's board frame (ChArUco: y DOWN), optional
  S45:
    - {stack: [25a, 20a], xy_m: [0.015, -0.035]}
    - {stack: [20b],      xy_m: [0.036, -0.035]}
    - {stack: [25b],      xy_m: [0.057, -0.035]}
  D:
    - {stack: [20a]}
    - ...
```

The positions only help match tops to items. Without them, equal heights
(layout D) are matched by increasing x, so list the items left to right;
with them, a rough ruler reading is enough (a top found farther than the
block length from its `xy_m` raises a warning).

## 8. A vernier caliper as an artefact (secondary)

Opening the jaws by a known amount and measuring the opening in the
reconstruction works, with limits:

- **Its own accuracy is about what we want to measure.** A vernier caliper
  reads to 0.02 or 0.05 mm, with a maximum permissible error of about
  ±0.02–0.05 mm (ISO 13385-1). Photogrammetric errors expected at 30 cm
  are 30–75 µm. It can catch gross errors (a wrong scale, a sign error),
  not validate at the 10 µm level. Setting the jaws on a gauge block and
  locking them makes the opening as good as the block, but then the block
  itself is the better artefact.
- **Do not measure the gap between the jaws.** The inner jaw faces are
  narrow, polished and seen only from views looking into the gap; and an
  inner distance between two edges is biased twice by edge localisation
  (the same problem as the print spread on the boards: use same-side
  features, never inner or outer extents).
- **Measure a displacement instead.** Stick a small target (a ring or
  ArUco sticker, or a sprayed speckle patch) on the fixed jaw and one on
  the slider. Capture at two openings: the change of the distance between
  the two target centres equals the change of the reading, free of edge
  bias. This needs two captures or one capture per opening.
- It is an **in-plane** length lying flat, which the ChArUco gauges already
  test better; it says nothing about depth unless it stands upright, which
  is unstable.

Better uses of the caliper here: measuring the ring spacing of the acrylic
gauges (same-side ring edges, e.g. the left edge of each outer ring),
checking it on the gauge blocks first, and locating the blocks on the
plate for the layout YAML.

## 9. Later

- Short blocks (e.g. 2, 5, 10 mm) would add levels near 0: a direct
  offset check and the step sizes of phantom features, all inside the
  depth of field at 20 cm too.
- Same experiment with the stereo endoscope at 40–120 mm (the plate is
  larger than its field: blocks in the centre, gauge partly visible).
- Spheres (precision ceramic balls) for the sphere tests of VDI/VDE 2634.
- Repeat at the hospital only if the conditions there (light, temperature)
  need checking: the measurement itself belongs in the lab.

## 10. Open points

- Certificate values of the four blocks (deviation from nominal, per
  block): enter them in the artefact YAML and set `lengths_certified: true`
  (reports say NOMINAL until then).
- Projector: request one to the specs in 3.3; until then, speckle powder.
- Granite colour (black assumed) and finish.
