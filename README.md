# Reading DSC plots with PointNet

[PointNet](cnn_reader/models.py) locates thermal events on a DSC plot. The
[geometry reader](cnn_reader/geometry_reader.py) uses two interchangeable boundary
points per event and a peak area in image fractions. The [direct experiment](cnn_reader/direct.py)
predicts temperatures and enthalpy from the image, with an option to decline enthalpy.
The [dsc-read-bench submodule](https://github.com/akabynda/dsc-read-bench) provides the
[generator](dsc-read-bench/dscgen/README.md) and [mutator settings](dsc-read-bench/protocol/mutators).

## Setup and offline checks

Use Python 3.14 in an activated virtual environment. Run these commands from the project root.

```sh
git -c core.autocrlf=false submodule update --init --recursive
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu130
python -B -X utf8 -m pytest -q -p no:cacheprovider
```

Pytest discovers the reader tests in `cnn_reader/`. They use hand-written labels and the
benchmark's committed examples. Some scripts in the submodule call external APIs on import.

To inspect the generator configuration without drawing a plot, run this from `dsc-read-bench/`.

```sh
python -B -X utf8 -m dscgen check --sample 0
```

The default protocol has all mutators switched off.

## Visual pilot

The [pilot configuration](cnn_reader/pilot.yaml) samples one to four curves per panel
and one to three events per curve. It includes rotated images and figures with multiple
panels. The direct experiment uses this pilot. Run generation from
`dsc-read-bench/` with an empty output directory.

```sh
python -B -X utf8 -m dscgen generate ../cnn_reader/pilot.yaml 1000 90000000 ../cnn_reader/data/pilot --workers 6
```

From the project root, check the existing files and build the review page.

```sh
python -B -X utf8 cnn_reader/pilot.py cnn_reader/data/pilot --expected 1000
```

Open `cnn_reader/data/pilot/review.html` next to the image folders. The two identical markers
for an event show its extrapolated boundaries. Select either marker or the event in the list
to highlight the pair. Peak and Tg anchors can be shown separately. Filters include layout
warnings, covered boundaries, points outside the axes and anchors sharing a 96 × 160 map cell.
Each review decision applies to the whole image. The browser stores these decisions by
seed when local storage is available. Export decisions as CSV to keep a copy. No filter
edits the dataset.

`points.csv` contains one row per event. The `a_*` and `b_*` columns hold two interchangeable
points from the generator's `start_*` and `end_*` fields. Both points belong to the same event,
including on glass transitions. The unprefixed coordinates locate the peak or Tg anchor.
Pixel coordinates start at the top left of the final image. The fractional y coordinate
counts from the bottom. CSV identifiers for panels and curves start at zero, while the
viewer numbers both from one. The script checks
the image hashes, event identifiers and physical values against `plots.jsonl`. It also
reprojects the events from the transformed corners of each panel, with a numerical tolerance
of 10⁻⁶ pixel. `inspection.json` reports the checks and counts. A point on the noise-free
curve can differ from the most extreme noisy pixel.

## Geometry and ideal calibration

[The label processor](cnn_reader/geometry.py) streams `plots.jsonl` and `labels.csv` in
seed order, including plots with no events. It checks identifiers, transformed corners,
physical values, points and flags between the two files. Peak or glass transition
midpoint (Tg) is the anchor. Use the label audit to check the inverse transform without
running a network. For datasets generated before area labels, add `--allow-missing-area`.
This masks area supervision. A partial set of area fields is an error.

```sh
python -B -X utf8 cnn_reader/geometry_reader.py cnn_reader/data/pilot_no_y
```

In Python from `cnn_reader/`, a batch keeps three parts separate.

```python
from geometry_reader import batches, calibrate
from models import PointNet, find_points, point_loss, to_numpy_readings

inputs, targets, plots = next(batches("data/pilot_no_y", batch_size=4))
model = PointNet()
output = model(inputs)
loss, terms = point_loss(output, targets)
predictions = to_numpy_readings(find_points(output))
values = calibrate(plots, predictions)
```

* `inputs` holds only the 384 × 640 RGB ink tensor. Coordinates in `targets` are
  `x / img_W` and `1 − y / img_H`. The peak and Tg anchors in the image contribute
  to the map. A pair contributes only when both points are known and in the image.
  Covered points retain their flags and are included. Empty slots are masked.
  Branches of a curve share its group within a panel. A batch needs no shared ticks.
* `area_frac` is the generator's integral for the entire isolated peak, transformed
  to final pixels squared and divided by image width times height. The generator also
  exports `area_px2` and `area_axes_frac`. Cropping can make a fraction exceed 1.
  Positive fractions train the log₁₀ area. Zero, missing and Tg areas have no log target.
* `plots` holds both physical answers and separate ideal calibration per line.
  `calibrate` matches detections one-to-one within one map cell on both axes,
  using only anchor positions. Each matched detection gets its line's calibration.
  Unmatched detections return `None`. This evaluates geometric predictions under
  ideal axis reading and line association, including on plots with hidden numbers.
  It does not measure optical reading of the axes.

The inverse affine transform of each panel maps an anchor or either boundary to
temperature in °C, including on rotated, inverted or stretched plots. For enthalpy,
divide the predicted image fraction by the absolute determinant of the panel's two
normalized edge vectors. Multiply by the absolute product of the axis spans, then
divide by the vertical conversion factor, the scan rate in K/s and, for mW, the
sample mass in mg. The result is J/g. The audit checks temperatures to 10⁻⁷ K
and enthalpies to 10⁻⁸ times the larger of 1 J/g and the reference magnitude.

## Direct pilot with abstention

Generate the paired version in a fresh directory from `dsc-read-bench/`. Use the same
configuration and seeds as the pilot, with `y-numbers` hiding the vertical tick labels.
The renderer can change the layout when the numbers disappear.

```sh
python -B -X utf8 -c "from dscgen import load, generate; generate(load('../cnn_reader/pilot.yaml').set('y-numbers', on=True), 1000, 90000000, '../cnn_reader/data/pilot_no_y', workers=6)"
```

Run from the project root with CUDA. Use a new run name for each fit.

```sh
python -B -X utf8 cnn_reader/direct_train.py --data pilot --paired pilot_no_y --train 800 --val 100 --test 100 --epochs 8 --batch 12 --seed 0 --name direct_pilot
python -B -X utf8 cnn_reader/direct_predict.py cnn_reader/runs/direct_pilot/best.pt cnn_reader/data/pilot/90000/90000998.png
```

The trainer splits the original images in seed order, then joins copies to the
same partition by seed. It verifies image hashes, event types and temperatures.
Each pair is dependent. The 100 test seeds are held out from fitting and selection.
This pilot assumes a labeled temperature axis, documented units and a title with
scan rate. All anchors must be in frame.

For peaks, the training label for an available ΔH requires vertical tick numbers,
a labeled unit and a scan rate. W/g and mW/mg are mass-normalized. For mW, the
title must give the mass. Multiple different masses require a legend with a unique
curve label and a style identifying a single mass by color, dash or markers.
Line width alone is ignored after resizing. This rule approximates readability.
Glass transitions have no ΔH. The network sees only the raster. A separate logit
learns availability on peaks. Missing ΔH contributes no regression loss.
At inference a predicted peak needs an availability probability of at least 0.5
to report ΔH. Other readings use JSON `null` for `dH_J_g`.

The training mean and standard deviation of center temperatures standardize all
three temperatures in °C. Only available training peaks determine the mean and
standard deviation of ln(ΔH). The model uses Smooth L1 for these regressions,
choosing the cheaper assignment of the two boundary temperatures per event.
It uses focal loss for the map, cross entropy for type and binary cross entropy
for availability. Validation loss is the image-count-weighted mean of batch
losses, with zero heat loss in batches without measurable peaks. It depends on
the fixed batch size and order (originals first, then copies). Its minimum selects
the checkpoint. The detection threshold maximizes validation F1 on 0.05 to 0.95
in steps of 0.05 at that epoch.

`runs/direct_pilot/` under `cnn_reader/` holds the configuration, log, weights,
`test.json` and per-image `predictions.jsonl`. Test results are descriptive.
One-to-one matching uses the same one-cell anchor rule as the geometry reader.
Pass counts include misses in their denominators. Temperature tolerance is 2 K
per value in either boundary order, and ΔH tolerance is 10%. The median baseline
uses the training medians at the model's own detections and abstains on the same
events. Errors in degrees and percent use matched answers only. `visible` and
`hidden` refer to ΔH availability under the pilot rule. Refusal rates use matched
peaks classified as peaks. Misclassifications as Tg are reported separately.
`dH_reported` counts every numeric enthalpy in the output, including false detections.
`plots_with_dH` counts affected images. `dH_outside_matched_peaks` counts numbers on
unmatched detections and on glass transitions classified as peaks.

## Single-scale training

Each split is a separate `dscgen` output directory under `cnn_reader/data/`. The [single-scale trainer](cnn_reader/train_events.py) uses
`events_train/` for fitting and `events_val/` for validation. Each row of `labels.csv` describes
one event. Image paths are relative to the split directory. Rows for a seed must be contiguous.
The loader counts plots with event rows in file order. Failed seeds leave gaps, and plots with
no events appear only in `plots.jsonl`. Check the written and failed counts in `run.json`.

Training reads final image coordinates from `labels.csv`. The peak or glass transition
midpoint (Tg) is the anchor for one event. Each anchor has two boundaries. On a peak
these come from extrapolation at both edges. On a step they are the intersections of the
tangent with the two baseline levels. The loader requires finite coordinates for the
anchor and both boundaries, including covered points. It divides x by `img_W` and uses
`1 − y / img_H` for height. Padding to the largest event count in a split is masked in
the loss. Two anchors in the same map cell share a single prediction.

This trainer assumes one shared set of axes, heating at 10 K/min, °C with mW or K with W/g,
regular ticks and the original axes geometry. The decoder uses one mass per plot for mW.
The generator can assign different masses to different curves, so the loader rejects
those mW plots. W/g is already normalized by mass. The trainer reads the generator's
image area when present. For older single-scale data it derives the target from ΔH.
Tick supervision uses the original axes box. For transformed figures, multiple panels
or different rates per curve use the geometry reader above.

### Single-scale model and evaluation

The network receives three channels of ink (`1 − RGB / 255`) at 384 × 640 pixels. A 96 × 160
map predicts event scores, anchor positions, two boundary offsets in x and y, area, shape,
vertical direction and an eight-value tag. Local score maxima identify peaks and glass
transition midpoints. Average-linkage clustering groups events on the same plot at a
squared tag distance of 1.

Each boundary position is the center of the anchor cell plus 0.1 times its predicted
offset in image fractions. The two outputs have no assigned recording direction. For each
event the loss compares both assignments of the complete points. Each assignment costs
the mean Smooth L1 over the four coordinates, with x errors scaled by 110 and y errors
by 100. The smaller cost is averaged over all present events, including Tg, and enters
the total loss once.

The model predicts the positions of the first and last labeled ticks. [The conversion code](cnn_reader/common.py)
takes their values, units, mass and exothermic direction from the labels. Temperatures use the
linear scale between ticks. Enthalpy in J/g is the predicted fractional area times both axis
spans, divided by the heating rate in K/s and the mass in mg for mW, or by the rate alone for W/g.

[Training and evaluation](cnn_reader/train_events.py) use CUDA. The first 2,000 labeled plots
of `events_val` select the epoch and score threshold. Selection needs both peaks and glass
transitions to define all seven rates. The rest of the split forms the holdout. Predictions
are matched to true events within each plot. For each candidate match, boundary error is
the smaller of the two maximum absolute coordinate errors in map cells. The matching
cost adds this error to the anchor temperature error in units of 2 K, the relative enthalpy
error in units of 10% for two peaks, and a 1,000 penalty for a peak/step mismatch.
Invalid ticks fail the affected physical checks. Their matching penalty preserves the
image-space error so geometrically correct pairs can still match.

`boundary_pass` counts an event if a single assignment puts both boundaries within
one cell on both axes (1/160 of image width and 1/96 of height). Missing answers fail.
Peak and Tg temperature tolerance is 2 K, and enthalpy tolerance is 10%. The epoch score
averages count, grouping, type, boundary, peak, enthalpy and Tg pass rates. Grouping
requires the correct event count and agreement on which event pairs share a curve.
In the evaluation CSV, `boundary_%` measures localization of boundary pairs and
`pairs_%` measures grouping of events by curve.

Inspect the commands from the project root without starting a run.

```sh
python -X utf8 cnn_reader/train_events.py train map --help
python -X utf8 cnn_reader/train_events.py evaluate --help
```

Datasets, logs and checkpoints under `cnn_reader/data/` and `cnn_reader/runs/` are local and
ignored by Git.
