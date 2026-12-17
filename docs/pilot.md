# Visual pilot

The [pilot configuration](../experiments/pilot.yaml) samples one to four curves per panel
and one to three events per curve. It includes rotated images and figures with multiple
panels. The direct experiment uses this pilot. Run generation from
`dsc-read-bench/` with an empty output directory.

```sh
python -B -X utf8 -m dscgen generate ../experiments/pilot.yaml 1000 90000000 ../data/pilot --workers 6
```

From the project root, check the existing files and build the review page.

```sh
python -B -X utf8 -m cnn_reader.pilot data/pilot --expected 1000
```

Open `data/pilot/review.html` next to the image folders. The two identical markers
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

## Direct pilot with abstention

Generate the paired version in a fresh directory from `dsc-read-bench/`. Use the same
configuration and seeds as the pilot, with `y-numbers` hiding the vertical tick labels.
The renderer can change the layout when the numbers disappear.

```sh
python -B -X utf8 -c "from dscgen import load, generate; generate(load('../experiments/pilot.yaml').set('y-numbers', on=True), 1000, 90000000, '../data/pilot_no_y', workers=6)"
```

Run from the project root with CUDA. Use a new run name for each fit.

```sh
python -B -X utf8 -m cnn_reader.direct_train --data pilot --paired pilot_no_y --train 800 --val 100 --test 100 --epochs 8 --batch 12 --seed 0 --name direct_pilot
python -B -X utf8 -m cnn_reader.direct_predict runs/direct_pilot/best.pt data/pilot/90000/90000998.png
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

`runs/direct_pilot/` holds the configuration, log, weights,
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
