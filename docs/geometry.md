# Geometry and ideal calibration

[The label processor](../src/cnn_reader/geometry.py) streams `plots.jsonl` and `labels.csv` in
seed order, including plots with no events. It checks identifiers, transformed corners,
physical values, points and flags between the two files. Peak or glass transition
midpoint (Tg) is the anchor. Use the label audit to check the inverse transform without
running a network. For datasets generated before area labels, add `--allow-missing-area`.
This masks area supervision. A partial set of area fields is an error.

```sh
python -B -X utf8 -m cnn_reader.geometry_reader data/geometry_mix/test/0000000
```

From the project root, a batch keeps three parts separate.

```python
from cnn_reader.geometry_reader import batches, calibrate
from cnn_reader.models import PointNet, find_points, point_loss, to_numpy_readings

inputs, targets, plots = next(batches("data/geometry_mix/test/0000000", batch_size=4))
model = PointNet()
output = model(inputs)
loss, terms = point_loss(output, targets)
predictions = to_numpy_readings(find_points(output))
values = calibrate(plots, predictions)
```

* `inputs` holds only the 384 × 640 RGB ink tensor. Coordinates in `targets` are
  `x / img_W` and `1 − y / img_H`. Visible peak and Tg anchors contribute to the map.
  A pair contributes only for a visible center and two visible endpoints.
  Empty slots are masked.
  Branches of a curve share its group within a panel. A batch needs no shared ticks.
* `area_frac` is the generator's integral for the entire isolated peak, transformed
  to final pixels squared and divided by image width times height. The generator also
  exports `area_px2` and `area_axes_frac`. Cropping can make a fraction exceed 1.
  A positive fraction with a complete visible peak triplet trains the log₁₀ area.
  Zero, missing and Tg areas have no log target.
* `plots` holds both physical answers and separate ideal calibration per line.
  `calibrate` matches detections one-to-one within the evaluation tolerance on both axes,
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

## Visibility

Each event retains its coordinates and physical truth. For the anchor (peak or Tg),
start and end, `known`, `inside_image`, `covered`, `occluded` and `hidden` have
three columns in that order. The [generator](../dsc-read-bench/dscgen/README.md#point-visibility)
uses bounding boxes for `covered` and later opaque paint at the point for
`occluded`. Translucent backgrounds pass this test. Opaque text on top can
still hide the point. The broader `hidden` mask also covers breaks, points outside
the recording, axes or frame, unavailable paint measurements and uniform images.
Visibility at a coordinate cannot guarantee enough contrast after resizing or
compression, or visibility of the surrounding profile or tangent.

An in-frame hidden center has `ignored=1` and `present=0`. It contributes to
no event loss. If only a boundary is hidden, the center stays active and both
`boundary_valid` and `area_valid` are zero. The audit counts these exclusions
separately. For legacy data without visibility fields, `visibility_known` is false
and the original in-frame rules apply. The loader rejects partial visibility labels.

## Sampling and storage

The [plan](../experiments/geometry_mix.yaml) uses disjoint seed ranges beginning at
100000000, 110000000 and 120000000. For each seed, NumPy's default generator
(PCG64) is initialized with `[seed, sampler_seed]`. It draws an inclusive uniform
count from 0 to 24 and a uniform subset of that size without replacement.
The two additional mandatory mutators request 1–15 curves per panel and
0–8 events per branch. The generator restricts counts to feasible widths.
Multi-panel and return plots can contain more curves or events in total.
A selected mutator can have no visible effect on a particular scene.

A split consists of the first requested number of successful plots in seed order.
Each `PlotFailed` consumes a seed and is logged with its selected keys and reason in
`failed.jsonl`. Other failures stop generation. Layout warnings, empty plots
and occluded events remain in the data. Conditioning on successful rendering
can change the distribution. Compare attempted and accepted counts in the audit.

Each complete shard contains 100 plots, except possibly the last. It holds
`plots.jsonl`, `labels.csv`, geometric targets with event offsets, compressed
640 × 384 RGB bytes and checksums. Only the test set retains original images.
Original filenames in train and validation metadata identify in-memory renders.
The audit checks per-split fingerprints, counts and mutator draws, unique seeds,
original and resized image hashes across splits, test pixels and physical conversions.
Keep the actual shards and manifests for resuming a fit. The SHA-256 checks
cover archive bytes, including ZIP metadata.

The [replay command](../src/cnn_reader/relabel.py) takes the original successful
seeds in order, copies failed attempts and checks the selected mutators, original
image digest, exact network RGB bytes and existing CSV values before publishing
each shard. Source split hashes, versions and the replay code digest are kept in
`dataset.json`. The output keeps its own copies of the input archives and test images.

## Training

The input is `1 − RGB / 255`. The default map is 160 × 96. With `--map-scale 2`,
the final convolution learns four outputs per channel and cell. Pixel shuffle
rearranges these into a 320 × 192 map with the same encoder and input resolution.
Both heads score local maxima in a 3 × 3 neighborhood in their own grids.
Multiple anchors in one cell share one prediction. The audit
counts excess anchors separately from cells with adjacent occupied neighbors.
The heat target is the maximum of Gaussian responses with a width of one native
cell. A focal loss supervises this map. Within one cell of a hidden anchor on the
default map or two cells on the dense map (square neighborhoods), background
loss is zero. Visible positives take priority. Other losses read the target anchor
cells. This exclusion provides no explicit abstention output at inference.

- Anchor coordinates use Smooth L1 with scales 110 horizontally and 100 vertically.
  Each predicted boundary is the cell center plus 0.1 times its predicted offset.
  Compute the mean Smooth L1 of all four scaled boundary coordinates in each
  assignment. Take the smaller cost per event, then average across valid pairs.
  The pair is one term of weight 1.
- Positive peak areas use Smooth L1 on log₁₀ fractions at scale 25. Binary cross
  entropy supervises peak versus step, peak direction and pairwise curve tags.
  The loss sums map, horizontal and vertical anchor position, pair, area, shape
  and tag terms. No tick or physical-value targets enter the fit.
- For each epoch, shuffle training plots using PyTorch and keep validation order
  fixed. AdamW uses weight decay 0.0001, maximum gradient norm 20 and OneCycleLR
  with a 10% rising phase. CUDA uses float16 autocast for the forward pass.
  The epoch loss is the mean of batch losses weighted by image count. Task
  masks differ between batches, so batch size and order matter.
- `config.json` records versions, hyperparameters and input fingerprints.
  `last.pt` saves the optimizer, scheduler, scaler, random states, history and
  best weights. The learning rate schedule advances only on optimizer updates.
  With the checkpoint present, the report checks the actual update count against
  all saved AdamW steps. CUDA execution can differ between runs even with the same seed.

## Evaluation

Select the lowest validation loss, keeping the earliest tie. At that epoch use
the lowest threshold maximizing validation center F1 on 0.05, 0.10, …, 0.95.
Score the test partition once. Match the maximum number of valid one-to-one
anchor pairs per image, then minimize their summed maximum coordinate errors
in evaluation cells. Geometry, temperature and heat metrics use this same assignment.
Both heads use a common tolerance of 1/160 in X and 1/96 in Y, or ±4 input pixels
on each axis. After matching visible events, exclude all remaining detections
within that tolerance of any ignored anchor. Report their count separately.
Threshold selection uses the same rule. A second evaluation halves the tolerance
on both axes and repeats matching at the fixed threshold (±2 input pixels).

Precision and recall pool detection counts across plots. F1 is twice the number
matched divided by the total numbers predicted and present, or zero when both
are empty. Missing predictions fail each applicable pass criterion. For boundary
accuracy both endpoints must fall within the evaluation tolerance on each axis under one
permutation. The baseline uses the predicted center twice. Temperature accuracy
allows 2 K absolute error. Enthalpy accuracy allows 10% relative error and uses
the training median positive area fraction as a baseline on the same detections.
A peak classified as a step has no predicted enthalpy. Mean absolute temperature
error and median absolute percentage enthalpy error use matched numerical answers.

The report groups eligible pairs by the reference shape (peak or glass transition).
Each pair is counted once as a missed center, a matched center with at least one
boundary outside tolerance, or a successful pair. The conditional success rate
excludes missed centers. Select a match under the image to inspect the maximum
coordinate error in input pixels for the better assignment. The score uses full
coordinates before rounding for display.

Average-linkage clustering of eight-value tags with squared distance cutoff 1
groups detections. Curve counts refer to curves with eligible anchors. Exact
grouping requires no missed or extra anchors and agreement on every pair's
membership. Pairwise agreement alone uses matched anchors.

The report resamples complete test plots, including their dependent events,
2,000 times with replacement (NumPy PCG64, seed 0). The 2.5th and 97.5th
percentiles give marginal intervals conditional on the fitted model and synthetic
distribution. Undefined ratios omit zero-denominator replicates. The subgroup
tables are descriptive, with no hypothesis tests or multiplicity adjustments.
For comparisons, verify the original predictions against their source metrics
and rescore them at their stored threshold on the relabelled plots. Hold
training hyperparameters and splits fixed. Compare masked versus original
training at 160 × 96, then the two masked heads. Paired differences reuse the
same sampled seeds for both models and subtract pooled rates within each draw.
The intervals exclude run-to-run training variability.
The number of simultaneous mutations and rendering failures can differ between
groups. Results do not estimate transfer to real plots.
