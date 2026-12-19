# Single-scale training

Each split is a separate `dscgen` output directory under `data/`. The [single-scale trainer](../src/cnn_reader/train_events.py) uses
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
or different rates per curve use the [geometry reader](geometry.md).

## Single-scale model and evaluation

The network receives three channels of ink (`1 − RGB / 255`) at 384 × 640 pixels. A 96 × 160
map predicts event scores, anchor positions, two boundary offsets in x and y, area, shape,
vertical direction and an eight-value tag. Each cell that passes the score cutoff
identifies a peak or glass transition midpoint. Average-linkage clustering groups events on the same plot at a
squared tag distance of 1.

Each boundary position is the center of the anchor cell plus 0.1 times its predicted
offset in image fractions. The two outputs have no assigned recording direction. For each
event the loss compares both assignments of the complete points. Each assignment costs
the mean Smooth L1 over the four coordinates, with x errors scaled by 110 and y errors
by 100. The smaller cost is averaged over all present events, including Tg, and enters
the total loss once.

The model predicts the positions of the first and last labeled ticks. [The conversion code](../src/cnn_reader/common.py)
takes their values, units, mass and exothermic direction from the labels. Temperatures use the
linear scale between ticks. Enthalpy in J/g is the predicted fractional area times both axis
spans, divided by the heating rate in K/s and the mass in mg for mW, or by the rate alone for W/g.

[Training and evaluation](../src/cnn_reader/train_events.py) use CUDA. The first 2,000 labeled plots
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
python -X utf8 -m cnn_reader.train_events train map --help
python -X utf8 -m cnn_reader.train_events evaluate --help
```

Datasets, logs and checkpoints under `data/` and `runs/` are local and
ignored by Git.
