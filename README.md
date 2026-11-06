# Reading DSC plots from images with trained models

Readers take a PNG of a DSC plot and return the values of [dsc-read-bench](https://github.com/ahbi8358/dsc-read-bench) (submodule `dsc-read-bench/`): event type, direction, onset, peak and ΔH, or the glass transition midpoint.

## Data

`cnn_reader/gen_data.py` draws curves with the benchmark's unchanged `generator.make_curve` and `render.draw`. Knob levels are drawn at random per seed.

| Split | Seeds | Plots | Use |
|---|---|---|---|
| train | 1,000,000 and up | 100,000 | fitting |
| val | 2,000,000 and up | 10,000 | all choices of model and settings |
| synth | 3,000,000 and up | 10,000 | final pass rates per knob level |
| stress | 4,000,000 and up | 1,000 per scenario | plots outside the training distribution |
| benchmark test | 1001-1108 | 108 | final comparison; never used for fitting or choices |

`cnn_reader/check_render.py` compares re-rendered dev curves with the benchmark's PNGs pixel by pixel.

### Several curves on one plot

`cnn_reader/gen_multi.py` draws 1 to 3 curves on one pair of axes, with the benchmark's `make_curve` and the look of `render.draw`. Each curve has one event. `labels.csv` has one row per curve.

| Split | Seeds | Plots | Use |
|---|---|---|---|
| multi_train | 5,000,000 and up | 30,000 | fitting |
| multi_val | 6,000,000 and up | 10,000 | the first 2,000 pick the epoch; the other 8,000 are the holdout |

Knobs, drawn at random per plot:

- number of curves: 1, 2 or 3;
- layout: `overlaid` (curves stay around one level and can cross), `shifted` (steps of 0.4 of the widest curve's range, curves can still cross), `stacked` (steps of 1.05, curves do not touch);
- colors: `distinct` (from a palette of 7), `close` (slight shifts in hue, saturation and value around one color), `same`;
- legend: none, or in a corner, with names that say nothing about the curve.

Noise, baseline and event are drawn per curve. All curves share a 100 K window, with events within 30 K of its middle. Mass, units and plot convention are shared. An event lower than 1/5 of the highest of its plot is scaled up to 1/5, together with its baseline and noise. The truth is built by the generator's own constructions on the scaled curve. The shifts are constants, so they do not change temperatures or areas.

### Several events on one curve

`cnn_reader/gen_events.py` draws 1 to 3 curves on one pair of axes, with 1 to 3 events on each curve. `labels.csv` has one row per event, with `curve`, `event_number` (from left to right along the curve) and `n_events`. It reuses the knobs of the multi-curve plots: number of curves, layout, colors and legend.

| Split | Seeds | Plots | Use |
|---|---|---|---|
| events_train | 7,000,000 and up | 30,000 | fitting |
| events_val | 8,000,000 and up | 10,000 | the first 2,000 pick the epoch and compare the readers; the other 8,000 are the holdout |

A curve is the sum of its events on one baseline, built with the functions of the benchmark's `generator.py`:

- Event types are drawn independently, in any order along the curve. The settings of each event come from `draw_params`.
- Events of one curve do not overlap. An event reaches as far as it differs by 2 % of its height from its level before or after. The events of a curve fit side by side in the 100 K window with a margin of 5 K at each edge. Their settings are drawn again if they do not fit, and the room left is split between the gaps at random. Events of different curves can overlap.
- After a step the level of the curve stays shifted, and later events stand on the new level.
- Baseline and noise are those of the curve's highest event, so a lower event of the curve has more noise relative to its height.
- An event lower than 1/5 of the highest of its plot is scaled up to 1/5, with its own baseline and noise settings.
- The truth of each event is built by the generator's constructions on that event alone.
- `event_y` is the height on the plot, in the plot's units and sign, of the peak top or the Tg, on the curve without noise and after the vertical shift of its layout.

## What is found and what is read

The reader finds on the picture: `onset_x`, `peak_x`, `tg_x` (`*_frac` in the code) and `area` (`area_frac`) as fractions of the axes box, `shape` (`is_step`), `goes_up` (`visual_up`), and the positions of the first and last labeled ticks `f_a`, `f_b` on x and `g_a`, `g_b` on y, as fractions of the box, y counted from the bottom.

A VLM reads what is written: tick values `x_a`, `x_b`, `y_a`, `y_b`, axis multiplier `M`, units, exo word, sample mass, heating rate. These readings are not produced by a VLM here: `common.add_oracle` takes them from the axes the plot was drawn with, so they carry no reading errors. No plot of the val split has an offset text, so `M` = 1 throughout; `add_oracle` stops on a plot that has one.

Formulas, in `common.values`:

- xspan = (x_b - x_a) / (f_b - f_a); xlim0 = x_a - f_a xspan; yspan = M (y_b - y_a) / (g_b - g_a).
- T = xlim0 + frac xspan - K0, with K0 = 273.15 on a K axis and 0 on a °C axis.
- ΔH = area xspan yspan / (rate m), with rate in K/s, and m the mass in mg on a mW axis and 1 on a W/g axis.
- Type: glass transition if `shape` is a step; crystallization if `goes_up` = (exo is up); melting otherwise. Direction: exo for crystallization, otherwise endo.
- Ticks found in the wrong order give NaN, which counts as a miss.

## Readers

Input to all readers is ink = 1 - min(R, G, B). `common.find_axes` locates the axes box from the spine lines; a plot without top and right spines is unreadable for readers that use it.

- `direct`: one CNN on the whole picture (384 x 640), no axes box and no mask. Encoder and decoder to 1/4 resolution, attention across rows and across columns, then soft-argmax along x (`onset_x`, `peak_x`, `tg_x`, `f_a`, `f_b`) and along y (`g_a`, `g_b`); `area`, `shape` and `goes_up` from the pooled profiles. All its fractions refer to the whole picture (`common.in_image`).
- `SetNet` (`cnn_reader/train_multi.py`): `direct` for several curves. The input is RGB, as ink per channel. The net has 3 slots, and each gives one curve's event position (the peak top or Tg), onset, `area`, `shape`, `goes_up`, and a flag for whether the slot holds a curve, so the net counts the curves itself. The ticks are given once. Slots have no set order: in training each plot's slots are matched to its true curves at the least total loss (`scipy.optimize.linear_sum_assignment`), and slots left over only learn to switch their flag off. In scoring, a plot's answers are matched to its true curves at the least total error in pass marks; a curve with no answer is a miss. This scoring shows whether the set of values is right, and not which name a curve has.
- Readers of plots with several events on each curve (`cnn_reader/train_events.py`), all with the input and encoder of `SetNet`, and the same ticks:
  - `flat`: `SetNet` with 9 slots, one event each, in no set order. Each slot also gives a tag of 8 numbers.
  - `nested`: the same net, with no tags. Slots come in 3 blocks of 3. In training, each block is matched to one true curve and its slots to that curve's events, at the least total loss of the plot. The block an answer comes from is its curve.
  - `map`: a map at 1/4 of the picture's size (96 x 160 cells), objects as points as in Zhou et al. 2019. Each cell gives a score for holding an event's point (the peak top or the middle of the step), the exact point, onset, `area`, `shape`, `goes_up`, and a tag. It sees its own features, its place, and the profiles of its column and row. The number of events is not fixed. Answers are the local peaks of the score above a threshold, chosen on the 2,000 plots that pick the epoch.
  - Tags say which curve an event is on, as in Newell et al. 2017: in training, the squared distance of two tags gives the chance that their events are on one curve. In reading, answers join while the average squared distance of their tags is below 1.
- `struct`: separate CNNs on the plot area (soft-argmax positions, as in Schmidt et al. 2019; area, shape, way up) and on the x and y strips (tick positions). The strips include the tick labels, which tell labeled ticks from minor ones.
- `classical_trace`: gradient boosting on the curve digitized from the pixels, and on PCA components of the strips for the ticks.
- `classical_whole`: gradient boosting on PCA components of the whole downscaled picture.
- `e2e`: reference that takes nothing from a VLM: a CNN from the whole picture (400 x 640) to temperatures, ΔH and type.

## Scoring

`cnn_reader/benchmark.py` builds each reply in the benchmark's answer format and scores it with its `score.score_reply`, after `score.load_curves` checks `SHA256SUMS`. Pass marks: 2 K for temperatures, 10 % for ΔH. A value not read counts as a fail. The unit of analysis is one curve. Intervals are Wilson 95 %. Comparisons with the benchmark's vision readers use the exact McNemar test on the same curves, Holm-corrected over all comparisons of one evaluation. Those readers read the axes themselves, unlike `struct` and `classical_*`.

`train_events.py` scores all its readers alike. Values: a plot's answers are matched to its true events at the least total error in pass marks, whatever curves the reader puts them on, with the marks above. Grouping, per plot: is the number of events right, is the number of curves right, and is every pair of events put on one curve or on two as drawn. `grouped` means that the number of events is right, each event has an answer, and all pairs are right. `all right` means that the plot is also right in every value of every event. This shows that events are on the right curves, and not which name a curve has.

For the test set, `evaluate.test_oracle` redraws each plot from its seed to get its axes and compares it with the committed PNG. `geometry_errors` reports the reader's own outputs separately from the values.

## Stress scenarios

`cnn_reader/stress.py`: a control, and one change at a time: font, dpi, figure size, line color and width, JPEG at quality 40, no top and right spines, a 60 K or 200 K window, Lorentzian peaks, doubled noise. The truth of a shifted curve comes from the generator's constructions on that curve.

## Commands

Clone with `git clone --recurse-submodules -c core.autocrlf=false <url>`: `score.py` checks the test set byte for byte. `pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu130`. Python 3.14. Run from `cnn_reader/`:

```bash
python -X utf8 -m pytest -q test_common.py test_models.py test_benchmark.py test_stress.py test_classical.py test_multi.py test_events.py test_event_nets.py
python -X utf8 check_render.py
python -X utf8 gen_data.py val 10000
python -X utf8 gen_data.py synth 10000
python -X utf8 gen_data.py train 100000
python -X utf8 train.py direct --n-train 30000 --epochs 10 --workers 10 --name direct_step1
python -X utf8 gen_multi.py multi_val 10000
python -X utf8 gen_multi.py multi_train 30000
python -X utf8 train_multi.py train --n-train 30000 --epochs 15 --name set_k3
python -X utf8 train_multi.py evaluate set_k3
python -X utf8 gen_events.py events_val 10000
python -X utf8 gen_events.py events_train 30000
python -X utf8 train_events.py train flat --n-train 30000 --epochs 15 --name events_flat
python -X utf8 train_events.py train nested --n-train 30000 --epochs 15 --name events_nested
python -X utf8 train_events.py train map --n-train 30000 --epochs 15 --name events_map
python -X utf8 train_events.py evaluate events_flat --on selection
python -X utf8 train_events.py evaluate events_nested --on selection
python -X utf8 train_events.py evaluate events_map --on selection
python -X utf8 train_events.py evaluate events_flat
python -X utf8 train_events.py evaluate events_nested
python -X utf8 train_events.py evaluate events_map
python -X utf8 train.py struct --epochs 6 --workers 6 --name struct
python -X utf8 train.py e2e --epochs 8 --workers 6 --name e2e
python -X utf8 classical.py whole
python -X utf8 classical.py trace
python -X utf8 evaluate.py synth struct e2e classical_whole classical_trace
python -X utf8 evaluate.py test struct e2e classical_whole classical_trace
python -X utf8 stress.py generate
python -X utf8 stress.py evaluate struct e2e classical_trace
```

`gen_data.py`, `train.py` and `classical.py` fix their seeds; `train.py` stores its arguments and versions in `runs/<name>/config.json`. `papers/`, `cnn_reader/data/` and `cnn_reader/runs/` are not tracked.
