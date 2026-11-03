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

## Readers

- `e2e`: CNN from the whole picture (400 x 640) to all values.
- `struct`: `find_axes` locates the axes box from the spine lines. Separate CNNs read the x strip (first and last tick: digits and positions, temperature unit), the y strip (tick step class, tick spacing, exo direction, heat-flow unit), the title (sample mass digits) and the plot area (soft-argmax positions of onset, peak and Tg, as in Schmidt et al. 2019; area as a fraction of the axes box; step or peak; up or down).
- `classical_whole`: PCA of the downscaled picture, then gradient boosting.
- `classical_trace`: curve digitized from the pixels, then gradient boosting; axis numbers from `struct`'s strip readers.

`struct` values, with `f` a fraction of the axes box:

- T = xlim0 + f x xspan, minus 273.15 if the axis is in K; xlim0 and xspan follow from the two read ticks.
- yspan = tick step / tick spacing as a fraction of the axis.
- ΔH = area fraction x xspan x yspan / rate, divided by the sample mass if the axis is in mW; rate = 10 K/min as in every benchmark title.
- Type: a step is a glass transition; otherwise exo = (peak goes up) XOR (axis says exo down).

Input to all readers is ink = 1 - min(R, G, B). Tick step classes are {1, 2, 2.5, 5} x 10^n.

## Scoring

`cnn_reader/benchmark.py` builds each reply in the benchmark's answer format and scores it with its `score.score_reply`, after `score.load_curves` checks `SHA256SUMS`. Pass marks: 2 K for temperatures, 10 % for ΔH. A value not read counts as a fail. The unit of analysis is one curve. Intervals are Wilson 95 %. Comparisons with the benchmark's vision readers use the exact McNemar test on the same curves, Holm-corrected over all comparisons of one evaluation.

## Stress scenarios

`cnn_reader/stress.py`: a control, and one change at a time: font, dpi, figure size, line color and width, JPEG at quality 40, no top and right spines, a 60 K or 200 K window, Lorentzian peaks, doubled noise. The truth of a shifted curve comes from the generator's constructions on that curve.

## Commands

Clone with `git clone --recurse-submodules -c core.autocrlf=false <url>`: `score.py` checks the test set byte for byte. `pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu130`. Python 3.14. Run from `cnn_reader/`:

```bash
python -X utf8 -m pytest -q test_common.py test_models.py test_benchmark.py test_stress.py test_classical.py
python -X utf8 check_render.py
python -X utf8 gen_data.py val 10000
python -X utf8 gen_data.py synth 10000
python -X utf8 gen_data.py train 100000
python -X utf8 train.py e2e --name e2e
python -X utf8 train.py struct --name struct
python -X utf8 classical.py whole --n-train 20000
python -X utf8 classical.py trace --n-train 30000 --cnn-run struct
python -X utf8 evaluate.py synth e2e struct classical_whole classical_trace
python -X utf8 evaluate.py test e2e struct classical_whole classical_trace
python -X utf8 stress.py generate
python -X utf8 stress.py evaluate e2e struct
```

`gen_data.py`, `train.py` and `classical.py` fix their seeds; `train.py` stores its arguments and versions in `runs/<name>/config.json`. `papers/`, `cnn_reader/data/` and `cnn_reader/runs/` are not tracked.
