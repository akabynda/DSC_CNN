# Reading DSC plots with PointNet

[PointNet](src/cnn_reader/models.py) locates peaks and glass transitions in images of
differential scanning calorimetry plots. It predicts the center of each event, two
interchangeable boundary points, peak area and curve membership. The
[geometry experiment](docs/geometry.md) converts these predictions to physical
units using the generator's calibration for each matched line.
The [visibility policy](docs/geometry.md#visibility) preserves hidden coordinates
for auditing. Training and evaluation use the visible endpoints of each visible
event. A single visible endpoint is scored separately. Peak area and enthalpy
require both endpoints and the center.

The [visual targets](docs/geometry.md#event-appearances) include visible repeats
in zooms and insets, plus the events on calculated curves. The generator stores
their source links in `plots.jsonl` for separate interpretation and evaluation.

## Explore the experiments

The [experiment viewer](experiment-viewer/README.md) compares PointNet runs on
1,000 synthetic validation plots. Download and extract the repository, then
open [experiment-viewer/index.html](experiment-viewer/index.html) in a browser.
Keep the accompanying folders together. The viewer works offline without
Python, a GPU or a separate dataset download.

| Path | Contents |
| --- | --- |
| [experiment-viewer/](experiment-viewer/) | Interactive validation results, figure overlays and CSV exports |
| [src/cnn_reader/](src/cnn_reader/) | Readers, PointNet, training, metrics and statistical analysis |
| [tests/](tests/) | Offline checks with synthetic fixtures |
| [experiments/](experiments/) | Sampling plans for the geometry experiment and visual pilot |
| [docs/](docs/) | Methods, assumptions and evaluation procedures |
| [dsc-read-bench/](https://github.com/akabynda/dsc-read-bench) | Pinned generator submodule with [mutator settings](dsc-read-bench/protocol/mutators) |
| `data/` | Local input shards and labels |
| `runs/` | Local checkpoints, logs and predictions |
| `reports/` | Local dataset audits and numerical results |

## Setup and offline checks

Use Python 3.14 in an activated virtual environment and an editable checkout. Run these commands from the project root.

```sh
git -c core.autocrlf=false submodule update --init --recursive
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu130
python -m pip install --no-deps --no-build-isolation --no-index -e .
python -B -X utf8 -m pytest -q -p no:cacheprovider
```

Pytest discovers the reader tests in `tests/`. They use hand-written labels and the
benchmark's committed examples. Some scripts in the submodule call external APIs on import.

To inspect the generator configuration without drawing a plot, run this from `dsc-read-bench/`.

```sh
python -B -X utf8 -m dscgen check --sample 0
```

The default protocol has all mutators switched off.

## Mixed geometry experiment

The [sampling plan](experiments/geometry_mix.yaml) requests 10,000 training plots,
1,000 validation plots and 1,000 test plots. The generator enables two count
mutators and selects 0–24 others from the remaining 121. See the [method](docs/geometry.md)
for masks, calibration, retries, baselines and uncertainty.

Run these commands from the project root after setup. Training requires CUDA.

```sh
python -B -X utf8 -m cnn_reader.synthesis experiments/geometry_mix.yaml data/geometry_mix --workers 8
python -B -X utf8 -m cnn_reader.dataset_audit data/geometry_mix --output reports/geometry_mix/dataset.json
python -B -X utf8 -m cnn_reader.geometry_train --data geometry_mix --name geometry_mix --epochs 8 --batch 12 --lr 0.001 --seed 0
python -B -X utf8 -m cnn_reader.report geometry_mix
```

Generation resumes from verified complete shards. Use `--splits train` and
`--splits val test` in separate processes to generate independent splits concurrently.
To limit CPU use, set `OPENBLAS_NUM_THREADS` and `OMP_NUM_THREADS` to 1 per process.
Add `--resume` to the same training command to recover the last complete epoch.
Use a fresh name for a separate experiment. Put its audit in `reports/<name>/dataset.json`.

The report command checks the saved predictions against `runs/geometry_mix/test.json`
without executing the network again. It writes `reports/geometry_mix/report.json`
with pooled metrics, group counts and bootstrap intervals.

## Comparing maps on an existing dataset

Fresh generation includes point visibility and all event appearances. Existing
target caches retain their original scope. To compare against a saved run with
earlier labels, keep the original dataset, predictions and configuration.
Replay the same seeds into a **new** directory with the pinned generator. The
following commands assume an existing unmasked `geometry_mix` run and its data.
Use the original Python and rendering environment. Set `OPENBLAS_NUM_THREADS` and
`OMP_NUM_THREADS` to 1 in the shell.

```sh
python -B -X utf8 -m cnn_reader.relabel data/geometry_mix data/geometry_visible --workers 12 --splits train val test
python -B -X utf8 -m cnn_reader.dataset_audit data/geometry_visible --output reports/visible_maps/dataset.json
python -B -X utf8 -m cnn_reader.geometry_train --data geometry_visible --name visible_160 --epochs 8 --batch 12 --lr 0.001 --seed 0 --map-scale 1
python -B -X utf8 -m cnn_reader.geometry_train --data geometry_visible --name visible_320 --epochs 8 --batch 12 --lr 0.001 --seed 0 --map-scale 2
python -B -X utf8 -m cnn_reader.compare_maps --data geometry_visible --baseline geometry_mix --standard visible_160 --dense visible_320 --output reports/visible_maps
```

Repeat the replay command to resume verified shards. Aggregated metrics, paired
differences and intervals are in `reports/visible_maps/report.json`.

## Other protocols

- [Pilot data and direct prediction with abstention](docs/pilot.md)
- [PointNet with a shared axis calibration](docs/single-scale.md)
