# stationwatch: will this station run out of bikes?

Model card: [registry/v0002/MODEL_CARD.md](registry/v0002/MODEL_CARD.md)<br>
Run: `MODEL_ROOT=registry MODEL_VERSION=v0002 python -m stationwatch.serve`

## What it does

Lakeshore Bike Share needs to decide which stations may need bikes moved to them. StationWatch estimates whether a station may run out of bikes during the next hour from a station-hour snapshot. It is a decision-support demonstration for restocking review, not an autonomous dispatch system.

## How to run it

From a fresh clone:

```bash
git clone https://github.com/matthewkaya/lab10-ship-a-model.git
cd lab10-ship-a-model
conda env create -f environment.yml
conda activate lab10-ship-a-model
python -m stationwatch.cli sweep --config configs/base.yaml
MODEL_ROOT=registry MODEL_VERSION=v0002 python -m stationwatch.serve
python -m pytest
```

The environment definition installs `requirements-dev.txt`, which includes the pinned runtime and development dependencies and installs the `src` package in editable mode. To refresh an existing environment after cloning, run `python -m pip install -r requirements-dev.txt` after activation.

## Configuration

Configuration precedence is **defaults < YAML file < environment variables < explicit CLI overrides**. The default configuration is also in [`configs/base.yaml`](configs/base.yaml); [`configs/forest.yaml`](configs/forest.yaml) selects the forest model. YAML and environment values configure sweeps; explicit sweep flags take precedence.

| Setting | Default | Environment variable | Sweep CLI flag |
|---|---:|---|---|
| `seed` | `2026` | `STATIONWATCH_SEED` | `--seed` |
| `model_type` | `logistic` | `STATIONWATCH_MODEL_TYPE` | `--model-type` (`logistic` or `forest`) |
| `logistic_c` | `1.0` | `STATIONWATCH_LOGISTIC_C` | `--logistic-c` |
| `forest_n_estimators` | `100` | `STATIONWATCH_FOREST_N_ESTIMATORS` | `--forest-n-estimators` |
| `forest_max_depth` | `10` | `STATIONWATCH_FOREST_MAX_DEPTH` | `--forest-max-depth` (`none` is allowed) |
| `warning_threshold` | `0.5` | `STATIONWATCH_WARNING_THRESHOLD` | `--warning-threshold` |
| `runs_dir` | `runs` | `STATIONWATCH_RUNS_DIR` | `--runs-dir` |
| `registry_dir` | `registry` | `STATIONWATCH_REGISTRY_DIR` | `--registry-dir` |

`.env.example` documents the serving variables and every supported `STATIONWATCH_*` model setting. It is a template only; the application and configuration loader do not load `.env` files automatically. Export values in the shell or pass supported sweep settings as CLI flags. `MODEL_ROOT`, `MODEL_VERSION`, `STATIONWATCH_HOST`, and `STATIONWATCH_PORT` configure serving; host and port are not training settings.

Use `python -m stationwatch.cli sweep --config configs/base.yaml` to run the seven-candidate comparison and three model-seed sensitivity runs. Optional sweep flags include `--reports-dir`; the configuration flags in the table; and `--forest-max-depth none` for unlimited depth. `python -m stationwatch.cli finalize` verifies the selected experiment, evaluates the held-out test partition once, and registers the models. It refuses to overwrite an existing final report or existing registry versions. `python -m stationwatch.cli cards --registry-dir registry` regenerates cards from saved metadata without fitting or evaluating models.

The `runs/runs.jsonl` file is an append-only, ignored local development history and may contain runs from earlier work. `reports/results.csv` is the committed official batch: the seven candidate records and three seed-sensitivity records selected by sweep ID. A fresh clone has no local JSONL history, so its new batch is recorded separately. Sweep runs append to the JSONL log and replace the sweep report files with the newly run batch.

To reproduce the official experiment reports in a fresh workspace, create and activate the environment above, start a fresh shell without exported `STATIONWATCH_*` overrides, and run:

```bash
python -m stationwatch.cli sweep --config configs/base.yaml
```

This writes `reports/results.csv` and `reports/selection.json`, and appends run records to the local JSONL log. The sweep does not write registry versions or `reports/final.json`. It recreates the fixed split and metrics; unique run IDs and timestamps naturally differ. Do not delete committed model artifacts to rerun a sweep. Finalization is not part of report reproduction: in this completed checkout, `finalize` stops at the existing `reports/final.json` before evaluating test data, and refuses to overwrite existing results or registry versions.

## Data and split

The source creates 6,000 synthetic station-hour records in `bike_data.py`. There are 4,491 negative `runs_empty` labels (74.85%) and 1,509 positive labels (25.15%). The target `runs_empty` means the station runs out of bikes during the following hour. The model inputs, in order, are `hour`, `weekday`, `temp_c`, `rain_mm`, `capacity`, `bikes_now`, `event_nearby`, and `minutes_since_restock`.

The split is stratified 60/20/20: 3,600 training, 1,200 validation, and 1,200 held-out test rows. Split seed 2026 produces training fingerprint `fb68cdad94c393491f985e4370c9d0cc686c7299883a14370575f79e9d86683f`. The sweep creates this split once and reuses the same rows for every candidate and model-seed comparison; model seeds do not change the split. Preprocessing and models are fitted on training rows only. Candidate selection uses validation data, and test rows are held out until finalization.

## Experiments

Positive-class F1 is the selection metric because stockout events are the positive class and both missed events and unnecessary warnings matter. Accuracy alone obscures positive-class failures: the majority baseline predicts every row as negative, gets 74.83% validation accuracy, but has zero recall and F1 and misses all 302 positive validation rows. An F1 difference of at most 0.01 is reported as an effective tie for practical comparison; this is not a significance test.

Official validation results from [`reports/results.csv`](reports/results.csv) and [`reports/selection.json`](reports/selection.json):

| Candidate | Accuracy | Precision | Recall | F1 | Avg. precision | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| Majority baseline (`most_frequent`) | 0.7483 | 0.0000 | 0.0000 | 0.0000 | 0.2517 | 0 | 302 |
| Logistic Regression, C=0.1 | 0.8342 | 0.7155 | 0.5662 | 0.6322 | 0.7529 | 68 | 131 |
| Logistic Regression, C=1.0 | 0.8392 | 0.7206 | 0.5894 | 0.6485 | 0.7523 | 69 | 124 |
| Logistic Regression, C=10.0 | 0.8392 | 0.7206 | 0.5894 | 0.6485 | 0.7523 | 69 | 124 |
| Random Forest, 100 trees, depth 5 | 0.8342 | 0.7373 | 0.5298 | 0.6166 | 0.7320 | 57 | 142 |
| Random Forest, 100 trees, depth 10 | 0.8375 | 0.7238 | 0.5728 | 0.6396 | 0.7326 | 66 | 129 |
| Random Forest, 100 trees, unlimited depth | 0.8283 | 0.6805 | 0.5993 | 0.6373 | 0.7172 | 85 | 121 |

Logistic Regression C=1.0 was selected: its F1 exactly matched C=10.0 for the best score, and it appeared first in the deterministic candidate order used to break exact ties. C=10.0 and the depth-10 forest are also within 0.01 F1 of the best. The comparison does not establish statistical superiority.

The selected Logistic Regression was repeated with model seeds 2026, 2027, and 2028 on the same split. Validation metric means and ranges were: accuracy 0.8392 (range 0.0000), precision 0.7206 (0.0000), recall 0.5894 (0.0000), and F1 0.6485 (0.0000). The default deterministic `lbfgs` solver is unaffected by `random_state`, so equal scores here do not show robustness to new data partitions or operating conditions.

The committed results were reproduced in the documented Linux environment. Results may vary slightly across platforms; cross-platform numerical differences were not independently assessed.

A public fresh clone using `environment.yml` passed Ruff, all 131 tests, and `pip check`. Its isolated validation sweep reproduced the official candidate metrics, training fingerprint, selection, and seed summaries. Final test evaluation was not repeated.

On the one-time held-out evaluation, v0002 scored accuracy 0.8392, precision 0.7072, recall 0.6159, F1 0.6584, average precision 0.7497, and ROC-AUC 0.9035. Its confusion matrix was TN=821, FP=77, FN=116, TP=186. See [`reports/final.json`](reports/final.json) for full results; no other registry model was evaluated on test rows.

## Versions

| Version | Contents | Evaluation scope |
|---|---|---|
| [`v0001` model card](registry/v0001/MODEL_CARD.md) | Random Forest, 100 trees, depth 10 | Validation only; not evaluated on test rows |
| [`v0002` model card](registry/v0002/MODEL_CARD.md) | Logistic Regression, C=1.0; shipped demonstration model | Validation and one held-out test evaluation |

The registry checks each `model.joblib` SHA-256 against its `metadata.json` before loading. A matching checksum establishes byte integrity against the recorded digest, not artifact authenticity. Joblib uses pickle-based serialization; loading an untrusted file may execute arbitrary code, so load artifacts only from trusted sources.

## Running the app

Start the shipped demonstration model with:

```bash
MODEL_ROOT=registry MODEL_VERSION=v0002 python -m stationwatch.serve
```

It binds to `0.0.0.0:7860`, loads the explicitly selected shipped model v0002, and does not train. Setting `MODEL_VERSION=latest` instead loads the highest available complete registry version (currently v0002). In Codespaces, open the **Ports** panel, forward port **7860** if it is not already forwarded, and open the forwarded application URL. You can set serving options with `MODEL_ROOT` (default `registry`) and `MODEL_VERSION` (default `latest`, or a specific version such as `v0002`); command-line `--model-root` and `--model-version` override those values. `STATIONWATCH_HOST` and `STATIONWATCH_PORT` set the bind host and port (defaults `0.0.0.0` and `7860`), with `--host` and `--port` as CLI overrides. These are serving settings, separate from the model configuration above. No secrets are required.

For example, the input `(8, 2, 15, 0, 23, 10, 0, 100)` returned “LOW RISK — no warning at the configured threshold”, a stockout probability of `5.2%`, a `50.0%` warning threshold, and model `v0002`. The app check records this and errors for missing, out-of-range, and fractional integer inputs: [`reports/app_check.txt`](reports/app_check.txt).

## Tests

After activating `lab10-ship-a-model`, run the repository checks:

```bash
python -m ruff format --check .
python -m ruff check .
python -m pytest
```

The project tests configuration, splitting, training, experiment tracking, selection, registry integrity, cards, and prediction serving using temporary fixtures. The official held-out test partition is not repeatedly evaluated by these tests.

## Limitations

The model was trained on synthetic data, not real station operations, and no real-world production validation has been done. Missed stockout events can leave riders without bikes; false alarms can cause unnecessary checks or restocking trips. The displayed probabilities have not been independently calibrated. Results may change under unseen station conditions, unusual events, extreme weather, or distribution drift. The three-seed check reused one fixed split and is not evidence of robustness across different data. Treat predictions as an aid to human review, not a dispatch instruction; real-world use would require representative operational data, calibration and threshold review, and prospective validation with operations staff.
