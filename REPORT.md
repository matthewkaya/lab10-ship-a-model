# Operational handover: StationWatch

To: Lakeshore Bike Share Operations Lead

The shipped demonstration is Logistic Regression C=1.0, registry v0002. Start it with `conda run --no-capture-output -n lab10-ship-a-model python -u -m stationwatch.serve`; it binds to `0.0.0.0:7860`. Forward port 7860 in Codespaces.

Positive-class F1 was chosen because missed stockouts and unnecessary warnings both affect operations. Accuracy alone hides missed events: the majority baseline scored 0.7483 accuracy but zero precision, recall, and F1, missing all 302 positive rows in validation.

Validation F1 was 0.6322 for Logistic C=0.1, 0.6485 for C=1, and 0.6485 for C=10; Random Forest with 100 trees scored 0.6166 at depth 5, 0.6396 at depth 10, and 0.6373 with unlimited depth. C=10 exactly tied C=1; depth 10 was within the 0.01 practical tie tolerance. C=1 stayed selected by deterministic candidate-order tie-breaking. This tolerance is not a significance test.

Across model seeds 2026, 2027, and 2028 on the same split, validation means (ranges) were accuracy 0.8392 (0.0000), precision 0.7206 (0.0000), recall 0.5894 (0.0000), and F1 0.6485 (0.0000). Logistic Regression’s default `lbfgs` solver ignores `random_state`; this says nothing about new data partitions.

The held-out test set was evaluated once: accuracy 0.8392, precision 0.7072, recall 0.6159, F1 0.6584, average precision 0.7497, ROC-AUC 0.9035; TN=821, FP=77, FN=116, TP=186. Despite 0.8392 accuracy, 116 stockout events were missed.

Version v0002 metadata records C=1.0, threshold 0.5, seeds 2026, training fingerprint `fb68cdad94c393491f985e4370c9d0cc686c7299883a14370575f79e9d86683f`, Git commit `8e8479da2ad8e6209010aa6ad4c6730a1ecfe047`, and Python 3.12.16 with NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, and joblib 1.6.0. Reproduce reports from a fresh clone with `git clone https://github.com/matthewkaya/lab10-ship-a-model.git`, `cd lab10-ship-a-model`, `conda env create -f environment.yml`, `conda activate lab10-ship-a-model`, then `python -m stationwatch.cli sweep --config configs/base.yaml`. Sweep writes only `results.csv`, `selection.json`, and the local run log; it never writes the registry or `final.json`. Do not run finalization to reproduce reports: in this completed checkout it exits before test evaluation because those outputs already exist.

An invalid `MODEL_VERSION=v9999` startup exited 1 and listed available versions, as intended; missing and out-of-range inputs also returned errors. No other app defect surfaced or required a fix. Real-station performance, calibration, new partitions, unusual weather/events, and staffing impacts remain untested. Since data is synthetic, use v0002 only for supervised demonstrations while gathering representative data. Before deployment, validate across stations and seasons, calibrate probabilities, agree thresholds with staff, and track false alarms and missed stockouts. Operators must make each dispatch decision.
