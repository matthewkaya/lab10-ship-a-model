# Operational handover: StationWatch

To: Lakeshore Bike Share Operations Lead

The shipped demonstration is Logistic Regression C=1.0, registry v0002. Start it with `MODEL_ROOT=registry MODEL_VERSION=v0002 python -m stationwatch.serve`; it binds to `0.0.0.0:7860`. Forward port 7860 in Codespaces.

Positive-class F1 was selected because missed stockouts and unnecessary warnings both matter. Accuracy alone hid missed events: the majority baseline scored 0.7483 accuracy but zero precision, recall, and F1, missing all 302 positive validation rows.

Validation F1 was 0.6322 for Logistic C=0.1, 0.6485 for C=1, and 0.6485 for C=10; Random Forest scored 0.6166 at depth 5, 0.6396 at depth 10, and 0.6373 at unlimited depth. C=10 tied C=1; depth 10 was within the 0.01 practical tolerance. C=1 remained selected by candidate-order tie-breaking. This is not a significance test.

Across seeds 2026, 2027, and 2028 on the same split, validation means (ranges) were accuracy 0.8392 (0.0000), precision 0.7206 (0.0000), recall 0.5894 (0.0000), and F1 0.6485 (0.0000). The default `lbfgs` solver ignores `random_state`; identical scores do not establish robustness to new partitions.

The held-out test set was evaluated once: accuracy 0.8392, precision 0.7072, recall 0.6159, F1 0.6584, average precision 0.7497, and ROC-AUC 0.9035; TN=821, FP=77, FN=116, TP=186. Despite 0.8392 accuracy, 116 stockout events were missed.

Version v0002 metadata records threshold 0.5, seeds 2026, training fingerprint `fb68cdad94c393491f985e4370c9d0cc686c7299883a14370575f79e9d86683f`, Git commit `8e8479da2ad8e6209010aa6ad4c6730a1ecfe047`, and Python 3.12.16 with NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, and joblib 1.6.0. Reproduce reports from a fresh clone with `git clone https://github.com/matthewkaya/lab10-ship-a-model.git`, `cd lab10-ship-a-model`, `conda env create -f environment.yml`, `conda activate lab10-ship-a-model`, then `python -m stationwatch.cli sweep --config configs/base.yaml`. The sweep does not evaluate test data or write registry versions or `final.json`; finalization refuses existing outputs. Do not remove committed artifacts to reproduce the sweep.

The same pinned environment produced exact experiment reproduction in the fresh-clone check. Minor Random Forest metric differences on macOS ARM64 were externally reported and not independently reproduced here; official results remain those in the committed reports. The fresh-clone evidence records an earlier invalid-version traceback, which this correction phase addresses. Synthetic data, calibration, new partitions, unusual conditions, and staffing impact remain untested. Use v0002 for supervised demonstrations while gathering representative data; before deployment, validate across stations and seasons, calibrate probabilities, agree thresholds with staff, and monitor false alarms and missed stockouts. Operators must make dispatch decisions.
