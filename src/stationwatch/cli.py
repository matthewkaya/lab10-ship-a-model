"""Command-line experiment sweep and validation-based model selection."""

from __future__ import annotations

import argparse
import json
import uuid
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any

from stationwatch.config import Config, load_config
from stationwatch.data import create_data_split
from stationwatch.tracking import export_runs_csv, record_run
from stationwatch.train import TrainingResult, train_model

CANDIDATE_TOLERANCE = 0.01
SEED_SENSITIVITY_SEEDS = (2026, 2027, 2028)
SUMMARY_METRICS = ("accuracy", "precision", "recall", "f1")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m stationwatch.cli")
    commands = parser.add_subparsers(dest="command", required=True)
    sweep = commands.add_parser("sweep", help="run the official validation sweep")
    sweep.add_argument("--config", dest="config_path", type=Path)
    sweep.add_argument("--reports-dir", type=Path, default=Path("reports"))
    sweep.add_argument("--seed", type=int)
    sweep.add_argument("--model-type", choices=("logistic", "forest"))
    sweep.add_argument("--logistic-c", type=float)
    sweep.add_argument("--forest-n-estimators", type=int)
    sweep.add_argument("--forest-max-depth", type=_nullable_int)
    sweep.add_argument("--warning-threshold", type=float)
    sweep.add_argument("--runs-dir")
    sweep.add_argument("--registry-dir")
    return parser


def _nullable_int(value: str) -> int | None:
    if value.strip().lower() in {"none", "null"}:
        return None
    try:
        return int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "expected a positive integer or 'none'"
        ) from exc


def config_from_args(args: argparse.Namespace) -> Config:
    """Apply file, environment, and explicit CLI values through load_config."""
    arg_to_field = {
        "seed": "seed",
        "model_type": "model_type",
        "logistic_c": "logistic_c",
        "forest_n_estimators": "forest_n_estimators",
        "forest_max_depth": "forest_max_depth",
        "warning_threshold": "warning_threshold",
        "runs_dir": "runs_dir",
        "registry_dir": "registry_dir",
    }
    explicit = {
        field: getattr(args, argument)
        for argument, field in arg_to_field.items()
        if getattr(args, argument, None) is not None
    }
    return load_config(getattr(args, "config_path", None), overrides=explicit)


def _candidate_configs(config: Config) -> list[tuple[str, Config, str]]:
    candidates: list[tuple[str, Config, str]] = [
        ("Majority baseline", config, "baseline")
    ]
    for c_value in (0.1, 1.0, 10.0):
        candidates.append(
            (
                f"Logistic Regression C={c_value:g}",
                replace(config, model_type="logistic", logistic_c=c_value),
                "logistic",
            )
        )
    for depth in (5, 10, None):
        depth_label = "None" if depth is None else str(depth)
        candidates.append(
            (
                f"Random Forest 100 trees depth={depth_label}",
                replace(
                    config,
                    model_type="forest",
                    forest_n_estimators=100,
                    forest_max_depth=depth,
                ),
                "forest",
            )
        )
    return candidates


def _candidate_summary(label: str, result: TrainingResult) -> dict[str, Any]:
    effective_config = asdict(result.config)
    effective_config["model_type"] = result.model_type
    if result.model_type == "baseline":
        hyperparameters = {"strategy": "most_frequent"}
    elif result.model_type == "logistic":
        hyperparameters = {
            "C": result.config.logistic_c,
            "max_iter": 1000,
            "scaler": "StandardScaler",
        }
    else:
        hyperparameters = {
            "n_estimators": result.config.forest_n_estimators,
            "max_depth": result.config.forest_max_depth,
            "n_jobs": 1,
        }
    return {
        "label": label,
        "model_type": result.model_type,
        "configuration": effective_config,
        "hyperparameters": hyperparameters,
        "model_seed": result.model_seed,
        "split_seed": result.split_seed,
        "training_fingerprint": result.training_fingerprint,
        "validation_metrics": asdict(result.validation_metrics),
    }


def _metric_summary(results: list[TrainingResult]) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}
    for metric in SUMMARY_METRICS:
        values = [
            float(getattr(result.validation_metrics, metric)) for result in results
        ]
        minimum = min(values)
        maximum = max(values)
        summary[metric] = {
            "mean": mean(values),
            "minimum": minimum,
            "maximum": maximum,
            "range": maximum - minimum,
        }
    return summary


def run_sweep(config: Config, reports_dir: str | Path = "reports") -> dict[str, Any]:
    """Run candidates and model-seed sensitivity on one fixed data split."""
    started = perf_counter()
    split = create_data_split(config)
    candidate_sweep_id = f"candidates-{uuid.uuid4()}"
    sensitivity_sweep_id = f"seed-sensitivity-{uuid.uuid4()}"
    candidate_results: list[tuple[str, TrainingResult]] = []

    for label, candidate_config, model_type in _candidate_configs(config):
        result = train_model(
            split,
            candidate_config,
            model_type=model_type,
            model_seed=config.seed,
        )
        record_run(
            result,
            sweep_id=candidate_sweep_id,
            experiment_kind="candidate",
        )
        candidate_results.append((label, result))

    # Candidate order is the deterministic tie-breaker for identical F1 values.
    selected_index = max(
        range(len(candidate_results)),
        key=lambda index: (
            candidate_results[index][1].validation_metrics.f1,
            -index,
        ),
    )
    selected_label, selected_result = candidate_results[selected_index]
    best_f1 = selected_result.validation_metrics.f1
    tied_candidates = [
        _candidate_summary(label, result)
        for label, result in candidate_results
        if best_f1 - result.validation_metrics.f1 <= CANDIDATE_TOLERANCE
    ]

    sensitivity_results: list[TrainingResult] = []
    for model_seed in SEED_SENSITIVITY_SEEDS:
        result = train_model(
            split,
            selected_result.config,
            model_type=selected_result.model_type,
            model_seed=model_seed,
        )
        record_run(
            result,
            sweep_id=sensitivity_sweep_id,
            experiment_kind="seed_sensitivity",
        )
        sensitivity_results.append(result)

    metric_values = [
        asdict(result.validation_metrics) for result in sensitivity_results
    ]
    identical_results = all(value == metric_values[0] for value in metric_values[1:])
    if identical_results:
        if selected_result.model_type == "logistic":
            identical_explanation = (
                "LogisticRegression uses the deterministic lbfgs solver by default; "
                "random_state does not affect this solver, so all three seeds produced "
                "identical validation metrics."
            )
        elif selected_result.model_type == "baseline":
            identical_explanation = (
                "DummyClassifier(strategy='most_frequent') has no randomized fitting "
                "step, so model seed does not affect its validation metrics."
            )
        else:
            identical_explanation = (
                "Validation metrics were identical for all three model seeds; this "
                "fixed dataset and estimator configuration showed no observable "
                "seed sensitivity."
            )
    else:
        identical_explanation = None

    summary: dict[str, Any] = {
        "candidate_sweep_id": candidate_sweep_id,
        "seed_sensitivity_sweep_id": sensitivity_sweep_id,
        "split_seed": split.split_seed,
        "training_fingerprint": split.training_fingerprint,
        "shared_training_fingerprint_verified": all(
            result.training_fingerprint == split.training_fingerprint
            for _, result in candidate_results
        )
        and all(
            result.training_fingerprint == split.training_fingerprint
            for result in sensitivity_results
        ),
        "warning_threshold": config.warning_threshold,
        "selection_metric": "validation positive-class F1",
        "practical_tie_tolerance": CANDIDATE_TOLERANCE,
        "tie_tolerance_note": (
            "A practical comparison tolerance, not a statistical significance test."
        ),
        "selected_candidate": _candidate_summary(selected_label, selected_result),
        "effectively_tied_candidates": tied_candidates,
        "candidates": [
            _candidate_summary(label, result) for label, result in candidate_results
        ],
        "seed_sensitivity": {
            "model_seeds": list(SEED_SENSITIVITY_SEEDS),
            "split_seed": split.split_seed,
            "training_fingerprint": split.training_fingerprint,
            "runs": [
                {
                    "model_seed": result.model_seed,
                    "validation_metrics": asdict(result.validation_metrics),
                }
                for result in sensitivity_results
            ],
            "metric_summary": _metric_summary(sensitivity_results),
            "identical_validation_results": identical_results,
            "identical_results_explanation": identical_explanation,
        },
        "execution_duration_seconds": perf_counter() - started,
    }

    reports_path = Path(reports_dir)
    reports_path.mkdir(parents=True, exist_ok=True)
    export_runs_csv(
        reports_path / "results.csv",
        config.runs_dir,
        sweep_ids={candidate_sweep_id, sensitivity_sweep_id},
    )
    (reports_path / "selection.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = config_from_args(args)
    if args.command == "sweep":
        summary = run_sweep(config, args.reports_dir)
        selected = summary["selected_candidate"]
        report_paths = (
            args.reports_dir / "results.csv",
            args.reports_dir / "selection.json",
        )
        print(
            f"Selected {selected['label']} "
            f"(validation F1={selected['validation_metrics']['f1']:.4f})"
        )
        print(f"Reports: {report_paths[0]}, {report_paths[1]}")
        return 0
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
