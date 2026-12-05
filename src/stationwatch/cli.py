"""Command-line experiment sweep and validation-based model selection."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import uuid
from dataclasses import asdict, replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from statistics import mean
from sys import version_info
from time import perf_counter
from typing import Any

from stationwatch.card import generate_model_cards
from stationwatch.config import Config, load_config
from stationwatch.data import FEATURES, create_data_split
from stationwatch.registry import save_model
from stationwatch.tracking import _git_metadata, export_runs_csv, read_runs, record_run
from stationwatch.train import TrainingResult, calculate_test_metrics, train_model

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
    sweep.add_argument(
        "--forest-max-depth", type=_nullable_int, default=argparse.SUPPRESS
    )
    sweep.add_argument("--warning-threshold", type=float)
    sweep.add_argument("--runs-dir")
    sweep.add_argument("--registry-dir")
    finalize = commands.add_parser(
        "finalize", help="evaluate the selected model once on held-out test data"
    )
    finalize.add_argument(
        "--selection", type=Path, default=Path("reports/selection.json")
    )
    finalize.add_argument(
        "--final-report", type=Path, default=Path("reports/final.json")
    )
    cards = commands.add_parser(
        "cards", help="regenerate model cards from saved registry metadata"
    )
    cards.add_argument("--registry-dir", type=Path, default=Path("registry"))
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
    explicit: dict[str, Any] = {}
    for argument, field in arg_to_field.items():
        if not hasattr(args, argument):
            continue
        value = getattr(args, argument)
        if value is not None or argument == "forest_max_depth":
            explicit[field] = value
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


def _json_metrics(metrics: Any) -> dict[str, Any]:
    return json.loads(json.dumps(asdict(metrics), allow_nan=False))


def _candidate_run(
    runs_dir: str | Path, sweep_id: str, candidate: dict[str, Any]
) -> dict[str, Any]:
    expected_config = candidate["configuration"]
    matches = [
        record
        for record in read_runs(runs_dir, sweep_id=sweep_id)
        if record["experiment_kind"] == "candidate"
        and record["model_type"] == candidate["model_type"]
        and record["configuration"] == expected_config
        and record["model_seed"] == candidate["model_seed"]
        and record["split_seed"] == candidate["split_seed"]
        and record["training_fingerprint"] == candidate["training_fingerprint"]
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one source candidate run for {candidate['label']!r}; "
            f"found {len(matches)}"
        )
    if matches[0]["validation_metrics"] != candidate["validation_metrics"]:
        raise ValueError(
            f"Recorded validation metrics disagree for {candidate['label']!r}"
        )
    return matches[0]


def _registry_metadata(
    result: TrainingResult,
    source_run_id: str,
    baseline_metrics: dict[str, Any],
    project_root: str | Path,
    *,
    test_metrics: dict[str, Any] | None = None,
    shipped: bool = False,
) -> dict[str, Any]:
    commit, _ = _git_metadata(project_root)
    library_versions: dict[str, str] = {}
    for package in ("numpy", "pandas", "scikit-learn", "PyYAML", "joblib"):
        try:
            library_versions[package] = version(package)
        except PackageNotFoundError:
            library_versions[package] = "unknown"
    metadata: dict[str, Any] = {
        "model_type": result.model_type,
        "model_configuration": asdict(result.config),
        "source_experiment_run_id": source_run_id,
        "training_fingerprint": result.training_fingerprint,
        "split_seed": result.split_seed,
        "model_seed": result.model_seed,
        "warning_threshold": result.config.warning_threshold,
        "validation_metrics": _json_metrics(result.validation_metrics),
        "baseline_validation_metrics": baseline_metrics,
        "feature_names": list(FEATURES),
        "git_commit": commit,
        "python_version": ".".join(map(str, version_info[:3])),
        "library_versions": library_versions,
        "shipped_model": shipped,
    }
    if test_metrics is not None:
        metadata["test_metrics"] = test_metrics
    return metadata


def finalize_selection(
    selection_path: str | Path = "reports/selection.json",
    final_report_path: str | Path = "reports/final.json",
    *,
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    """Verify selected provenance, evaluate test once, and register models."""
    final_path = Path(final_report_path)
    if final_path.exists():
        raise FileExistsError(
            f"Final evaluation report already exists: {final_path}; "
            "refusing repeated test evaluation"
        )
    selection_file = Path(selection_path)
    try:
        selection = json.loads(selection_file.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Selection report not found: {selection_file}"
        ) from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed selection report {selection_file}: {exc}") from exc
    if not isinstance(selection, dict):
        raise ValueError("Selection report must contain a JSON object")

    selected = selection.get("selected_candidate", {})
    selected_config_data = selected.get("configuration", {})
    if (
        selected.get("model_type") != "logistic"
        or selected_config_data.get("logistic_c") != 1.0
    ):
        raise ValueError("Finalization expects the selected Logistic Regression C=1.0")
    config = Config(**selected_config_data)
    split_seed = selection.get("split_seed")
    model_seed = selected.get("model_seed")
    fingerprint = selection.get("training_fingerprint")
    if config.seed != split_seed or selected.get("split_seed") != split_seed:
        raise ValueError("Selected configuration and recorded split seeds do not match")
    if model_seed != 2026 or config.warning_threshold != 0.5:
        raise ValueError(
            "Finalization requires model seed 2026 and warning threshold 0.5"
        )
    if selected.get("training_fingerprint") != fingerprint:
        raise ValueError(
            "Selected candidate training fingerprint does not match the sweep"
        )

    registry_root = Path(config.registry_dir)
    if registry_root.exists() and any(
        child.is_dir() and child.name.startswith("v")
        for child in registry_root.iterdir()
    ):
        raise FileExistsError(
            f"Registry already contains version directories: {registry_root}"
        )

    sweep_id = selection.get("candidate_sweep_id")
    runs_dir = config.runs_dir
    selected_source = _candidate_run(runs_dir, sweep_id, selected)
    candidates = selection.get("candidates", [])
    baseline = next(
        (item for item in candidates if item.get("model_type") == "baseline"), None
    )
    forest = next(
        (
            item
            for item in candidates
            if item.get("model_type") == "forest"
            and item.get("configuration", {}).get("forest_n_estimators") == 100
            and item.get("configuration", {}).get("forest_max_depth") == 10
        ),
        None,
    )
    if baseline is None or forest is None:
        raise ValueError(
            "Selection report is missing baseline or depth-10 forest results"
        )
    _candidate_run(runs_dir, sweep_id, baseline)
    forest_source = _candidate_run(runs_dir, sweep_id, forest)

    split = create_data_split(Config(seed=split_seed))
    if split.training_fingerprint != fingerprint:
        raise ValueError(
            "Recreated training fingerprint does not match selected experiment"
        )
    if split.split_seed != split_seed:
        raise ValueError("Recreated split seed does not match selected experiment")

    root = Path(project_root) if project_root else Path(__file__).resolve().parents[2]
    forest_config = Config(**forest["configuration"])
    forest_result = train_model(
        split, forest_config, model_type="forest", model_seed=forest["model_seed"]
    )
    if _json_metrics(forest_result.validation_metrics) != forest["validation_metrics"]:
        raise ValueError(
            "Recreated forest validation metrics do not match its experiment"
        )
    forest_version = save_model(
        forest_result.estimator,
        _registry_metadata(
            forest_result,
            forest_source["run_id"],
            baseline["validation_metrics"],
            root,
        ),
        registry_root,
    )
    if forest_version != "v0001":
        raise ValueError(
            f"Expected the validation-only forest as v0001, got {forest_version}"
        )

    selected_result = train_model(
        split, config, model_type="logistic", model_seed=model_seed
    )
    if (
        _json_metrics(selected_result.validation_metrics)
        != selected["validation_metrics"]
    ):
        raise ValueError("Recreated selected validation metrics do not match the sweep")

    test_metrics = _json_metrics(
        calculate_test_metrics(
            selected_result.estimator, split, config.warning_threshold
        )
    )
    logistic_version = save_model(
        selected_result.estimator,
        _registry_metadata(
            selected_result,
            selected_source["run_id"],
            baseline["validation_metrics"],
            root,
            test_metrics=test_metrics,
            shipped=True,
        ),
        registry_root,
    )
    if logistic_version != "v0002":
        raise ValueError(
            f"Expected the shipped logistic model as v0002, got {logistic_version}"
        )
    generate_model_cards(registry_root)

    commit, _ = _git_metadata(root)
    report = {
        "selected_run_id": selected_source["run_id"],
        "selected_model_type": selected_result.model_type,
        "configuration": asdict(config),
        "training_fingerprint": fingerprint,
        "split_seed": split_seed,
        "model_seed": model_seed,
        "git_commit": commit,
        "validation_metrics": _json_metrics(selected_result.validation_metrics),
        "test_metrics": test_metrics,
        "library_versions": {
            "python": ".".join(map(str, version_info[:3])),
            "numpy": version("numpy"),
            "pandas": version("pandas"),
            "scikit-learn": version("scikit-learn"),
            "joblib": version("joblib"),
        },
        "shipped_registry_version": logistic_version,
        "validation_only_registry_version": forest_version,
    }
    final_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=final_path.parent,
        prefix=f".{final_path.name}.",
        suffix=".tmp",
        delete=False,
    ) as temporary:
        temp_path = Path(temporary.name)
        temporary.write(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
    try:
        os.replace(temp_path, final_path)
    finally:
        temp_path.unlink(missing_ok=True)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "sweep":
        try:
            config = config_from_args(args)
        except (OSError, ValueError) as exc:
            print(f"Configuration error: {exc}", file=sys.stderr)
            return 2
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
    if args.command == "finalize":
        report = finalize_selection(args.selection, args.final_report)
        metrics = report["test_metrics"]
        print(
            f"Final test evaluation complete: F1={metrics['f1']:.4f}; "
            f"shipped model={report['shipped_registry_version']}"
        )
        print(f"Report: {args.final_report}")
        return 0
    if args.command == "cards":
        paths = generate_model_cards(args.registry_dir)
        print("Generated model cards:")
        for path in paths:
            print(path)
        return 0
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
