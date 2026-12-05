"""Gradio demonstration app for the checksummed local model registry."""

from __future__ import annotations

import argparse
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gradio as gr
import pandas as pd

from stationwatch.data import FEATURES
from stationwatch.registry import (
    RegistryIntegrityError,
    list_versions,
    load_latest_model,
    load_model,
    read_metadata,
)
from stationwatch.train import positive_class_probabilities

FEATURE_RANGES: dict[str, tuple[float, float]] = {
    "hour": (5, 22),
    "weekday": (0, 6),
    "temp_c": (-16.7, 49.5),
    "rain_mm": (0, 5.0),
    "capacity": (15, 35),
    "bikes_now": (0, 35),
    "event_nearby": (0, 1),
    "minutes_since_restock": (0, 719),
}
INTEGER_FEATURES = {
    "hour",
    "weekday",
    "capacity",
    "bikes_now",
    "event_nearby",
    "minutes_since_restock",
}
CAPACITIES = {15, 19, 23, 27, 35}


@dataclass(frozen=True)
class PredictionService:
    """Loaded registry model and metadata used for prediction validation."""

    model: Any
    metadata: dict[str, Any]

    @property
    def model_version(self) -> str:
        return str(self.metadata["registry_version"])

    def predict_values(self, *values: Any) -> dict[str, Any]:
        if len(values) != len(FEATURES):
            return {
                "status": "error",
                "error": f"Expected {len(FEATURES)} inputs in this order: "
                f"{', '.join(FEATURES)}",
            }
        provided = dict(zip(FEATURES, values, strict=True))
        missing = [name for name, value in provided.items() if value is None]
        if missing:
            return {
                "status": "error",
                "error": f"Missing required input(s): {', '.join(missing)}",
            }

        converted: dict[str, float] = {}
        for name, value in provided.items():
            if isinstance(value, bool):
                return {
                    "status": "error",
                    "error": f"{name} must be numeric, not boolean",
                }
            try:
                number = float(value)
            except (TypeError, ValueError):
                return {"status": "error", "error": f"{name} must be a numeric value"}
            if not math.isfinite(number):
                return {"status": "error", "error": f"{name} must be finite"}
            low, high = FEATURE_RANGES[name]
            if number < low or number > high:
                return {
                    "status": "error",
                    "error": f"{name} must be between {low:g} and {high:g}",
                }
            if name in INTEGER_FEATURES and not number.is_integer():
                return {"status": "error", "error": f"{name} must be a whole number"}
            converted[name] = number

        capacity = int(converted["capacity"])
        if capacity not in CAPACITIES:
            allowed = ", ".join(str(value) for value in sorted(CAPACITIES))
            return {
                "status": "error",
                "error": f"capacity must be one of: {allowed}",
            }
        bikes = converted["bikes_now"]
        if bikes > capacity:
            return {"status": "error", "error": "bikes_now cannot exceed capacity"}

        frame = pd.DataFrame([[converted[name] for name in FEATURES]], columns=FEATURES)
        probability = float(positive_class_probabilities(self.model, frame)[0])
        threshold = float(self.metadata["warning_threshold"])
        warning = probability >= threshold
        return {
            "status": "ok",
            "model_version": self.model_version,
            "probability_runs_empty": probability,
            "warning_threshold": threshold,
            "prediction": int(warning),
            "warning": warning,
            "message": (
                "Stockout warning: consider reviewing restocking needs."
                if warning
                else "No stockout warning at the configured threshold."
            ),
        }

    def predict_display(self, *values: Any) -> tuple[str, str, str, str]:
        """Format predictions and validation failures for the human-facing UI."""
        result = self.predict_values(*values)
        if result["status"] != "ok":
            return f"Input error: {result['error']}", "—", "—", self.model_version
        risk_status = (
            "HIGH RISK — review restocking needs"
            if result["warning"]
            else "LOW RISK — no warning at the configured threshold"
        )
        probability = f"{result['probability_runs_empty'] * 100:.1f}%"
        threshold = f"{result['warning_threshold'] * 100:.1f}%"
        return risk_status, probability, threshold, self.model_version


def load_prediction_service(
    model_root: str | Path | None = None,
    model_version: str | None = None,
) -> PredictionService:
    """Load and integrity-check the configured model without fitting anything."""
    root = Path(model_root or os.environ.get("MODEL_ROOT", "registry"))
    selected_version = model_version or os.environ.get("MODEL_VERSION", "latest")
    if selected_version == "latest":
        model = load_latest_model(root)
        versions = list_versions(root)
        if not versions:
            raise FileNotFoundError(f"No model versions are available in {root}")
        selected_version = versions[-1]
    else:
        model = load_model(selected_version, root)
    metadata = read_metadata(selected_version, root)
    if metadata.get("feature_names") != list(FEATURES):
        raise ValueError(
            f"Registry model {selected_version} has incompatible feature order; "
            f"expected {list(FEATURES)}"
        )
    return PredictionService(model=model, metadata=metadata)


def build_app(
    model_root: str | Path | None = None,
    model_version: str | None = None,
) -> gr.Blocks:
    """Create the Gradio interface backed by a previously saved registry model."""
    service = load_prediction_service(model_root, model_version)
    with gr.Blocks(title="StationWatch") as app:
        gr.Markdown(
            "# StationWatch\n"
            f"Serving model **{service.model_version}**. This decision-support "
            "demo uses synthetic data and does not dispatch staff."
        )
        gr.Markdown(
            "Enter one station-hour row to estimate next-hour stockout risk. "
            "Inputs must be within the ranges represented by the generated dataset."
        )
        inputs = [
            gr.Number(label=name, precision=None if name in INTEGER_FEATURES else 2)
            for name in FEATURES
        ]
        with gr.Row():
            predict_button = gr.Button("Predict", variant="primary")
            clear_button = gr.Button("Clear")
        with gr.Row():
            risk_output = gr.Textbox(label="Risk status", interactive=False)
            probability_output = gr.Textbox(
                label="Stockout probability", interactive=False
            )
        with gr.Row():
            threshold_output = gr.Textbox(label="Warning threshold", interactive=False)
            version_output = gr.Textbox(label="Model version", interactive=False)

        outputs = [
            risk_output,
            probability_output,
            threshold_output,
            version_output,
        ]
        predict_button.click(
            fn=service.predict_display,
            inputs=inputs,
            outputs=outputs,
            api_name="predict",
        )
        clear_button.click(
            fn=lambda: [None] * len(inputs) + [""] * len(outputs),
            inputs=[],
            outputs=inputs + outputs,
        )
    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m stationwatch.serve")
    parser.add_argument(
        "--host", default=os.environ.get("STATIONWATCH_HOST", "0.0.0.0")
    )
    parser.add_argument(
        "--port", type=int, default=os.environ.get("STATIONWATCH_PORT", "7860")
    )
    parser.add_argument("--model-root", default=None)
    parser.add_argument("--model-version", default=None)
    args = parser.parse_args(argv)
    try:
        app = build_app(args.model_root, args.model_version)
        app.launch(server_name=args.host, server_port=args.port, show_error=True)
    except (OSError, ValueError, RegistryIntegrityError) as exc:
        print(f"StationWatch startup error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
