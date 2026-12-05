"""Atomic, checksum-verified local model registry."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib

_VERSION_PATTERN = re.compile(r"v\d{4,}\Z")
_METADATA_FIELDS = {
    "model_type",
    "model_configuration",
    "source_experiment_run_id",
    "training_fingerprint",
    "split_seed",
    "model_seed",
    "warning_threshold",
    "validation_metrics",
    "baseline_validation_metrics",
    "feature_names",
    "git_commit",
    "library_versions",
}


class RegistryIntegrityError(ValueError):
    """Raised when a model artifact does not match its recorded digest."""


def _validate_version(version: str) -> str:
    if not isinstance(version, str) or not _VERSION_PATTERN.fullmatch(version):
        raise ValueError("Registry version must look like 'v0001'")
    return version


def _version_path(registry_dir: str | Path, version: str) -> Path:
    return Path(registry_dir).expanduser() / _validate_version(version)


def list_versions(registry_dir: str | Path = "registry") -> list[str]:
    """List complete registry versions in ascending numeric order."""
    root = Path(registry_dir).expanduser()
    if not root.exists():
        return []
    versions = [
        path.name
        for path in root.iterdir()
        if path.is_dir()
        and _VERSION_PATTERN.fullmatch(path.name)
        and (path / "model.joblib").is_file()
        and (path / "metadata.json").is_file()
    ]
    return sorted(versions, key=lambda name: int(name[1:]))


def _next_version(registry_dir: Path) -> str:
    registry_dir.mkdir(parents=True, exist_ok=True)
    numbers = [
        int(path.name[1:])
        for path in registry_dir.iterdir()
        if path.is_dir() and _VERSION_PATTERN.fullmatch(path.name)
    ]
    return f"v{max(numbers, default=0) + 1:04d}"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_model(
    model: Any,
    metadata: dict[str, Any],
    registry_dir: str | Path = "registry",
    *,
    version: str | None = None,
) -> str:
    """Save a fitted estimator under a new sequential version, never replacing one."""
    missing = sorted(_METADATA_FIELDS - set(metadata))
    if missing:
        raise ValueError(f"Missing registry metadata fields: {', '.join(missing)}")
    root = Path(registry_dir).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    selected_version = _validate_version(version) if version else _next_version(root)
    destination = root / selected_version
    try:
        destination.mkdir()
    except FileExistsError as exc:
        raise FileExistsError(
            f"Registry version already exists: {selected_version}"
        ) from exc

    try:
        with tempfile.NamedTemporaryFile(
            prefix=".model-", suffix=".tmp", dir=destination, delete=False
        ) as temp_file:
            model_temp = Path(temp_file.name)
        joblib.dump(model, model_temp)
        checksum = _sha256(model_temp)
        model_path = destination / "model.joblib"
        os.replace(model_temp, model_path)

        document = {
            **metadata,
            "registry_version": selected_version,
            "created_at_utc": datetime.now(UTC).isoformat(),
            "artifact_sha256": checksum,
        }
        metadata_temp = destination / ".metadata.json.tmp"
        metadata_temp.write_text(
            json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.replace(metadata_temp, destination / "metadata.json")
    except Exception:
        for temporary in destination.glob(".*.tmp"):
            temporary.unlink(missing_ok=True)
        raise
    return selected_version


def read_metadata(
    version: str, registry_dir: str | Path = "registry"
) -> dict[str, Any]:
    """Read metadata for one version, with available versions in missing errors."""
    path = _version_path(registry_dir, version)
    metadata_path = path / "metadata.json"
    if not metadata_path.is_file():
        available = list_versions(registry_dir)
        listing = ", ".join(available) if available else "none"
        raise FileNotFoundError(
            f"Registry version {version!r} is unavailable. "
            f"Available versions: {listing}"
        )
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise ValueError(f"Invalid registry metadata for {version}: {exc}") from exc
    if not isinstance(metadata, dict):
        raise ValueError(
            f"Invalid registry metadata for {version}: expected a JSON object"
        )
    return metadata


def verify_artifact(version: str, registry_dir: str | Path = "registry") -> bool:
    """Verify artifact SHA-256 against metadata without deserializing the model."""
    path = _version_path(registry_dir, version)
    metadata = read_metadata(version, registry_dir)
    artifact = path / "model.joblib"
    if not artifact.is_file():
        raise FileNotFoundError(
            f"Model artifact is missing for registry version {version}"
        )
    actual = _sha256(artifact)
    expected = metadata.get("artifact_sha256")
    if not isinstance(expected, str) or actual != expected:
        raise RegistryIntegrityError(
            f"Artifact checksum mismatch for {version}: "
            f"expected {expected!r}, got {actual}"
        )
    return True


def load_model(version: str, registry_dir: str | Path = "registry") -> Any:
    """Verify a specific artifact before deserialization, then load it."""
    verify_artifact(version, registry_dir)
    return joblib.load(_version_path(registry_dir, version) / "model.joblib")


def load_latest_model(registry_dir: str | Path = "registry") -> Any:
    """Load the most recently allocated complete version."""
    versions = list_versions(registry_dir)
    if not versions:
        raise FileNotFoundError(f"No model versions are available in {registry_dir}")
    return load_model(versions[-1], registry_dir)
