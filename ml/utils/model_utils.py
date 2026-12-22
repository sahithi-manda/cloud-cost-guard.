"""Versioned model bundle serialization with SHA-256 integrity checks (Sprint 11)."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib

MANIFEST_FILENAME = "latest_manifest.json"


def _compute_sha256(file_path: Path) -> str:
    """Compute hex SHA-256 digest of a saved artifact file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_model_bundle(
    bundle: dict[str, Any],
    models_dir: Path,
    version: str,
    metadata: dict[str, Any],
) -> dict[str, Path]:
    """Persist a versioned joblib artifact, metadata JSON, and latest manifest.

    Args:
        bundle: Serializable Python dictionary containing selected model names,
            thresholds, and schema expectations.
        models_dir: Target directory (e.g., ``ml/trained_models``).
        version: Version label (e.g., ``"v1"`` or ``"20261222_v1"``).
        metadata: Extra JSON-serializable training info (metrics, seed, disclaimer).

    Raises:
        ValueError: If ``version`` is blank or contains unsafe path characters.
    """
    clean_ver = version.strip()
    if not clean_ver or any(ch in clean_ver for ch in ("/", "\\", "..", " ")):
        raise ValueError(f"Invalid model version identifier: '{version}'.")

    models_dir.mkdir(parents=True, exist_ok=True)
    artifact_name = f"cloud_cost_guard_{clean_ver}.joblib"
    metadata_name = f"cloud_cost_guard_{clean_ver}_metadata.json"

    artifact_path = models_dir / artifact_name
    metadata_path = models_dir / metadata_name
    manifest_path = models_dir / MANIFEST_FILENAME

    joblib.dump(bundle, artifact_path)
    sha256_hex = _compute_sha256(artifact_path)

    full_metadata: dict[str, Any] = {
        "version": clean_ver,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "artifact_filename": artifact_name,
        "artifact_sha256": sha256_hex,
        **metadata,
    }
    metadata_path.write_text(json.dumps(full_metadata, indent=2), encoding="utf-8")

    manifest = {
        "latest_version": clean_ver,
        "artifact_filename": artifact_name,
        "metadata_filename": metadata_name,
        "artifact_sha256": sha256_hex,
        "updated_at_utc": full_metadata["saved_at_utc"],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return {
        "artifact": artifact_path,
        "metadata": metadata_path,
        "manifest": manifest_path,
    }


def load_latest_bundle(models_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load the latest versioned artifact bundle and verify its SHA-256 hash.

    Returns:
        Tuple of ``(bundle, metadata)``.

    Raises:
        FileNotFoundError: If manifest, artifact, or metadata file is missing.
        ValueError: If the artifact SHA-256 digest does not match metadata.
    """
    manifest_path = models_dir / MANIFEST_FILENAME
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Missing model manifest at {manifest_path}. "
            "Run: python -m ml.pipelines.training_pipeline"
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifact_path = models_dir / manifest["artifact_filename"]
    metadata_path = models_dir / manifest["metadata_filename"]

    if not artifact_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(f"Artifact or metadata missing in {models_dir}.")

    actual_sha = _compute_sha256(artifact_path)
    expected_sha = str(manifest["artifact_sha256"])
    if actual_sha != expected_sha:
        raise ValueError(
            f"Model artifact integrity check failed for {artifact_path.name}! "
            f"Expected SHA-256 {expected_sha}, got {actual_sha}."
        )

    bundle = joblib.load(artifact_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return bundle, metadata