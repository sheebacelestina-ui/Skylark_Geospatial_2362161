"""Validate the public JSON schemas and exact manifest-scene coverage."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from jsonschema import Draft202012Validator


NUMERIC_FIELDS = ("pixel_x", "pixel_y", "longitude", "latitude", "confidence")


class ContractError(ValueError):
    """A deterministic, candidate-actionable contract failure."""


def json_path(parts: object) -> str:
    result = "$"
    for part in parts:
        result += f"[{part}]" if isinstance(part, int) else f".{part}"
    return result


def load_strict_json(path: Path) -> object:
    def reject_constant(value: str) -> None:
        raise ContractError(f"{path}: non-finite JSON constant {value!r} is not allowed")

    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle, parse_constant=reject_constant)
    except json.JSONDecodeError as exc:
        raise ContractError(f"{path}: invalid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}") from exc


def validate_schema(instance: object, schema: object, label: str) -> None:
    validator = Draft202012Validator(schema)
    errors = sorted(
        validator.iter_errors(instance),
        key=lambda error: tuple(str(part) for part in error.absolute_path),
    )
    if errors:
        error = errors[0]
        raise ContractError(
            f"{label} schema error at {json_path(error.absolute_path)}: {error.message}"
        )


def validate_contract(predictions_path: Path, manifest_path: Path, schema_dir: Path) -> None:
    manifest = load_strict_json(manifest_path)
    predictions = load_strict_json(predictions_path)
    input_schema = load_strict_json(schema_dir / "input_manifest.schema.json")
    prediction_schema = load_strict_json(schema_dir / "predictions.schema.json")
    validate_schema(manifest, input_schema, "manifest")
    validate_schema(predictions, prediction_schema, "predictions")

    manifest_ids = [scene["scene_id"] for scene in manifest["scenes"]]
    duplicate_manifest = sorted({scene_id for scene_id in manifest_ids if manifest_ids.count(scene_id) > 1})
    if duplicate_manifest:
        raise ContractError(f"manifest has duplicate scene IDs: {duplicate_manifest}")

    prediction_ids = [scene["scene_id"] for scene in predictions["scenes"]]
    duplicate_predictions = sorted(
        {scene_id for scene_id in prediction_ids if prediction_ids.count(scene_id) > 1}
    )
    if duplicate_predictions:
        raise ContractError(f"predictions have duplicate scene IDs: {duplicate_predictions}")
    unknown = sorted(set(prediction_ids) - set(manifest_ids))
    if unknown:
        raise ContractError(f"predictions contain unknown scene IDs: {unknown}")
    missing = sorted(set(manifest_ids) - set(prediction_ids))
    if missing:
        raise ContractError(f"predictions are missing manifest scene IDs: {missing}")
    if len(prediction_ids) != len(manifest_ids):
        raise ContractError("predictions must cover every manifest scene exactly once")

    for scene_index, scene in enumerate(predictions["scenes"]):
        for detection_index, detection in enumerate(scene["detections"]):
            for field in NUMERIC_FIELDS:
                value = detection[field]
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ContractError(
                        f"predictions.scenes[{scene_index}].detections[{detection_index}].{field} "
                        "must be a number, not a boolean or other type"
                    )
                if not math.isfinite(value):
                    raise ContractError(
                        f"predictions.scenes[{scene_index}].detections[{detection_index}].{field} "
                        "must be finite"
                    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    try:
        validate_contract(args.predictions, args.manifest, Path(__file__).resolve().parent / "schemas")
    except (ContractError, OSError) as exc:
        print(f"validation failed: {exc}", file=sys.stderr)
        return 1
    print("predictions valid: schemas and exact manifest-scene coverage passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
