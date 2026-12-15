from pathlib import Path
import math

import yaml


PLACEHOLDERS = {
    "todo",
    "tbd",
    "placeholder",
    "unknown",
    "n/a",
    "none",
    "null",
    "to be completed",
    "not implemented",
    "a completer",
    "à compléter",
}


def _is_valid_value(value):
    """
    Check that a value is complete and valid.
    """

    if value is None:
        return False

    if isinstance(value, str):
        normalized = value.strip().lower()

        if not normalized:
            return False

        if normalized in PLACEHOLDERS:
            return False

        if normalized.startswith(
            ("todo:", "tbd:", "placeholder:")
        ):
            return False

        return True

    if isinstance(value, bool):
        return True

    if isinstance(value, int):
        return True

    if isinstance(value, float):
        return math.isfinite(value)

    if isinstance(value, list):
        return bool(value) and all(
            _is_valid_value(item)
            for item in value
        )

    if isinstance(value, dict):
        return bool(value) and all(
            _is_valid_value(key)
            and _is_valid_value(item)
            for key, item in value.items()
        )

    return False


def evaluate_documentation(
    card_path,
    required_fields,
    candidate_id
) -> dict:
    """
    Evaluate the completeness and validity
    of a candidate model card.
    """

    result = {
        "name": "documentation",
        "passed": False,
        "metrics": {
            "file_exists": False,
            "valid_yaml": False,
            "required_fields_count": 0,
            "valid_fields_count": 0,
            "missing_fields": [],
            "invalid_fields": [],
            "identity_valid": False,
        },
        "thresholds": {
            "required_fields": [],
        },
        "message": "",
    }

    metrics = result["metrics"]

    # 1. Validate the control configuration

    if (
        not isinstance(required_fields, list)
        or not required_fields
        or not all(
            isinstance(field, str) and field.strip()
            for field in required_fields
        )
        or len(set(required_fields)) != len(required_fields)
        or "model_name" not in required_fields
    ):
        result["message"] = "Invalid required fields configuration."
        return result

    if not isinstance(candidate_id, str) or not candidate_id.strip():
        result["message"] = "Invalid candidate identifier."
        return result

    result["thresholds"]["required_fields"] = required_fields
    metrics["required_fields_count"] = len(required_fields)

    # 2. Check whether the model card exists

    try:
        path = Path(card_path)

        if not path.is_file():
            result["message"] = f"Model card not found: {path}"
            return result

        metrics["file_exists"] = True

        # 3. Read and parse the YAML file

        with path.open("r", encoding="utf-8-sig") as file:
            card = yaml.safe_load(file)

    except (OSError, TypeError, ValueError, yaml.YAMLError) as error:
        result["message"] = f"Unable to read model card: {error}"
        return result

    if not isinstance(card, dict):
        result["message"] = "Model card must contain a YAML mapping."
        return result

    metrics["valid_yaml"] = True

    # 4. Check required fields

    try:
        for field in required_fields:

            if field not in card:
                metrics["missing_fields"].append(field)

            elif not _is_valid_value(card[field]):
                metrics["invalid_fields"].append(field)

            else:
                metrics["valid_fields_count"] += 1

    except RecursionError:
        result["message"] = "Invalid recursive model card content."
        return result

    # 5. Check candidate identity

    metrics["identity_valid"] = (
        card.get("model_name") == candidate_id
    )

    # 6. Determine the final decision

    problems = []

    if metrics["missing_fields"]:
        problems.append(
            "Missing fields: "
            + ", ".join(metrics["missing_fields"])
        )

    if metrics["invalid_fields"]:
        problems.append(
            "Invalid or incomplete fields: "
            + ", ".join(metrics["invalid_fields"])
        )

    if not metrics["identity_valid"]:
        problems.append(
            f"Model identity does not match {candidate_id}"
        )

    if problems:
        result["message"] = "; ".join(problems)
        return result

    result["passed"] = True
    result["message"] = "Model card is complete and valid."

    return result