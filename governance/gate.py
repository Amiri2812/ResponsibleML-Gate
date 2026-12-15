import json


REQUIRED_CONTROLS = (
    "performance",
    "drift",
    "fairness",
    "documentation",
)


def _is_number(value):
    """
    Check whether a value is numeric.
    Boolean values are not accepted as metrics.
    """

    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
    )


def _validate_control(control):
    """
    Validate the structure and required metrics
    of a control result.

    Return None if valid, otherwise an error message.
    """

    if type(control.get("passed")) is not bool:
        return "Invalid or missing passed value."

    if not isinstance(control.get("metrics"), dict):
        return "Invalid or missing metrics."

    if not isinstance(control.get("thresholds"), dict):
        return "Invalid or missing thresholds."

    message = control.get("message")

    if not isinstance(message, str) or not message.strip():
        return "Invalid or missing message."

    # Check JSON compatibility and reject NaN/infinity.

    try:
        json.dumps(control, allow_nan=False)

    except (TypeError, ValueError, OverflowError):
        return "Control contains invalid or non-serializable values."

    # A failed control may contain unavailable metrics.
    # It will still block the candidate.

    if not control["passed"]:
        return None

    name = control["name"]
    metrics = control["metrics"]

    if not control["thresholds"]:
        return "Applied thresholds are missing."

    # Validate required performance metrics.

    if name == "performance":
        accuracy = metrics.get("accuracy")

        if not _is_number(accuracy) or not 0 <= accuracy <= 1:
            return "Invalid or missing accuracy."

    # Validate required drift metrics.

    elif name == "drift":
        max_psi = metrics.get("max_psi")
        psi_by_feature = metrics.get("psi_by_feature")

        if not _is_number(max_psi) or max_psi < 0:
            return "Invalid or missing maximum PSI."

        if not isinstance(psi_by_feature, dict) or not psi_by_feature:
            return "Missing PSI values by feature."

        for feature, psi in psi_by_feature.items():
            if not _is_number(psi) or psi < 0:
                return f"Invalid PSI for feature: {feature}"

    # Validate required fairness metrics.

    elif name == "fairness":
        gap = metrics.get("equal_opportunity_gap")

        if not _is_number(gap) or not 0 <= gap <= 1:
            return "Invalid or missing equal opportunity gap."

    # Validate documentation status.

    elif name == "documentation":

        required_flags = (
            "file_exists",
            "valid_yaml",
            "identity_valid",
        )

        for flag in required_flags:
            if metrics.get(flag) is not True:
                return f"Invalid documentation status: {flag}"

        required_count = metrics.get("required_fields_count")
        valid_count = metrics.get("valid_fields_count")

        if (
            type(required_count) is not int
            or type(valid_count) is not int
            or required_count <= 0
            or valid_count != required_count
        ):
            return "Model card fields are incomplete."

    return None


def evaluate_gate(control_results: list[dict]) -> dict:
    """
    Evaluate the four governance controls.

    A candidate is approved only when all required
    controls are present, valid and successful.
    """

    result = {
        "approved": False,
        "status": "BLOCKED",
        "passed_controls": 0,
        "total_controls": len(REQUIRED_CONTROLS),
        "failed_controls": [],
        "controls": [],
        "errors": [],
    }

    # 1. Validate the input.

    if not isinstance(control_results, list):

        result["failed_controls"] = list(REQUIRED_CONTROLS)

        result["errors"].append(
            "Control results must be provided as a list."
        )

        return result

    # 2. Group results by control name.

    grouped_controls = {
        name: [] for name in REQUIRED_CONTROLS
    }

    for control in control_results:

        if not isinstance(control, dict):
            result["errors"].append(
                "A control result is not a dictionary."
            )
            continue

        name = control.get("name")

        if not isinstance(name, str) or name not in REQUIRED_CONTROLS:

            result["errors"].append(
                f"Unexpected control: {name}"
            )

            continue

        grouped_controls[name].append(control)

    # 3. Evaluate each required control.

    for name in REQUIRED_CONTROLS:

        matches = grouped_controls[name]

        # Missing control.

        if not matches:

            result["failed_controls"].append(name)

            result["errors"].append(
                f"{name}: missing control."
            )

            continue

        # Duplicate control.

        if len(matches) > 1:

            result["failed_controls"].append(name)

            result["errors"].append(
                f"{name}: duplicate control."
            )

            continue

        control = matches[0]

        # Invalid control structure.

        validation_error = _validate_control(control)

        if validation_error is not None:

            result["failed_controls"].append(name)

            result["errors"].append(
                f"{name}: {validation_error}"
            )

            continue

        result["controls"].append(control)

        # Check the control decision.

        if control["passed"]:

            result["passed_controls"] += 1

        else:

            result["failed_controls"].append(name)

            result["errors"].append(
                f"{name}: {control['message']}"
            )

    # 4. Make the final governance decision.

    if (
        result["passed_controls"] == result["total_controls"]
        and not result["failed_controls"]
        and not result["errors"]
    ):

        result["approved"] = True
        result["status"] = "APPROVED"

    return result