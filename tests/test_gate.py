import pytest

from governance.gate import evaluate_gate


@pytest.fixture
def valid_controls():
    """
    Synthetic control results used for unit testing.
    """

    return [
        {
            "name": "performance",
            "passed": True,
            "metrics": {
                "accuracy": 0.85
            },
            "thresholds": {
                "min_accuracy": 0.80
            },
            "message": "Performance control passed"
        },
        {
            "name": "drift",
            "passed": True,
            "metrics": {
                "max_psi": 0.12,
                "psi_by_feature": {
                    "age": 0.12,
                    "hours-per-week": 0.08
                }
            },
            "thresholds": {
                "max_psi": 0.25
            },
            "message": "Drift control passed"
        },
        {
            "name": "fairness",
            "passed": True,
            "metrics": {
                "equal_opportunity_gap": 0.05
            },
            "thresholds": {
                "max_gap": 0.10
            },
            "message": "Fairness control passed"
        },
        {
            "name": "documentation",
            "passed": True,
            "metrics": {
                "file_exists": True,
                "valid_yaml": True,
                "identity_valid": True,
                "required_fields_count": 10,
                "valid_fields_count": 10,
                "missing_fields": [],
                "invalid_fields": []
            },
            "thresholds": {
                "required_fields": [
                    "model_name",
                    "version",
                    "description",
                    "intended_use",
                    "training_data",
                    "metrics",
                    "fairness",
                    "limitations",
                    "risks",
                    "monitoring"
                ]
            },
            "message": "Documentation control passed"
        }
    ]


def test_all_controls_pass(valid_controls):

    result = evaluate_gate(valid_controls)

    assert result["approved"] is True
    assert result["status"] == "APPROVED"
    assert result["passed_controls"] == 4
    assert result["total_controls"] == 4
    assert result["failed_controls"] == []
    assert result["errors"] == []


def test_fairness_failure(valid_controls):

    valid_controls[2]["passed"] = False

    valid_controls[2]["metrics"][
        "equal_opportunity_gap"
    ] = 0.25

    valid_controls[2]["message"] = "Fairness threshold exceeded"

    result = evaluate_gate(valid_controls)

    assert result["approved"] is False
    assert result["status"] == "BLOCKED"
    assert result["passed_controls"] == 3
    assert "fairness" in result["failed_controls"]


def test_drift_failure(valid_controls):

    valid_controls[1]["passed"] = False

    valid_controls[1]["metrics"]["max_psi"] = 0.45

    valid_controls[1]["metrics"][
        "psi_by_feature"
    ]["age"] = 0.45

    valid_controls[1]["message"] = "PSI threshold exceeded"

    result = evaluate_gate(valid_controls)

    assert result["approved"] is False
    assert result["status"] == "BLOCKED"
    assert "drift" in result["failed_controls"]


def test_multiple_failures(valid_controls):

    valid_controls[0]["passed"] = False
    valid_controls[2]["passed"] = False

    result = evaluate_gate(valid_controls)

    assert result["approved"] is False
    assert result["passed_controls"] == 2

    assert set(result["failed_controls"]) == {
        "performance",
        "fairness"
    }


def test_missing_control(valid_controls):

    valid_controls.pop()

    result = evaluate_gate(valid_controls)

    assert result["approved"] is False
    assert "documentation" in result["failed_controls"]


def test_duplicate_control(valid_controls):

    valid_controls.append(
        valid_controls[0].copy()
    )

    result = evaluate_gate(valid_controls)

    assert result["approved"] is False
    assert "performance" in result["failed_controls"]


def test_invalid_passed_value(valid_controls):

    valid_controls[0]["passed"] = "True"

    result = evaluate_gate(valid_controls)

    assert result["approved"] is False
    assert "performance" in result["failed_controls"]


def test_missing_required_metric(valid_controls):

    valid_controls[0]["metrics"] = {}

    result = evaluate_gate(valid_controls)

    assert result["approved"] is False
    assert "performance" in result["failed_controls"]


def test_non_finite_metric(valid_controls):

    valid_controls[0]["metrics"]["accuracy"] = float("nan")

    result = evaluate_gate(valid_controls)

    assert result["approved"] is False
    assert "performance" in result["failed_controls"]


def test_unexpected_control(valid_controls):

    valid_controls.append({
        "name": "unknown_control",
        "passed": True
    })

    result = evaluate_gate(valid_controls)

    assert result["approved"] is False
    assert result["errors"]


def test_empty_controls():

    result = evaluate_gate([])

    assert result["approved"] is False
    assert result["passed_controls"] == 0
    assert len(result["failed_controls"]) == 4


def test_invalid_input():

    result = evaluate_gate(None)

    assert result["approved"] is False
    assert result["status"] == "BLOCKED"


def test_invalid_documentation(valid_controls):

    valid_controls[3]["metrics"]["identity_valid"] = False

    result = evaluate_gate(valid_controls)

    assert result["approved"] is False
    assert "documentation" in result["failed_controls"]


def test_undefined_failed_metric(valid_controls):

    valid_controls[2]["passed"] = False

    valid_controls[2]["metrics"][
        "equal_opportunity_gap"
    ] = None

    valid_controls[2]["message"] = "Fairness metric undefined"

    result = evaluate_gate(valid_controls)

    assert result["approved"] is False
    assert "fairness" in result["failed_controls"]
    assert len(result["controls"]) == 4