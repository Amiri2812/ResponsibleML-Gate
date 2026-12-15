from pathlib import Path

import pytest
import yaml

from governance.documentation import evaluate_documentation


@pytest.fixture
def required_fields():
    config_path = (
        Path(__file__).resolve().parents[1]
        / "config"
        / "thresholds.yaml"
    )

    with config_path.open(
        "r", encoding="utf-8-sig"
    ) as file:
        config = yaml.safe_load(file)

    return config["documentation"]["required_fields"]


@pytest.fixture
def valid_card():
    """
    Synthetic model card used only for unit tests.
    """

    return {
        "model_name": "model_a",
        "version": "1.0",
        "description": "Test classification model",
        "intended_use": "Academic testing",

        "training_data": {
            "dataset": "Synthetic test dataset",
            "n_samples": 100,
        },

        "metrics": {
            "accuracy": 0.85,
            "f1_score": 0.80,
        },

        "fairness": {
            "equal_opportunity_gap": 0.05,
        },

        "limitations": [
            "Limited test dataset"
        ],

        "risks": [
            "Potential data drift"
        ],

        "monitoring": {
            "enabled": True,
            "metric": "PSI",
        },
    }


def save_card(tmp_path, card):
    path = tmp_path / "model_card.yaml"

    with path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(card, file)

    return path


def test_complete_model_card(
    tmp_path, valid_card, required_fields
):
    path = save_card(tmp_path, valid_card)

    result = evaluate_documentation(
        path, required_fields, "model_a"
    )

    assert result["passed"] is True
    assert result["name"] == "documentation"
    assert result["metrics"]["valid_fields_count"] == 10


def test_missing_model_card(
    tmp_path, required_fields
):
    result = evaluate_documentation(
        tmp_path / "missing.yaml",
        required_fields,
        "model_a"
    )

    assert result["passed"] is False
    assert result["metrics"]["file_exists"] is False


def test_missing_required_field(
    tmp_path, valid_card, required_fields
):
    del valid_card["risks"]

    path = save_card(tmp_path, valid_card)

    result = evaluate_documentation(
        path, required_fields, "model_a"
    )

    assert result["passed"] is False
    assert "risks" in result["metrics"]["missing_fields"]


@pytest.mark.parametrize(
    "invalid_value",
    [None, "", "TODO", [], {}]
)
def test_invalid_field_value(
    tmp_path,
    valid_card,
    required_fields,
    invalid_value
):
    valid_card["limitations"] = invalid_value

    path = save_card(tmp_path, valid_card)

    result = evaluate_documentation(
        path, required_fields, "model_a"
    )

    assert result["passed"] is False
    assert "limitations" in result["metrics"]["invalid_fields"]


def test_incomplete_nested_metrics(
    tmp_path, valid_card, required_fields
):
    valid_card["metrics"]["accuracy"] = None

    path = save_card(tmp_path, valid_card)

    result = evaluate_documentation(
        path, required_fields, "model_a"
    )

    assert result["passed"] is False
    assert "metrics" in result["metrics"]["invalid_fields"]


def test_invalid_yaml(
    tmp_path, required_fields
):
    path = tmp_path / "invalid.yaml"

    path.write_text(
        "metrics: [invalid",
        encoding="utf-8"
    )

    result = evaluate_documentation(
        path, required_fields, "model_a"
    )

    assert result["passed"] is False
    assert result["metrics"]["valid_yaml"] is False


def test_wrong_model_identity(
    tmp_path, valid_card, required_fields
):
    path = save_card(tmp_path, valid_card)

    result = evaluate_documentation(
        path, required_fields, "model_b"
    )

    assert result["passed"] is False
    assert result["metrics"]["identity_valid"] is False


def test_zero_and_false_are_valid(
    tmp_path, valid_card, required_fields
):
    valid_card["fairness"]["equal_opportunity_gap"] = 0.0
    valid_card["monitoring"]["enabled"] = False

    path = save_card(tmp_path, valid_card)

    result = evaluate_documentation(
        path, required_fields, "model_a"
    )

    assert result["passed"] is True


def test_non_finite_metric(
    tmp_path, valid_card, required_fields
):
    valid_card["metrics"]["accuracy"] = float("nan")

    path = save_card(tmp_path, valid_card)

    result = evaluate_documentation(
        path, required_fields, "model_a"
    )

    assert result["passed"] is False
    assert "metrics" in result["metrics"]["invalid_fields"]


def test_invalid_configuration(
    tmp_path, valid_card
):
    path = save_card(tmp_path, valid_card)

    result = evaluate_documentation(
        path, [], "model_a"
    )

    assert result["passed"] is False 