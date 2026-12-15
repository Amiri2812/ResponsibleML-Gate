from pathlib import Path

import mlflow
import pandas as pd
import pytest
import yaml

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from governance.documentation import evaluate_documentation

from registry.mlflow_registry import (
    MLflowRegistry,
    REGISTERED_MODEL_NAME,
    PRODUCTION_ALIAS
)


@pytest.fixture
def registry(tmp_path):

    old_tracking_uri = mlflow.get_tracking_uri()
    old_registry_uri = mlflow.get_registry_uri()

    instance = MLflowRegistry(
        storage_dir=tmp_path / "mlflow"
    )

    yield instance

    mlflow.set_tracking_uri(old_tracking_uri)
    mlflow.set_registry_uri(old_registry_uri)


@pytest.fixture
def candidate():
    """
    Small synthetic model for integration testing.
    """

    X = pd.DataFrame({
        "age": [20, 25, 30, 40, 45, 50],
        "hours-per-week": [20, 25, 30, 40, 45, 50]
    })

    y = pd.Series([0, 0, 0, 1, 1, 1])

    model = Pipeline([
        (
            "classifier",
            LogisticRegression(
                random_state=42
            )
        )
    ])

    model.fit(X, y)

    return {
        "candidate_id": "model_a",
        "model": model,
        "params": {
            "algorithm": "LogisticRegression",
            "random_state": 42
        },
        "X_train": X,
        "X_test": X,
        "y_test": y,
        "X_recent": X.copy(),
        "metadata": {
            "dataset": "Synthetic test dataset"
        }
    }


def create_model_card(tmp_path, candidate_id):

    card = {
        "model_name": candidate_id,
        "version": "1.0",
        "description": "Synthetic test model",
        "intended_use": "Unit testing",
        "training_data": {
            "dataset": "Synthetic dataset",
            "n_samples": 6
        },
        "metrics": {
            "accuracy": 0.85
        },
        "fairness": {
            "equal_opportunity_gap": 0.05
        },
        "limitations": [
            "Small synthetic dataset"
        ],
        "risks": [
            "Not suitable for real deployment"
        ],
        "monitoring": {
            "metric": "PSI"
        }
    }

    path = tmp_path / f"{candidate_id}.yaml"

    with path.open("w", encoding="utf-8") as file:

        yaml.safe_dump(card, file)

    return path


def create_controls(
    card_path,
    candidate_id,
    fairness_passed=True,
    drift_passed=True
):

    config_path = (
        Path(__file__).resolve().parents[1]
        / "config"
        / "thresholds.yaml"
    )

    with config_path.open(
        encoding="utf-8-sig"
    ) as file:

        config = yaml.safe_load(file)

    documentation = evaluate_documentation(
        card_path,
        config["documentation"]["required_fields"],
        candidate_id
    )

    psi = 0.12 if drift_passed else 0.45

    fairness_gap = (
        0.05 if fairness_passed else 0.25
    )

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
            "passed": drift_passed,
            "metrics": {
                "max_psi": psi,
                "psi_by_feature": {
                    "age": psi,
                    "hours-per-week": 0.08
                }
            },
            "thresholds": {
                "max_psi": 0.25
            },
            "message": (
                "Drift control passed"
                if drift_passed
                else "PSI threshold exceeded"
            )
        },
        {
            "name": "fairness",
            "passed": fairness_passed,
            "metrics": {
                "equal_opportunity_gap": fairness_gap
            },
            "thresholds": {
                "max_gap": 0.10
            },
            "message": (
                "Fairness control passed"
                if fairness_passed
                else "Fairness threshold exceeded"
            )
        },
        documentation
    ]


def test_registration_and_promotion(
    registry, candidate, tmp_path
):

    card_path = create_model_card(
        tmp_path, "model_a"
    )

    controls = create_controls(
        card_path, "model_a"
    )

    result = registry.register_candidate(
        candidate,
        controls,
        card_path
    )

    assert result["approved"] is True
    assert result["status"] == "APPROVED"
    assert result["promoted"] is False

    version = registry.client.get_model_version(
        REGISTERED_MODEL_NAME,
        result["version"]
    )

    assert version.tags[
        "candidate_id"
    ] == "model_a"

    # Verify tracked metrics.

    run = registry.client.get_run(
        result["run_id"]
    )

    assert run.data.metrics[
        "performance.accuracy"
    ] == pytest.approx(0.85)

    # Promote the approved candidate.

    promotion = registry.promote_candidate(
        result["version"]
    )

    assert promotion["promoted"] is True

    production = (
        registry.client.get_model_version_by_alias(
            REGISTERED_MODEL_NAME,
            PRODUCTION_ALIAS
        )
    )

    assert str(production.version) == result["version"]

    # Verify that the promoted model is usable.

    loaded_model = mlflow.sklearn.load_model(
        promotion["model_uri"]
    )

    predictions = loaded_model.predict(
        candidate["X_test"]
    )

    assert len(predictions) == len(
        candidate["X_test"]
    )


def test_blocked_models_cannot_be_promoted(
    registry, candidate, tmp_path
):

    # Register and promote Model A.

    card_a = create_model_card(
        tmp_path, "model_a"
    )

    result_a = registry.register_candidate(
        candidate,
        create_controls(card_a, "model_a"),
        card_a
    )

    registry.promote_candidate(
        result_a["version"]
    )

    # Register Model B with fairness failure.

    candidate_b = {
        **candidate,
        "candidate_id": "model_b"
    }

    card_b = create_model_card(
        tmp_path, "model_b"
    )

    result_b = registry.register_candidate(
        candidate_b,
        create_controls(
            card_b,
            "model_b",
            fairness_passed=False
        ),
        card_b
    )

    assert result_b["approved"] is False

    assert "fairness" in result_b["failed_controls"]

    with pytest.raises(PermissionError):

        registry.promote_candidate(
            result_b["version"]
        )

    # Register Model C with drift failure.

    candidate_c = {
        **candidate,
        "candidate_id": "model_c"
    }

    card_c = create_model_card(
        tmp_path, "model_c"
    )

    result_c = registry.register_candidate(
        candidate_c,
        create_controls(
            card_c,
            "model_c",
            drift_passed=False
        ),
        card_c
    )

    assert result_c["approved"] is False

    assert "drift" in result_c["failed_controls"]

    with pytest.raises(PermissionError):

        registry.promote_candidate(
            result_c["version"]
        )

    # Verify that the three models were registered.

    versions = registry.client.search_model_versions(
        f"name = '{REGISTERED_MODEL_NAME}'"
    )

    assert len(versions) == 3

    # Verify that production still points to Model A.

    production = (
        registry.client.get_model_version_by_alias(
            REGISTERED_MODEL_NAME,
            PRODUCTION_ALIAS
        )
    )

    assert str(production.version) == result_a["version"]

    assert production.tags[
        "candidate_id"
    ] == "model_a"