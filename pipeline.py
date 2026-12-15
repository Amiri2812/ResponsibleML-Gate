import argparse
import json
import math
from pathlib import Path
from datetime import datetime, timezone

import yaml

from src.scenarios import build_candidates

from governance.performance import evaluate_performance
from governance.drift import evaluate_drift
from governance.fairness import evaluate_fairness
from governance.documentation import evaluate_documentation

from governance.gate import evaluate_gate

from registry.mlflow_registry import MLflowRegistry


# ==========================================================
# Configuration
# ==========================================================

ROOT = Path(__file__).resolve().parent

CONFIG_PATH = ROOT / "config" / "thresholds.yaml"

ARTIFACTS_DIR = ROOT / "artifacts"

CARDS_DIR = ARTIFACTS_DIR / "model_cards"

RESULTS_PATH = ARTIFACTS_DIR / "results.json"

REPORT_PATH = ROOT / "reports" / "decision_report.md"


EXPECTED_FAILURES = {
    "model_a": set(),
    "model_b": {"fairness"},
    "model_c": {"drift"},
}


def load_config():
    """Load governance configuration."""

    with CONFIG_PATH.open(
        encoding="utf-8-sig"
    ) as file:
        return yaml.safe_load(file)


# ==========================================================
# Governance controls
# ==========================================================

def failed_control(name, thresholds, error):
    """Return a blocked control when evaluation fails."""

    return {
        "name": name,
        "passed": False,
        "metrics": {},
        "thresholds": thresholds,
        "message": str(error)
    }


def run_control(name, function, thresholds, *args, **kwargs):
    """Execute a control safely."""

    try:
        result = function(*args, **kwargs)

        if not isinstance(result, dict):
            raise ValueError("Invalid control result.")

        if result.get("name") != name:
            raise ValueError("Incorrect control name.")

        if type(result.get("passed")) is not bool:
            raise ValueError("Invalid control decision.")

        json.dumps(result, allow_nan=False)

        return result

    except Exception as error:

        return failed_control(
            name,
            thresholds,
            error
        )


def is_valid_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def verify_numeric_control(control, metric, threshold, minimum=False):
    """
    Verify consistency between the reported decision
    and the configured threshold.
    """

    if control["passed"] is not True:
        return control

    value = control.get("metrics", {}).get(metric)

    if not is_valid_number(value):
        control["passed"] = False
        control["message"] = f"Invalid metric: {metric}"
        return control

    compliant = (
        value >= threshold
        if minimum
        else value <= threshold
    )

    if not compliant:

        control["passed"] = False

        control["message"] = (
            f"Inconsistent decision: "
            f"{metric}={value}, threshold={threshold}"
        )

    return control


def evaluate_ml_controls(candidate, config):
    """Evaluate performance, drift and fairness."""

    model = candidate["model"]

    X_test = candidate["X_test"]
    y_test = candidate["y_test"]

    min_accuracy = config["performance"]["min_accuracy"]

    max_psi = config["drift"]["max_psi"]

    max_gap = config["fairness"][
        "max_equal_opportunity_gap"
    ]

    # Generate predictions

    y_pred = model.predict(X_test)

    # 1. Performance

    performance = run_control(
        "performance",
        evaluate_performance,
        {"min_accuracy": min_accuracy},
        y_test,
        y_pred,
        min_accuracy=min_accuracy
    )

    performance = verify_numeric_control(
        performance,
        "accuracy",
        min_accuracy,
        minimum=True
    )

    # 2. Data drift

    drift = run_control(
        "drift",
        evaluate_drift,
        {"max_psi": max_psi},
        candidate["X_train"],
        candidate["X_recent"],
        max_psi=max_psi
    )

    drift = verify_numeric_control(
        drift,
        "max_psi",
        max_psi
    )

    # Verify consistency of the maximum PSI

    if drift["passed"]:

        psi_values = drift.get("metrics", {}).get(
            "psi_by_feature", {}
        )

        reported_max = drift.get("metrics", {}).get(
            "max_psi"
        )

        valid_psi = (
            isinstance(psi_values, dict)
            and bool(psi_values)
            and all(
                is_valid_number(value) and value >= 0
                for value in psi_values.values()
            )
        )

        if not valid_psi or not math.isclose(
            reported_max,
            max(psi_values.values()),
            rel_tol=1e-6,
            abs_tol=1e-9
        ):
            drift["passed"] = False
            drift["message"] = "Inconsistent PSI metrics."

    # 3. Fairness

    fairness = run_control(
        "fairness",
        evaluate_fairness,
        {"max_gap": max_gap},
        y_test,
        y_pred,
        candidate["sensitive_features"],
        max_gap=max_gap
    )

    fairness = verify_numeric_control(
        fairness,
        "equal_opportunity_gap",
        max_gap
    )

    return [performance, drift, fairness]


# ==========================================================
# Model cards
# ==========================================================

def generate_model_card(candidate, controls):
    """Complete a model card with actual model information."""

    candidate_id = candidate["candidate_id"]

    template_path = (
        ROOT / "model_cards" / f"{candidate_id}.yaml"
    )

    with template_path.open(
        encoding="utf-8-sig"
    ) as file:
        card = yaml.safe_load(file)

    results = {
        control["name"]: control
        for control in controls
    }

    performance_metrics = results["performance"]["metrics"]

    fairness_metrics = results["fairness"]["metrics"]

    drift_metrics = results["drift"]["metrics"]

    # Complete training data information

    card["training_data"]["n_samples"] = len(
        candidate["X_train"]
    )

    card["training_data"]["features"] = [
        str(column)
        for column in candidate["X_train"].columns
    ]

    # Add actual performance metrics

    card["metrics"] = {
        "accuracy": performance_metrics.get("accuracy")
    }

    for metric in ["precision", "recall", "f1_score"]:

        if metric in performance_metrics:

            card["metrics"][metric] = (
                performance_metrics[metric]
            )

    # Add actual fairness metrics

    sensitive = candidate["sensitive_features"]

    if hasattr(sensitive, "columns"):

        sensitive_attribute = [
            str(column)
            for column in sensitive.columns
        ]

    else:

        sensitive_attribute = (
            getattr(sensitive, "name", None)
            or card["fairness"]["sensitive_attribute"]
        )

    card["fairness"] = {
        "sensitive_attribute": sensitive_attribute,
        "equal_opportunity_gap": fairness_metrics.get(
            "equal_opportunity_gap"
        )
    }

    if "demographic_parity_gap" in fairness_metrics:

        card["fairness"]["demographic_parity_gap"] = (
            fairness_metrics["demographic_parity_gap"]
        )

    # Add actual drift information

    card["drift"] = {
        "max_psi": drift_metrics.get("max_psi"),
        "psi_by_feature": drift_metrics.get(
            "psi_by_feature", {}
        )
    }

    # Save completed card separately from its template

    CARDS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    card_path = CARDS_DIR / f"{candidate_id}.yaml"

    with card_path.open(
        "w", encoding="utf-8"
    ) as file:

        yaml.safe_dump(
            card,
            file,
            sort_keys=False,
            allow_unicode=True
        )

    return card_path


# ==========================================================
# Candidate evaluation
# ==========================================================

def process_candidate(candidate, config, registry):
    """Evaluate and register one candidate."""

    candidate_id = candidate["candidate_id"]

    print("\n" + "=" * 60)
    print(f"Processing candidate: {candidate_id}")
    print("=" * 60)

    # 1. Calculate the three ML controls

    controls = evaluate_ml_controls(
        candidate,
        config
    )

    # 2. Generate and validate the model card

    required_fields = config[
        "documentation"
    ]["required_fields"]

    card_path = CARDS_DIR / f"{candidate_id}.yaml"

    try:

        # Prevent reuse of a card from an older execution

        card_path.unlink(missing_ok=True)

        card_path = generate_model_card(
            candidate,
            controls
        )

        documentation = run_control(
            "documentation",
            evaluate_documentation,
            {"required_fields": required_fields},
            card_path,
            required_fields,
            candidate_id
        )

    except Exception as error:

        documentation = failed_control(
            "documentation",
            {"required_fields": required_fields},
            error
        )

    controls.append(documentation)

    # 3. Display control results

    for control in controls:

        status = (
            "PASS"
            if control["passed"]
            else "FAIL"
        )

        print(
            f"[{status}] "
            f"{control['name']}: "
            f"{control['message']}"
        )

    # 4. Apply the governance gate

    decision = evaluate_gate(controls)

    print(f"\nDecision: {decision['status']}")

    # 5. Register the candidate in MLflow

    result = registry.register_candidate(
        candidate=candidate,
        control_results=controls,
        card_path=card_path
    )

    print(f"MLflow run: {result['run_id']}")
    print(f"Registered version: {result['version']}")

    return result


# ==========================================================
# Expected decisions
# ==========================================================

def matches_expected_decision(result):
    """Verify the experimental scenario outcome."""

    candidate_id = result["candidate_id"]

    expected = EXPECTED_FAILURES[candidate_id]

    actual = set(result["failed_controls"])

    expected_status = (
        "BLOCKED"
        if expected
        else "APPROVED"
    )

    return (
        result["status"] == expected_status
        and actual == expected
    )


# ==========================================================
# Reports
# ==========================================================

def generate_reports(
    results,
    mode,
    execution_errors,
    success
):
    """Save machine-readable and human-readable results."""

    ARTIFACTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now(
        timezone.utc
    ).isoformat()

    summary = {
        "project": "ResponsibleML Gate",
        "timestamp": timestamp,
        "mode": mode,
        "success": success,
        "candidates": results,
        "execution_errors": execution_errors
    }

    # JSON report

    with RESULTS_PATH.open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )

    # Markdown report

    lines = [
        "# ResponsibleML Gate - Decision Report",
        "",
        f"Execution: {timestamp}",
        f"Mode: {mode}",
        f"Execution successful: {success}",
        "",
        "## Governance results",
        "",
        "| Candidate | Version | Decision | Failed controls | Promoted |",
        "|---|---|---|---|---|"
    ]

    for result in results:

        failed = ", ".join(
            result["failed_controls"]
        ) or "None"

        promoted = (
            "Yes"
            if result["promoted"]
            else "No"
        )

        lines.append(
            f"| {result['candidate_id']} "
            f"| {result['version']} "
            f"| {result['status']} "
            f"| {failed} "
            f"| {promoted} |"
        )

    # Detailed results for each candidate

    for result in results:

        lines.extend([
            "",
            f"## Candidate: {result['candidate_id']}",
            "",
            f"- Decision: {result['status']}",
            f"- MLflow run: {result['run_id']}",
            f"- Expected scenario: "
            f"{result['expected_match']}",
            ""
        ])

        for control in result["decision"]["controls"]:

            status = (
                "PASS"
                if control["passed"]
                else "FAIL"
            )

            lines.extend([
                f"### {control['name']} - {status}",
                "",
                f"Message: {control['message']}",
                "",
                "```json",
                json.dumps(
                    control["metrics"],
                    indent=2,
                    ensure_ascii=False
                ),
                "```",
                ""
            ])

        for error in result["decision"]["errors"]:

            lines.append(f"- Governance error: {error}")

    # Final conclusion

    lines.extend([
        "",
        "## Final decision",
        ""
    ])

    promoted_models = [
        result for result in results
        if result["promoted"]
    ]

    if promoted_models:

        for result in promoted_models:

            lines.append(
                f"- {result['candidate_id']} "
                f"(version {result['version']}) "
                "was promoted to production."
            )

    else:

        lines.append(
            "No new model was promoted during this execution."
        )

    if execution_errors:

        lines.extend([
            "",
            "## Execution errors",
            ""
        ])

        for error in execution_errors:

            lines.append(f"- {error}")

    lines.extend([
        "",
        "## Limitations",
        "",
        "- Governance thresholds are experimental.",
        "- Fairness metrics do not guarantee absence of bias.",
        "- PSI measures distribution changes, not concept drift.",
        "- Production deployment is simulated through an MLflow alias.",
        "- The system is intended for academic demonstration."
    ])

    REPORT_PATH.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    print(f"\nJSON report: {RESULTS_PATH}")
    print(f"Decision report: {REPORT_PATH}")


# ==========================================================
# Global pipeline
# ==========================================================

def run_pipeline(candidate_filter=None):

    print("=" * 60)
    print("ResponsibleML Gate - MLOps Pipeline")
    print("=" * 60)

    config = load_config()

    registry = MLflowRegistry()

    results = []
    execution_errors = []

    mode = (
        "individual"
        if candidate_filter
        else "demonstration"
    )

    # 1. Build candidate models

    candidates = build_candidates(
        random_state=config["project"]["random_state"]
    )

    candidate_ids = [
        candidate["candidate_id"]
        for candidate in candidates
    ]

    if (
        len(candidate_ids) != 3
        or set(candidate_ids) != set(EXPECTED_FAILURES)
    ):

        raise ValueError(
            "Expected exactly model_a, model_b and model_c."
        )

    if candidate_filter:

        candidates = [
            candidate
            for candidate in candidates
            if candidate["candidate_id"] == candidate_filter
        ]

    # 2. Evaluate and register selected candidates

    for candidate in candidates:

        try:

            result = process_candidate(
                candidate,
                config,
                registry
            )

            result["expected_match"] = (
                matches_expected_decision(result)
            )

            results.append(result)

        except Exception as error:

            message = (
                f"{candidate['candidate_id']}: {error}"
            )

            execution_errors.append(message)

            print(f"[ERROR] {message}")

    # 3. Validate the execution before promotion

    if mode == "demonstration":

        success = (
            len(results) == 3
            and not execution_errors
            and all(
                result["expected_match"]
                for result in results
            )
        )

    else:

        success = (
            len(results) == 1
            and not execution_errors
            and results[0]["approved"] is True
        )

    # 4. Promote only approved models

    if success:

        for result in results:

            if result["approved"]:

                try:

                    promotion = registry.promote_candidate(
                        result["version"]
                    )

                    result["promoted"] = promotion["promoted"]

                    print(
                        f"\n[PROMOTED] "
                        f"{result['candidate_id']} "
                        f"version {result['version']}"
                    )

                except Exception as error:

                    success = False

                    execution_errors.append(
                        f"Promotion failed: {error}"
                    )

    else:

        print(
            "\n[BLOCKED] No new production promotion."
        )

    # 5. Generate reports

    generate_reports(
        results,
        mode,
        execution_errors,
        success
    )

    # 6. Display final summary

    print("\n" + "=" * 60)
    print("FINAL SUMMARY")
    print("=" * 60)

    for result in results:

        print(
            f"{result['candidate_id']}: "
            f"{result['status']} | "
            f"Version: {result['version']} | "
            f"Promoted: {result['promoted']}"
        )

    print(
        "\nPipeline status:",
        "SUCCESS" if success else "FAILED"
    )

    return 0 if success else 1


# ==========================================================
# CLI
# ==========================================================

def main():

    parser = argparse.ArgumentParser(
        description="ResponsibleML Gate pipeline"
    )

    parser.add_argument(
        "--candidate",
        choices=[
            "model_a",
            "model_b",
            "model_c"
        ],
        default=None,
        help="Evaluate a specific candidate"
    )

    args = parser.parse_args()

    try:

        return run_pipeline(args.candidate)

    except Exception as error:

        print(f"\n[FATAL ERROR] {error}")

        return 1


if __name__ == "__main__":
    raise SystemExit(main())