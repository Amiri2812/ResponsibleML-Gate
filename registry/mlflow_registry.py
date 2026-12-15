import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import mlflow.sklearn

from mlflow.tracking import MlflowClient
from mlflow.models import infer_signature

from governance.gate import evaluate_gate


PROJECT_ROOT = Path(__file__).resolve().parents[1]

EXPERIMENT_NAME = "ResponsibleML-Gate"
REGISTERED_MODEL_NAME = "AdultIncomeClassifier"
PRODUCTION_ALIAS = "production"


class MLflowRegistry:

    def __init__(self, storage_dir=None):

        if storage_dir is None:
            storage_dir = (
                PROJECT_ROOT / "artifacts" / "mlflow"
            )

        self.storage_dir = Path(storage_dir).resolve()

        self.storage_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.artifact_dir = self.storage_dir / "mlruns"

        self.artifact_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.db_path = self.storage_dir / "mlflow.db"

        self.tracking_uri = (
            f"sqlite:///{self.db_path.as_posix()}"
        )

        self._configure_mlflow()

        self.client = MlflowClient(
            tracking_uri=self.tracking_uri,
            registry_uri=self.tracking_uri
        )

        self.experiment_id = self._get_experiment()


    def _configure_mlflow(self):
        """
        Configure persistent local MLflow storage.
        """

        mlflow.set_tracking_uri(self.tracking_uri)
        mlflow.set_registry_uri(self.tracking_uri)


    def _get_experiment(self):
        """
        Create or retrieve the shared experiment.
        """

        experiment = self.client.get_experiment_by_name(
            EXPERIMENT_NAME
        )

        if experiment is None:

            return self.client.create_experiment(
                name=EXPERIMENT_NAME,
                artifact_location=self.artifact_dir.as_uri()
            )

        return experiment.experiment_id


    @staticmethod
    def _serialize_param(value):
        """
        Convert complex parameters to strings.
        """

        if isinstance(value, (dict, list, tuple)):
            return json.dumps(
                value,
                ensure_ascii=False,
                default=str
            )

        return str(value)


    @staticmethod
    def _log_control_metrics(controls):
        """
        Log numeric governance metrics in MLflow.
        Detailed metrics remain available in JSON.
        """

        for control in controls:

            name = control["name"]

            mlflow.log_metric(
                f"governance.{name}.passed",
                int(control["passed"])
            )

            for key, value in control["metrics"].items():

                if (
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and math.isfinite(value)
                ):

                    mlflow.log_metric(
                        f"{name}.{key}",
                        float(value)
                    )

            # Log individual PSI values.

            if name == "drift":

                psi_values = control["metrics"].get(
                    "psi_by_feature", {}
                )

                if isinstance(psi_values, dict):

                    for feature, psi in psi_values.items():

                        if (
                            isinstance(psi, (int, float))
                            and not isinstance(psi, bool)
                            and math.isfinite(psi)
                        ):

                            mlflow.log_metric(
                                f"drift.psi.{feature}",
                                float(psi)
                            )


    def register_candidate(
        self,
        candidate: dict,
        control_results: list[dict],
        card_path
    ) -> dict:
        """
        Track and register a candidate regardless
        of its governance decision.

        Registration does not imply promotion.
        """

        self._configure_mlflow()

        candidate_id = candidate["candidate_id"]
        model = candidate["model"]
        params = candidate.get("params", {})
        metadata = candidate.get("metadata", {})

        if candidate_id not in {
            "model_a", "model_b", "model_c"
        }:
            raise ValueError(
                f"Invalid candidate: {candidate_id}"
            )

        # Recompute the governance decision.

        decision = evaluate_gate(control_results)

        card_path = Path(card_path)

        # A missing card must never allow approval.

        if decision["approved"] and not card_path.is_file():

            decision["approved"] = False
            decision["status"] = "BLOCKED"

            decision["passed_controls"] -= 1

            decision["failed_controls"].append(
                "documentation"
            )

            decision["errors"].append(
                "Model card artifact is missing."
            )

            for control in decision["controls"]:

                if control["name"] == "documentation":

                    control["passed"] = False
                    control["metrics"]["file_exists"] = False
                    control["message"] = (
                        "Model card artifact is missing."
                    )

        tags = {
            "candidate_id": candidate_id,
            "governance_status": decision["status"],
            "failed_controls": ",".join(
                decision["failed_controls"]
            ),
            "dataset": "Adult Income"
        }

        with mlflow.start_run(
            experiment_id=self.experiment_id,
            run_name=candidate_id
        ) as run:

            run_id = run.info.run_id

            # 1. Log tags.

            mlflow.set_tags(tags)

            # 2. Log training parameters.

            mlflow.log_params({
                key: self._serialize_param(value)
                for key, value in params.items()
            })

            # 3. Log governance metrics.

            self._log_control_metrics(
                decision["controls"]
            )

            mlflow.log_metric(
                "governance.passed_controls",
                decision["passed_controls"]
            )

            mlflow.log_metric(
                "governance.approved",
                int(decision["approved"])
            )

            # 4. Log detailed results.

            mlflow.log_dict(
                decision,
                "governance/decision.json"
            )

            mlflow.log_dict(
                decision["controls"],
                "governance/controls.json"
            )

            mlflow.log_dict(
                metadata,
                "metadata/scenario.json"
            )

            # 5. Log the model card.

            if card_path.is_file():

                mlflow.log_artifact(
                    str(card_path),
                    artifact_path="model_cards"
                )

                mlflow.set_tag(
                    "model_card",
                    card_path.name
                )

            # 6. Infer the model signature.

            sample = candidate["X_test"].head(5)

            signature = infer_signature(
                sample,
                model.predict(sample)
            )

            # 7. Log the trained model.

            model_info = mlflow.sklearn.log_model(
                sk_model=model,
                name="model",
                signature=signature,
                serialization_format="cloudpickle"
            )

        # 8. Create a registered model version.

        model_version = mlflow.register_model(
            model_uri=model_info.model_uri,
            name=REGISTERED_MODEL_NAME
        )

        version = str(model_version.version)

        # 9. Store governance tags on the version.

        for key, value in tags.items():

            self.client.set_model_version_tag(
                name=REGISTERED_MODEL_NAME,
                version=version,
                key=key,
                value=value
            )

        return {
            "candidate_id": candidate_id,
            "run_id": run_id,
            "registered_model_name": REGISTERED_MODEL_NAME,
            "version": version,
            "model_uri": (
                f"models:/{REGISTERED_MODEL_NAME}/{version}"
            ),
            "approved": decision["approved"],
            "status": decision["status"],
            "failed_controls": decision["failed_controls"],
            "promoted": False,
            "decision": decision
        }


    def promote_candidate(self, version) -> dict:
        """
        Assign the production alias only to an
        approved and successfully registered version.
        """

        self._configure_mlflow()

        version = str(version)

        model_version = self.client.get_model_version(
            name=REGISTERED_MODEL_NAME,
            version=version
        )

        # 1. Verify model version status.

        if model_version.status != "READY":

            raise PermissionError(
                "Model version is not ready."
            )

        # 2. Verify stored governance decision.

        if (
            model_version.tags.get("governance_status")
            != "APPROVED"
        ):

            raise PermissionError(
                f"Version {version} is not approved. "
                "Production promotion denied."
            )

        # 3. Verify the original experiment run.

        if not model_version.run_id:

            raise PermissionError(
                "Missing source run."
            )

        run = self.client.get_run(
            model_version.run_id
        )

        if run.info.status != "FINISHED":

            raise PermissionError(
                "Source run is not finished."
            )

        if (
            run.data.tags.get("governance_status")
            != "APPROVED"
        ):

            raise PermissionError(
                "Source run is not approved."
            )

        if (
            run.data.tags.get("candidate_id")
            != model_version.tags.get("candidate_id")
        ):

            raise PermissionError(
                "Candidate identity mismatch."
            )

        # 4. Verify the saved governance report.

        with TemporaryDirectory() as temp_dir:

            decision_path = self.client.download_artifacts(
                model_version.run_id,
                "governance/decision.json",
                temp_dir
            )

            with open(
                decision_path,
                encoding="utf-8"
            ) as file:

                saved_decision = json.load(file)

            verified_decision = evaluate_gate(
                saved_decision.get("controls", [])
            )

            if (
                saved_decision.get("approved") is not True
                or saved_decision.get("status") != "APPROVED"
                or verified_decision["approved"] is not True
            ):

                raise PermissionError(
                    "Governance verification failed."
                )

        # 5. Verify that a model card was logged.

        card_name = run.data.tags.get("model_card")

        if not card_name:

            raise PermissionError(
                "Missing model card artifact."
            )

        card_artifacts = self.client.list_artifacts(
            model_version.run_id,
            path="model_cards"
        )

        if not any(
            artifact.path == f"model_cards/{card_name}"
            and not artifact.is_dir
            for artifact in card_artifacts
        ):

            raise PermissionError(
                "Model card artifact not found."
            )

        # 6. Assign the production alias.

        self.client.set_registered_model_alias(
            name=REGISTERED_MODEL_NAME,
            alias=PRODUCTION_ALIAS,
            version=version
        )

        return {
            "candidate_id": model_version.tags.get(
                "candidate_id"
            ),
            "version": version,
            "alias": PRODUCTION_ALIAS,
            "promoted": True,
            "model_uri": (
                f"models:/{REGISTERED_MODEL_NAME}"
                f"@{PRODUCTION_ALIAS}"
            )
        }