# ResponsibleML Gate - Technical Contract

## 1. Team

- Abdo: MLOps, Governance, MLflow, CI/CD.
- Douae: Data Science, Machine Learning, ML evaluation.

Both contributors work on the main branch.

## 2. File Responsibilities

### Douae

- data/
- notebooks/01_eda.ipynb
- src/data_loader.py
- src/preprocessing.py
- src/train.py
- src/scenarios.py
- governance/performance.py
- governance/drift.py
- governance/fairness.py
- tests/test_ml_controls.py
- tests/test_scenarios.py
- reports/ml_analysis.md
- reports/figures/

### Abdo

- .github/workflows/ci_cd.yml
- config/thresholds.yaml
- governance/documentation.py
- governance/gate.py
- registry/mlflow_registry.py
- model_cards/
- tests/test_documentation.py
- tests/test_gate.py
- tests/test_registry.py
- reports/decision_report.md
- docs/
- pipeline.py
- app.py
- requirements.txt
- README.md
- .gitignore

## 3. Dataset

Dataset: Adult Income.

Task: Binary classification.

Target encoding:

- 0: Annual income <= 50K USD.
- 1: Annual income > 50K USD.

Default random state: 42.

Proposed sensitive attribute: sex.

Sensitive features must be preserved separately
for fairness evaluation.

Training and test sets must be separated before
fitting preprocessing or training models.

Model tuning must not use the final test set.

## 4. Candidate Interface

File: src/scenarios.py

Required function:

```python
def build_candidates(random_state=42) -> list[dict]:
    ...
```

The function must return three candidate dictionaries.

Each candidate must follow this structure:

```python
{
    "candidate_id": "model_a",
    "model": fitted_pipeline,
    "params": {},
    "X_train": X_train,
    "X_test": X_test,
    "y_test": y_test,
    "X_recent": X_recent,
    "sensitive_features": sensitive_features,
    "metadata": {}
}
```

### Required Candidate Fields

| Field | Description |
|---|---|
| candidate_id | Unique candidate identifier |
| model | Fitted Scikit-learn pipeline |
| params | Training parameters |
| X_train | Reference training features |
| X_test | Test features |
| y_test | True test labels |
| X_recent | Recent features used for drift evaluation |
| sensitive_features | Sensitive attributes aligned with X_test |
| metadata | Model and scenario information |

### Data Requirements

- X_train, X_test and X_recent: pandas DataFrame.
- y_test: binary pandas Series.
- sensitive_features: pandas Series or DataFrame.
- X_test, y_test and sensitive_features must have
  matching row order and length.
- X_train, X_test and X_recent must have compatible
  feature names and types.
- Sensitive attributes used for auditing are stored
  separately from model input features.
- Model predictions must use labels 0 and 1.
- The model must include its fitted preprocessing.
- Params and metadata must be JSON-serializable.

## 5. Experimental Scenarios

### Model A

Candidate ID: model_a

Objective:

- Acceptable predictive performance.
- Acceptable fairness gap.
- No significant data drift.
- Valid model card.

Expected decision: APPROVED.

### Model B

Candidate ID: model_b

Objective:

- Construct a controlled fairness failure.
- Calculate actual fairness metrics.
- Demonstrate that good accuracy alone is
  insufficient for production.

Expected decision: BLOCKED.

Expected failed control: fairness.

### Model C

Candidate ID: model_c

Objective:

- Evaluate a trained model under significant
  simulated data drift.
- Calculate actual PSI values.

Expected decision: BLOCKED.

Expected failed control: drift.

Expected decisions are experimental objectives.
Actual decisions must always depend on calculated
metrics, not candidate identifiers.

All scenario modifications must be documented.

## 6. Performance Control

File: governance/performance.py

```python
def evaluate_performance(
    y_true,
    y_pred,
    min_accuracy=0.80
) -> dict:
    ...
```

Required metric:

- accuracy

Additional recommended metrics:

- precision
- recall
- f1_score

Decision:

PASS if accuracy >= min_accuracy.

## 7. Drift Control

File: governance/drift.py

```python
def evaluate_drift(
    X_reference,
    X_recent,
    max_psi=0.25
) -> dict:
    ...
```

Required metrics:

- max_psi
- psi_by_feature

PSI must be calculated for the evaluated features
using consistent reference and recent bins/categories.

The global PSI metric is the maximum PSI among
the evaluated features.

Decision:

PASS if every required feature has a valid PSI
and max_psi <= the configured threshold.

## 8. Fairness Control

File: governance/fairness.py

```python
def evaluate_fairness(
    y_true,
    y_pred,
    sensitive_features,
    max_gap=0.10
) -> dict:
    ...
```

Required metric:

- equal_opportunity_gap

Recommended additional metrics:

- demographic_parity_gap
- true_positive_rate_by_group
- false_positive_rate_by_group
- selection_rate_by_group

Equal opportunity gap:

Maximum group true positive rate minus minimum
group true positive rate.

Use Fairlearn for fairness evaluation.

Decision:

PASS if equal_opportunity_gap <= max_gap.

Undefined group metrics must not be treated
as successful fairness results.

## 9. Documentation Control

File: governance/documentation.py

```python
def evaluate_documentation(
    card_path,
    required_fields,
    candidate_id
) -> dict:
    ...
```

Verify:

- Model card exists.
- YAML content is valid.
- All required fields exist.
- Required values are not empty.
- No unfinished placeholders remain.
- Model identity matches candidate_id.

Model cards must use real training and evaluation
information.

## 10. Common Control Result

All four controls must return the following format:

```python
{
    "name": "performance",
    "passed": True,
    "metrics": {
        "accuracy": 0.85
    },
    "thresholds": {
        "min_accuracy": 0.80
    },
    "message": "Accuracy threshold satisfied"
}
```

The numerical values above are format examples only.

Allowed control names:

- performance
- drift
- fairness
- documentation

Rules:

- passed must be a Python boolean.
- metrics must be JSON-serializable.
- thresholds must contain the applied thresholds.
- message must explain the result.
- Missing or invalid required metrics must fail.
- NaN and infinite metrics must not pass.
- Undefined metrics may be represented as None
  with passed set to False and an explanatory message.

## 11. Governance Gate

File: governance/gate.py

```python
def evaluate_gate(control_results: list[dict]) -> dict:
    ...
```

Expected result:

```python
{
    "approved": True,
    "status": "APPROVED",
    "passed_controls": 4,
    "total_controls": 4,
    "failed_controls": [],
    "controls": []
}
```

A model is approved only if exactly four distinct,
valid required controls are present and all pass.

Missing, duplicated or invalid controls must block
the candidate.

Allowed decisions:

- APPROVED
- BLOCKED

## 12. MLflow Integration

All candidates must be tracked and registered.

Each candidate must store:

- Candidate identifier.
- Training parameters.
- Model artifact.
- Performance metrics.
- Drift metrics.
- Fairness metrics.
- Model card.
- Governance results.
- Final decision.

Only an approved candidate can receive the
production alias.

Blocked candidates remain in the registry
for traceability and auditing.

A blocked candidate must not modify an existing
production alias.

## 13. Pipeline Execution

Full demonstration:

```powershell
python pipeline.py
```

Individual candidate:

```powershell
python pipeline.py --candidate model_a
python pipeline.py --candidate model_b
python pipeline.py --candidate model_c
```

In demonstration mode, expected blocked candidates
are considered successful governance outcomes.

Unexpected decisions must be reported as failures.

In individual mode, a blocked candidate must return
a non-zero exit code and prevent promotion.

## 14. Git Collaboration

Before starting:

```powershell
git status
git pull --rebase origin main
```

Each contributor must modify only assigned files.

Before pushing:

```powershell
git status
git diff
```

Commit assigned files, synchronize and push.

Never use git push --force.

## 15. Contract Changes

Any modification to function signatures, data formats
or thresholds must be communicated and agreed upon
by both contributors.

No fabricated experimental metrics are allowed.
