# ResponsibleML Gate

### Automated MLOps Governance for Responsible AI

![Python](https://img.shields.io/badge/Python-3.11-blue)
![MLflow](https://img.shields.io/badge/MLflow-Tracking-orange)
![Fairlearn](https://img.shields.io/badge/Fairlearn-Fairness-green)
![Tests](https://img.shields.io/badge/Tests-37_passed-green)
![GitHub Actions](https://github.com/Amiri2812/ResponsibleML-Gate/actions/workflows/ci_cd.yml/badge.svg)

## About the Project

ResponsibleML Gate is an automated MLOps governance
pipeline designed to evaluate machine learning models
before authorizing their promotion to production.

Unlike traditional deployment pipelines based primarily
on predictive performance, ResponsibleML Gate integrates
four mandatory responsible AI controls:

- Predictive performance
- Data drift
- Fairness
- Model documentation

A model is promoted only when all governance controls
are successfully validated.

## Academic Context

- Institution: ENSA Fes
- Program: ISDIA3
- Module: MLOps and Responsible AI
- Academic year: 2026/2027
- Project 6: Governance Gate in a CI/CD Pipeline
- Supervisor: Mohammed Airaj

## Authors

- Amiri Abdelhadi
- Chaibi Douae

## Dataset

The project uses the Adult Income dataset from
the UCI Machine Learning Repository.

Objective: predict whether annual income exceeds
50,000 USD.

Source:
https://archive.ics.uci.edu/dataset/2/adult

The sensitive attribute used for fairness auditing
is sex.

The project is intended for academic experimentation,
not real financial or employment decisions.

## System Architecture

```mermaid
flowchart TD
    A[Adult Income Dataset] --> B[Data Preprocessing]
    B --> C[Model Training]
    C --> D[Three Candidate Scenarios]

    D --> E1[Performance Control]
    D --> E2[Data Drift Control]
    D --> E3[Fairness Control]

    E1 --> F[Model Card Generation]
    E2 --> F
    E3 --> F

    F --> G[Documentation Control]

    E1 --> H[Governance Gate]
    E2 --> H
    E3 --> H
    G --> H

    H --> I[MLflow Model Registry]
    I --> J{Approved?}

    J -->|Yes| K[Production Alias]
    J -->|No| L[Blocked Model]

    K --> M[Decision Report]
    L --> M
```

## Governance Policy

| Control | Metric | Acceptance threshold |
|---|---|---|
| Performance | Accuracy | >= 0.80 |
| Data Drift | Maximum PSI | <= 0.25 |
| Fairness | Equal Opportunity Gap | <= 0.10 |
| Documentation | Model Card | Complete and valid |

Thresholds are centralized in:

`config/thresholds.yaml`

The governance gate follows a fail-closed policy.

Missing, invalid or failed controls prevent promotion.

## Experimental Scenarios

### Model A - Compliant Candidate

A candidate satisfying all four governance controls.

Expected decision: APPROVED.

### Model B - Fairness Violation

A candidate with a significant difference in true
positive rates between sensitive groups.

Expected decision: BLOCKED.

### Model C - Data Drift

A candidate evaluated against a simulated recent
population with significant distribution changes.

Expected decision: BLOCKED.

## Experimental Results

The following rounded metrics were observed during
local experimentation on Adult Income.

| Metric | Model A | Model B | Model C |
|---|---:|---:|---:|
| Accuracy | 84.65% | 84.12% | 84.65% |
| Precision | 69.91% | 72.77% | 69.91% |
| Recall | 62.97% | 53.77% | 62.97% |
| F1-score | 0.6626 | 0.6184 | 0.6626 |
| Maximum PSI | 0.0072 | 0.0072 | 1.9123 |
| Equal Opportunity Gap | 0.0024 | 0.4732 | 0.0024 |
| Demographic Parity Gap | 0.1555 | 0.2414 | 0.1555 |

After resolving metric naming compatibility,
the local pipeline successfully produced the
following governance decisions:

| Governance Control | Model A | Model B | Model C |
|---|---|---|---|
| Performance | PASS | PASS | PASS |
| Data Drift | PASS | PASS | FAIL |
| Fairness | PASS | FAIL | PASS |
| Documentation | PASS | PASS | PASS |
| Final Decision | APPROVED | BLOCKED | BLOCKED |
| Production Promotion | Yes | No | No |

The successful local validation completed with
37 passing automated tests and pipeline exit code 0.

New executions generate fresh experimental results.

## Project Structure

```text
ResponsibleML-Gate/
├── .github/workflows/
│   └── ci_cd.yml
├── config/
│   └── thresholds.yaml
├── data/
├── notebooks/
│   └── 01_eda.ipynb
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── train.py
│   └── scenarios.py
├── governance/
│   ├── performance.py
│   ├── drift.py
│   ├── fairness.py
│   ├── documentation.py
│   └── gate.py
├── registry/
│   └── mlflow_registry.py
├── model_cards/
├── artifacts/
├── tests/
├── reports/
├── docs/
├── pipeline.py
├── app.py
├── requirements.txt
└── README.md
```

## Technologies

- Python
- Pandas and NumPy
- Scikit-learn
- Fairlearn
- MLflow Tracking
- MLflow Model Registry
- SQLite
- Pytest
- GitHub Actions
- PyYAML
- Matplotlib and Seaborn

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Amiri2812/ResponsibleML-Gate.git
cd ResponsibleML-Gate
```

### 2. Create a virtual environment

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Linux / macOS:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
python -m pip check
```

## Running the Project

### Run the complete pipeline

```bash
python pipeline.py
```

The pipeline:

1. Loads and validates Adult Income.
2. Trains three model candidates.
3. Evaluates performance, drift and fairness.
4. Generates model cards.
5. Validates documentation.
6. Applies the governance gate.
7. Registers candidates in MLflow.
8. Promotes the compliant model.
9. Generates governance reports.

### Evaluate an individual candidate

```bash
python pipeline.py --candidate model_a
python pipeline.py --candidate model_b
python pipeline.py --candidate model_c
```

A blocked candidate returns a non-zero exit code
in individual evaluation mode.

In demonstration mode, expected model blocking
is considered a successful governance outcome.

Individual executions replace the latest results
file. Run the complete pipeline again to restore
the three-candidate demonstration report.

## Automated Testing

```bash
python -m pytest tests/ -v
```

The automated tests cover:

- Machine learning controls
- Experimental scenarios
- Model card validation
- Governance gate decisions
- MLflow model registration
- Production promotion
- Prevention of blocked model promotion

## MLflow Tracking and Registry

Start the MLflow interface:

```bash
mlflow ui --backend-store-uri sqlite:///artifacts/mlflow/mlflow.db --host 127.0.0.1 --port 5000
```

Open:

http://127.0.0.1:5000

Experiment:

`ResponsibleML-Gate`

Registered model:

`AdultIncomeClassifier`

Production model URI:

`models:/AdultIncomeClassifier@production`

All candidates are registered for traceability.

Only approved candidates are eligible for promotion
through the application's governance policy.

## Generated Artifacts

After running the pipeline:

```text
artifacts/
├── results.json
├── model_cards/
│   ├── model_a.yaml
│   ├── model_b.yaml
│   └── model_c.yaml
└── mlflow/
    ├── mlflow.db
    └── mlruns/
```

The human-readable decision report is available at:

`reports/decision_report.md`

## CI/CD Automation

GitHub Actions is configured to:

- Install Python dependencies.
- Execute automated tests.
- Run the complete governance pipeline.
- Validate the expected candidate decisions.
- Verify the MLflow production alias.
- Archive generated governance reports.

The workflow runs on pushes to main, pull requests
targeting main, and manual execution.

## Responsible AI Considerations

High predictive accuracy does not guarantee fairness.

A model may have good overall performance while
producing unequal outcomes across sensitive groups.

ResponsibleML Gate demonstrates how governance
controls can be integrated into the MLOps lifecycle
to prevent non-compliant model promotion.

## Limitations

- Governance thresholds are experimental.
- Equal opportunity does not guarantee the absence
  of discrimination under other fairness definitions.
- Adult Income contains historical demographic data.
- PSI measures distribution drift, not concept drift.
- Model C performance is measured on the original
  test set, not on labeled drifted data.
- Production deployment is simulated using an
  MLflow model alias.
- GitHub Actions uses temporary local storage.
- Only trusted serialized model artifacts should
  be loaded.
- The application-level governance gate does not
  replace production access control.

## Conclusion

ResponsibleML Gate demonstrates that responsible
model deployment requires more than predictive
performance.

By combining automated governance controls,
model documentation, MLflow and CI/CD, the project
provides a reproducible academic demonstration of
responsible machine learning deployment.
