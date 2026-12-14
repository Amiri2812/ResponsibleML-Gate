# ResponsibleML Gate - Architecture

## 1. Overview

ResponsibleML Gate is an automated MLOps governance
system that evaluates machine learning candidates
before authorizing production promotion.

## 2. Architecture

```text
Adult Income Dataset
        |
        v
Data Loading
        |
        v
Preprocessing
        |
        v
Model Training
        |
        v
Candidate Scenarios A, B, C
        |
        v
Global Pipeline
        |
        +-- Performance Control
        +-- Data Drift Control
        +-- Fairness Control
        +-- Documentation Control
        |
        v
Governance Gate
        |
        v
MLflow Tracking and Model Registry
        |
        +-- APPROVED --> Production Alias
        |
        +-- BLOCKED --> Registry Only
```

## 3. Main Components

### Data and Machine Learning

Directory: src/

Responsibilities:

- Load Adult Income data.
- Clean and preprocess features.
- Train classification pipelines.
- Construct three experimental scenarios.

Owner: Douae.

### ML Governance Controls

Directory: governance/

Responsibilities:

- Evaluate predictive performance.
- Calculate PSI.
- Evaluate fairness metrics.

Owner: Douae.

### Documentation and Governance Gate

Directory: governance/

Responsibilities:

- Validate model cards.
- Aggregate control results.
- Generate promotion decisions.
- Prevent unsafe promotion.

Owner: Abdo.

### Model Registry

Directory: registry/

Responsibilities:

- Configure MLflow Tracking.
- Log parameters and metrics.
- Store trained model artifacts.
- Register model versions.
- Manage the production alias.

Owner: Abdo.

### Configuration

Directory: config/

Responsibilities:

- Centralize governance thresholds.
- Define required model card fields.
- Store reproducibility parameters.

Owner: Abdo.

### Pipeline Orchestration

File: pipeline.py

Responsibilities:

- Load configuration.
- Build model candidates.
- Generate predictions.
- Execute governance controls.
- Generate and validate model cards.
- Apply governance decisions.
- Register model candidates.
- Promote approved candidates.
- Generate decision reports.

Owner: Abdo.

### CI/CD

File: .github/workflows/ci_cd.yml

Responsibilities:

- Install Python dependencies.
- Execute automated tests.
- Run demonstration scenarios.
- Verify expected governance decisions.
- Upload generated reports.

Owner: Abdo.

### Dashboard

File: app.py

Optional Streamlit interface.

Responsibilities:

- Display model candidates.
- Display governance metrics.
- Display approval and blocking reasons.
- Display model registry information.

Owner: Abdo.

## 4. Storage

Raw and processed data:

- data/raw/
- data/processed/

Generated results:

- artifacts/

Model documentation:

- model_cards/

Human-readable reports:

- reports/

MLflow metadata and artifacts:

- Persistent local storage.
- SQLite backend.
- Local artifact storage.

CI storage is temporary unless explicitly persisted.

## 5. Governance Policy

Production promotion requires:

1. Valid performance control.
2. Valid drift control.
3. Valid fairness control.
4. Valid documentation control.

If any required control fails, is missing or is
invalid, the candidate must be blocked.

## 6. Reproducibility

- Python 3.11.
- Shared requirements.txt.
- Centralized YAML configuration.
- Fixed random state.
- Automated Pytest tests.
- Git version control.
- GitHub Actions.

## 7. Project Scope

Production deployment is simulated through an
MLflow Model Registry production alias.

This project does not require a cloud platform,
Kubernetes or a real-time inference API.

The priority is a functional, reproducible and
responsible MLOps governance pipeline.
