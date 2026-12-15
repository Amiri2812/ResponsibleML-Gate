# ResponsibleML Gate - Decision Report

Execution: 2026-12-15T19:43:46.669885+00:00
Mode: demonstration
Execution successful: True

## Governance results

| Candidate | Version | Decision | Failed controls | Promoted |
|---|---|---|---|---|
| model_a | 10 | APPROVED | None | Yes |
| model_b | 11 | BLOCKED | fairness | No |
| model_c | 12 | BLOCKED | drift | No |

## Candidate: model_a

- Decision: APPROVED
- MLflow run: b8f90b9eeabd45a68d0e821d1b47ae31
- Expected scenario: True

### performance - PASS

Message: Performance control passed

```json
{
  "accuracy": 0.8464849354375896,
  "precision": 0.6991444866920152,
  "recall": 0.629708904109589,
  "f1_score": 0.6626126126126126,
  "confusion_matrix": [
    [
      6789,
      633
    ],
    [
      865,
      1471
    ]
  ]
}
```

### drift - PASS

Message: Drift control passed

```json
{
  "max_psi": 0.007244206720470893,
  "mean_psi": 0.0027501807832737892,
  "psi_by_feature": {
    "age": 0.002931959069477388,
    "workclass": 0.003343007911443257,
    "fnlwgt": 0.0014769392449244844,
    "education": 0.0071977644306076265,
    "education-num": 0.0010797734607667065,
    "marital-status": 0.0009451286269970448,
    "occupation": 0.005736683297550149,
    "relationship": 0.00033704069498041684,
    "capital-gain": 7.068969837953863e-05,
    "capital-loss": 0.00030606113032480753,
    "hours-per-week": 0.0023329151133631605,
    "native-country": 0.007244206720470893
  },
  "drifted_features": []
}
```

### fairness - PASS

Message: Fairness control passed

```json
{
  "demographic_parity_gap": 0.15554091320492303,
  "equal_opportunity_gap": 0.0023785748265354734,
  "demographic_parity_difference": 0.15554091320492303,
  "equal_opportunity_difference": 0.0023785748265354734,
  "group_metrics": {
    "Female": {
      "selection_rate": 0.11162646876932591,
      "true_positive_rate": 0.6317280453257791,
      "false_positive_rate": 0.04790003471017008,
      "accuracy": 0.91713048855906,
      "count": 3234
    },
    "Male": {
      "selection_rate": 0.26716738197424894,
      "true_positive_rate": 0.6293494704992436,
      "false_positive_rate": 0.10900682669015635,
      "accuracy": 0.811465358675659,
      "count": 6524
    }
  }
}
```

### documentation - PASS

Message: Model card is complete and valid.

```json
{
  "file_exists": true,
  "valid_yaml": true,
  "required_fields_count": 10,
  "valid_fields_count": 10,
  "missing_fields": [],
  "invalid_fields": [],
  "identity_valid": true
}
```


## Candidate: model_b

- Decision: BLOCKED
- MLflow run: 75d64538c03441cb97ef57050ee880bd
- Expected scenario: True

### performance - PASS

Message: Performance control passed

```json
{
  "accuracy": 0.841155974584956,
  "precision": 0.727694090382387,
  "recall": 0.5376712328767124,
  "f1_score": 0.6184145741014279,
  "confusion_matrix": [
    [
      6952,
      470
    ],
    [
      1080,
      1256
    ]
  ]
}
```

### drift - PASS

Message: Drift control passed

```json
{
  "max_psi": 0.007244206720470893,
  "mean_psi": 0.0027501807832737892,
  "psi_by_feature": {
    "age": 0.002931959069477388,
    "workclass": 0.003343007911443257,
    "fnlwgt": 0.0014769392449244844,
    "education": 0.0071977644306076265,
    "education-num": 0.0010797734607667065,
    "marital-status": 0.0009451286269970448,
    "occupation": 0.005736683297550149,
    "relationship": 0.00033704069498041684,
    "capital-gain": 7.068969837953863e-05,
    "capital-loss": 0.00030606113032480753,
    "hours-per-week": 0.0023329151133631605,
    "native-country": 0.007244206720470893
  },
  "drifted_features": []
}
```

### fairness - FAIL

Message: Fairness threshold exceeded

```json
{
  "demographic_parity_gap": 0.24143687908249528,
  "equal_opportunity_gap": 0.47320067600096566,
  "demographic_parity_difference": 0.24143687908249528,
  "equal_opportunity_difference": 0.47320067600096566,
  "group_metrics": {
    "Female": {
      "selection_rate": 0.015460729746444033,
      "true_positive_rate": 0.1359773371104816,
      "false_positive_rate": 0.0006942034015966678,
      "accuracy": 0.9050711193568336,
      "count": 3234
    },
    "Male": {
      "selection_rate": 0.2568976088289393,
      "true_positive_rate": 0.6091780131114473,
      "false_positive_rate": 0.10306099977978418,
      "accuracy": 0.8094727161250767,
      "count": 6524
    }
  }
}
```

### documentation - PASS

Message: Model card is complete and valid.

```json
{
  "file_exists": true,
  "valid_yaml": true,
  "required_fields_count": 10,
  "valid_fields_count": 10,
  "missing_fields": [],
  "invalid_fields": [],
  "identity_valid": true
}
```

- Governance error: fairness: Fairness threshold exceeded

## Candidate: model_c

- Decision: BLOCKED
- MLflow run: 6ad09e798e2c42ca9e7677fbd000fe98
- Expected scenario: True

### performance - PASS

Message: Performance control passed

```json
{
  "accuracy": 0.8464849354375896,
  "precision": 0.6991444866920152,
  "recall": 0.629708904109589,
  "f1_score": 0.6626126126126126,
  "confusion_matrix": [
    [
      6789,
      633
    ],
    [
      865,
      1471
    ]
  ]
}
```

### drift - FAIL

Message: Significant drift detected

```json
{
  "max_psi": 1.912340587879064,
  "mean_psi": 0.2453293145117793,
  "psi_by_feature": {
    "age": 1.912340587879064,
    "workclass": 0.07995985864544555,
    "fnlwgt": 0.031538519851786545,
    "education": 0.09825021079534449,
    "education-num": 0.05310241752243909,
    "marital-status": 0.3485901126156404,
    "occupation": 0.0607102243414492,
    "relationship": 0.2579929246699351,
    "capital-gain": 0.0004787249667700238,
    "capital-loss": 0.0033703378604861747,
    "hours-per-week": 0.013490206604698494,
    "native-country": 0.08412764838829236
  },
  "drifted_features": [
    "age",
    "marital-status",
    "relationship"
  ]
}
```

### fairness - PASS

Message: Fairness control passed

```json
{
  "demographic_parity_gap": 0.15554091320492303,
  "equal_opportunity_gap": 0.0023785748265354734,
  "demographic_parity_difference": 0.15554091320492303,
  "equal_opportunity_difference": 0.0023785748265354734,
  "group_metrics": {
    "Female": {
      "selection_rate": 0.11162646876932591,
      "true_positive_rate": 0.6317280453257791,
      "false_positive_rate": 0.04790003471017008,
      "accuracy": 0.91713048855906,
      "count": 3234
    },
    "Male": {
      "selection_rate": 0.26716738197424894,
      "true_positive_rate": 0.6293494704992436,
      "false_positive_rate": 0.10900682669015635,
      "accuracy": 0.811465358675659,
      "count": 6524
    }
  }
}
```

### documentation - PASS

Message: Model card is complete and valid.

```json
{
  "file_exists": true,
  "valid_yaml": true,
  "required_fields_count": 10,
  "valid_fields_count": 10,
  "missing_fields": [],
  "invalid_fields": [],
  "identity_valid": true
}
```

- Governance error: drift: Significant drift detected

## Final decision

- model_a (version 10) was promoted to production.

## Limitations

- Governance thresholds are experimental.
- Fairness metrics do not guarantee absence of bias.
- PSI measures distribution changes, not concept drift.
- Production deployment is simulated through an MLflow alias.
- The system is intended for academic demonstration.