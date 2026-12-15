"""Train reproducible models and choose weights on the validation partition only."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
from src.preprocessing import build_preprocessor
from governance.fairness import evaluate_fairness


def train_model(X_train, y_train, sample_weight=None, random_state=42):
    model = Pipeline([('preprocessing', build_preprocessor(X_train)),
                      ('classifier', LogisticRegression(max_iter=1000, random_state=random_state, solver='liblinear'))])
    kwargs = {} if sample_weight is None else {'classifier__sample_weight': sample_weight}
    model.fit(X_train, y_train, **kwargs)
    return model


def select_models(data, min_accuracy=.80, max_gap=.10, random_state=42):
    X, y, groups = data['X_train'], data['y_train'], data['s_train']
    val_X, val_y, val_s = data['X_val'], data['y_val'], data['s_val']
    options = [(None, 1.0)] + [(g, w) for g in ['Female', 'Male'] for w in [.03, .10, .25, .5, .75, 1.25, 1.5, 2., 3., 4., 6.]]
    records = []
    for group, multiplier in options:
        weights = np.ones(len(y), dtype=float)
        if group is not None:
            weights[(np.asarray(groups) == group) & (np.asarray(y) == 1)] = multiplier
        model = train_model(X, y, weights, random_state)
        pred = model.predict(val_X)
        acc = float(accuracy_score(val_y, pred))
        fairness = evaluate_fairness(val_y, pred, val_s, max_gap)
        gap = fairness['metrics']['equal_opportunity_difference']
        if gap is None:
            raise ValueError(fairness['message'])
        records.append({'model': model, 'accuracy': acc, 'gap': gap,
                        'params': {'algorithm': 'LogisticRegression', 'solver': 'liblinear', 'max_iter': 1000,
                                   'random_state': random_state, 'weighted_positive_group': group or 'none',
                                   'positive_weight_multiplier': multiplier}})
    # Prefer a safety margin; do not use the final test labels for selection.
    good = [r for r in records if r['accuracy'] >= min_accuracy and r['gap'] <= max_gap]
    bad = [r for r in records if r['accuracy'] >= min_accuracy and r['gap'] > max_gap]
    if not good or not bad:
        raise RuntimeError('Validation search did not yield both expected scenarios; inspect validation results without tuning on test')
    margin = [r for r in good if r['gap'] <= max_gap * .7 and r['accuracy'] >= min_accuracy + .005]
    a = max(margin or good, key=lambda r: (r['accuracy'], -r['gap']))
    b = max(bad, key=lambda r: (r['gap'], r['accuracy']))
    return a, b, records[0]
