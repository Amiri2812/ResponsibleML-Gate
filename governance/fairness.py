"""Fairlearn group audit; equal opportunity is the gating metric."""
import numpy as np
import pandas as pd
from fairlearn.metrics import (MetricFrame, selection_rate, true_positive_rate,
                               false_positive_rate, demographic_parity_difference, count)
from sklearn.metrics import accuracy_score


def evaluate_fairness(y_true, y_pred, sensitive_features, max_gap=0.10) -> dict:
    result = {'name': 'fairness', 'passed': False,
              'metrics': {'demographic_parity_difference': None, 'equal_opportunity_difference': None, 'group_metrics': {}},
              'thresholds': {'max_equal_opportunity_gap': float(max_gap)}, 'message': ''}
    y, pred, groups = np.asarray(y_true), np.asarray(y_pred), np.asarray(sensitive_features)
    if groups.ndim == 2 and groups.shape[1] == 1:
        groups = groups.ravel()
    if y.ndim != 1 or pred.ndim != 1 or groups.ndim != 1 or not (len(y) == len(pred) == len(groups)) or len(y) == 0:
        result['message'] = 'Invalid or misaligned inputs'
        return result
    if pd.isna(groups).any() or not np.isin(y, [0, 1]).all() or not np.isin(pred, [0, 1]).all():
        result['message'] = 'Missing groups or invalid binary labels'
        return result
    if len(np.unique(groups)) < 2:
        result['message'] = 'At least two sensitive groups are required'
        return result
    for group in np.unique(groups):
        if len(np.unique(y[groups == group])) < 2:
            result['message'] = f'Undefined TPR or FPR for group {group}: both true classes are required'
            return result
    frame = MetricFrame(metrics={'selection_rate': selection_rate, 'true_positive_rate': true_positive_rate,
                                 'false_positive_rate': false_positive_rate, 'accuracy': accuracy_score, 'count': count},
                        y_true=y, y_pred=pred, sensitive_features=groups)
    table = frame.by_group
    gap = float(table['true_positive_rate'].max() - table['true_positive_rate'].min())
    dp = float(demographic_parity_difference(y, pred, sensitive_features=groups))
    result['metrics'] = {'demographic_parity_difference': dp, 'equal_opportunity_difference': gap,
                         'group_metrics': {str(g): {k: int(v) if k == 'count' else float(v) for k, v in row.items()}
                                           for g, row in table.iterrows()}}
    result['passed'] = bool(gap <= max_gap)
    result['message'] = 'Fairness control passed' if result['passed'] else 'Fairness threshold exceeded'
    return result
