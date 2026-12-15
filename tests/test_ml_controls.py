import json
import numpy as np
import pandas as pd
import pytest
from governance.performance import evaluate_performance
from governance.drift import calculate_psi, evaluate_drift


def test_performance():
    assert evaluate_performance([0, 1, 0, 1], [0, 1, 0, 1])['passed']
    result = evaluate_performance([0, 1, 0, 1], [0, 0, 0, 0])
    assert not result['passed']
    json.dumps(result, allow_nan=False)


def test_psi_numeric():
    x = pd.Series(np.arange(100))
    assert calculate_psi(x, x) == pytest.approx(0)
    assert calculate_psi(x, x + 200) > .25
    assert calculate_psi(pd.Series([1, 1]), pd.Series([2, 2])) > .25


def test_psi_categories_and_missing():
    x = pd.Series(['a', 'b', None, 'a'])
    z = pd.Series(['new', 'new', 'new', None])
    assert calculate_psi(x, x) == pytest.approx(0)
    result = evaluate_drift(pd.DataFrame({'feature': x}), pd.DataFrame({'feature': z}))
    assert not result['passed']
    assert result['metrics']['drifted_features'] == ['feature']
    json.dumps(result, allow_nan=False)


def test_fairness_pass_and_fail():
    from governance.fairness import evaluate_fairness
    y = [0, 1, 0, 1] * 2
    s = ['Female'] * 4 + ['Male'] * 4
    assert evaluate_fairness(y, y, s)['passed']
    result = evaluate_fairness(y, [0, 0, 0, 0, 0, 1, 0, 1], s)
    assert not result['passed']
    assert result['metrics']['equal_opportunity_difference'] == pytest.approx(1.)
    json.dumps(result, allow_nan=False)


def test_fairness_undefined():
    from governance.fairness import evaluate_fairness
    result = evaluate_fairness([0, 0, 1, 0], [0, 0, 1, 0], ['F', 'F', 'M', 'M'])
    assert not result['passed']
    assert result['metrics']['equal_opportunity_difference'] is None
    json.dumps(result, allow_nan=False)
