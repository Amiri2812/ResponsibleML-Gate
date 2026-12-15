import json
import pytest
from src.scenarios import build_candidates, _thresholds
from governance.performance import evaluate_performance
from governance.drift import evaluate_drift
from governance.fairness import evaluate_fairness


@pytest.fixture(scope='module')
def candidates():
    return build_candidates()


def test_candidate_contract(candidates):
    assert [c['candidate_id'] for c in candidates] == ['model_a', 'model_b', 'model_c']
    required = {'candidate_id', 'model', 'params', 'X_train', 'X_test', 'y_test', 'X_recent', 'sensitive_features', 'metadata'}
    for c in candidates:
        assert required <= c.keys()
        assert c['X_train'].columns.equals(c['X_test'].columns)
        assert c['X_train'].columns.equals(c['X_recent'].columns)
        assert c['X_test'].index.equals(c['sensitive_features'].index)
        assert c['X_test'].index.equals(c['y_test'].index)
        assert not {'sex', 'race', 'class'} & set(c['X_train'].columns)
        assert not set(c['X_train'].index) & set(c['X_test'].index)
        assert len(c['model'].predict(c['X_test'])) == len(c['y_test'])


def test_expected_controls(candidates):
    cfg = _thresholds()
    expected = {'model_a': (True, True, True), 'model_b': (True, True, False), 'model_c': (True, False, True)}
    for c in candidates:
        y, pred = c['y_test'], c['model'].predict(c['X_test'])
        p = evaluate_performance(y, pred, cfg['performance']['min_accuracy'])
        d = evaluate_drift(c['X_train'], c['X_recent'], cfg['drift']['max_psi'])
        f = evaluate_fairness(y, pred, c['sensitive_features'], cfg['fairness']['max_equal_opportunity_gap'])
        print(c['candidate_id'], json.dumps([p, d, f], allow_nan=False))
        assert (p['passed'], d['passed'], f['passed']) == expected[c['candidate_id']], c['candidate_id']
