"""Build the three candidates with the shared project interface."""
from pathlib import Path
import numpy as np
import yaml
from src.preprocessing import prepare_data
from src.train import select_models

ROOT = Path(__file__).resolve().parents[1]


def _thresholds():
    with (ROOT / 'config' / 'thresholds.yaml').open(encoding='utf-8') as f:
        return yaml.safe_load(f)


def simulate_drift(X_recent, random_state=42):
    # Reweight existing rows: no fabricated features or labels.
    rng = np.random.default_rng(random_state)
    ages = X_recent['age'].to_numpy(dtype=float)
    cutoff = np.nanquantile(ages, .75)
    weights = np.where(ages >= cutoff, 25., 1.)
    weights = weights / weights.sum()
    idx = rng.choice(len(X_recent), size=len(X_recent), replace=True, p=weights)
    return X_recent.iloc[idx].reset_index(drop=True).copy()


def build_candidates(random_state=42) -> list[dict]:
    config = _thresholds()
    data = prepare_data(random_state=random_state)
    a, b, baseline = select_models(data, min_accuracy=config['performance']['min_accuracy'],
                                   max_gap=config['fairness']['max_equal_opportunity_gap'], random_state=random_state)
    drifted = simulate_drift(data['X_recent'], random_state)
    def candidate(cid, selected, recent, description):
        return {'candidate_id': cid, 'model': selected['model'], 'params': selected['params'].copy(),
                'X_train': data['X_train'].copy(), 'X_test': data['X_test'].copy(), 'y_test': data['y_test'].copy(),
                'X_recent': recent.copy(), 'sensitive_features': data['s_test'].copy(),
                'metadata': {'model_name': cid, 'version': '1.0', 'description': description,
                             'intended_use': 'Academic demonstration of an income classification governance gate only',
                             'training_data': 'Adult Income, OpenML 1590; stratified 60% training split; sex and race excluded from predictors',
                             'limitations': 'Historical US census sample; binary target; observational biases and limited generalizability',
                             'risks': 'Proxy discrimination; distribution shifts; not validated for real individual decisions',
                             'monitoring': 'Accuracy, per-feature PSI, equal opportunity difference and group metrics',
                             'validation_accuracy': selected['accuracy'], 'validation_fairness_gap': selected['gap'],
                             'baseline_validation_accuracy': baseline['accuracy'], 'baseline_validation_fairness_gap': baseline['gap']}}
    return [candidate('model_a', a, data['X_recent'], 'Validation-selected candidate with fairness mitigation if needed'),
            candidate('model_b', b, data['X_recent'], 'Controlled biased training through positive-example weights'),
            candidate('model_c', a, drifted, 'Same trained model as A, evaluated against an age-shifted recent window')]
