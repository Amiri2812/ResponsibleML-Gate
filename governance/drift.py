"""Population Stability Index using reference-based bins."""
import numpy as np
import pandas as pd


def _counts_numeric(reference, recent, bins=10):
    ref = pd.to_numeric(reference, errors='coerce').replace([np.inf, -np.inf], np.nan)
    cur = pd.to_numeric(recent, errors='coerce').replace([np.inf, -np.inf], np.nan)
    observed = ref.dropna().to_numpy(dtype=float)
    if len(observed) == 0:
        return ([0, int(ref.isna().sum())], [int(cur.notna().sum()), int(cur.isna().sum())])
    if observed.min() == observed.max():
        value = observed[0]
        def count(x):
            return [int((x < value).sum()), int((x == value).sum()), int((x > value).sum()), int(x.isna().sum())]
        return count(ref), count(cur)
    # Reference range boundaries also capture previously unseen extremes.
    inner = np.unique(np.quantile(observed, np.linspace(0, 1, bins + 1)))
    edges = np.r_[-np.inf, inner, np.inf]
    def count(x):
        return np.r_[np.histogram(x.dropna().to_numpy(dtype=float), bins=edges)[0], x.isna().sum()]
    return count(ref), count(cur)


def _counts_categorical(reference, recent):
    def normalize(x):
        # Prefix real values so a literal missing marker cannot collide.
        return x.astype('string').map(lambda v: 'value:' + v if pd.notna(v) else 'missing')
    ref, cur = normalize(reference), normalize(recent)
    categories = sorted(set(ref) | set(cur))
    return ref.value_counts().reindex(categories, fill_value=0), cur.value_counts().reindex(categories, fill_value=0)


def calculate_psi(reference, recent, bins=10, epsilon=1e-6):
    if len(reference) == 0 or len(recent) == 0:
        raise ValueError('PSI requires nonempty samples')
    if pd.api.types.is_numeric_dtype(reference):
        a, b = _counts_numeric(reference, recent, bins)
    else:
        a, b = _counts_categorical(reference, recent)
    p, q = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    p, q = p / p.sum(), q / q.sum()
    p, q = np.maximum(p, epsilon), np.maximum(q, epsilon)
    p, q = p / p.sum(), q / q.sum()
    return float(np.sum((q - p) * np.log(q / p)))


def evaluate_drift(X_reference, X_recent, max_psi=0.25) -> dict:
    if X_reference.empty or X_recent.empty or set(X_reference.columns) != set(X_recent.columns):
        raise ValueError('Drift requires nonempty DataFrames with matching columns')
    scores = {str(c): calculate_psi(X_reference[c], X_recent[c]) for c in X_reference.columns}
    drifted = [c for c, score in scores.items() if score > max_psi]
    return {'name': 'drift', 'passed': not bool(drifted),
            'metrics': {'max_psi': max(scores.values()), 'mean_psi': float(np.mean(list(scores.values()))),
                        'psi_by_feature': scores, 'drifted_features': drifted},
            'thresholds': {'max_psi': float(max_psi)},
            'message': 'Significant drift detected' if drifted else 'Drift control passed'}
