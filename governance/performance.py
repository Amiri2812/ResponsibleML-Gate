"""Classification performance governance control."""
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


def evaluate_performance(y_true, y_pred, min_accuracy=0.80) -> dict:
    accuracy = float(accuracy_score(y_true, y_pred))
    passed = accuracy >= min_accuracy
    return {
        'name': 'performance', 'passed': bool(passed),
        'metrics': {'accuracy': accuracy,
                    'precision': float(precision_score(y_true, y_pred, zero_division=0)),
                    'recall': float(recall_score(y_true, y_pred, zero_division=0)),
                    'f1_score': float(f1_score(y_true, y_pred, zero_division=0)),
                    'confusion_matrix': confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()},
        'thresholds': {'min_accuracy': float(min_accuracy)},
        'message': 'Performance control passed' if passed else 'Accuracy below threshold',
    }
