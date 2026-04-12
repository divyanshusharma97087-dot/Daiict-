"""
SupplyLense — Evaluation Metrics
WMAPE, RMSE, Pinball Loss, Coverage, and Composite Score.
"""
import numpy as np
import pandas as pd


def wmape(actual, predicted):
    """Weighted Mean Absolute Percentage Error."""
    actual = np.array(actual, dtype=float)
    predicted = np.array(predicted, dtype=float)
    total = np.sum(np.abs(actual))
    if total == 0:
        return 0.0
    return (np.sum(np.abs(actual - predicted)) / total) * 100


def rmse(actual, predicted):
    """Root Mean Squared Error."""
    actual = np.array(actual, dtype=float)
    predicted = np.array(predicted, dtype=float)
    return np.sqrt(np.mean((actual - predicted) ** 2))


def pinball_loss(actual, predicted, quantile):
    """Pinball (quantile) loss."""
    actual = np.array(actual, dtype=float)
    predicted = np.array(predicted, dtype=float)
    delta = actual - predicted
    return np.mean(np.maximum(quantile * delta, (quantile - 1) * delta))


def coverage(actual, lower, upper):
    """Prediction interval coverage (fraction of actuals within [lower, upper])."""
    actual = np.array(actual, dtype=float)
    lower = np.array(lower, dtype=float)
    upper = np.array(upper, dtype=float)
    return np.mean((actual >= lower) & (actual <= upper))


def composite_score(metrics_dict, all_models_metrics):
    """
    Composite score: 0.35*norm(WMAPE) + 0.25*norm(RMSE) + 0.30*norm(PinballComposite) + 0.10*|coverage-0.80|
    Lower is better.
    """
    if len(all_models_metrics) <= 1:
        return 0.0
    
    def normalize(val, key):
        vals = [m[key] for m in all_models_metrics if m.get('status') == 'OK']
        if not vals or max(vals) == min(vals):
            return 0.0
        return (val - min(vals)) / (max(vals) - min(vals))
    
    pinball_composite = (metrics_dict.get('pinball_10', 0) + metrics_dict.get('pinball_90', 0)) / 2
    
    score = (
        0.35 * normalize(metrics_dict['wmape'], 'wmape') +
        0.25 * normalize(metrics_dict['rmse'], 'rmse') +
        0.30 * normalize(pinball_composite, 'pinball_composite') +
        0.10 * abs(metrics_dict.get('coverage', 0.8) - 0.80)
    )
    return round(score, 4)


def evaluate_model(actual, pred_50, pred_10=None, pred_90=None):
    """
    Compute all metrics for a model's predictions.
    Returns dict of metrics.
    """
    metrics = {
        'wmape': round(wmape(actual, pred_50), 2),
        'rmse': round(rmse(actual, pred_50), 2),
        'status': 'OK',
    }
    
    if pred_10 is not None and pred_90 is not None:
        metrics['pinball_10'] = round(pinball_loss(actual, pred_10, 0.1), 2)
        metrics['pinball_90'] = round(pinball_loss(actual, pred_90, 0.9), 2)
        metrics['pinball_composite'] = round(
            (metrics['pinball_10'] + metrics['pinball_90']) / 2, 2
        )
        metrics['coverage'] = round(coverage(actual, pred_10, pred_90), 4)
    
    return metrics
