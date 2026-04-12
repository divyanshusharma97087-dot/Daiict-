"""
SupplyLense — Cross-Validation (Expanding Window)
Time-series compliant, no data leakage, 5-fold minimum.
"""
import numpy as np
import pandas as pd
from .metrics import evaluate_model


def expanding_window_cv(df, model_fn, n_folds=5, min_train_days=180, test_days=30):
    """
    Expanding window cross-validation for time-series data.
    
    Args:
        df: DataFrame sorted by date, with 'date', 'units_sold', and features.
        model_fn: callable(train_df, test_df) → (pred_50, pred_10, pred_90)
        n_folds: number of CV folds (5 minimum)
        min_train_days: minimum training window for fold 1
        test_days: test window per fold
    
    Returns:
        fold_metrics: list of dicts, one per fold
        avg_metrics: dict of averaged metrics
    """
    total_days = len(df)
    
    if total_days > 900:
        n_folds = min(8, n_folds + 3)
    
    # Calculate fold expansion step
    available = total_days - min_train_days - test_days
    if available < 0:
        print(f"  ⚠ Not enough data for CV ({total_days} days, need {min_train_days + test_days})")
        return [], {}
    
    step = max(1, available // n_folds)
    
    fold_metrics = []
    for fold in range(n_folds):
        train_end = min_train_days + fold * step
        test_start = train_end
        test_end = min(test_start + test_days, total_days)
        
        if test_end <= test_start:
            break
        
        train_df = df.iloc[:train_end].copy()
        test_df = df.iloc[test_start:test_end].copy()
        
        try:
            pred_50, pred_10, pred_90 = model_fn(train_df, test_df)
            
            # Clip negatives
            pred_50 = np.clip(pred_50, 0, None)
            pred_10 = np.clip(pred_10, 0, None) if pred_10 is not None else None
            pred_90 = np.clip(pred_90, 0, None) if pred_90 is not None else None
            
            # Fix quantile crossing via isotonic regression
            if pred_10 is not None and pred_90 is not None:
                pred_10 = np.minimum(pred_10, pred_50)
                pred_90 = np.maximum(pred_90, pred_50)
            
            actual = test_df['units_sold'].values
            metrics = evaluate_model(actual, pred_50, pred_10, pred_90)
            metrics['fold'] = fold + 1
            metrics['train_days'] = train_end
            metrics['test_days'] = test_end - test_start
            fold_metrics.append(metrics)
            
        except Exception as e:
            print(f"    Fold {fold + 1} failed: {e}")
            fold_metrics.append({'fold': fold + 1, 'status': 'ERROR', 'error': str(e)})
    
    # Average across successful folds
    valid = [m for m in fold_metrics if m.get('status') == 'OK']
    if not valid:
        return fold_metrics, {'status': 'ERROR', 'wmape': 999, 'rmse': 999}
    
    avg = {}
    for key in ['wmape', 'rmse', 'pinball_10', 'pinball_90', 'pinball_composite', 'coverage']:
        vals = [m[key] for m in valid if key in m]
        if vals:
            avg[key] = round(np.mean(vals), 2)
            avg[f'{key}_std'] = round(np.std(vals), 2)
    
    avg['status'] = 'OK'
    avg['n_folds'] = len(valid)
    avg['n_folds_total'] = len(fold_metrics)
    
    return fold_metrics, avg
