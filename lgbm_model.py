"""
SupplyLense — LightGBM Quantile Regression Model
Three separate models per product: 10th, 50th, 90th percentile.
"""
import os, warnings, pickle
import numpy as np
import pandas as pd
import lightgbm as lgb

warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL_DIR = os.path.join(BASE_DIR, 'data', 'models')
os.makedirs(MODEL_DIR, exist_ok=True)


def get_feature_cols():
    """Feature columns for LightGBM."""
    lag_cols = [f'lag_{l}' for l in [1, 2, 3, 7, 14, 21, 28]]
    roll_cols = []
    for w in [7, 14, 28, 90]:
        roll_cols.extend([f'rolling_mean_{w}', f'rolling_std_{w}'])
    for w in [7, 28]:
        roll_cols.extend([f'rolling_min_{w}', f'rolling_max_{w}'])
    ewm_cols = [f'ewm_mean_{s}' for s in [7, 14]]
    calendar_cols = ['day_of_week', 'is_weekend', 'month', 'quarter', 'week_of_year',
                     'is_month_start', 'is_month_end']
    weather_cols = ['temperature_max_c', 'temperature_min_c', 'rainfall_mm', 'humidity_pct',
                    'weather_encoded', 'heatwave_flag', 'heavy_rain_flag', 'cold_snap_flag', 'fog_flag']
    holiday_cols = ['is_holiday', 'holiday_impact_encoded', 'days_to_next_holiday',
                    'days_since_last_holiday', 'in_holiday_window', 'ipl_season']
    competitor_cols = ['competitor_promo_active', 'discount_pct', 'estimated_demand_impact_factor']
    macro_cols = ['weekly_fuel_price_index', 'consumer_sentiment_score',
                  'monthly_inflation_rate_pct', 'disposable_income_index']
    interaction_cols = ['temp_x_weekend', 'holiday_impact_x_dow']
    static_cols = ['weather_sensitivity_encoded', 'holiday_sensitivity_encoded',
                   'demand_velocity_encoded', 'shelf_life_days', 'is_perishable']
    
    return (lag_cols + roll_cols + ewm_cols + calendar_cols + weather_cols +
            holiday_cols + competitor_cols + macro_cols + interaction_cols + static_cols)


def train_lgbm_quantile(train_df, feature_cols, target_col='units_sold', quantile=0.5, n_trials=15):
    """Train a single LightGBM quantile regression model with Optuna tuning."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    
    X = train_df[feature_cols].values
    y = train_df[target_col].values
    
    # Split last 30 days for validation
    val_size = min(30, len(X) // 5)
    X_train, X_val = X[:-val_size], X[-val_size:]
    y_train, y_val = y[:-val_size], y[-val_size:]
    
    def objective(trial):
        params = {
            'objective': 'quantile',
            'alpha': quantile,
            'metric': 'quantile',
            'num_leaves': trial.suggest_int('num_leaves', 20, 150),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'min_child_samples': trial.suggest_int('min_child_samples', 5, 50),
            'feature_fraction': trial.suggest_float('feature_fraction', 0.6, 1.0),
            'bagging_fraction': trial.suggest_float('bagging_fraction', 0.6, 1.0),
            'bagging_freq': 5,
            'lambda_l1': trial.suggest_float('lambda_l1', 0, 5),
            'lambda_l2': trial.suggest_float('lambda_l2', 0, 5),
            'verbose': -1,
            'n_jobs': -1,
        }
        
        dtrain = lgb.Dataset(X_train, y_train)
        dval = lgb.Dataset(X_val, y_val, reference=dtrain)
        
        model = lgb.train(
            params, dtrain,
            num_boost_round=500,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(20, verbose=False), lgb.log_evaluation(0)]
        )
        
        pred = model.predict(X_val)
        # Quantile loss for validation
        delta = y_val - pred
        loss = np.mean(np.maximum(quantile * delta, (quantile - 1) * delta))
        return loss
    
    study = optuna.create_study(direction='minimize')
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    
    # Retrain with best params on full data
    best_params = study.best_params
    best_params.update({
        'objective': 'quantile',
        'alpha': quantile,
        'metric': 'quantile',
        'verbose': -1,
        'n_jobs': -1,
        'bagging_freq': 5,
    })
    
    dtrain = lgb.Dataset(X, y)
    model = lgb.train(best_params, dtrain, num_boost_round=500)
    
    return model, best_params


def train_lgbm_for_product(product_df, feature_cols, product_id, n_trials=15):
    """Train all 3 quantile models for a single product."""
    models = {}
    for q, label in [(0.1, 'q10'), (0.5, 'q50'), (0.9, 'q90')]:
        try:
            model, params = train_lgbm_quantile(product_df, feature_cols, quantile=q, n_trials=n_trials)
            models[label] = {'model': model, 'params': params}
        except Exception as e:
            print(f"    ⚠ LightGBM {label} failed for {product_id}: {e}")
            models[label] = None
    
    return models


def predict_lgbm(models, test_df, feature_cols):
    """Generate predictions from trained LightGBM models."""
    X = test_df[feature_cols].values
    preds = {}
    
    for label in ['q10', 'q50', 'q90']:
        if models.get(label) and models[label].get('model'):
            pred = models[label]['model'].predict(X)
            pred = np.clip(pred, 0, None)
            preds[label] = pred
        else:
            preds[label] = None
    
    return preds.get('q50'), preds.get('q10'), preds.get('q90')


def lgbm_cv_predict_fn(feature_cols):
    """Return a prediction function for cross-validation."""
    def predict_fn(train_df, test_df):
        models = train_lgbm_for_product(train_df, feature_cols, 'cv', n_trials=8)
        return predict_lgbm(models, test_df, feature_cols)
    return predict_fn


def save_models(all_models, path=None):
    """Save all trained models."""
    if path is None:
        path = os.path.join(MODEL_DIR, 'lgbm_models.pkl')
    with open(path, 'wb') as f:
        # Can't pickle lgb models directly with full objects, save params + retrain
        save_data = {}
        for pid, models in all_models.items():
            save_data[pid] = {}
            for q_label, m_data in models.items():
                if m_data and m_data.get('model'):
                    save_data[pid][q_label] = {
                        'model_str': m_data['model'].model_to_string(),
                        'params': m_data['params']
                    }
        pickle.dump(save_data, f)


def load_models(path=None):
    """Load saved models."""
    if path is None:
        path = os.path.join(MODEL_DIR, 'lgbm_models.pkl')
    with open(path, 'rb') as f:
        save_data = pickle.load(f)
    
    all_models = {}
    for pid, models in save_data.items():
        all_models[pid] = {}
        for q_label, m_data in models.items():
            model = lgb.Booster(model_str=m_data['model_str'])
            all_models[pid][q_label] = {'model': model, 'params': m_data['params']}
    
    return all_models
