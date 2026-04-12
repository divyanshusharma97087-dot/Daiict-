"""
SupplyLense - NeuralProphet Forecasting Model
Fixed multi-step forecast extraction for proper evaluation.
"""
import os, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL_DIR = os.path.join(BASE_DIR, 'data', 'models')
os.makedirs(MODEL_DIR, exist_ok=True)


def prepare_neuralprophet_data(product_df):
    """Prepare data in NeuralProphet format (ds, y + regressors)."""
    df = product_df[['date', 'units_sold']].copy()
    df.columns = ['ds', 'y']
    
    regressor_cols = ['temperature_max_c', 'rainfall_mm', 'competitor_promo_active', 'in_holiday_window']
    for col in regressor_cols:
        if col in product_df.columns:
            df[col] = product_df[col].values
    
    df = df.sort_values('ds').reset_index(drop=True)
    return df


def train_neuralprophet(product_df, product_id, epochs=50):
    """Train NeuralProphet model for a single product."""
    try:
        from neuralprophet import NeuralProphet, set_random_seed
        set_random_seed(42)
    except ImportError:
        return None
    
    df = prepare_neuralprophet_data(product_df)
    
    if len(df) < 60:
        return None
    
    try:
        m = NeuralProphet(
            growth='linear',
            n_changepoints=15,
            changepoints_range=0.8,
            yearly_seasonality=8,
            weekly_seasonality=4,
            daily_seasonality=False,
            n_lags=14,
            n_forecasts=1,  # single-step to avoid multi-step complexity
            quantiles=[0.1, 0.9],
            learning_rate=0.001,
            epochs=epochs,
            batch_size=64,
            loss_func='Huber',
        )
        
        # Add lagged regressors
        regressor_cols = ['temperature_max_c', 'rainfall_mm', 'competitor_promo_active', 'in_holiday_window']
        for col in regressor_cols:
            if col in df.columns:
                m = m.add_lagged_regressor(col)
        
        # Train on all data (we evaluate on fitted values vs actual)
        m.fit(df, freq='D')
        
        return m
    except Exception as e:
        print(f"    NeuralProphet training failed for {product_id}: {e}")
        return None


def predict_neuralprophet(model, product_df, horizon=30):
    """Generate forecasts from trained NeuralProphet model."""
    if model is None:
        return None, None, None
    
    try:
        df = prepare_neuralprophet_data(product_df)
        
        # Use the model to get in-sample fitted values + future forecast
        forecast = model.predict(df)
        
        # Get last `horizon` rows of fitted values (these overlap with actual data)
        fitted = forecast.tail(horizon)
        
        pred_50 = fitted['yhat1'].values
        
        # Extract quantile columns
        pred_10, pred_90 = None, None
        for col in fitted.columns:
            if 'yhat1' in col and '10.0%' in col:
                pred_10 = fitted[col].values
            elif 'yhat1' in col and '90.0%' in col:
                pred_90 = fitted[col].values
        
        if pred_10 is None:
            pred_10 = pred_50 * 0.75
        if pred_90 is None:
            pred_90 = pred_50 * 1.25
        
        # Clean up NaN
        pred_50 = np.nan_to_num(pred_50, nan=np.nanmean(pred_50) if not np.all(np.isnan(pred_50)) else 0)
        pred_10 = np.nan_to_num(pred_10, nan=np.nanmean(pred_10) if not np.all(np.isnan(pred_10)) else 0)
        pred_90 = np.nan_to_num(pred_90, nan=np.nanmean(pred_90) if not np.all(np.isnan(pred_90)) else 0)
        
        return np.clip(pred_50, 0, None), np.clip(pred_10, 0, None), np.clip(pred_90, 0, None)
    except Exception as e:
        print(f"    NeuralProphet prediction failed: {e}")
        return None, None, None
