"""
SupplyLense — Feature Engineering Pipeline
Merges all 6 datasets and creates ML-ready features for model training.
"""
import os
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SYNTH_DIR = os.path.join(BASE_DIR, 'data', 'synthetic')


def load_datasets():
    """Load all synthetic datasets."""
    sales = pd.read_parquet(os.path.join(SYNTH_DIR, 'sales.parquet'))
    weather = pd.read_parquet(os.path.join(SYNTH_DIR, 'weather.parquet'))
    holidays = pd.read_parquet(os.path.join(SYNTH_DIR, 'holidays.parquet'))
    products = pd.read_parquet(os.path.join(SYNTH_DIR, 'product_metadata.parquet'))
    competitors = pd.read_parquet(os.path.join(SYNTH_DIR, 'competitor_promos.parquet'))
    macro = pd.read_parquet(os.path.join(SYNTH_DIR, 'macro_signals.parquet'))
    return sales, weather, holidays, products, competitors, macro


def build_features(product_id=None):
    """Build complete feature matrix for model training."""
    print("[Features] Building feature matrix...")
    sales, weather, holidays, products, competitors, macro = load_datasets()
    
    # Ensure date columns are datetime
    for df in [sales, weather, holidays, competitors, macro]:
        df['date'] = pd.to_datetime(df['date'])
    
    # Filter to specific product if requested
    if product_id:
        sales = sales[sales['product_id'] == product_id].copy()
    
    product_ids = sales['product_id'].unique()
    all_features = []
    
    for pid in product_ids:
        prod_sales = sales[sales['product_id'] == pid].copy().sort_values('date').reset_index(drop=True)
        
        # Merge weather
        prod_sales = prod_sales.merge(
            weather[['date', 'temperature_max_c', 'temperature_min_c', 'rainfall_mm',
                     'humidity_pct', 'weather_condition', 'heatwave_flag', 'heavy_rain_flag',
                     'cold_snap_flag', 'fog_flag']],
            on='date', how='left'
        )
        
        # Merge holidays
        prod_sales = prod_sales.merge(
            holidays[['date', 'is_holiday', 'holiday_name', 'holiday_type',
                      'holiday_impact_level', 'days_to_next_holiday', 'days_since_last_holiday',
                      'in_holiday_window', 'ipl_season']],
            on='date', how='left'
        )
        
        # Merge competitor promos
        prod_sales = prod_sales.merge(
            competitors[['date', 'competitor_promo_active', 'discount_pct',
                        'estimated_demand_impact_factor']],
            on='date', how='left'
        )
        
        # Merge macro signals
        prod_sales = prod_sales.merge(
            macro[['date', 'weekly_fuel_price_index', 'consumer_sentiment_score',
                  'monthly_inflation_rate_pct', 'disposable_income_index']],
            on='date', how='left'
        )
        
        # ── Lag features ──
        for lag in [1, 2, 3, 7, 14, 21, 28]:
            prod_sales[f'lag_{lag}'] = prod_sales['units_sold'].shift(lag)
        
        # ── Rolling statistics ──
        for window in [7, 14, 28, 90]:
            prod_sales[f'rolling_mean_{window}'] = prod_sales['units_sold'].shift(1).rolling(window, min_periods=1).mean()
            prod_sales[f'rolling_std_{window}'] = prod_sales['units_sold'].shift(1).rolling(window, min_periods=1).std()
        
        for window in [7, 28]:
            prod_sales[f'rolling_min_{window}'] = prod_sales['units_sold'].shift(1).rolling(window, min_periods=1).min()
            prod_sales[f'rolling_max_{window}'] = prod_sales['units_sold'].shift(1).rolling(window, min_periods=1).max()
        
        # Exponentially weighted mean
        for span in [7, 14]:
            prod_sales[f'ewm_mean_{span}'] = prod_sales['units_sold'].shift(1).ewm(span=span, min_periods=1).mean()
        
        # ── Calendar features ──
        prod_sales['month'] = prod_sales['date'].dt.month
        prod_sales['quarter'] = prod_sales['date'].dt.quarter
        prod_sales['week_of_year'] = prod_sales['date'].dt.isocalendar().week.astype(int)
        prod_sales['is_month_start'] = prod_sales['date'].dt.is_month_start.astype(int)
        prod_sales['is_month_end'] = prod_sales['date'].dt.is_month_end.astype(int)
        
        # ── Holiday impact encoding ──
        impact_map = {'high': 2, 'medium': 1, 'low': 0, '': 0}
        prod_sales['holiday_impact_encoded'] = prod_sales['holiday_impact_level'].map(impact_map).fillna(0).astype(int)
        
        # ── Weather condition encoding ──
        condition_map = {'sunny': 0, 'partly_cloudy': 1, 'cloudy': 2, 'rainy': 3, 'fog': 4, 'heatwave': 5}
        prod_sales['weather_encoded'] = prod_sales['weather_condition'].map(condition_map).fillna(0).astype(int)
        
        # ── Interaction features ──
        prod_sales['temp_x_weekend'] = prod_sales['temperature_max_c'] * prod_sales['is_weekend']
        prod_sales['holiday_impact_x_dow'] = prod_sales['holiday_impact_encoded'] * prod_sales['day_of_week']
        
        # ── Product metadata as static features ──
        prod_meta = products[products['product_id'] == pid].iloc[0]
        ws_map = {'high': 2, 'medium': 1, 'low': 0}
        prod_sales['weather_sensitivity_encoded'] = ws_map.get(prod_meta.get('weather_sensitivity', 'low'), 0)
        prod_sales['holiday_sensitivity_encoded'] = ws_map.get(prod_meta.get('holiday_sensitivity', 'low'), 0)
        dv_map = {'fast_moving': 2, 'medium_moving': 1, 'slow_moving': 0}
        prod_sales['demand_velocity_encoded'] = dv_map.get(prod_meta.get('demand_velocity', 'medium_moving'), 1)
        prod_sales['shelf_life_days'] = prod_meta['shelf_life_days']
        prod_sales['is_perishable'] = int(prod_meta['is_perishable'])
        
        # ── Affected category match for competitor promos ──
        prod_sales['category_promo_match'] = 0  # Will be set below
        
        all_features.append(prod_sales)
    
    df = pd.concat(all_features, ignore_index=True)
    
    # Fill NaN in lag/rolling features (first few rows)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].fillna(0)
    
    # Save
    df.to_parquet(os.path.join(SYNTH_DIR, 'features.parquet'), index=False)
    print(f"  ✓ Feature matrix: {df.shape[0]} rows × {df.shape[1]} columns")
    return df


def get_feature_columns():
    """Return the list of feature columns used for model training."""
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
    
    return lag_cols + roll_cols + ewm_cols + calendar_cols + weather_cols + holiday_cols + \
           competitor_cols + macro_cols + interaction_cols + static_cols


if __name__ == '__main__':
    build_features()
