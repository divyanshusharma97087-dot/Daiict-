"""
SupplyLense — Complete Synthetic Dataset Generation Pipeline
Generates all 6 datasets (D1-D6) aligned to weather data temporal anchor.
City: Ahmedabad, Gujarat, India  |  Store: Urban General Grocery
"""
import os, sys, json, warnings
import numpy as np
import pandas as pd
import requests
from datetime import datetime, timedelta
from scipy import stats

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

warnings.filterwarnings('ignore')
np.random.seed(42)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW_DIR = os.path.join(BASE_DIR, 'data', 'raw')
SYNTH_DIR = os.path.join(BASE_DIR, 'data', 'synthetic')
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(SYNTH_DIR, exist_ok=True)

# ──────────────────────────────────────────────
# Store Configuration (Onboarding defaults)
# ──────────────────────────────────────────────
STORE_CONFIG = {
    'city': 'Ahmedabad',
    'state': 'Gujarat',
    'latitude': 23.0225,
    'longitude': 72.5714,
    'area_type': 'Urban',
    'urban_density': 'High-density',
    'store_type': 'General Grocery',
    'store_id': 'STORE_AHM_001',
    'operating_since': '2020-01-01',
}

# ──────────────────────────────────────────────
# D4: Product Metadata (static reference)
# ──────────────────────────────────────────────
PRODUCTS = [
    {'product_id': 'P001', 'product_name': 'Full-cream Milk (500ml)', 'category': 'Dairy',
     'shelf_life_days': 2, 'is_perishable': True, 'unit_cost_inr': 25.0, 'unit_price_inr': 30.0,
     'peak_season': 'all', 'weather_sensitivity': 'medium', 'holiday_sensitivity': 'low',
     'demand_velocity': 'fast_moving', 'base_demand': 80},
    {'product_id': 'P002', 'product_name': 'Buttermilk (200ml)', 'category': 'Dairy',
     'shelf_life_days': 3, 'is_perishable': True, 'unit_cost_inr': 10.0, 'unit_price_inr': 15.0,
     'peak_season': 'summer', 'weather_sensitivity': 'high', 'holiday_sensitivity': 'low',
     'demand_velocity': 'fast_moving', 'base_demand': 60},
    {'product_id': 'P003', 'product_name': 'Curd (400g)', 'category': 'Dairy',
     'shelf_life_days': 5, 'is_perishable': True, 'unit_cost_inr': 30.0, 'unit_price_inr': 40.0,
     'peak_season': 'summer', 'weather_sensitivity': 'medium', 'holiday_sensitivity': 'medium',
     'demand_velocity': 'medium_moving', 'base_demand': 45},
    {'product_id': 'P004', 'product_name': 'Paneer (200g)', 'category': 'Dairy',
     'shelf_life_days': 7, 'is_perishable': True, 'unit_cost_inr': 60.0, 'unit_price_inr': 80.0,
     'peak_season': 'festive', 'weather_sensitivity': 'low', 'holiday_sensitivity': 'high',
     'demand_velocity': 'medium_moving', 'base_demand': 25},
    {'product_id': 'P005', 'product_name': 'Butter (100g)', 'category': 'Dairy',
     'shelf_life_days': 30, 'is_perishable': False, 'unit_cost_inr': 40.0, 'unit_price_inr': 55.0,
     'peak_season': 'winter', 'weather_sensitivity': 'medium', 'holiday_sensitivity': 'medium',
     'demand_velocity': 'medium_moving', 'base_demand': 20},
    {'product_id': 'P006', 'product_name': 'Biscuits (assorted 100g)', 'category': 'Snacks',
     'shelf_life_days': 180, 'is_perishable': False, 'unit_cost_inr': 15.0, 'unit_price_inr': 20.0,
     'peak_season': 'all', 'weather_sensitivity': 'low', 'holiday_sensitivity': 'medium',
     'demand_velocity': 'fast_moving', 'base_demand': 50},
    {'product_id': 'P007', 'product_name': 'Namkeen (200g)', 'category': 'Snacks',
     'shelf_life_days': 90, 'is_perishable': False, 'unit_cost_inr': 25.0, 'unit_price_inr': 40.0,
     'peak_season': 'festive', 'weather_sensitivity': 'low', 'holiday_sensitivity': 'high',
     'demand_velocity': 'medium_moving', 'base_demand': 30},
    {'product_id': 'P008', 'product_name': 'Sweets / Mithai (250g)', 'category': 'Sweets',
     'shelf_life_days': 3, 'is_perishable': True, 'unit_cost_inr': 80.0, 'unit_price_inr': 120.0,
     'peak_season': 'festive', 'weather_sensitivity': 'low', 'holiday_sensitivity': 'high',
     'demand_velocity': 'slow_moving', 'base_demand': 15},
    {'product_id': 'P009', 'product_name': 'Cold Drink / Soda (600ml)', 'category': 'Beverages',
     'shelf_life_days': 270, 'is_perishable': False, 'unit_cost_inr': 25.0, 'unit_price_inr': 40.0,
     'peak_season': 'summer', 'weather_sensitivity': 'high', 'holiday_sensitivity': 'medium',
     'demand_velocity': 'fast_moving', 'base_demand': 55},
    {'product_id': 'P010', 'product_name': 'Packaged Water (1L)', 'category': 'Beverages',
     'shelf_life_days': 365, 'is_perishable': False, 'unit_cost_inr': 10.0, 'unit_price_inr': 20.0,
     'peak_season': 'summer', 'weather_sensitivity': 'high', 'holiday_sensitivity': 'low',
     'demand_velocity': 'fast_moving', 'base_demand': 70},
    {'product_id': 'P011', 'product_name': 'Bread Loaf (400g)', 'category': 'Staples',
     'shelf_life_days': 4, 'is_perishable': True, 'unit_cost_inr': 25.0, 'unit_price_inr': 35.0,
     'peak_season': 'all', 'weather_sensitivity': 'low', 'holiday_sensitivity': 'low',
     'demand_velocity': 'fast_moving', 'base_demand': 40},
    {'product_id': 'P012', 'product_name': 'Eggs (tray of 6)', 'category': 'Staples',
     'shelf_life_days': 14, 'is_perishable': True, 'unit_cost_inr': 30.0, 'unit_price_inr': 42.0,
     'peak_season': 'winter', 'weather_sensitivity': 'low', 'holiday_sensitivity': 'low',
     'demand_velocity': 'medium_moving', 'base_demand': 35},
]


def generate_product_metadata():
    """D4: Product Metadata — static reference dataset."""
    print("[D4] Generating product metadata...")
    df = pd.DataFrame(PRODUCTS)
    df['margin_pct'] = ((df['unit_price_inr'] - df['unit_cost_inr']) / df['unit_price_inr'] * 100).round(1)
    df['store_id'] = STORE_CONFIG['store_id']
    cols = ['product_id', 'product_name', 'category', 'shelf_life_days', 'is_perishable',
            'unit_cost_inr', 'unit_price_inr', 'margin_pct', 'peak_season',
            'weather_sensitivity', 'holiday_sensitivity', 'demand_velocity', 'store_id']
    df = df[cols]
    df.to_parquet(os.path.join(SYNTH_DIR, 'product_metadata.parquet'), index=False)
    df.to_csv(os.path.join(SYNTH_DIR, 'product_metadata.csv'), index=False)
    print(f"  ✓ {len(df)} products saved")
    return df


def download_weather_data():
    """D1: Download weather from Open-Meteo Historical API for Ahmedabad."""
    print("[D1] Downloading Ahmedabad weather data from Open-Meteo...")
    cache_path = os.path.join(RAW_DIR, 'weather_ahmedabad_raw.csv')
    
    if os.path.exists(cache_path):
        print("  → Using cached weather data")
        return pd.read_csv(cache_path, parse_dates=['date'])
    
    # Download daily data: 2020-01-01 to 2024-03-31 (1552 days)
    url = (
        "https://archive-api.open-meteo.com/v1/archive"
        "?latitude=23.0225&longitude=72.5714"
        "&start_date=2020-01-01&end_date=2024-03-31"
        "&daily=temperature_2m_max,temperature_2m_min,precipitation_sum,"
        "relative_humidity_2m_mean,weather_code,wind_speed_10m_max"
        "&timezone=Asia%2FKolkata"
    )
    
    try:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        daily = data['daily']
        df = pd.DataFrame({
            'date': pd.to_datetime(daily['time']),
            'temperature_max_c': daily['temperature_2m_max'],
            'temperature_min_c': daily['temperature_2m_min'],
            'rainfall_mm': daily['precipitation_sum'],
            'humidity_pct': daily['relative_humidity_2m_mean'],
            'weather_code': daily.get('weather_code', [0]*len(daily['time'])),
            'wind_speed_kmh': daily.get('wind_speed_10m_max', [10]*len(daily['time'])),
        })
        print(f"  ✓ Downloaded {len(df)} days from API")
    except Exception as e:
        print(f"  ⚠ API failed ({e}), generating synthetic Ahmedabad weather...")
        df = _generate_synthetic_weather()
    
    # Derive weather_condition from WMO weather codes
    df['weather_condition'] = df['weather_code'].apply(_wmo_to_condition)
    
    # Add derived heatwave / heavy_rain / cold_snap / fog flags
    df['heatwave_flag'] = (df['temperature_max_c'] >= 42).astype(int)
    df['heavy_rain_flag'] = (df['rainfall_mm'] >= 30).astype(int)
    df['cold_snap_flag'] = (df['temperature_min_c'] <= 8).astype(int)
    df['fog_flag'] = ((df['humidity_pct'] >= 90) & (df['temperature_min_c'] <= 15)).astype(int)
    
    # Backfill to 1552 days if needed
    target_start = pd.Timestamp('2020-01-01')
    target_end = pd.Timestamp('2024-03-31')
    full_dates = pd.date_range(target_start, target_end, freq='D')
    df = df.set_index('date').reindex(full_dates).reset_index().rename(columns={'index': 'date'})
    
    # Fill any NaN with synthetic values
    for col in ['temperature_max_c', 'temperature_min_c', 'rainfall_mm', 'humidity_pct']:
        if df[col].isna().any():
            df[col] = df[col].ffill().bfill()
    df['weather_condition'] = df['weather_condition'].fillna('sunny')
    for flag_col in ['heatwave_flag', 'heavy_rain_flag', 'cold_snap_flag', 'fog_flag', 'weather_code', 'wind_speed_kmh']:
        df[flag_col] = df[flag_col].fillna(0).astype(float)
    
    df.to_csv(cache_path, index=False)
    df.to_parquet(os.path.join(SYNTH_DIR, 'weather.parquet'), index=False)
    df.to_csv(os.path.join(SYNTH_DIR, 'weather.csv'), index=False)
    print(f"  ✓ Weather dataset: {len(df)} days ({df['date'].min().date()} → {df['date'].max().date()})")
    return df


def _wmo_to_condition(code):
    """Map WMO weather code to categorical condition."""
    if pd.isna(code): return 'sunny'
    code = int(code)
    if code in [0, 1]: return 'sunny'
    if code in [2]: return 'partly_cloudy'
    if code in [3]: return 'cloudy'
    if code in [45, 48]: return 'fog'
    if code in [51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82, 95, 96, 99]: return 'rainy'
    return 'partly_cloudy'


def _generate_synthetic_weather():
    """Fallback: generate synthetic Ahmedabad weather using sinusoidal model."""
    dates = pd.date_range('2020-01-01', '2024-03-31', freq='D')
    n = len(dates)
    day_of_year = dates.dayofyear.values.astype(float)
    
    # Ahmedabad temperature model (hot semi-arid climate)
    # Summer peak ~42°C in May (day 140), winter min ~12°C in Jan (day 15)
    temp_max = 33 + 9 * np.sin(2 * np.pi * (day_of_year - 100) / 365) + np.random.normal(0, 2, n)
    temp_min = 20 + 8 * np.sin(2 * np.pi * (day_of_year - 100) / 365) + np.random.normal(0, 1.5, n)
    temp_max = np.clip(temp_max, 15, 48)
    temp_min = np.clip(temp_min, 5, 38)
    temp_min = np.minimum(temp_min, temp_max - 3)
    
    # Monsoon rainfall (June-September heavy, rest sparse)
    month = dates.month.values
    is_monsoon = np.isin(month, [6, 7, 8, 9])
    rainfall = np.zeros(n)
    rainfall[is_monsoon] = np.random.exponential(8, is_monsoon.sum()) * (np.random.random(is_monsoon.sum()) > 0.3)
    rainfall[~is_monsoon] = np.random.exponential(1, (~is_monsoon).sum()) * (np.random.random((~is_monsoon).sum()) > 0.85)
    rainfall = np.clip(rainfall, 0, 150).round(1)
    
    # Humidity
    humidity = 45 + 25 * np.isin(month, [6, 7, 8, 9]).astype(float) + np.random.normal(0, 8, n)
    humidity = np.clip(humidity, 15, 98).round(0)
    
    # Weather codes
    codes = np.where(rainfall > 20, 65,   # heavy rain
            np.where(rainfall > 5, 61,     # moderate rain
            np.where(rainfall > 0, 51,     # light drizzle
            np.where(humidity > 90, 45,    # fog
            np.where(temp_max > 42, 0,     # heatwave (sunny)
            np.where(np.random.random(n) > 0.6, 2, 0))))))  # partly cloudy or sunny
    
    return pd.DataFrame({
        'date': dates,
        'temperature_max_c': temp_max.round(1),
        'temperature_min_c': temp_min.round(1),
        'rainfall_mm': rainfall,
        'humidity_pct': humidity,
        'weather_code': codes,
        'wind_speed_kmh': (10 + 5 * np.random.random(n)).round(1),
    })


def generate_holidays(dates):
    """D3: Holiday & Events Dataset for Ahmedabad/Gujarat."""
    print("[D3] Generating holidays & events dataset...")
    n = len(dates)
    df = pd.DataFrame({'date': dates})
    df['is_holiday'] = 0
    df['holiday_name'] = ''
    df['holiday_type'] = ''
    df['holiday_impact_level'] = ''
    
    try:
        import holidays as hol
        india_holidays = hol.India(years=list(range(2020, 2025)))
        for i, row in df.iterrows():
            d = row['date'].date() if hasattr(row['date'], 'date') else row['date']
            if d in india_holidays:
                df.at[i, 'is_holiday'] = 1
                df.at[i, 'holiday_name'] = india_holidays.get(d, '')
                df.at[i, 'holiday_type'] = 'national'
                df.at[i, 'holiday_impact_level'] = 'medium'
    except Exception:
        pass
    
    # Major festivals with precise dates & impact levels
    festivals = {
        # Diwali (approximate dates)
        '2020-11-14': ('Diwali', 'religious', 'high'),
        '2020-11-15': ('Diwali', 'religious', 'high'),
        '2021-11-04': ('Diwali', 'religious', 'high'),
        '2021-11-05': ('Diwali', 'religious', 'high'),
        '2022-10-24': ('Diwali', 'religious', 'high'),
        '2022-10-25': ('Diwali', 'religious', 'high'),
        '2023-11-12': ('Diwali', 'religious', 'high'),
        '2023-11-13': ('Diwali', 'religious', 'high'),
        '2024-11-01': ('Diwali', 'religious', 'high'),
        # Holi
        '2020-03-10': ('Holi', 'religious', 'high'),
        '2021-03-29': ('Holi', 'religious', 'high'),
        '2022-03-18': ('Holi', 'religious', 'high'),
        '2023-03-08': ('Holi', 'religious', 'high'),
        '2024-03-25': ('Holi', 'religious', 'high'),
        # Navratri (Gujarat special - 9 days each year)
        '2020-10-17': ('Navratri', 'religious', 'high'),
        '2020-10-18': ('Navratri', 'religious', 'high'),
        '2020-10-19': ('Navratri', 'religious', 'high'),
        '2020-10-20': ('Navratri', 'religious', 'high'),
        '2020-10-21': ('Navratri', 'religious', 'high'),
        '2020-10-22': ('Navratri', 'religious', 'high'),
        '2020-10-23': ('Navratri', 'religious', 'high'),
        '2020-10-24': ('Navratri', 'religious', 'high'),
        '2020-10-25': ('Navratri', 'religious', 'high'),
        '2021-10-07': ('Navratri', 'religious', 'high'),
        '2021-10-08': ('Navratri', 'religious', 'high'),
        '2021-10-09': ('Navratri', 'religious', 'high'),
        '2021-10-10': ('Navratri', 'religious', 'high'),
        '2021-10-11': ('Navratri', 'religious', 'high'),
        '2021-10-12': ('Navratri', 'religious', 'high'),
        '2021-10-13': ('Navratri', 'religious', 'high'),
        '2021-10-14': ('Navratri', 'religious', 'high'),
        '2021-10-15': ('Navratri', 'religious', 'high'),
        '2022-09-26': ('Navratri', 'religious', 'high'),
        '2022-09-27': ('Navratri', 'religious', 'high'),
        '2022-09-28': ('Navratri', 'religious', 'high'),
        '2022-09-29': ('Navratri', 'religious', 'high'),
        '2022-09-30': ('Navratri', 'religious', 'high'),
        '2022-10-01': ('Navratri', 'religious', 'high'),
        '2022-10-02': ('Navratri', 'religious', 'high'),
        '2022-10-03': ('Navratri', 'religious', 'high'),
        '2022-10-04': ('Navratri', 'religious', 'high'),
        '2023-10-15': ('Navratri', 'religious', 'high'),
        '2023-10-16': ('Navratri', 'religious', 'high'),
        '2023-10-17': ('Navratri', 'religious', 'high'),
        '2023-10-18': ('Navratri', 'religious', 'high'),
        '2023-10-19': ('Navratri', 'religious', 'high'),
        '2023-10-20': ('Navratri', 'religious', 'high'),
        '2023-10-21': ('Navratri', 'religious', 'high'),
        '2023-10-22': ('Navratri', 'religious', 'high'),
        '2023-10-23': ('Navratri', 'religious', 'high'),
        '2023-10-24': ('Navratri', 'religious', 'high'),
        # Uttarayan / Makar Sankranti (Jan 14 - huge in Gujarat)
        '2020-01-14': ('Uttarayan', 'religious', 'high'),
        '2020-01-15': ('Uttarayan', 'religious', 'high'),
        '2021-01-14': ('Uttarayan', 'religious', 'high'),
        '2021-01-15': ('Uttarayan', 'religious', 'high'),
        '2022-01-14': ('Uttarayan', 'religious', 'high'),
        '2022-01-15': ('Uttarayan', 'religious', 'high'),
        '2023-01-14': ('Uttarayan', 'religious', 'high'),
        '2023-01-15': ('Uttarayan', 'religious', 'high'),
        '2024-01-14': ('Uttarayan', 'religious', 'high'),
        '2024-01-15': ('Uttarayan', 'religious', 'high'),
        # Eid-ul-Fitr
        '2020-05-25': ('Eid-ul-Fitr', 'religious', 'medium'),
        '2021-05-14': ('Eid-ul-Fitr', 'religious', 'medium'),
        '2022-05-03': ('Eid-ul-Fitr', 'religious', 'medium'),
        '2023-04-22': ('Eid-ul-Fitr', 'religious', 'medium'),
        '2024-04-11': ('Eid-ul-Fitr', 'religious', 'medium'),
        # Christmas
        '2020-12-25': ('Christmas', 'religious', 'medium'),
        '2021-12-25': ('Christmas', 'religious', 'medium'),
        '2022-12-25': ('Christmas', 'religious', 'medium'),
        '2023-12-25': ('Christmas', 'religious', 'medium'),
        # Janmashtami
        '2020-08-12': ('Janmashtami', 'religious', 'medium'),
        '2021-08-30': ('Janmashtami', 'religious', 'medium'),
        '2022-08-19': ('Janmashtami', 'religious', 'medium'),
        '2023-09-07': ('Janmashtami', 'religious', 'medium'),
        # Republic Day, Independence Day, Gandhi Jayanti
    }
    
    # Add national holidays for all years
    for y in range(2020, 2025):
        festivals[f'{y}-01-26'] = ('Republic Day', 'national', 'medium')
        festivals[f'{y}-08-15'] = ('Independence Day', 'national', 'medium')
        festivals[f'{y}-10-02'] = ('Gandhi Jayanti', 'national', 'low')
    
    # Apply festival overrides
    for date_str, (name, htype, impact) in festivals.items():
        try:
            dt = pd.Timestamp(date_str)
            mask = df['date'] == dt
            if mask.any():
                df.loc[mask, 'is_holiday'] = 1
                df.loc[mask, 'holiday_name'] = name
                df.loc[mask, 'holiday_type'] = htype
                df.loc[mask, 'holiday_impact_level'] = impact
        except Exception:
            continue
    
    # IPL season flags (April-May each year)
    month = df['date'].dt.month
    df['ipl_season'] = ((month >= 4) & (month <= 5)).astype(int)
    
    # Local fair/mela (2-3 per year, 3-7 day duration)
    for y in range(2020, 2025):
        n_mela = np.random.randint(2, 4)
        for _ in range(n_mela):
            start_day = np.random.randint(30, 330)
            duration = np.random.randint(3, 8)
            mela_start = pd.Timestamp(f'{y}-01-01') + timedelta(days=int(start_day))
            mela_dates = pd.date_range(mela_start, periods=duration, freq='D')
            for md in mela_dates:
                mask = df['date'] == md
                if mask.any() and df.loc[mask, 'is_holiday'].values[0] == 0:
                    df.loc[mask, 'is_holiday'] = 1
                    df.loc[mask, 'holiday_name'] = 'Local Mela'
                    df.loc[mask, 'holiday_type'] = 'regional'
                    df.loc[mask, 'holiday_impact_level'] = 'low'
    
    # Compute derived columns
    # days_to_next_holiday
    holiday_dates = df[df['is_holiday'] == 1]['date'].values
    df['days_to_next_holiday'] = 999
    df['days_since_last_holiday'] = 999
    
    for i, row in df.iterrows():
        future = holiday_dates[holiday_dates > row['date']]
        if len(future) > 0:
            df.at[i, 'days_to_next_holiday'] = (pd.Timestamp(future[0]) - row['date']).days
        past = holiday_dates[holiday_dates <= row['date']]
        if len(past) > 0:
            df.at[i, 'days_since_last_holiday'] = (row['date'] - pd.Timestamp(past[-1])).days
    
    # in_holiday_window: True for 3 days before and 2 days after any high-impact event
    df['in_holiday_window'] = 0
    high_impact_dates = df[df['holiday_impact_level'] == 'high']['date'].values
    for hd in high_impact_dates:
        window_start = pd.Timestamp(hd) - timedelta(days=3)
        window_end = pd.Timestamp(hd) + timedelta(days=2)
        mask = (df['date'] >= window_start) & (df['date'] <= window_end)
        df.loc[mask, 'in_holiday_window'] = 1
    
    df.to_parquet(os.path.join(SYNTH_DIR, 'holidays.parquet'), index=False)
    df.to_csv(os.path.join(SYNTH_DIR, 'holidays.csv'), index=False)
    n_holidays = df['is_holiday'].sum()
    print(f"  ✓ Holidays dataset: {n} days, {n_holidays} holiday days")
    return df


def generate_sales(weather_df, holidays_df, products_df):
    """D2: Sales Dataset — multiplicative model per product per day."""
    print("[D2] Generating synthetic sales data...")
    dates = weather_df['date'].values
    n_days = len(dates)
    
    # Location multiplier for high-density urban Ahmedabad
    location_mult = 1.2
    
    all_rows = []
    for _, prod in products_df.iterrows():
        pid = prod['product_id']
        pname = prod['product_name']
        cat = prod['category']
        base = prod.get('base_demand', 30)
        
        # Look up base_demand from PRODUCTS list
        prod_info = [p for p in PRODUCTS if p['product_id'] == pid][0]
        base = prod_info['base_demand']
        
        for day_idx in range(n_days):
            dt = pd.Timestamp(dates[day_idx])
            dow = dt.dayofweek  # 0=Mon, 6=Sun
            month = dt.month
            
            # Day of week factor
            if cat in ['Snacks', 'Beverages']:
                dow_factor = 1.2 if dow >= 5 else 1.0  # weekend +20%
            elif cat == 'Dairy' and pid == 'P001':
                dow_factor = 1.1 if dow == 0 else 1.0  # Monday restock
            elif cat == 'Staples':
                dow_factor = 0.95 if dow >= 5 else 1.0
            else:
                dow_factor = 1.0 + 0.05 * (dow >= 5)
            
            # Weather factor
            w = weather_df.iloc[day_idx]
            temp_max = w.get('temperature_max_c', 35)
            rain = w.get('rainfall_mm', 0)
            weather_factor = 1.0
            
            ws = prod_info['weather_sensitivity']
            if ws == 'high':
                if cat == 'Beverages':
                    # Heatwave boosts cold drinks
                    if temp_max >= 42:
                        weather_factor = 1.7
                    elif temp_max >= 38:
                        weather_factor = 1.4
                    elif temp_max >= 34:
                        weather_factor = 1.2
                    if rain > 20:
                        weather_factor *= 0.6
                elif cat == 'Dairy' and pid == 'P002':  # Buttermilk
                    if temp_max >= 38:
                        weather_factor = 1.5
                    elif temp_max >= 34:
                        weather_factor = 1.3
            elif ws == 'medium':
                if temp_max >= 40:
                    weather_factor = 0.9 if cat == 'Dairy' else 1.1
                if rain > 20:
                    weather_factor *= (1.25 if pid == 'P011' else 0.9)  # Bread up in rain
            
            # Holiday factor
            h = holidays_df.iloc[day_idx]
            holiday_factor = 1.0
            hs = prod_info['holiday_sensitivity']
            if h['is_holiday'] == 1:
                hname = h['holiday_name']
                if 'Diwali' in str(hname):
                    if cat == 'Sweets': holiday_factor = 5.0
                    elif cat == 'Snacks': holiday_factor = 3.0
                    elif cat == 'Dairy' and pid == 'P004': holiday_factor = 2.5  # Paneer
                    else: holiday_factor = 1.3
                elif 'Navratri' in str(hname):
                    if cat == 'Sweets': holiday_factor = 3.0
                    elif cat == 'Snacks': holiday_factor = 2.0
                    elif cat == 'Dairy': holiday_factor = 1.5
                    else: holiday_factor = 1.2
                elif 'Holi' in str(hname):
                    if cat == 'Beverages': holiday_factor = 2.0
                    elif cat == 'Sweets': holiday_factor = 2.5
                    elif cat == 'Snacks': holiday_factor = 1.8
                    else: holiday_factor = 1.2
                elif 'Uttarayan' in str(hname):
                    if cat == 'Snacks': holiday_factor = 2.5
                    elif cat == 'Sweets': holiday_factor = 2.0
                    else: holiday_factor = 1.3
                elif 'Eid' in str(hname):
                    if cat == 'Sweets': holiday_factor = 3.0
                    elif cat == 'Snacks': holiday_factor = 1.5
                    else: holiday_factor = 1.1
                elif hs == 'high':
                    holiday_factor = 1.5
                elif hs == 'medium':
                    holiday_factor = 1.2
            
            # Holiday window (pre/post event lift)
            if h['in_holiday_window'] == 1 and h['is_holiday'] == 0:
                if hs == 'high':
                    holiday_factor *= 1.3
                elif hs == 'medium':
                    holiday_factor *= 1.15
            
            # IPL season boost for beverages
            if h.get('ipl_season', 0) == 1 and cat == 'Beverages':
                holiday_factor *= 1.15
            
            # Seasonal/month factor
            season_factor = 1.0
            ps = prod_info['peak_season']
            if ps == 'summer' and month in [3, 4, 5, 6]:
                season_factor = 1.3
            elif ps == 'winter' and month in [11, 12, 1, 2]:
                season_factor = 1.2
            elif ps == 'monsoon' and month in [7, 8, 9]:
                season_factor = 1.15
            elif ps == 'festive' and month in [10, 11]:
                season_factor = 1.2
            
            # Trend factor: slow linear growth 0.03% per day
            trend_factor = 1.0 + 0.0003 * day_idx
            
            # Noise: multiplicative log-normal with sigma=0.08
            noise = np.random.lognormal(0, 0.08)
            
            # Final sales
            units = base * location_mult * dow_factor * weather_factor * holiday_factor * season_factor * trend_factor * noise
            units = max(1, int(round(units)))
            
            revenue = units * prod_info['unit_price_inr']
            
            # Stock available (simplistic — always enough + buffer)
            stock = units + np.random.randint(5, 30)
            
            # Units wasted (perishables only)
            wasted = 0
            if prod_info['is_perishable'] and stock > units * 1.5:
                wasted = max(0, int(np.random.exponential(2)) if np.random.random() > 0.7 else 0)
            
            all_rows.append({
                'date': dt,
                'product_id': pid,
                'product_name': pname,
                'category': cat,
                'units_sold': units,
                'revenue_inr': round(revenue, 2),
                'store_id': STORE_CONFIG['store_id'],
                'day_of_week': dow,
                'is_weekend': int(dow >= 5),
                'stock_available': stock,
                'units_wasted': wasted,
            })
    
    df = pd.DataFrame(all_rows)
    df.to_parquet(os.path.join(SYNTH_DIR, 'sales.parquet'), index=False)
    df.to_csv(os.path.join(SYNTH_DIR, 'sales.csv'), index=False)
    print(f"  ✓ Sales dataset: {len(df)} rows ({len(products_df)} products × {n_days} days)")
    return df


def generate_competitor_promos(dates):
    """D5: Competitor Promotions Dataset."""
    print("[D5] Generating competitor promotions...")
    n = len(dates)
    df = pd.DataFrame({'date': dates})
    df['competitor_promo_active'] = 0
    df['affected_category'] = ''
    df['discount_pct'] = 0.0
    df['estimated_demand_impact_factor'] = 1.0
    
    categories = ['Dairy', 'Snacks', 'Beverages', 'Staples', 'Sweets']
    discount_levels = [10, 15, 20, 25, 30]
    
    # 2-5 promo events per quarter
    for year in range(2020, 2025):
        for quarter in range(4):
            q_start = pd.Timestamp(f'{year}-{quarter*3+1:02d}-01')
            n_promos = np.random.randint(2, 6)
            for _ in range(n_promos):
                start_offset = np.random.randint(5, 80)
                duration = np.random.randint(3, 15)
                promo_start = q_start + timedelta(days=int(start_offset))
                promo_dates = pd.date_range(promo_start, periods=duration, freq='D')
                
                affected_cats = np.random.choice(categories, size=np.random.randint(1, 4), replace=False)
                discount = np.random.choice(discount_levels)
                impact = round(np.random.uniform(0.80, 0.92), 2)
                
                for pd_date in promo_dates:
                    mask = df['date'] == pd_date
                    if mask.any():
                        for cat in affected_cats:
                            df.loc[mask, 'competitor_promo_active'] = 1
                            df.loc[mask, 'affected_category'] = cat
                            df.loc[mask, 'discount_pct'] = discount
                            df.loc[mask, 'estimated_demand_impact_factor'] = impact
    
    df.to_parquet(os.path.join(SYNTH_DIR, 'competitor_promos.parquet'), index=False)
    df.to_csv(os.path.join(SYNTH_DIR, 'competitor_promos.csv'), index=False)
    promo_days = df['competitor_promo_active'].sum()
    print(f"  ✓ Competitor promos: {n} days, {promo_days} active promo days")
    return df


def generate_macro_signals(dates):
    """D6: Macroeconomic Signals Dataset."""
    print("[D6] Generating macroeconomic signals...")
    n = len(dates)
    df = pd.DataFrame({'date': dates})
    
    # Fuel price index: random walk with slow drift (base=100)
    fuel = [100.0]
    for i in range(1, n):
        fuel.append(fuel[-1] + np.random.normal(0.01, 0.3))
    df['weekly_fuel_price_index'] = np.clip(fuel, 70, 150).round(1)
    
    # Consumer sentiment score: 0-100, inversely correlated with inflation
    sentiment_base = 65 + 10 * np.sin(2 * np.pi * np.arange(n) / 365)
    df['consumer_sentiment_score'] = np.clip(
        sentiment_base + np.random.normal(0, 5, n), 20, 95
    ).round(1)
    
    # Monthly inflation rate: monthly value broadcast to all days
    months = pd.to_datetime(dates).to_period('M')
    unique_months = months.unique()
    inflation = {}
    inf_val = 5.0
    for m in unique_months:
        inf_val += np.random.normal(0, 0.3)
        inf_val = np.clip(inf_val, 2, 12)
        inflation[m] = round(inf_val, 1)
    df['monthly_inflation_rate_pct'] = [inflation[m] for m in months]
    
    # Disposable income index: slow seasonal trend
    income_base = 100 + 5 * np.sin(2 * np.pi * np.arange(n) / 365)
    trend = np.linspace(0, 8, n)  # slow growth over 4 years
    df['disposable_income_index'] = (income_base + trend + np.random.normal(0, 2, n)).round(1)
    
    df.to_parquet(os.path.join(SYNTH_DIR, 'macro_signals.parquet'), index=False)
    df.to_csv(os.path.join(SYNTH_DIR, 'macro_signals.csv'), index=False)
    print(f"  ✓ Macro signals: {n} days")
    return df


def save_store_config():
    """Save store configuration to JSON."""
    config_path = os.path.join(BASE_DIR, 'data', 'store_config.json')
    with open(config_path, 'w') as f:
        json.dump(STORE_CONFIG, f, indent=2)
    print(f"  ✓ Store config saved to {config_path}")


def run_all():
    """Execute full data generation pipeline."""
    print("=" * 60)
    print("SupplyLense — Synthetic Data Generation Pipeline")
    print(f"City: {STORE_CONFIG['city']} | Store: {STORE_CONFIG['store_type']}")
    print("=" * 60)
    
    save_store_config()
    products_df = generate_product_metadata()
    weather_df = download_weather_data()
    dates = weather_df['date'].values
    holidays_df = generate_holidays(dates)
    sales_df = generate_sales(weather_df, holidays_df, products_df)
    competitor_df = generate_competitor_promos(dates)
    macro_df = generate_macro_signals(dates)
    
    print("\n" + "=" * 60)
    print("✅ All 6 datasets generated successfully!")
    print(f"  📁 Synthetic data saved to: {SYNTH_DIR}")
    print(f"  📊 Days covered: {len(dates)} ({pd.Timestamp(dates[0]).date()} → {pd.Timestamp(dates[-1]).date()})")
    print("=" * 60)
    
    return weather_df, holidays_df, sales_df, products_df, competitor_df, macro_df


if __name__ == '__main__':
    run_all()
