# 🛒 SmartShelf
### Predictive Demand Forecasting & Supply Chain Intelligence for Retail Stores

> **Prama Innovations Hackathon — Problem Statement 5**
> DA-IICT | Time-Series Forecasting & Supply Chain Domain

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat&logo=python&logoColor=white)](https://python.org)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.x-5B8DB8?style=flat)](https://lightgbm.readthedocs.io)
[![NeuralProphet](https://img.shields.io/badge/NeuralProphet-0.9+-FF6B6B?style=flat)](https://neuralprophet.com)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688?style=flat&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat)](LICENSE)

---

## 📌 Table of Contents

- [Problem Statement](#-problem-statement)
- [Solution Overview](#-solution-overview)
- [Key Features](#-key-features)
- [System Architecture](#-system-architecture)
- [Dataset Pipeline](#-dataset-pipeline)
- [Forecasting Models](#-forecasting-models)
- [Hierarchical Forecasting](#-hierarchical-forecasting)
- [Cross-Validation Strategy](#-cross-validation-strategy)
- [Error Metrics & Leaderboard](#-error-metrics--leaderboard)
- [What-If Simulation Engine](#-what-if-simulation-engine)
- [Dashboard](#-dashboard)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Running the Project](#-running-the-project)
- [Evaluation Criteria Alignment](#-evaluation-criteria-alignment)

---

## 🎯 Problem Statement

Global supply chains face unprecedented volatility from geopolitical disruptions, climate events, demand shocks, and shifting consumer behaviour. Traditional demand forecasting approaches — based on simple moving averages or single-source historical data — consistently fail to capture the complex, multi-factorial nature of modern demand patterns.

**SmartShelf** solves this for small-format retail stores (kirana / neighbourhood grocery stores) by:
- Fusing **6 synthetic data sources** (weather, sales, holidays, competitor activity, product metadata, macroeconomics)
- Training **3 production-grade forecasting models** with full probabilistic outputs
- Delivering **30-day demand forecasts** with confidence intervals and explainability
- Enabling **interactive what-if simulations** across 5 real-world business scenarios

---

## 💡 Solution Overview

SmartShelf is an end-to-end interactive demand forecasting platform. The user onboards by describing their store context, inputs current stock for 12 products, and uploads their weather data. The system then auto-generates 1500+ days of aligned synthetic training data, trains all three models, evaluates them via time-series cross-validation, and surfaces everything through a live dashboard.

```
User Onboarding → Synthetic Data Generation → Feature Engineering
        ↓
NeuralProphet + TFT + LightGBM (trained in parallel per product)
        ↓
5-Fold Expanding Window Cross-Validation (30-day test window per fold)
        ↓
WMAPE + RMSE + Pinball Loss + Coverage → Model Leaderboard
        ↓
Bottom-Up Hierarchical Rollup (SKU → Category → Store Total)
        ↓
Interactive Dashboard + What-If Simulation + User Feedback Loop
```

---

## ✨ Key Features

| Feature | Details |
|---|---|
| **Multi-source data fusion** | Weather, sales, holidays, competitor promos, product metadata, macroeconomic signals |
| **1500+ day synthetic history** | ~4.1 years of aligned training data seeded from user-provided weather file |
| **3 forecasting models** | NeuralProphet, Temporal Fusion Transformer (TFT), LightGBM |
| **Probabilistic forecasts** | 10th / 50th / 90th percentile confidence intervals from all models |
| **Hierarchical bottom-up** | SKU → Category → Store Total with 100% coherence by construction |
| **5-fold CV (30-day windows)** | Expanding window cross-validation; minimum 180-day training floor |
| **3 error metrics** | WMAPE + RMSE + Pinball Loss (composite leaderboard score) |
| **Model leaderboard** | Per-product winner badges, fold variance, error/fallback handling |
| **5 what-if scenarios** | Festival spike, weather event, competitor promo, supply disruption, price change |
| **User feedback loop** | Corrections logged → retraining trigger → accuracy improvement tracking |
| **Expiry waste alerts** | Flags perishables where stock exceeds forecasted demand before expiry |

---

## 🏗 System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        USER INTERFACE                           │
│  Onboarding Wizard → Dashboard → Simulation → Feedback Panel    │
└──────────────────────────┬──────────────────────────────────────┘
                           │ FastAPI REST
┌──────────────────────────▼──────────────────────────────────────┐
│                       BACKEND SERVICES                          │
│  /predict  /simulate  /feedback  /retrain  /leaderboard         │
└───────┬────────────────────────────────────────┬────────────────┘
        │                                        │
┌───────▼────────────┐              ┌────────────▼───────────────┐
│   MODEL REGISTRY   │              │    DATASET PIPELINE        │
│  NeuralProphet     │              │  D1: Weather (user upload) │
│  TFT               │              │  D2: Sales (synthetic)     │
│  LightGBM          │              │  D3: Holidays              │
│  Composite Score   │              │  D4: Product Metadata      │
│  Fallback Logic    │              │  D5: Competitor Promos     │
└───────┬────────────┘              │  D6: Macroeconomic         │
        │                           └────────────────────────────┘
┌───────▼────────────────────────────────────────────────────────┐
│                      DATA WAREHOUSE                            │
│         DuckDB  ·  Parquet Files  ·  SQLite (feedback)         │
└────────────────────────────────────────────────────────────────┘
```

---

## 📦 Dataset Pipeline

The user uploads their weather CSV as the **primary temporal anchor**. All other datasets are generated to exactly match its date range, extended to 1500+ days if shorter.

### D1 — Weather Dataset *(User-Provided + Synthetic Backfill)*

**Required columns** (system remaps aliases automatically):

| Column | Type | Description |
|---|---|---|
| `date` | YYYY-MM-DD | Daily date |
| `temperature_max_c` | Float | Max daily temperature (°C) |
| `temperature_min_c` | Float | Min daily temperature (°C) |
| `humidity_pct` | Float | Relative humidity (0–100) |
| `rainfall_mm` | Float | Daily precipitation (mm) |
| `weather_condition` | String | sunny / partly_cloudy / cloudy / rainy / heatwave / fog / cold_snap |

Missing days are backfilled using a sinusoidal temperature model calibrated to Indian seasonal patterns (summer/monsoon/winter) + Markov chain weather condition transitions.

### D2 — Sales Dataset *(Synthetic)*

Generated using a multiplicative demand model:

```
units_sold = base_demand
           × location_multiplier
           × day_of_week_factor
           × weather_factor
           × holiday_factor
           × trend_factor
           × log_normal_noise(σ=0.08)
```

Includes: `date`, `product_id`, `units_sold`, `revenue_inr`, `day_of_week`, `is_weekend`, `units_wasted`

### D3 — Holiday & Events Dataset *(Synthetic)*

Covers 1500+ days with:
- **National holidays**: Republic Day, Independence Day, Gandhi Jayanti
- **Religious festivals**: Diwali, Holi, Eid, Christmas, Navratri, Onam, Pongal, Baisakhi, Janmashtami, and more
- **Sporting events**: IPL season, cricket World Cup/Test match flags
- **Local events**: Synthetic fair/mela (2–3 per year, 3–7 day duration)

Derived features: `is_holiday`, `holiday_impact_level`, `days_to_next_holiday`, `days_since_last_holiday`, `in_holiday_window`

### D4 — Product Metadata Dataset *(Static)*

| Field | Description |
|---|---|
| `shelf_life_days` | Max days before expiry |
| `is_perishable` | True if shelf_life < 15 days |
| `unit_cost_inr` / `unit_price_inr` | Cost and selling price |
| `peak_season` | summer / winter / monsoon / festive / all |
| `weather_sensitivity` | high / medium / low |
| `holiday_sensitivity` | high / medium / low |
| `demand_velocity` | fast_moving / medium_moving / slow_moving |

### D5 — Competitor Promotions Dataset *(Synthetic)*

2–5 competitor promo events per quarter, randomly injected. Fields: `competitor_promo_active`, `discount_pct`, `affected_category`, `estimated_demand_impact_factor`

### D6 — Macroeconomic Signals Dataset *(Synthetic)*

Weekly signals interpolated to daily: `weekly_fuel_price_index`, `consumer_sentiment_score`, `monthly_inflation_rate_pct`, `disposable_income_index`

---

## 🤖 Forecasting Models

All three models are trained **independently per product** and output probabilistic forecasts at the **10th, 50th, and 90th percentiles** across **7-day, 14-day, and 30-day horizons**.

---

### Model 1 — NeuralProphet

Extends Facebook Prophet with neural network components — ideal for strong weekly/annual seasonality, explicit holiday regressors, and exogenous weather signals.

**Components:**
- Piecewise linear trend with automatic changepoint detection (`n_changepoints=25`)
- Weekly seasonality (Fourier order 4) + Yearly seasonality (Fourier order 8)
- Holiday regressors from D3 with pre/post-event windows (`lower_window=-2`, `upper_window=2` for high-impact events)
- AR-Net auto-regression (`n_lags=14`)
- Lagged exogenous regressors: temperature, rainfall, competitor promo flag, holiday window flag

**Training config:**
```python
epochs=200, early_stopping=True (patience=20)
loss_function="Huber" (delta=1.0)     # robust to demand spikes
quantiles=[0.10, 0.50, 0.90]
optimizer="Adam", lr=1e-3 (cosine annealing)
batch_size=64
```

---

### Model 2 — Temporal Fusion Transformer (TFT)

Deep learning architecture for multi-horizon forecasting with heterogeneous inputs. Attention mechanism provides interpretable feature importance scores surfaced on the dashboard.

**Input categorization:**

| Input Type | Variables |
|---|---|
| Static covariates | `product_id`, `category`, `is_perishable`, `weather_sensitivity`, `location_type` |
| Known future inputs | `day_of_week`, `month`, `is_holiday`, `holiday_type`, `in_holiday_window`, `weather_forecast` |
| Observed past inputs | `units_sold` (lagged), `competitor_promo_active`, `rainfall_mm`, `temperature_max_c` |

**Architecture config:**
```python
hidden_size=64, attention_head_size=4, dropout=0.1
lstm_layers=2, hidden_continuous_size=32
max_encoder_length=60    # 60-day lookback window
max_prediction_length=30 # 30-day forecast horizon
loss=QuantileLoss([0.10, 0.50, 0.90])
gradient_clip_val=0.1
```

Implementation: `pytorch-forecasting` library

---

### Model 3 — LightGBM (Quantile Regression)

Three separate LightGBM models per product per horizon (one per quantile: 10th, 50th, 90th). Hyperparameters tuned per product via **Optuna (50 trials, minimize WMAPE)**.

**Feature engineering pipeline (20+ features):**

```python
# Lag features
lags = [1, 2, 3, 7, 14, 21, 28]

# Rolling statistics
rolling_windows = [7, 14, 28, 90]  # mean, std, min, max

# Exponentially weighted mean
ewm_spans = [7, 14]

# Calendar features
day_of_week (one-hot), week_of_year, month, quarter,
is_weekend, is_month_start, is_month_end

# Holiday proximity
days_to_next_holiday, days_since_last_holiday,
in_holiday_window, holiday_impact_level

# Weather
temperature_max_c, rainfall_mm, weather_condition (encoded),
heatwave_flag, heavy_rain_flag

# Competitor
competitor_promo_active, discount_pct,
affected_category_match (binary)

# Interaction features
temperature_max_c × is_weekend
holiday_impact_level × day_of_week
```

**Error handling:**
- NaN/Inf predictions → model flagged as `ERROR`, system falls back to NeuralProphet median
- Negative predictions → clipped to 0
- Quantile crossing (10th > 50th) → corrected via isotonic regression post-processing

---

## 📐 Hierarchical Forecasting

Bottom-up architecture with three aggregation levels:

```
Level 1 — Store Total
    │   Σ all 12 SKU forecasts
    │
Level 2 — Category
    │   Dairy | Snacks | Beverages | Staples | Sweets
    │   (sum of SKUs in each category)
    │
Level 3 — SKU (leaf)  ← ALL MODEL TRAINING HAPPENS HERE
    Milk | Buttermilk | Curd | Paneer | Butter
    Biscuits | Namkeen | Sweets
    Cold Drink | Water | Bread | Eggs
```

**Why bottom-up?**
A kirana store owner makes reorder decisions at the product level. Bottom-up preserves that granularity and **guarantees perfect coherence by construction** — no MinT/ERM reconciliation needed.

**Probabilistic rollup:**
```
Store 50th pct  = Σ (SKU 50th percentiles)
Store 10th pct  = Σ (SKU 10th percentiles)   ← conservative lower bound
Store 90th pct  = Σ (SKU 90th percentiles)   ← optimistic upper bound
```
*(Conservative positive-correlation assumption — appropriate since all products at a single store face the same local demand shocks simultaneously)*

**Leaderboard coherence score: always 100%** — explicitly noted as a deliberate architectural decision.

---

## 🔁 Cross-Validation Strategy

Time-series expanding window CV — no shuffling, no random splits (would leak future data).

| Parameter | Value | Rationale |
|---|---|---|
| Number of folds | 5 minimum (up to 8 if data > 900 days) | More folds = more reliable error estimate |
| Minimum training window (Fold 1) | 180 days | Model sees at least one full seasonal cycle |
| **Test window per fold** | **30 days** | Tests a full month of unseen demand (4+ weekly cycles) |
| Fold expansion step | `(total_days - 180 - 30) / n_folds` days | Each fold adds one step of history |
| Forecasting mode | Recursive 30-day multi-step | Day 1 forecast used as input for Day 2, etc. |

**Fold layout example (5 folds, 400-day dataset):**

```
Fold 1: Train [  1 – 180]  →  Test [181 – 210]
Fold 2: Train [  1 – 224]  →  Test [225 – 254]
Fold 3: Train [  1 – 268]  →  Test [269 – 298]
Fold 4: Train [  1 – 312]  →  Test [313 – 342]
Fold 5: Train [  1 – 356]  →  Test [357 – 386]

Final model: retrained on ALL 1500+ days after CV completes
```

All metric scores are averaged across 5 folds per product per model. **Fold-level variance** (std dev of fold scores) is also computed and shown on the leaderboard tooltip — high variance signals temporal instability.

---

## 📊 Error Metrics & Leaderboard

### Metrics

| Metric | Formula | Purpose |
|---|---|---|
| **WMAPE** | `Σ\|actual - pred\| / Σactual × 100` | Scale-independent % error; primary metric |
| **RMSE** | `√(mean((actual - pred)²))` | Penalises large errors quadratically |
| **Pinball Loss (10th)** | `mean(max(0.1×(a-p), 0.9×(p-a)))` | Lower bound calibration — stockout risk |
| **Pinball Loss (90th)** | `mean(max(0.9×(a-p), 0.1×(p-a)))` | Upper bound calibration — overstock risk |
| **Coverage** | `% actuals within [10th, 90th] interval` | Should be ~80% for perfect calibration |

### Composite Score Formula

```python
score = (0.35 × norm(WMAPE)
       + 0.25 × norm(RMSE)
       + 0.30 × norm(PinballLoss_composite)
       + 0.10 × abs(coverage - 0.80))

# norm() = (value - min) / (max - min)  across the 3 models
# Lower score = better model
```

### Error & Fallback Handling

- Model produces `NaN` / `Inf` → `ERROR` status, red row on leaderboard, excluded from scoring
- All 3 models error for a product → fallback to 28-day rolling mean, warning banner on dashboard
- Quantile crossing (`10th > 50th`) → auto-corrected via isotonic regression, warning flag shown
- One fold fails → excluded from fold average, noted in fold count on leaderboard

---

## 🔮 What-If Simulation Engine

Configure one or more concurrent scenarios and see how demand shifts vs baseline. All scenarios apply multipliers on top of the winning model's forecast.

### Scenario 1 — Festival / Holiday Spike
Select event (Diwali / Holi / Eid / IPL Final / Custom), intensity multiplier (1.0× – 4.0×), date range, and pre-event window. Pre-calibrated product-level multipliers per event (e.g., Diwali → Sweets 4–6×, Namkeen 3×).

### Scenario 2 — Sudden Weather Event
Select event type (Heatwave / Heavy Rain / Cold Snap / Dense Fog), severity (Mild / Moderate / Severe), and duration. Uses product weather sensitivity coefficients from D4 (e.g., severe heatwave → Cold Drinks +80%, Dairy -10%).

### Scenario 3 — Competitor Discount / Promo Nearby
Select discount level (10–30%+), affected product categories, duration, and competitor proximity (same street / neighbourhood / zone). Closer competitor = stronger demand shift.

### Scenario 4 — Supply Disruption
Select affected products, disruption type (Full stockout / Partial 50% supply / Delayed N days), duration, and optional substitution effect (shift a fraction of lost demand to a substitute product).

### Scenario 5 — Price Change
Select product, price change direction and magnitude (5–50%), effective date, and price elasticity coefficient (auto from category or manual override).

### Simulation Output

After clicking **Run Simulation**, the dashboard shows:
- Scenario forecast overlaid in orange dashed line vs baseline in blue
- Per-product delta cards: absolute and % demand change
- Revenue impact estimate (₹): `(scenario_demand − baseline_demand) × unit_price`
- Stockout risk change: green / amber / red re-evaluation under scenario
- Adjusted reorder quantity recommendations
- Scenarios can be saved, named, and compared side-by-side

---

## 🖥 Dashboard

### Layout Overview

```
┌──────────────────────── HEADER BAR ────────────────────────────┐
│  Store Name + Location Badge  │  Last Retrain  │  Buttons      │
├─────────────────────────────────────────────────────────────────┤
│          DEMAND FORECAST CARDS (horizontal scroll)              │
│  [Milk ↑ 🟢]  [Curd ↓ 🔴]  [Bread → 🟡]  [Cold Drink ↑ 🟢]  │
├─────────────────────────────┬───────────────────────────────────┤
│                             │                                   │
│    FORECAST CHART           │     MODEL LEADERBOARD             │
│  (Plotly time-series)       │  NeuralProphet  🥇 0.142          │
│  actual | forecast | band   │  LightGBM       🥈 0.187          │
│  7d / 14d / 30d toggle      │  TFT            🥉 0.203          │
│                             │                                   │
├─────────────────────────────┴───────────────────────────────────┤
│                    HIERARCHY PANEL                               │
│  Store Total → Category Donut → SKU Drill-down                  │
├─────────────────────────────────────────────────────────────────┤
│                  WHAT-IF SIMULATION PANEL                        │
│  [Scenario Builder]  →  [Run Simulation]  →  [Delta Cards]      │
├─────────────────────────────────────────────────────────────────┤
│                   USER FEEDBACK PANEL                            │
│  Milk: 👍 / 👎  |  Actual was: [___]  |  Accuracy +1.8%        │
└─────────────────────────────────────────────────────────────────┘
```

### Forecast Cards
Each card shows: predicted units (7-day), trend arrow (↑↓→), stock status badge (🟢 healthy / 🟡 low / 🔴 critical), days until estimated stockout.

### Forecast Chart
- Past 30 days actuals (solid dark line) + next 7/14/30 days forecast (solid blue)
- 10th–90th confidence band (shaded light blue)
- Scenario overlay (orange dashed, only when simulation is active)
- User-corrected actuals shown as orange dots

### User Feedback Loop
1. User rates prediction (👍 / 👎) and optionally enters actual units sold
2. Corrections validated (≥ 0, < 10× forecast) and logged to SQLite
3. After 10+ corrections accumulate → badge appears on **Retrain Models** button
4. After retraining → accuracy improvement banner: *"Your 23 corrections improved model WMAPE by 1.8%"*

---

## 🛠 Tech Stack

| Layer | Technology |
|---|---|
| Data generation | Python, pandas, NumPy, scipy |
| Model 1 | NeuralProphet (`neuralprophet`) |
| Model 2 | TFT (`pytorch-forecasting`, PyTorch) |
| Model 3 | LightGBM + Optuna (hyperparameter tuning) |
| Cross-validation | Custom expanding window (scikit-learn `TimeSeriesSplit` extended) |
| Data warehouse | DuckDB (file-based, no server needed) |
| Orchestration | Prefect (or plain Python scheduler) |
| Backend API | FastAPI + OpenAPI/Swagger |
| Dashboard | Streamlit (or React + Plotly) |
| Visualization | Plotly |
| Feedback storage | SQLite via SQLAlchemy |
| Dataset storage | Parquet (primary) + CSV (export) |

---

## 📁 Project Structure

```
smartshelf/
├── data/
│   ├── raw/                        # User-uploaded weather CSV
│   ├── synthetic/                  # Generated Parquet files (D1–D6)
│   └── feedback/                   # SQLite feedback log
│
├── src/
│   ├── data_gen/
│   │   ├── weather_backfill.py     # Sinusoidal backfill for missing days
│   │   ├── sales_generator.py      # Multiplicative demand model
│   │   ├── holiday_generator.py    # Indian holiday + events calendar
│   │   ├── competitor_generator.py # Random promo event injection
│   │   └── macro_generator.py      # Weekly macroeconomic signals
│   │
│   ├── features/
│   │   └── feature_pipeline.py     # Full feature engineering (20+ features)
│   │
│   ├── models/
│   │   ├── neuralprophet_model.py
│   │   ├── tft_model.py
│   │   ├── lgbm_model.py
│   │   └── model_registry.py       # Save/load trained models + metadata
│   │
│   ├── evaluation/
│   │   ├── cross_validation.py     # Expanding window CV engine
│   │   └── metrics.py              # WMAPE, RMSE, Pinball Loss, Coverage
│   │
│   ├── hierarchy/
│   │   └── bottom_up.py            # SKU → Category → Store rollup + coherence
│   │
│   ├── simulation/
│   │   └── scenarios.py            # 5 what-if scenario multiplier engines
│   │
│   └── api/
│       └── main.py                 # FastAPI app (predict, simulate, feedback)
│
├── dashboard/
│   └── app.py                      # Streamlit dashboard
│
├── notebooks/                      # Exploratory data analysis
├── tests/                          # Unit tests for metrics, CV, scenarios
├── requirements.txt
├── .env.example
└── README.md
```

---

## ⚙️ Installation

### Prerequisites
- Python 3.11+
- Git

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/your-username/smartshelf.git
cd smartshelf

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

### Key dependencies

```txt
neuralprophet>=0.9.0
pytorch-forecasting>=1.0.0
torch>=2.0.0
lightgbm>=4.0.0
optuna>=3.5.0
pandas>=2.0.0
numpy>=1.26.0
scikit-learn>=1.4.0
duckdb>=0.10.0
fastapi>=0.110.0
uvicorn>=0.29.0
streamlit>=1.32.0
plotly>=5.20.0
prefect>=2.16.0
sqlalchemy>=2.0.0
scipy>=1.12.0
```

---

## 🚀 Running the Project

### Step 1 — Prepare your weather data

Place your weather CSV file in `data/raw/weather.csv`. Required columns:
```
date, temperature_max_c, temperature_min_c, humidity_pct, rainfall_mm, weather_condition
```

### Step 2 — Generate synthetic datasets

```bash
python src/data_gen/sales_generator.py --weather data/raw/weather.csv --days 1500
```

This generates all 6 datasets (D1–D6) in `data/synthetic/` as Parquet files.

### Step 3 — Run the feature engineering pipeline

```bash
python src/features/feature_pipeline.py
```

### Step 4 — Train all models

```bash
# Train all 3 models for all 12 products with 5-fold CV
python src/models/model_registry.py --train-all --folds 5
```

Training logs and CV scores are saved to `data/model_outputs/`.

### Step 5 — Start the backend API

```bash
uvicorn src.api.main:app --reload --port 8000
# API docs available at: http://localhost:8000/docs
```

### Step 6 — Launch the dashboard

```bash
streamlit run dashboard/app.py
# Opens at: http://localhost:8501
```

### All-in-one (Prefect pipeline)

```bash
prefect run pipeline.py
```

---

## 📋 Evaluation Criteria Alignment

| Judge Criterion | SmartShelf Component | Score Target |
|---|---|---|
| **WMAPE across SKU-location combinations** | Computed per product per CV fold, averaged across 5 folds, displayed on leaderboard | < 15% average across all products |
| **Probabilistic calibration** | Coverage metric — % of actuals within 10th–90th interval; deviation from 80% target | Coverage deviation < 5% |
| **Hierarchical coherence score** | Bottom-up architecture guarantees 100% coherence by construction | 1.00 always |
| **Scenario simulation plausibility** | 5 parameterised what-if scenarios with revenue impact, stockout risk, and reorder output | All 5 scenarios functional |
| **End-to-end pipeline reliability** | NaN/Inf error handling, fallback logic, quantile-crossing correction, feedback retraining | Zero silent failures |

---

## 🤝 Contributing



1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Commit your changes: `git commit -m "Add your feature"`
4. Push to the branch: `git push origin feature/your-feature`
5. Open a Pull Request

