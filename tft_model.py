"""
SupplyLense — Temporal Fusion Transformer (TFT) Model
Multi-horizon deep learning with static covariates and attention interpretability.
"""
import os, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL_DIR = os.path.join(BASE_DIR, 'data', 'models')
os.makedirs(MODEL_DIR, exist_ok=True)

TFT_AVAILABLE = False
try:
    import torch
    import pytorch_lightning as pl
    from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
    from pytorch_forecasting.data import GroupNormalizer
    from pytorch_forecasting.metrics import QuantileLoss
    TFT_AVAILABLE = True
except ImportError:
    pass


def prepare_tft_data(features_df, product_ids=None):
    """Prepare data for TFT training."""
    df = features_df.copy()
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values(['product_id', 'date']).reset_index(drop=True)
    
    # Add time_idx (integer time index per product)
    df['time_idx'] = df.groupby('product_id').cumcount()
    
    if product_ids:
        df = df[df['product_id'].isin(product_ids)]
    
    return df


def train_tft(features_df, max_encoder_length=60, max_prediction_length=30, epochs=15):
    """Train TFT model on all products jointly."""
    if not TFT_AVAILABLE:
        print("  ⚠ pytorch-forecasting not available, skipping TFT...")
        return None
    
    try:
        df = prepare_tft_data(features_df)
        
        # Define known and unknown reals/categoricals
        time_varying_known_reals = [
            'day_of_week', 'is_weekend', 'month', 'quarter', 'week_of_year',
            'is_holiday', 'holiday_impact_encoded', 'days_to_next_holiday',
            'in_holiday_window', 'ipl_season',
            'temperature_max_c', 'temperature_min_c', 'rainfall_mm', 'humidity_pct',
        ]
        
        time_varying_unknown_reals = [
            'units_sold',
            'lag_1', 'lag_7', 'lag_14',
            'rolling_mean_7', 'rolling_mean_28',
            'competitor_promo_active',
            'consumer_sentiment_score', 'monthly_inflation_rate_pct',
        ]
        
        static_categoricals = ['product_id', 'category']
        
        # Ensure columns exist
        available_known = [c for c in time_varying_known_reals if c in df.columns]
        available_unknown = [c for c in time_varying_unknown_reals if c in df.columns]
        available_static = [c for c in static_categoricals if c in df.columns]
        
        # Fill NaN
        for col in available_known + available_unknown:
            df[col] = df[col].fillna(0)
        
        # Create training cutoff
        training_cutoff = df['time_idx'].max() - max_prediction_length
        
        training = TimeSeriesDataSet(
            df[df['time_idx'] <= training_cutoff],
            time_idx='time_idx',
            target='units_sold',
            group_ids=['product_id'],
            min_encoder_length=max_encoder_length // 2,
            max_encoder_length=max_encoder_length,
            min_prediction_length=1,
            max_prediction_length=max_prediction_length,
            static_categoricals=available_static,
            time_varying_known_reals=available_known,
            time_varying_unknown_reals=available_unknown,
            target_normalizer=GroupNormalizer(groups=['product_id']),
            add_relative_time_idx=True,
            add_target_scales=True,
            add_encoder_length=True,
        )
        
        validation = TimeSeriesDataSet.from_dataset(training, df, predict=True, stop_randomization=True)
        
        train_dataloader = training.to_dataloader(train=True, batch_size=64, num_workers=0)
        val_dataloader = validation.to_dataloader(train=False, batch_size=64, num_workers=0)
        
        # Configure TFT
        tft = TemporalFusionTransformer.from_dataset(
            training,
            learning_rate=0.001,
            hidden_size=32,
            attention_head_size=2,
            dropout=0.1,
            hidden_continuous_size=16,
            output_size=7,  # 7 quantiles
            loss=QuantileLoss(quantiles=[0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98]),
            log_interval=10,
            reduce_on_plateau_patience=4,
        )
        
        trainer = pl.Trainer(
            max_epochs=epochs,
            accelerator='auto',
            enable_model_summary=False,
            gradient_clip_val=0.1,
            enable_progress_bar=True,
            callbacks=[pl.callbacks.EarlyStopping(monitor='val_loss', patience=5)],
        )
        
        trainer.fit(tft, train_dataloaders=train_dataloader, val_dataloaders=val_dataloader)
        
        return tft, training
    except Exception as e:
        print(f"  ⚠ TFT training failed: {e}")
        return None


def predict_tft(model_data, features_df, product_id):
    """Generate predictions from trained TFT."""
    if model_data is None:
        return None, None, None
    
    try:
        tft, training_dataset = model_data
        df = prepare_tft_data(features_df, product_ids=[product_id])
        
        prediction_dataset = TimeSeriesDataSet.from_dataset(training_dataset, df, predict=True, stop_randomization=True)
        prediction_dataloader = prediction_dataset.to_dataloader(train=False, batch_size=64, num_workers=0)
        
        predictions = tft.predict(prediction_dataloader, mode='quantiles')
        
        # Extract quantiles: [0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98]
        pred_10 = predictions[:, :, 1].cpu().numpy().flatten()  # 0.1 quantile
        pred_50 = predictions[:, :, 3].cpu().numpy().flatten()  # 0.5 quantile
        pred_90 = predictions[:, :, 5].cpu().numpy().flatten()  # 0.9 quantile
        
        return np.clip(pred_50, 0, None), np.clip(pred_10, 0, None), np.clip(pred_90, 0, None)
    except Exception as e:
        print(f"  ⚠ TFT prediction failed for {product_id}: {e}")
        return None, None, None


def tft_cv_predict_fn(features_df):
    """Return a prediction function for cross-validation (simplified for TFT)."""
    def predict_fn(train_df, test_df):
        # Train a quick TFT on the training data
        result = train_tft(train_df, max_encoder_length=30, max_prediction_length=len(test_df), epochs=5)
        if result is None:
            raise RuntimeError("TFT training failed")
        tft, training_dataset = result
        
        # Use the last sequence to predict
        df = prepare_tft_data(pd.concat([train_df, test_df], ignore_index=True))
        prediction_dataset = TimeSeriesDataSet.from_dataset(training_dataset, df, predict=True, stop_randomization=True)
        prediction_dataloader = prediction_dataset.to_dataloader(train=False, batch_size=64, num_workers=0)
        
        predictions = tft.predict(prediction_dataloader, mode='quantiles')
        n = len(test_df)
        pred_50 = predictions[0, :n, 3].cpu().numpy()
        pred_10 = predictions[0, :n, 1].cpu().numpy()
        pred_90 = predictions[0, :n, 5].cpu().numpy()
        
        return np.clip(pred_50, 0, None), np.clip(pred_10, 0, None), np.clip(pred_90, 0, None)
    return predict_fn
