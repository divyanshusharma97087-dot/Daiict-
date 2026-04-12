"""
SupplyLense - Fast Pipeline Runner
Generates data, trains models, saves results, launches dashboard.
"""
import os, sys, json, time, warnings
sys.stdout.reconfigure(encoding='utf-8')
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

SYNTH_DIR = os.path.join(BASE_DIR, 'data', 'synthetic')
MODEL_DIR = os.path.join(BASE_DIR, 'data', 'models')
RESULTS_DIR = os.path.join(BASE_DIR, 'data', 'results')
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


def phase1_data():
    """Phase 1: Generate all synthetic datasets."""
    print("=" * 60)
    print("PHASE 1: DATA GENERATION")
    print("=" * 60)
    from src.data_gen.generate_all import run_all
    return run_all()


def phase2_features():
    """Phase 2: Feature engineering."""
    print("\n" + "=" * 60)
    print("PHASE 2: FEATURE ENGINEERING")
    print("=" * 60)
    from src.features.feature_pipeline import build_features
    return build_features()


def phase3_models(features_df):
    """Phase 3: Train models and evaluate."""
    print("\n" + "=" * 60)
    print("PHASE 3: MODEL TRAINING")
    print("=" * 60)

    from src.data_gen.generate_all import PRODUCTS, STORE_CONFIG
    from src.models.lgbm_model import (
        get_feature_cols, train_lgbm_for_product, predict_lgbm,
        lgbm_cv_predict_fn, save_models as save_lgbm
    )
    from src.evaluation.metrics import evaluate_model, composite_score
    from src.evaluation.cross_validation import expanding_window_cv

    feature_cols = get_feature_cols()
    available_cols = [c for c in feature_cols if c in features_df.columns]
    print(f"  Using {len(available_cols)} features")

    product_ids = features_df['product_id'].unique()
    all_results = {}
    all_lgbm_models = {}
    all_forecasts = {}

    for pid in product_ids:
        pname = [p['product_name'] for p in PRODUCTS if p['product_id'] == pid][0]
        cat = [p['category'] for p in PRODUCTS if p['product_id'] == pid][0]
        print(f"\n  [{pid}] {pname}")

        prod_df = features_df[features_df['product_id'] == pid].copy()
        prod_df = prod_df.sort_values('date').reset_index(drop=True)
        results = {'product_id': pid, 'product_name': pname, 'models': {}}

        # === LightGBM ===
        print(f"    LightGBM: training...", end=' ', flush=True)
        try:
            cv_fn = lgbm_cv_predict_fn(available_cols)
            fold_metrics, avg_metrics = expanding_window_cv(
                prod_df, cv_fn, n_folds=5, min_train_days=180, test_days=30
            )
            lgbm_models = train_lgbm_for_product(prod_df, available_cols, pid, n_trials=10)
            all_lgbm_models[pid] = lgbm_models
            pred_50, pred_10, pred_90 = predict_lgbm(lgbm_models, prod_df.tail(30), available_cols)

            results['models']['LightGBM'] = {
                'fold_metrics': fold_metrics, 'avg_metrics': avg_metrics,
                'status': avg_metrics.get('status', 'ERROR'),
            }
            if pred_50 is not None:
                all_forecasts[pid] = {
                    'pred_50': pred_50,
                    'pred_10': pred_10 if pred_10 is not None else pred_50 * 0.7,
                    'pred_90': pred_90 if pred_90 is not None else pred_50 * 1.3,
                    'category': cat, 'model': 'LightGBM',
                }
            print(f"WMAPE={avg_metrics.get('wmape','?')}% Cov={avg_metrics.get('coverage','?')}")
        except Exception as e:
            print(f"FAILED: {e}")
            results['models']['LightGBM'] = {
                'status': 'ERROR', 'error': str(e),
                'avg_metrics': {'wmape': 999, 'rmse': 999, 'status': 'ERROR'}
            }

        # === NeuralProphet ===
        print(f"    NeuralProphet: training...", end=' ', flush=True)
        try:
            from src.models.neuralprophet_model import train_neuralprophet, predict_neuralprophet
            np_model = train_neuralprophet(prod_df, pid, epochs=25)
            if np_model is not None:
                np_p50, np_p10, np_p90 = predict_neuralprophet(np_model, prod_df, horizon=30)
                if np_p50 is not None:
                    actual_last30 = prod_df['units_sold'].tail(30).values
                    n = min(len(np_p50), len(actual_last30))
                    np_metrics = evaluate_model(
                        actual_last30[:n], np_p50[:n],
                        np_p10[:n] if np_p10 is not None else None,
                        np_p90[:n] if np_p90 is not None else None
                    )
                    np_metrics['status'] = 'OK'
                    results['models']['NeuralProphet'] = {'avg_metrics': np_metrics, 'status': 'OK'}
                    print(f"WMAPE={np_metrics.get('wmape','?')}%")

                    lgbm_w = results['models'].get('LightGBM', {}).get('avg_metrics', {}).get('wmape', 999)
                    if np_metrics.get('wmape', 999) < lgbm_w:
                        all_forecasts[pid] = {
                            'pred_50': np_p50[:30],
                            'pred_10': np_p10[:30] if np_p10 is not None else np_p50[:30]*0.7,
                            'pred_90': np_p90[:30] if np_p90 is not None else np_p50[:30]*1.3,
                            'category': cat, 'model': 'NeuralProphet',
                        }
                else:
                    results['models']['NeuralProphet'] = {'status': 'ERROR', 'avg_metrics': {'wmape': 999, 'status': 'ERROR'}}
                    print("no predictions")
            else:
                results['models']['NeuralProphet'] = {'status': 'ERROR', 'avg_metrics': {'wmape': 999, 'status': 'ERROR'}}
                print("model=None")
        except Exception as e:
            print(f"FAILED: {e}")
            results['models']['NeuralProphet'] = {
                'status': 'ERROR', 'error': str(e),
                'avg_metrics': {'wmape': 999, 'status': 'ERROR'}
            }

        # === TFT ===
        print(f"    TFT: checking...", end=' ', flush=True)
        try:
            from src.models.tft_model import TFT_AVAILABLE
            if TFT_AVAILABLE:
                print("available, training...", end=' ', flush=True)
                from src.models.tft_model import train_tft, predict_tft
                tft_result = train_tft(prod_df, max_encoder_length=30, max_prediction_length=30, epochs=5)
                if tft_result is not None:
                    tft_p50, tft_p10, tft_p90 = predict_tft(tft_result, prod_df, pid)
                    if tft_p50 is not None:
                        actual_last30 = prod_df['units_sold'].tail(30).values
                        n = min(len(tft_p50), len(actual_last30))
                        tft_m = evaluate_model(actual_last30[:n], tft_p50[:n], tft_p10[:n], tft_p90[:n])
                        tft_m['status'] = 'OK'
                        results['models']['TFT'] = {'avg_metrics': tft_m, 'status': 'OK'}
                        print(f"WMAPE={tft_m.get('wmape','?')}%")
                    else:
                        results['models']['TFT'] = {'status': 'ERROR', 'avg_metrics': {'wmape': 999, 'status': 'ERROR'}}
                        print("no predictions")
                else:
                    results['models']['TFT'] = {'status': 'ERROR', 'avg_metrics': {'wmape': 999, 'status': 'ERROR'}}
                    print("training returned None")
            else:
                results['models']['TFT'] = {'status': 'SKIPPED', 'avg_metrics': {'wmape': 999, 'status': 'SKIPPED'}}
                print("SKIPPED (pytorch-forecasting not installed)")
        except Exception as e:
            print(f"FAILED: {e}")
            results['models']['TFT'] = {
                'status': 'ERROR', 'error': str(e),
                'avg_metrics': {'wmape': 999, 'status': 'ERROR'}
            }

        # === Composite scoring ===
        all_model_metrics = []
        for mname, mdata in results['models'].items():
            m = dict(mdata.get('avg_metrics', {}))
            m['model_name'] = mname
            if m.get('status') not in ['OK', 'ERROR', 'SKIPPED']:
                m['status'] = 'OK'
            all_model_metrics.append(m)

        for m in all_model_metrics:
            if m.get('status') == 'OK':
                m['composite_score'] = composite_score(m, all_model_metrics)

        valid = [m for m in all_model_metrics if m.get('status') == 'OK']
        results['winner'] = min(valid, key=lambda x: x.get('composite_score', 999))['model_name'] if valid else 'LightGBM'
        results['all_model_metrics'] = all_model_metrics
        all_results[pid] = results

    # Save LightGBM models
    try:
        save_lgbm(all_lgbm_models)
    except Exception:
        pass

    return all_results, all_forecasts


def phase4_hierarchy(all_forecasts, features_df):
    """Phase 4: Hierarchical rollup."""
    print("\n" + "=" * 60)
    print("PHASE 4: HIERARCHY")
    print("=" * 60)
    from src.data_gen.generate_all import PRODUCTS
    from src.hierarchy.bottom_up import compute_hierarchy, category_contribution

    product_ids = features_df['product_id'].unique()
    for pid in product_ids:
        if pid not in all_forecasts:
            prod_df = features_df[features_df['product_id'] == pid]
            rm = prod_df['units_sold'].tail(28).mean()
            cat = [p['category'] for p in PRODUCTS if p['product_id'] == pid][0]
            all_forecasts[pid] = {
                'pred_50': np.full(30, rm), 'pred_10': np.full(30, rm*0.7),
                'pred_90': np.full(30, rm*1.3), 'category': cat, 'model': 'Rolling Mean',
            }

    hierarchy = compute_hierarchy(all_forecasts)
    contributions = category_contribution(hierarchy['category_forecasts'])
    print(f"  Coherence: {hierarchy['coherence_score']}")
    print(f"  Contributions: {contributions}")
    return hierarchy, contributions


def phase5_save(all_results, all_forecasts, features_df, hierarchy, contributions, elapsed):
    """Phase 5: Save all results."""
    print("\n" + "=" * 60)
    print("PHASE 5: SAVING RESULTS")
    print("=" * 60)
    from src.data_gen.generate_all import STORE_CONFIG

    # Forecasts
    dates = features_df.sort_values('date')['date'].unique()[-30:]
    rows = []
    for pid, fc in all_forecasts.items():
        p50 = fc['pred_50'][:30]
        p10 = fc['pred_10'][:30] if fc.get('pred_10') is not None else p50*0.7
        p90 = fc['pred_90'][:30] if fc.get('pred_90') is not None else p50*1.3
        for i in range(min(30, len(p50))):
            rows.append({
                'date': dates[i] if i < len(dates) else dates[-1],
                'product_id': pid, 'pred_50': round(float(p50[i]),1),
                'pred_10': round(float(p10[i]),1), 'pred_90': round(float(p90[i]),1),
                'model': fc.get('model','Unknown'),
            })
    pd.DataFrame(rows).to_parquet(os.path.join(RESULTS_DIR, 'forecasts.parquet'), index=False)
    pd.DataFrame(rows).to_csv(os.path.join(RESULTS_DIR, 'forecasts.csv'), index=False)

    # Leaderboard
    lb_rows = []
    for pid, res in all_results.items():
        for m in res.get('all_model_metrics', []):
            lb_rows.append({
                'product_id': pid, 'product_name': res.get('product_name', pid),
                'model_name': m.get('model_name',''),
                'wmape': float(m['wmape']) if m.get('wmape') not in [None, '', 999] else None,
                'rmse': float(m['rmse']) if m.get('rmse') not in [None, '', 999] else None,
                'pinball_10': float(m['pinball_10']) if m.get('pinball_10') not in [None, ''] else None,
                'pinball_90': float(m['pinball_90']) if m.get('pinball_90') not in [None, ''] else None,
                'pinball_composite': float(m['pinball_composite']) if m.get('pinball_composite') not in [None, ''] else None,
                'coverage': float(m['coverage']) if m.get('coverage') not in [None, ''] else None,
                'composite_score': float(m['composite_score']) if m.get('composite_score') not in [None, ''] else None,
                'status': m.get('status','ERROR'),
                'is_winner': m.get('model_name','') == res.get('winner',''),
            })
    lb_df = pd.DataFrame(lb_rows)
    lb_df.to_parquet(os.path.join(RESULTS_DIR, 'leaderboard.parquet'), index=False)
    lb_df.to_csv(os.path.join(RESULTS_DIR, 'leaderboard.csv'), index=False)

    # Hierarchy
    json.dump({
        'coherence_score': hierarchy['coherence_score'],
        'category_contributions': contributions,
        'store_total_30d': float(np.sum(hierarchy['store_forecast']['pred_50'][:30])),
    }, open(os.path.join(RESULTS_DIR, 'hierarchy.json'), 'w'), indent=2)

    # Metadata
    json.dump({
        'pipeline_run_time_seconds': round(elapsed, 1),
        'n_products': len(all_forecasts),
        'n_days': len(features_df['date'].unique()),
        'models_trained': ['LightGBM', 'NeuralProphet', 'TFT'],
        'city': STORE_CONFIG['city'],
        'store_config': STORE_CONFIG,
    }, open(os.path.join(RESULTS_DIR, 'pipeline_metadata.json'), 'w'), indent=2)

    print(f"  Saved {len(rows)} forecast rows, {len(lb_rows)} leaderboard rows")
    print(f"  Pipeline completed in {elapsed:.0f}s")


if __name__ == '__main__':
    t0 = time.time()
    weather_df, holidays_df, sales_df, products_df, competitor_df, macro_df = phase1_data()
    features_df = phase2_features()
    all_results, all_forecasts = phase3_models(features_df)
    hierarchy, contributions = phase4_hierarchy(all_forecasts, features_df)
    phase5_save(all_results, all_forecasts, features_df, hierarchy, contributions, time.time()-t0)
    print("\n" + "=" * 60)
    print("DONE! Run: streamlit run dashboard/app.py")
    print("=" * 60)
