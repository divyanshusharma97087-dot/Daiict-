"""
SupplyLense — Bottom-Up Hierarchical Forecasting
Guarantees 100% coherence by construction — no reconciliation needed.
"""
import numpy as np
import pandas as pd


def rollup_to_category(product_forecasts):
    """
    Roll up SKU-level forecasts to category level.
    product_forecasts: dict of {product_id: {pred_50, pred_10, pred_90, category, dates}}
    """
    categories = {}
    for pid, pdata in product_forecasts.items():
        cat = pdata['category']
        if cat not in categories:
            categories[cat] = {'pred_50': [], 'pred_10': [], 'pred_90': [], 'products': []}
        categories[cat]['pred_50'].append(pdata['pred_50'])
        categories[cat]['pred_10'].append(pdata['pred_10'])
        categories[cat]['pred_90'].append(pdata['pred_90'])
        categories[cat]['products'].append(pid)
    
    cat_forecasts = {}
    for cat, data in categories.items():
        cat_forecasts[cat] = {
            'pred_50': np.sum(data['pred_50'], axis=0),
            'pred_10': np.sum(data['pred_10'], axis=0),
            'pred_90': np.sum(data['pred_90'], axis=0),
            'products': data['products'],
            'n_products': len(data['products']),
        }
    
    return cat_forecasts


def rollup_to_store(cat_forecasts):
    """Roll up category-level to store total."""
    store = {
        'pred_50': np.sum([c['pred_50'] for c in cat_forecasts.values()], axis=0),
        'pred_10': np.sum([c['pred_10'] for c in cat_forecasts.values()], axis=0),
        'pred_90': np.sum([c['pred_90'] for c in cat_forecasts.values()], axis=0),
        'categories': list(cat_forecasts.keys()),
    }
    return store


def compute_hierarchy(product_forecasts):
    """
    Complete hierarchy computation: SKU → Category → Store.
    Returns coherence score (always 1.00 for bottom-up).
    """
    cat_forecasts = rollup_to_category(product_forecasts)
    store_forecast = rollup_to_store(cat_forecasts)
    
    # Verify coherence: store total == sum of categories == sum of SKUs
    sku_total = np.sum([p['pred_50'] for p in product_forecasts.values()], axis=0)
    cat_total = np.sum([c['pred_50'] for c in cat_forecasts.values()], axis=0)
    store_total = store_forecast['pred_50']
    
    coherence = 1.0 if np.allclose(sku_total, cat_total) and np.allclose(cat_total, store_total) else 0.0
    
    return {
        'product_forecasts': product_forecasts,
        'category_forecasts': cat_forecasts,
        'store_forecast': store_forecast,
        'coherence_score': coherence,
    }


def category_contribution(cat_forecasts, horizon=30):
    """Calculate each category's % share of total demand over the forecast horizon."""
    totals = {}
    grand_total = 0
    for cat, data in cat_forecasts.items():
        total = np.sum(data['pred_50'][:horizon])
        totals[cat] = total
        grand_total += total
    
    contributions = {}
    for cat, total in totals.items():
        contributions[cat] = round(total / grand_total * 100, 1) if grand_total > 0 else 0
    
    return contributions
