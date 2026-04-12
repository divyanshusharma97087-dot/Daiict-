"""
SupplyLense — What-If Simulation Engine
5 fully parameterised scenarios with multiplier overrides on baseline forecasts.
"""
import numpy as np
import pandas as pd


def apply_festival_spike(baseline_pred, params):
    """
    Scenario 1: Festival / Holiday Spike
    params: {event_type, intensity, start_date, duration_days, pre_event_days}
    """
    pred = baseline_pred.copy()
    intensity = params.get('intensity', 2.0)
    start_idx = params.get('start_idx', 0)
    duration = params.get('duration_days', 5)
    pre_event = params.get('pre_event_days', 3)
    
    # Pre-event lift (50% of multiplier)
    for i in range(max(0, start_idx - pre_event), start_idx):
        if i < len(pred):
            pred[i] *= (1 + (intensity - 1) * 0.5)
    
    # Event period
    for i in range(start_idx, min(start_idx + duration, len(pred))):
        pred[i] *= intensity
    
    # Taper off (2 days after)
    for i in range(start_idx + duration, min(start_idx + duration + 2, len(pred))):
        if i < len(pred):
            taper = 1 + (intensity - 1) * 0.3 * (1 - (i - start_idx - duration) / 2)
            pred[i] *= max(1, taper)
    
    return np.clip(pred, 0, None)


def apply_weather_event(baseline_pred, params, product_info):
    """
    Scenario 2: Sudden Weather Event
    params: {event_type, severity, start_idx, duration_days}
    product_info: {category, weather_sensitivity}
    """
    pred = baseline_pred.copy()
    event_type = params.get('event_type', 'Heatwave')
    severity = params.get('severity', 'Moderate')
    start_idx = params.get('start_idx', 0)
    duration = params.get('duration_days', 5)
    
    # Severity multipliers
    sev_map = {'Mild': 0.5, 'Moderate': 1.0, 'Severe': 1.5}
    sev_mult = sev_map.get(severity, 1.0)
    
    category = product_info.get('category', '')
    ws = product_info.get('weather_sensitivity', 'low')
    ws_mult = {'high': 1.0, 'medium': 0.5, 'low': 0.2}.get(ws, 0.2)
    
    # Event-specific demand shifts
    shift = 0
    if event_type == 'Heatwave':
        if category == 'Beverages': shift = 0.8 * sev_mult * ws_mult
        elif category == 'Dairy': shift = -0.1 * sev_mult * ws_mult
        else: shift = 0.05 * sev_mult * ws_mult
    elif event_type == 'Heavy Rain':
        if category == 'Beverages': shift = -0.4 * sev_mult * ws_mult
        elif category == 'Staples': shift = 0.25 * sev_mult * ws_mult
        else: shift = -0.1 * sev_mult * ws_mult
    elif event_type == 'Cold Snap':
        if category == 'Beverages': shift = -0.2 * sev_mult * ws_mult
        elif category == 'Dairy': shift = 0.15 * sev_mult * ws_mult
        else: shift = 0.1 * sev_mult * ws_mult
    elif event_type == 'Dense Fog':
        shift = -0.15 * sev_mult * ws_mult
    
    for i in range(start_idx, min(start_idx + duration, len(pred))):
        pred[i] *= (1 + shift)
    
    return np.clip(pred, 0, None)


def apply_competitor_promo(baseline_pred, params, product_info):
    """
    Scenario 3: Competitor Discount / Promo
    params: {discount_pct, affected_categories, duration_days, proximity, start_idx}
    """
    pred = baseline_pred.copy()
    discount = params.get('discount_pct', 15)
    affected_cats = params.get('affected_categories', [])
    duration = params.get('duration_days', 7)
    proximity = params.get('proximity', 'Same neighbourhood')
    start_idx = params.get('start_idx', 0)
    
    category = product_info.get('category', '')
    
    if category not in affected_cats:
        return pred
    
    # Proximity impact
    prox_map = {'Same street': 1.0, 'Same neighbourhood': 0.7, 'Same zone': 0.4}
    prox_mult = prox_map.get(proximity, 0.7)
    
    # Demand reduction: 8-20% based on discount level
    base_reduction = min(0.20, discount / 100 * 0.6)
    reduction = base_reduction * prox_mult
    
    for i in range(start_idx, min(start_idx + duration, len(pred))):
        pred[i] *= (1 - reduction)
    
    return np.clip(pred, 0, None)


def apply_supply_disruption(baseline_pred, params, product_info):
    """
    Scenario 4: Supply Disruption
    params: {disruption_type, severity, start_idx, duration_days}
    """
    pred = baseline_pred.copy()
    severity = params.get('severity', 'Moderate')
    start_idx = params.get('start_idx', 0)
    duration = params.get('duration_days', 7)
    
    # Stock availability drops → demand unfulfilled
    sev_map = {'Mild': 0.85, 'Moderate': 0.65, 'Severe': 0.40}
    available_pct = sev_map.get(severity, 0.65)
    
    for i in range(start_idx, min(start_idx + duration, len(pred))):
        pred[i] *= available_pct
    
    # Post-disruption demand surge (restock rush)
    surge_days = min(3, len(pred) - start_idx - duration)
    for i in range(start_idx + duration, start_idx + duration + surge_days):
        if i < len(pred):
            pred[i] *= 1.3
    
    return np.clip(pred, 0, None)


def apply_price_change(baseline_pred, params, product_info):
    """
    Scenario 5: Price Change
    params: {price_change_pct, start_idx}
    """
    pred = baseline_pred.copy()
    pct_change = params.get('price_change_pct', 10)  # positive = price increase
    start_idx = params.get('start_idx', 0)
    
    # Price elasticity of demand (rough estimates by category)
    elasticity = {
        'Dairy': -0.3,
        'Staples': -0.2,
        'Beverages': -0.5,
        'Snacks': -0.6,
        'Sweets': -0.4,
    }
    
    category = product_info.get('category', 'Staples')
    e = elasticity.get(category, -0.3)
    
    demand_change = e * (pct_change / 100)
    
    for i in range(start_idx, len(pred)):
        pred[i] *= (1 + demand_change)
    
    return np.clip(pred, 0, None)


def run_scenario(baseline_pred, scenario_type, params, product_info):
    """Run a single scenario and return modified predictions."""
    scenario_fns = {
        'Festival / Holiday Spike': apply_festival_spike,
        'Sudden Weather Event': lambda p, par: apply_weather_event(p, par, product_info),
        'Competitor Discount': lambda p, par: apply_competitor_promo(p, par, product_info),
        'Supply Disruption': lambda p, par: apply_supply_disruption(p, par, product_info),
        'Price Change': lambda p, par: apply_price_change(p, par, product_info),
    }
    
    fn = scenario_fns.get(scenario_type)
    if fn is None:
        return baseline_pred
    
    return fn(baseline_pred, params)


def compute_scenario_impact(baseline_pred, scenario_pred, unit_price):
    """Compute revenue impact, stockout risk change, and reorder quantity."""
    baseline_total = np.sum(baseline_pred)
    scenario_total = np.sum(scenario_pred)
    
    demand_change = scenario_total - baseline_total
    demand_change_pct = (demand_change / baseline_total * 100) if baseline_total > 0 else 0
    
    revenue_impact = demand_change * unit_price
    
    # Stockout risk: higher demand = higher risk
    stockout_risk_change = max(0, demand_change_pct)
    
    # Recommended reorder quantity
    reorder_qty = max(0, int(demand_change))
    
    return {
        'demand_change_units': round(demand_change, 0),
        'demand_change_pct': round(demand_change_pct, 1),
        'revenue_impact_inr': round(revenue_impact, 0),
        'stockout_risk_change_pct': round(stockout_risk_change, 1),
        'recommended_reorder_qty': reorder_qty,
    }
