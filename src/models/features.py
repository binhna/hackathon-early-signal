"""
Feature Engineering for Student Risk Prediction
Dynamic features that adapt to number of submissions available.
"""

import pandas as pd
import numpy as np
from typing import Dict


def calculate_percentage_score(row) -> float:
    """
    Calculate percentage score from applicable dimensions only.
    Zero means "Not Applicable" - excluded from average.

    Example: CT=3, Structure=3, Language=4, Grammar=0, Sources=0
    → (3+3+4) / 3 / 5.0 * 100 = 66.6%  (not 40% from averaging in zeros)
    """
    score_cols = [
        'critical_thinking_score', 'structure_score', 'language_score',
        'grammar_score', 'use_of_sources_score'
    ]
    scores = [row[col] for col in score_cols]
    applicable = [s for s in scores if s > 0]

    if len(applicable) == 0:
        return np.nan

    return (sum(applicable) / len(applicable) / 5.0) * 100


def extract_features(student_data: pd.DataFrame) -> Dict[str, float]:
    """
    Extract features that work with ANY number of submissions.

    Features available with n=1:  latest scores, error rates, aggregates
    Features available with n>=2:  trend, improvement rate, first-last ratio
    Features available with n>=3:  stagnation, half-comparison, volatility

    Missing higher-order features are filled with neutral values (0 or equal averages)
    so one model handles all submission counts.
    """
    n = len(student_data)
    features = {}

    features['num_submissions'] = n
    features['days_active'] = (
        student_data['date'].max() - student_data['date'].min()
    ).days if n > 1 else 0

    percentages = student_data['percentage_score'].dropna().values
    latest = student_data.iloc[-1]

    # --- Latest submission ---
    features['latest_percentage'] = percentages[-1] if len(percentages) > 0 else 0
    features['latest_ct']        = latest['critical_thinking_score']
    features['latest_structure'] = latest['structure_score']
    features['latest_language']  = latest['language_score']
    features['latest_grammar']   = latest['grammar_score']
    features['latest_sources']   = latest['use_of_sources_score']
    features['latest_grammar_errors']  = latest['grammar_annotations']
    features['latest_language_errors'] = latest['language_annotations']
    features['latest_word_count']      = latest['word_count']

    progress_map = {"It's my first draft": 0, "Nearly there": 1, "Almost ready to hand in": 2}
    features['latest_progress_stage'] = progress_map.get(latest['document_progress'], 0)

    wc = latest['word_count']
    features['grammar_error_rate']  = (latest['grammar_annotations'] / wc * 100) if wc > 0 else 0
    features['language_error_rate'] = (latest['language_annotations'] / wc * 100) if wc > 0 else 0

    # --- Aggregates (n>=1) ---
    features['avg_percentage'] = percentages.mean() if len(percentages) > 0 else 0
    features['min_percentage'] = percentages.min() if len(percentages) > 0 else 0
    features['max_percentage'] = percentages.max() if len(percentages) > 0 else 0
    features['std_percentage'] = percentages.std() if len(percentages) > 1 else 0

    for col in ['critical_thinking_score', 'structure_score', 'language_score',
                'grammar_score', 'use_of_sources_score']:
        nz = student_data[student_data[col] > 0][col]
        features[f'avg_{col}'] = nz.mean() if len(nz) > 0 else 0
        features[f'min_{col}'] = nz.min() if len(nz) > 0 else 0

    features['avg_grammar_errors']  = student_data['grammar_annotations'].mean()
    features['max_grammar_errors']  = student_data['grammar_annotations'].max()
    features['avg_language_errors'] = student_data['language_annotations'].mean()

    # --- Trend features (n>=2) ---
    if n >= 2 and len(percentages) >= 2:
        features['percentage_change']      = percentages[-1] - percentages[0]
        features['percentage_change_rate'] = features['percentage_change'] / n
        features['is_improving']           = 1 if features['percentage_change'] > 5 else 0
        features['is_declining']           = 1 if features['percentage_change'] < -5 else 0

        for col in ['critical_thinking_score', 'grammar_score', 'language_score']:
            nz = student_data[student_data[col] > 0][col]
            features[f'{col}_trend'] = (nz.iloc[-1] - nz.iloc[0]) if len(nz) >= 2 else 0

        features['grammar_error_trend'] = (
            student_data['grammar_annotations'].iloc[-1] -
            student_data['grammar_annotations'].iloc[0]
        )
        features['first_percentage']  = percentages[0]
        features['first_last_ratio']  = (
            percentages[-1] / percentages[0] if percentages[0] > 0 else 1.0
        )
    else:
        features['percentage_change']      = 0
        features['percentage_change_rate'] = 0
        features['is_improving']           = 0
        features['is_declining']           = 0
        features['critical_thinking_score_trend'] = 0
        features['grammar_score_trend']           = 0
        features['language_score_trend']          = 0
        features['grammar_error_trend']           = 0
        features['first_percentage']  = features['latest_percentage']
        features['first_last_ratio']  = 1.0

    # --- Progression features (n>=3) ---
    if n >= 3 and len(percentages) >= 3:
        mid = len(percentages) // 2
        first_half_avg  = percentages[:mid].mean()
        second_half_avg = percentages[mid:].mean()

        features['is_stagnant']      = 1 if abs(percentages[-1] - percentages[0]) < 5 else 0
        features['first_half_avg']   = first_half_avg
        features['second_half_avg']  = second_half_avg
        features['half_improvement'] = second_half_avg - first_half_avg
        diffs = np.diff(percentages)
        features['max_drop']    = diffs.min()
        features['max_gain']    = diffs.max()
        features['volatility']  = diffs.std()
    else:
        avg = features['avg_percentage']
        features['is_stagnant']      = 0
        features['first_half_avg']   = avg
        features['second_half_avg']  = avg
        features['half_improvement'] = 0
        features['max_drop']         = 0
        features['max_gain']         = 0
        features['volatility']       = 0

    # --- Interaction features ---
    features['low_ct_high_errors']     = int(features['latest_ct'] < 3 and features['latest_grammar_errors'] > 30)
    features['claiming_ready_low_perf'] = int(features['latest_progress_stage'] == 2 and features['latest_percentage'] < 60)
    features['declining_with_errors']  = int(features['is_declining'] == 1 and features['avg_grammar_errors'] > 30)

    return features
