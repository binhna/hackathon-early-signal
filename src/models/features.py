"""
Feature Engineering for Student Risk Prediction
Extracts predictive features from student submission data
"""

import pandas as pd
import numpy as np
from typing import Dict, List


class FeatureEngine:
    """Extract features from student submission history"""

    SCORE_COLS = [
        'critical_thinking_score',
        'structure_score',
        'language_score',
        'grammar_score',
        'use_of_sources_score'
    ]

    ANNOTATION_COLS = [
        'language_annotations',
        'grammar_annotations',
        'use_of_sources_annotations'
    ]

    def calculate_percentage_score(self, row) -> float:
        """
        Calculate percentage score from applicable dimensions only.
        Zero scores mean "Not Applicable" and are excluded.

        Example:
        - CT=3, Structure=3, Language=4, Grammar=0, Sources=0
        - Applicable: [3, 3, 4] (3 dimensions)
        - Average: 3.33/5.0 = 66.6%
        """
        scores = [row[col] for col in self.SCORE_COLS]
        applicable = [s for s in scores if s > 0]

        if len(applicable) == 0:
            return 0.0

        avg_score = sum(applicable) / len(applicable)
        percentage = (avg_score / 5.0) * 100
        return percentage

    def extract_features(self, student_submissions: pd.DataFrame) -> Dict[str, float]:
        """
        Extract features from a student's submission history.
        Works with as few as 1 submission!

        Args:
            student_submissions: DataFrame of submissions for ONE student

        Returns:
            Dictionary of features
        """
        if len(student_submissions) == 0:
            raise ValueError("No submissions provided")

        features = {}

        # Calculate percentage scores for each submission
        percentages = []
        for _, row in student_submissions.iterrows():
            pct = self.calculate_percentage_score(row)
            if pct > 0:
                percentages.append(pct)

        # Percentage-based features
        if len(percentages) > 0:
            features['avg_percentage'] = np.mean(percentages)
            features['min_percentage'] = np.min(percentages)
            features['latest_percentage'] = percentages[-1]
            features['percentage_std'] = np.std(percentages) if len(percentages) > 1 else 0
        else:
            features['avg_percentage'] = 0
            features['min_percentage'] = 0
            features['latest_percentage'] = 0
            features['percentage_std'] = 0

        # Percentage trend
        if len(percentages) >= 2:
            features['percentage_improvement'] = percentages[-1] - percentages[0]
            features['improvement_rate'] = features['percentage_improvement'] / len(percentages)
            features['is_declining'] = 1 if features['improvement_rate'] < -0.1 else 0
        else:
            features['percentage_improvement'] = 0
            features['improvement_rate'] = 0
            features['is_declining'] = 0

        # Latest submission features
        latest = student_submissions.iloc[-1]
        for col in self.SCORE_COLS:
            features[f'latest_{col}'] = latest[col]
        for col in self.ANNOTATION_COLS:
            features[f'latest_{col}'] = latest[col]

        # Average scores (non-zero)
        for col in self.SCORE_COLS:
            non_zero = student_submissions[student_submissions[col] > 0][col]
            features[f'{col}_avg'] = non_zero.mean() if len(non_zero) > 0 else 0
            features[f'{col}_min'] = non_zero.min() if len(non_zero) > 0 else 0
            features[f'{col}_max'] = non_zero.max() if len(non_zero) > 0 else 5

        # Average annotations
        for col in self.ANNOTATION_COLS:
            features[f'{col}_avg'] = student_submissions[col].mean()
            features[f'{col}_max'] = student_submissions[col].max()

        # Submission behavior
        features['num_submissions'] = len(student_submissions)
        features['days_active'] = (
            student_submissions['date'].max() -
            student_submissions['date'].min()
        ).days if len(student_submissions) > 1 else 0

        # Trend features (if 2+ submissions)
        if len(student_submissions) >= 2:
            for col in self.SCORE_COLS:
                non_zero = student_submissions[student_submissions[col] > 0]
                if len(non_zero) >= 2:
                    first = non_zero.iloc[0][col]
                    last = non_zero.iloc[-1][col]
                    features[f'{col}_trend'] = last - first
                    features[f'{col}_improving'] = 1 if last > first else 0
                else:
                    features[f'{col}_trend'] = 0
                    features[f'{col}_improving'] = 0
        else:
            for col in self.SCORE_COLS:
                features[f'{col}_trend'] = 0
                features[f'{col}_improving'] = 0

        # Progress stage features
        progress_stages = {
            "It's my first draft": 1,
            "Nearly there": 2,
            "Almost ready to hand in": 3
        }
        features['latest_progress_stage'] = progress_stages.get(
            latest['document_progress'], 1
        )

        # Overconfidence detection (claiming ready but low performance)
        if latest['document_progress'] == 'Almost ready to hand in':
            features['claiming_ready_but_low_score'] = 1 if features['latest_percentage'] < 60.0 else 0
        else:
            features['claiming_ready_but_low_score'] = 0

        # Stagnation detection (3+ submissions with <5% improvement)
        if len(percentages) >= 3:
            improvement_pct = percentages[-1] - percentages[0]
            features['is_stagnant'] = 1 if improvement_pct < 5.0 else 0
        else:
            features['is_stagnant'] = 0

        return features

    def get_feature_names(self) -> List[str]:
        """Get list of all feature names"""
        features = []

        # Latest features
        for col in self.SCORE_COLS + self.ANNOTATION_COLS:
            features.append(f'latest_{col}')

        # Aggregate features
        for col in self.SCORE_COLS:
            features.extend([f'{col}_avg', f'{col}_min', f'{col}_max',
                           f'{col}_trend', f'{col}_improving'])
        for col in self.ANNOTATION_COLS:
            features.extend([f'{col}_avg', f'{col}_max'])

        # Behavioral features
        features.extend([
            'num_submissions', 'days_active', 'latest_progress_stage',
            'claiming_ready_but_low_score', 'overall_improvement', 'is_stagnant',
            'overall_avg_score', 'score_variability'
        ])

        return features
