"""
Student Risk Predictor
Predicts if a student is at risk of academic failure
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import pickle
import os

from .features import FeatureEngine


class StudentRiskPredictor:
    """
    Predicts student risk level based on submission history.
    Can work with as little as 1 submission!
    """

    def __init__(self):
        self.feature_engine = FeatureEngine()
        self.model_trained = False

    def calculate_risk_score(self, features: Dict[str, float]) -> Tuple[int, str, List[str]]:
        """
        Calculate risk score using percentage-based rules.
        Returns: (risk_score, risk_level, risk_factors)
        """
        risk_score = 0
        risk_factors = []

        # Factor 1: Performance level (0-30 points)
        avg_pct = features.get('avg_percentage', 0)
        latest_pct = features.get('latest_percentage', 0)

        if avg_pct == 0:
            risk_score += 20
            risk_factors.append("No valid scores yet")
        elif avg_pct < 50:  # < 50% = failing
            risk_score += 30
            risk_factors.append(f"Very low performance ({avg_pct:.0f}%)")
        elif avg_pct < 60:  # 50-60% = at risk
            risk_score += 20
            risk_factors.append(f"Below passing performance ({avg_pct:.0f}%)")
        elif avg_pct < 70:  # 60-70% = borderline
            risk_score += 10
            risk_factors.append(f"Borderline performance ({avg_pct:.0f}%)")

        # Factor 2: Critical thinking deficit (0-20 points)
        ct_avg = features.get('critical_thinking_score_avg', 0)
        latest_ct = features.get('latest_critical_thinking_score', 0)
        if ct_avg == 0 and latest_ct == 0:
            risk_score += 15
            risk_factors.append("No critical thinking assessment")
        elif ct_avg < 2.5 or latest_ct < 2.5:
            risk_score += 20
            risk_factors.append("Critical thinking needs development")
        elif ct_avg < 3.0 or latest_ct < 3.0:
            risk_score += 10

        # Factor 3: High error count (0-15 points)
        grammar_annotations = features.get('grammar_annotations_avg', 0)
        if grammar_annotations > 40:
            risk_score += 15
            risk_factors.append("Very high error count (>40)")
        elif grammar_annotations > 25:
            risk_score += 8
            risk_factors.append("High error count (>25)")

        # Factor 4: Declining performance (0-20 points)
        if features.get('is_declining', 0) == 1:
            improvement_rate = features.get('improvement_rate', 0)
            risk_score += 20
            risk_factors.append(f"Performance declining ({improvement_rate:.1f}% per submission)")
        elif features.get('percentage_improvement', 0) < 0:
            risk_score += 10
            risk_factors.append("Performance decreased since first submission")

        # Factor 5: Stagnation (0-15 points)
        if features.get('is_stagnant', 0) == 1:
            risk_score += 10
            risk_factors.append("No improvement despite multiple submissions (<5%)")

        if features.get('claiming_ready_but_low_score', 0) == 1:
            risk_score += 5
            risk_factors.append("Claiming ready but performance <60%")

        # Factor 6: Latest submission concern (0-10 points)
        if latest_pct > 0 and latest_pct < 50:
            risk_score += 10
            risk_factors.append(f"Latest submission very weak ({latest_pct:.0f}%)")

        # Cap at 100
        risk_score = min(risk_score, 100)

        # Determine risk level
        if risk_score >= 60:
            risk_level = "HIGH"
        elif risk_score >= 35:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"

        return risk_score, risk_level, risk_factors

    def get_recommendations(self, features: Dict[str, float], risk_factors: List[str]) -> List[str]:
        """Generate personalized intervention recommendations"""
        recommendations = []

        # Critical thinking support
        if features.get('critical_thinking_score_avg', 0) < 2.5:
            recommendations.append("Enroll in Critical Thinking Workshop")

        # Grammar and writing support
        if features.get('grammar_score_avg', 0) < 2.5 or \
           features.get('grammar_annotations_avg', 0) > 40:
            recommendations.append("Intensive Grammar Tutoring")
            recommendations.append("Writing Center Appointment")

        # Research skills
        if features.get('use_of_sources_score_avg', 0) < 2.5:
            recommendations.append("Library Research Skills Workshop")

        # General academic support
        if features.get('is_stagnant', 0) == 1:
            recommendations.append("Academic Advisor Consultation")

        # Language support
        if features.get('language_score_avg', 0) < 3.5:
            recommendations.append("English Language Support Program")

        # If high risk but no specific recommendations yet
        if len(recommendations) == 0:
            recommendations.append("General Academic Support Services")

        return recommendations

    def predict(self, student_submissions: pd.DataFrame) -> Dict:
        """
        Predict risk for a student based on their submission history.

        Args:
            student_submissions: DataFrame with student's submissions
                                Must have columns: date, scores, annotations

        Returns:
            Dictionary with:
                - risk_score: 0-100
                - risk_level: HIGH/MEDIUM/LOW
                - risk_factors: List of specific concerns
                - recommendations: List of suggested interventions
                - features: Extracted features (for debugging)
        """
        # Ensure date column is datetime
        if 'date' in student_submissions.columns:
            student_submissions = student_submissions.copy()
            student_submissions['date'] = pd.to_datetime(student_submissions['date'])

        # Extract features
        features = self.feature_engine.extract_features(student_submissions)

        # Calculate risk
        risk_score, risk_level, risk_factors = self.calculate_risk_score(features)

        # Get recommendations
        recommendations = self.get_recommendations(features, risk_factors)

        return {
            'risk_score': risk_score,
            'risk_level': risk_level,
            'risk_factors': risk_factors,
            'recommendations': recommendations,
            'features': features,
            'num_submissions': len(student_submissions)
        }

    def predict_batch(self, df: pd.DataFrame, student_id_col: str = 'student_id') -> pd.DataFrame:
        """
        Predict risk for multiple students.

        Args:
            df: DataFrame with ALL students' submissions
            student_id_col: Name of student ID column

        Returns:
            DataFrame with one row per student with predictions
        """
        results = []

        for student_id in df[student_id_col].unique():
            student_data = df[df[student_id_col] == student_id]

            try:
                prediction = self.predict(student_data)

                # Get student info from latest submission
                latest = student_data.iloc[-1]

                result = {
                    'student_id': student_id,
                    'student_name': latest.get('student_name', 'Unknown'),
                    'student_email': latest.get('student_email', ''),
                    'institution': latest.get('client_name', ''),
                    'year_level': latest.get('year_level', ''),
                    'faculty': latest.get('faculty', ''),
                    'num_submissions': len(student_data),
                    'first_submission': student_data['date'].min(),
                    'latest_submission': student_data['date'].max(),
                    'risk_score': prediction['risk_score'],
                    'risk_level': prediction['risk_level'],
                    'risk_factors': ', '.join(prediction['risk_factors']),
                    'recommendations': ', '.join(prediction['recommendations']),
                }

                # Add key features
                result.update({
                    'avg_percentage': prediction['features'].get('avg_percentage', 0),
                    'latest_percentage': prediction['features'].get('latest_percentage', 0),
                    'percentage_improvement': prediction['features'].get('percentage_improvement', 0),
                    'avg_critical_thinking': prediction['features'].get('critical_thinking_score_avg', 0),
                    'avg_grammar': prediction['features'].get('grammar_score_avg', 0),
                    'avg_language': prediction['features'].get('language_score_avg', 0),
                })

                results.append(result)

            except Exception as e:
                print(f"Error processing student {student_id}: {str(e)}")
                continue

        return pd.DataFrame(results)

    def save_model(self, filepath: str):
        """Save predictor to file"""
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)

    @staticmethod
    def load_model(filepath: str) -> 'StudentRiskPredictor':
        """Load predictor from file"""
        with open(filepath, 'rb') as f:
            return pickle.load(f)
