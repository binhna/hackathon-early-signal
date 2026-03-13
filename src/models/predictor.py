"""
Student Risk Predictor
Uses trained XGBoost model (Notebook 6 approach).
Falls back to rule-based scoring when model is not available.
"""

import pickle
from pathlib import Path
from typing import Dict, List

import pandas as pd

from .features import calculate_percentage_score, extract_features


_DEFAULT_MODEL_PATH  = Path(__file__).parent.parent.parent / 'models' / 'xgboost_balanced.pkl'
_DEFAULT_NAMES_PATH  = Path(__file__).parent.parent.parent / 'models' / 'feature_names.pkl'


class StudentRiskPredictor:
    """
    Predict student risk level from submission history.

    If a trained model exists at models/xgboost_balanced.pkl it is used.
    Otherwise falls back to rule-based scoring so the system works
    out-of-the-box before the first training run.
    """

    def __init__(self, model_path: str = None, feature_names_path: str = None):
        model_path = Path(model_path) if model_path else _DEFAULT_MODEL_PATH
        names_path = Path(feature_names_path) if feature_names_path else _DEFAULT_NAMES_PATH

        self._model = None
        self._feature_names = None

        if model_path.exists() and names_path.exists():
            with open(model_path, 'rb') as f:
                self._model = pickle.load(f)
            with open(names_path, 'rb') as f:
                self._feature_names = pickle.load(f)
            print(f"Loaded trained model from {model_path}")
        else:
            print("No trained model found — using rule-based fallback. Run `train` to build the model.")

    # ── Public API ──────────────────────────────────────────────────────────

    def predict(self, student_submissions: pd.DataFrame) -> Dict:
        """
        Predict risk for one student.

        Works with 1 or more submissions.
        Returns risk_score (0-100), risk_level, risk_factors, recommendations.
        """
        submissions = student_submissions.copy()
        submissions['date'] = pd.to_datetime(submissions['date'])
        submissions = submissions.sort_values('date')
        submissions['percentage_score'] = submissions.apply(calculate_percentage_score, axis=1)

        features = extract_features(submissions)

        if self._model is not None:
            risk_score, risk_level = self._ml_predict(features)
            risk_factors = self._explain(features, risk_level)
        else:
            risk_score, risk_level, risk_factors = self._rule_predict(features)

        recommendations = self._recommend(features)

        return {
            'risk_score':      risk_score,
            'risk_level':      risk_level,
            'risk_factors':    risk_factors,
            'recommendations': recommendations,
            'features':        features,
            'num_submissions': len(submissions),
        }

    def predict_batch(self, df: pd.DataFrame,
                      student_id_col: str = 'student_id') -> pd.DataFrame:
        """Predict risk for all students in a DataFrame."""
        results = []
        for student_id in df[student_id_col].unique():
            student_data = df[df[student_id_col] == student_id]
            try:
                pred = self.predict(student_data)
                latest = student_data.iloc[-1]
                results.append({
                    'student_id':            student_id,
                    'student_name':          latest.get('student_name', 'Unknown'),
                    'student_email':         latest.get('student_email', ''),
                    'institution':           latest.get('client_name', ''),
                    'year_level':            latest.get('year_level', ''),
                    'faculty':               latest.get('faculty', ''),
                    'num_submissions':       len(student_data),
                    'first_submission':      student_data['date'].min(),
                    'latest_submission':     student_data['date'].max(),
                    'risk_score':            pred['risk_score'],
                    'risk_level':            pred['risk_level'],
                    'risk_factors':          ', '.join(pred['risk_factors']),
                    'recommendations':       ', '.join(pred['recommendations']),
                    'avg_percentage':        pred['features'].get('avg_percentage', 0),
                    'latest_percentage':     pred['features'].get('latest_percentage', 0),
                    'percentage_improvement': pred['features'].get('percentage_change', 0),
                    'avg_critical_thinking': pred['features'].get('avg_critical_thinking_score', 0),
                    'avg_grammar':           pred['features'].get('avg_grammar_score', 0),
                    'avg_language':          pred['features'].get('avg_language_score', 0),
                })
            except Exception as e:
                print(f"Error processing student {student_id}: {e}")
        return pd.DataFrame(results)

    # ── ML prediction ────────────────────────────────────────────────────────

    def _ml_predict(self, features: Dict) -> tuple:
        """Use trained XGBoost to produce a probability-based risk score."""
        row = pd.DataFrame([features]).reindex(columns=self._feature_names, fill_value=0)
        proba = self._model.predict_proba(row)[0, 1]          # P(struggling)
        risk_score = int(round(proba * 100))
        risk_level = 'HIGH' if proba >= 0.6 else ('MEDIUM' if proba >= 0.35 else 'LOW')
        return risk_score, risk_level

    def _explain(self, features: Dict, risk_level: str) -> List[str]:
        """Generate human-readable explanation based on feature values."""
        factors = []
        avg_pct = features.get('avg_percentage', 0)
        latest_pct = features.get('latest_percentage', 0)

        if avg_pct > 0 and avg_pct < 60:
            factors.append(f"Low average performance ({avg_pct:.0f}%)")
        if features.get('is_declining', 0):
            rate = features.get('percentage_change_rate', 0)
            factors.append(f"Declining performance ({rate:.1f}% per submission)")
        if features.get('is_stagnant', 0):
            factors.append("No improvement despite multiple submissions")
        if features.get('avg_grammar_errors', 0) > 40:
            factors.append("Very high error count (>40)")
        ct = features.get('avg_critical_thinking_score', 0)
        if 0 < ct < 2.5:
            factors.append("Critical thinking needs development")
        if features.get('claiming_ready_low_perf', 0):
            factors.append("Claiming ready but performance <60%")
        if latest_pct > 0 and latest_pct < 50:
            factors.append(f"Latest submission very weak ({latest_pct:.0f}%)")

        if not factors and risk_level != 'LOW':
            factors.append("Combined pattern signals risk")
        return factors

    # ── Rule-based fallback ──────────────────────────────────────────────────

    def _rule_predict(self, features: Dict) -> tuple:
        """Simple rule-based scoring used when no trained model is available."""
        score = 0
        factors = []

        avg_pct = features.get('avg_percentage', 0)
        if avg_pct == 0:
            score += 20; factors.append("No valid scores yet")
        elif avg_pct < 50:
            score += 30; factors.append(f"Very low performance ({avg_pct:.0f}%)")
        elif avg_pct < 60:
            score += 20; factors.append(f"Below passing ({avg_pct:.0f}%)")
        elif avg_pct < 70:
            score += 10; factors.append(f"Borderline performance ({avg_pct:.0f}%)")

        ct = features.get('avg_critical_thinking_score', 0)
        if ct == 0:
            score += 15; factors.append("No critical thinking assessment")
        elif ct < 2.5:
            score += 20; factors.append("Critical thinking needs development")

        errors = features.get('avg_grammar_errors', 0)
        if errors > 40:
            score += 15; factors.append("Very high error count (>40)")
        elif errors > 25:
            score += 8;  factors.append("High error count (>25)")

        if features.get('is_declining', 0):
            score += 20; factors.append("Declining performance")
        if features.get('is_stagnant', 0):
            score += 10; factors.append("No improvement despite multiple submissions")
        if features.get('claiming_ready_low_perf', 0):
            score += 5;  factors.append("Claiming ready but performance <60%")

        score = min(score, 100)
        level = 'HIGH' if score >= 60 else ('MEDIUM' if score >= 35 else 'LOW')
        return score, level, factors

    # ── Recommendations ──────────────────────────────────────────────────────

    def _recommend(self, features: Dict) -> List[str]:
        recs = []
        if features.get('avg_critical_thinking_score', 0) < 2.5:
            recs.append("Critical Thinking Workshop")
        if (features.get('avg_grammar_score', 0) < 2.5 or
                features.get('avg_grammar_errors', 0) > 40):
            recs.append("Grammar Tutoring")
            recs.append("Writing Center Appointment")
        if features.get('avg_use_of_sources_score', 0) < 2.5:
            recs.append("Library Research Skills Workshop")
        if features.get('is_stagnant', 0):
            recs.append("Academic Advisor Consultation")
        if features.get('avg_language_score', 0) < 3.5:
            recs.append("English Language Support Program")
        return recs or ["General Academic Support Services"]
