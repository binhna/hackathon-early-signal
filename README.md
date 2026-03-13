# Student Early Warning System

**Predict which students will struggle BEFORE they fail.**

A real-time ML-powered system that identifies at-risk students from writing feedback data. Works with as little as one submission.

## The Problem

Universities react to failure instead of preventing it. By the time a student fails, it's often too late for effective intervention.

## Our Solution

An XGBoost classifier trained on balanced augmented student data that:
- Identifies struggling students from their first submission
- Detects declining and stagnating performance trends
- Provides specific, actionable recommendations
- Gets more accurate as students submit more work

## Quick Start

### 1. Train the Model
```bash
python -c "from src.models import train; train()"
```

Trains on historical data, saves model to `models/xgboost_balanced.pkl`.

### 2. Run Predictions
```bash
python app.py
```

Generates `data/predictions.csv` with risk scores for all students.

### 3. Launch Dashboard
```bash
streamlit run src/dashboard/app.py
```

Interactive dashboard at `http://localhost:8501`

## How It Works

### Training (Notebook 6 approach)

**Ground truth labeling** — students with 3+ submissions are labeled as "struggling" if:
- Average performance < 60%, OR
- Declining trend with final performance < 70%, OR
- Persistent high errors (>50 annotations) in later submissions

**Balanced augmentation** — to handle class imbalance (only ~8% struggling):
- Struggling students → ALL partial histories (3, 4, …, N submissions)
- Not-struggling students → subsampled partial histories to match struggling count
- Result: ~25% struggling in training data, model split by student to prevent leakage

**Model** — XGBoost with `scale_pos_weight` tuned to residual class ratio after augmentation.

### Features

Dynamic features that adapt to however many submissions are available:

| Submissions | Features available |
|---|---|
| n ≥ 1 | Latest scores, error rates, aggregates (avg/min/max) |
| n ≥ 2 | Trend: percentage change, improvement rate, first-last ratio |
| n ≥ 3 | Progression: stagnation flag, first-half vs second-half, volatility |

**Percentage scoring** — zero scores mean "Not Applicable" and are excluded:
```
CT=3, Structure=3, Language=4, Grammar=0, Sources=0
→ (3+3+4) / 3 / 5.0 * 100 = 66.6%   ✓
→ NOT (3+3+4+0+0) / 5 / 5.0 * 100 = 40%  ✗
```

### Risk Levels

The ML model outputs a probability P(struggling), mapped to:
- **HIGH** (P ≥ 0.60): Immediate intervention required
- **MEDIUM** (0.35 ≤ P < 0.60): Proactive support recommended
- **LOW** (P < 0.35): Monitor and encourage

Fallback to rule-based scoring if no trained model is found.

### Model Performance (Test Set)

| Metric | Score |
|--------|-------|
| Precision | 0.757 |
| Recall | 0.548 |
| F1 Score | 0.636 |
| Accuracy | 0.840 |

Evaluated on 4,135 held-out samples from 3,092 students unseen during training.

## Results

From analyzing 37,298 students with the trained ML model:
- **3,840 (10.3%)** High Risk — need immediate intervention
- **5,824 (15.6%)** Medium Risk — need proactive support
- **27,634 (74.1%)** Low Risk — on track

## Project Structure

```
early-signal/
├── src/
│   ├── models/
│   │   ├── features.py      # Dynamic feature extraction
│   │   ├── train.py         # NB6 training pipeline
│   │   └── predictor.py     # ML predictor (rule-based fallback)
│   └── dashboard/
│       └── app.py           # Interactive Streamlit dashboard
├── models/
│   ├── xgboost_balanced.pkl # Trained model
│   └── feature_names.pkl    # Feature list for inference
├── notebooks/               # Exploration and model development
├── data/
│   └── raw_all.csv          # Input data
├── app.py                   # Main entry point
└── requirements.txt
```

## Usage

### Predict for a new student (real-time)
```python
from src.models import StudentRiskPredictor
import pandas as pd

predictor = StudentRiskPredictor()   # loads trained model automatically

result = predictor.predict(pd.DataFrame([{
    'date': pd.Timestamp.now(),
    'critical_thinking_score': 2.0,
    'structure_score': 0,            # 0 = N/A for this submission
    'grammar_score': 2.5,
    'language_score': 3.5,
    'use_of_sources_score': 0,
    'grammar_annotations': 45,
    'language_annotations': 8,
    'use_of_sources_annotations': 0,
    'word_count': 800,
    'document_progress': "It's my first draft"
}]))

print(result['risk_level'])       # HIGH / MEDIUM / LOW
print(result['risk_score'])       # 0-100
print(result['risk_factors'])     # reasons
print(result['recommendations'])  # interventions
```

### Retrain the model
```python
from src.models import train
train(data_path='data/raw_all.csv', model_dir='models')
```

### Batch predictions
```python
results = predictor.predict_batch(pd.read_csv('data/raw_all.csv'))
results.to_csv('data/predictions.csv', index=False)
```

## Requirements

```
pandas, numpy, xgboost, scikit-learn, lightgbm, catboost
streamlit, plotly, matplotlib, seaborn
```

Install: `pip install -r requirements.txt`

## License

MIT License — Built for the Studiosity Hackathon 2026
