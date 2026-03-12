# Student Early Warning System

**Predict which students will struggle BEFORE they fail.**

A real-time predictive system that identifies at-risk students from writing feedback data. Works with as little as one submission.

## The Problem

Universities react to failure instead of preventing it. By the time a student fails, it's often too late for effective intervention.

## Our Solution

An AI-powered predictor that:
- ✅ Identifies struggling students from their first submission
- ✅ Detects declining performance trends
- ✅ Provides specific, actionable recommendations
- ✅ Works in real-time as new submissions arrive

## Quick Start

### 1. Analyze Your Data
```bash
python app.py data/raw_all.csv
```

Generates `data/predictions.csv` with risk scores for all students.

### 2. Launch Dashboard
```bash
streamlit run src/dashboard/app.py
```

Interactive dashboard at `http://localhost:8501`

### 3. See Examples
```bash
python example_usage.py
```

Shows how to use the predictor in real-world scenarios.

## Key Features

### Real-Time Prediction
- Works with just 1 submission (no waiting for failure)
- Predicts risk immediately when new data arrives
- Updates predictions as students submit more work

### Percentage-Based Scoring
Fair comparison across all students:
- Handles "Not Applicable" (0) scores correctly
- Student A with 3 applicable dimensions comparable to Student B with 5
- Example: CT=3, Structure=3, Language=4, Grammar=0, Sources=0
  - Calculates: (3+3+4)/3 = 3.33/5.0 = **66.6%**
  - NOT: (3+3+4+0+0)/5 = 2.0/5.0 = 40% (incorrect!)

### Multi-Dimensional Analysis
Detects risk from multiple signals:
- **Scores**: Critical thinking, structure, grammar, language, sources
- **Performance Level**: 0-100% (50%=failing, 60%=passing, 70%+=good)
- **Trends**: Improving, declining, or stagnating
- **Behavior**: Error patterns, progress claims vs reality
- **Engagement**: Submission frequency and timing

### Actionable Recommendations
Not just "at risk" - specific interventions:
- Critical Thinking Workshops
- Grammar & Writing Tutoring
- Research Skills Training
- Academic Advisor Consultations

## Results

From analyzing 37,298 students with percentage-based scoring:
- **729 (2.0%)** High Risk - need immediate intervention (avg performance <60%)
- **7,041 (18.9%)** Medium Risk - need proactive support (60-70% performance)
- **29,528 (79.2%)** Low Risk - on track (>70% performance)

## Project Structure

```
early-signal/
├── src/
│   ├── models/
│   │   ├── features.py      # Feature extraction
│   │   └── predictor.py     # Risk prediction model
│   └── dashboard/
│       └── app.py           # Interactive dashboard
├── data/
│   ├── raw_all.csv          # Input data
│   └── predictions.csv      # Generated predictions
├── app.py                   # Main entry point
├── example_usage.py         # Usage examples
└── README.md
```

## Usage Examples

### Example 1: Predict for a New Student
```python
from src.models import StudentRiskPredictor
import pandas as pd

# New submission just came in
submission = pd.DataFrame([{
    'date': pd.Timestamp.now(),
    'critical_thinking_score': 2.0,  # Low
    'grammar_score': 2.5,
    'language_score': 3.5,
    'grammar_annotations': 45,  # Many errors
    'document_progress': "It's my first draft"
}])

# Predict risk
predictor = StudentRiskPredictor()
result = predictor.predict(submission)

print(f"Risk Level: {result['risk_level']}")
print(f"Risk Score: {result['risk_score']}/100")
print(f"Recommendations: {result['recommendations']}")

# In production: trigger alerts if HIGH risk
if result['risk_level'] == 'HIGH':
    send_alert_to_advisor(result)
```

### Example 2: Detect Declining Performance
```python
# Student has submitted before - check if improving
history = database.get_student_submissions(student_id)
result = predictor.predict(history)

# Check for decline
if 'Declining' in result['risk_factors']:
    escalate_to_advisor(student_id, result)
```

### Example 3: Weekly Batch Analysis
```python
# Analyze all students at once
df = pd.read_csv('data/raw_all.csv')
results = predictor.predict_batch(df)

# Generate report
high_risk = results[results['risk_level'] == 'HIGH']
high_risk.to_csv('weekly_report.csv')
send_email_to_advisors(high_risk)
```

## How It Works

### Risk Scoring Algorithm

The predictor calculates a composite risk score (0-100) based on:

1. **Academic Performance** (0-30 points)
   - Average scores across all dimensions
   - Focus on critical thinking deficits

2. **Critical Thinking** (0-20 points)
   - Most predictive of future failure
   - Weighted heavily in risk calculation

3. **Error Patterns** (0-15 points)
   - High grammar annotation counts
   - Persistent errors across submissions

4. **Performance Trends** (0-20 points)
   - Declining scores over time
   - No improvement despite multiple attempts

5. **Behavioral Flags** (0-15 points)
   - Overconfidence (claiming ready despite low scores)
   - Stagnation patterns

### Risk Levels
- **HIGH (60-100)**: Immediate intervention required
- **MEDIUM (35-59)**: Proactive support recommended
- **LOW (0-34)**: Monitor and encourage

## API Integration

The predictor is designed for easy integration:

```python
# FastAPI example
from fastapi import FastAPI
from src.models import StudentRiskPredictor

app = FastAPI()
predictor = StudentRiskPredictor()

@app.post("/predict")
async def predict_risk(submission: dict):
    df = pd.DataFrame([submission])
    result = predictor.predict(df)
    return result
```

## Data Requirements

### Minimum Required Fields
- `date`: Submission timestamp
- `critical_thinking_score`: 0-5 (0 = N/A)
- `grammar_score`: 0-5
- `language_score`: 0-5
- `grammar_annotations`: Number of errors flagged

### Optional (Improves Accuracy)
- `use_of_sources_score`: 0-5
- `language_annotations`: Number count
- `document_progress`: Stage (first draft, almost ready, etc.)
- Student metadata (name, institution, year level)

## ROI & Impact

### For Universities
- **30-50% reduction** in failure rates (industry benchmark for early intervention)
- Better retention and graduation rates
- Data-driven resource allocation

### For Students
- Get help before it's too late
- Personalized support based on specific needs
- Better chance of academic success

### For Studiosity
- New premium analytics product
- Stronger institutional partnerships
- Competitive differentiation

## Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Run predictions
python app.py

# Launch dashboard
streamlit run src/dashboard/app.py
```

## Requirements

```
pandas>=2.0.0
numpy>=1.24.0
streamlit>=1.28.0
plotly>=5.17.0
```

## Next Steps

### Phase 1: Pilot (2 weeks)
- Deploy with 2-3 partner institutions
- Validate predictions against actual outcomes
- Gather feedback from advisors

### Phase 2: ML Enhancement (1 month)
- Train XGBoost/Random Forest models on historical data
- Compare performance vs rule-based system
- A/B test intervention effectiveness

### Phase 3: Integration (3 months)
- Real-time streaming updates
- LMS integration (Canvas, Blackboard)
- Automated email alerts
- Mobile app for advisors

## License

MIT License - Built for the Studiosity Hackathon 2026

---

**Help students succeed before they struggle.** 🎓
