#!/usr/bin/env python3
"""
Student Early Warning System - Main Application
Run predictions on student data
"""

import pandas as pd
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.models import StudentRiskPredictor


def predict_from_csv(input_file: str, output_file: str = None):
    """
    Predict risk for all students in a CSV file.

    Args:
        input_file: Path to CSV with student submissions
        output_file: Path to save predictions (optional)
    """
    print("="*80)
    print("STUDENT EARLY WARNING SYSTEM")
    print("="*80)

    # Load data
    print(f"\nLoading data from {input_file}...")
    df = pd.read_csv(input_file)
    print(f"Loaded {len(df):,} submissions for {df['student_id'].nunique():,} students")

    # Initialize predictor
    print("\nInitializing predictor...")
    predictor = StudentRiskPredictor()

    # Run predictions
    print("\nAnalyzing students...")
    results = predictor.predict_batch(df)

    # Summary statistics
    print("\n" + "="*80)
    print("RESULTS SUMMARY")
    print("="*80)
    print(f"Total students analyzed: {len(results):,}")
    print(f"\nRisk Distribution:")
    for level in ['HIGH', 'MEDIUM', 'LOW']:
        count = len(results[results['risk_level'] == level])
        pct = count / len(results) * 100 if len(results) > 0 else 0
        print(f"  {level:8} {count:>6,} ({pct:>5.1f}%)")

    # Show top 5 highest risk
    print("\n" + "="*80)
    print("TOP 5 HIGHEST RISK STUDENTS")
    print("="*80)
    high_risk = results.nlargest(5, 'risk_score')
    for idx, row in high_risk.iterrows():
        print(f"\n{row['student_name']} (ID: {row['student_id']})")
        print(f"  Institution: {row['institution']}")
        print(f"  Risk Score: {row['risk_score']:.0f}/100 ({row['risk_level']})")
        print(f"  Submissions: {row['num_submissions']}")
        print(f"  Avg Scores: CT={row['avg_critical_thinking']:.1f}, " +
              f"Grammar={row['avg_grammar']:.1f}, " +
              f"Language={row['avg_language']:.1f}")
        print(f"  Issues: {row['risk_factors']}")
        print(f"  Recommended: {row['recommendations']}")

    # Save results
    if output_file is None:
        output_file = 'data/predictions.csv'

    results.to_csv(output_file, index=False)
    print(f"\n✓ Saved predictions to {output_file}")

    print("\n" + "="*80)
    print("Done!")
    print("="*80)

    return results


def predict_single_student(student_submissions: pd.DataFrame):
    """
    Predict risk for a single student.
    Useful for real-time predictions when a new submission comes in.

    Args:
        student_submissions: DataFrame with student's submissions

    Returns:
        Dictionary with prediction results
    """
    predictor = StudentRiskPredictor()
    return predictor.predict(student_submissions)


if __name__ == '__main__':
    # Default: analyze the full dataset
    input_file = 'data/raw_all.csv'

    if len(sys.argv) > 1:
        input_file = sys.argv[1]

    output_file = sys.argv[2] if len(sys.argv) > 2 else None

    predict_from_csv(input_file, output_file)
