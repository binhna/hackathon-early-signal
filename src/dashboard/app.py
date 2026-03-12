#!/usr/bin/env python3
"""
Interactive Dashboard for Student Risk Monitoring
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.models import StudentRiskPredictor

st.set_page_config(
    page_title="Student Risk Monitor",
    page_icon="🎓",
    layout="wide"
)

@st.cache_data
def load_predictions():
    """Load pre-computed predictions"""
    return pd.read_csv('data/predictions.csv')

@st.cache_resource
def get_predictor():
    """Get predictor instance"""
    return StudentRiskPredictor()

# Header
st.title("🎓 Student Early Warning System")
st.markdown("**Real-time risk monitoring for student success**")
st.markdown("---")

# Load data
try:
    df = load_predictions()

    # Sidebar filters
    st.sidebar.header("Filters")
    risk_levels = st.sidebar.multiselect(
        "Risk Level",
        options=['HIGH', 'MEDIUM', 'LOW'],
        default=['HIGH', 'MEDIUM']
    )

    institutions = ['All'] + sorted(df['institution'].dropna().unique().tolist())
    selected_institution = st.sidebar.selectbox("Institution", institutions)

    risk_threshold = st.sidebar.slider("Minimum Risk Score", 0, 100, 35)

    # Apply filters
    filtered_df = df[df['risk_level'].isin(risk_levels)]
    filtered_df = filtered_df[filtered_df['risk_score'] >= risk_threshold]

    if selected_institution != 'All':
        filtered_df = filtered_df[filtered_df['institution'] == selected_institution]

    # Metrics
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Students", f"{len(df):,}")

    with col2:
        high_count = len(df[df['risk_level'] == 'HIGH'])
        st.metric("High Risk", f"{high_count:,}", delta=f"{high_count/len(df)*100:.1f}%", delta_color="inverse")

    with col3:
        medium_count = len(df[df['risk_level'] == 'MEDIUM'])
        st.metric("Medium Risk", f"{medium_count:,}")

    with col4:
        st.metric("Filtered Results", f"{len(filtered_df):,}")

    st.markdown("---")

    # Risk Distribution
    col1, col2 = st.columns(2)

    with col1:
        risk_dist = df['risk_level'].value_counts()
        fig = px.pie(
            values=risk_dist.values,
            names=risk_dist.index,
            title="Risk Distribution",
            color_discrete_map={'HIGH': '#d62728', 'MEDIUM': '#ff7f0e', 'LOW': '#2ca02c'}
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.histogram(
            df,
            x='risk_score',
            nbins=50,
            title="Risk Score Distribution"
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # At-Risk Students Table
    st.header(f"At-Risk Students ({len(filtered_df):,})")

    if len(filtered_df) > 0:
        display_df = filtered_df[[
            'student_name', 'institution', 'risk_score', 'risk_level',
            'num_submissions', 'avg_critical_thinking', 'avg_grammar',
            'recommendations'
        ]].copy()

        display_df = display_df.sort_values('risk_score', ascending=False)
        display_df.columns = [
            'Name', 'Institution', 'Risk Score', 'Risk Level',
            'Submissions', 'Avg CT', 'Avg Grammar', 'Recommendations'
        ]

        st.dataframe(display_df, use_container_width=True, height=400)

        # Download
        csv = display_df.to_csv(index=False)
        st.download_button(
            "Download CSV",
            data=csv,
            file_name=f"at_risk_students_{pd.Timestamp.now().strftime('%Y%m%d')}.csv",
            mime="text/csv"
        )
    else:
        st.info("No students match the filters")

except FileNotFoundError:
    st.error("⚠️ No predictions found. Run `python app.py` first to generate predictions.")
    st.info("Run: `python app.py` in your terminal")

# Real-time prediction demo
st.markdown("---")
st.header("🔮 Real-Time Prediction Demo")
st.markdown("See how the system works with a single new submission")

col1, col2 = st.columns(2)

with col1:
    st.subheader("New Student Submission")
    critical_thinking = st.slider("Critical Thinking Score", 0.0, 5.0, 3.0, 0.1)
    grammar = st.slider("Grammar Score", 0.0, 5.0, 3.0, 0.1)
    language = st.slider("Language Score", 0.0, 5.0, 4.0, 0.1)
    grammar_errors = st.number_input("Grammar Errors", 0, 100, 15)

    if st.button("Predict Risk"):
        # Create sample submission
        sample_submission = pd.DataFrame([{
            'date': pd.Timestamp.now(),
            'critical_thinking_score': critical_thinking,
            'grammar_score': grammar,
            'language_score': language,
            'use_of_sources_score': 3.0,
            'grammar_annotations': grammar_errors,
            'language_annotations': 5,
            'use_of_sources_annotations': 0,
            'document_progress': "It's my first draft"
        }])

        predictor = get_predictor()
        result = predictor.predict(sample_submission)

        with col2:
            st.subheader("Prediction Result")

            # Risk score with color
            risk_color = {
                'HIGH': '🔴',
                'MEDIUM': '🟡',
                'LOW': '🟢'
            }
            st.markdown(f"### {risk_color[result['risk_level']]} Risk Score: {result['risk_score']}/100")
            st.markdown(f"**Risk Level:** {result['risk_level']}")

            st.markdown("**Risk Factors:**")
            for factor in result['risk_factors']:
                st.markdown(f"- {factor}")

            st.markdown("**Recommended Interventions:**")
            for rec in result['recommendations']:
                st.markdown(f"- {rec}")
