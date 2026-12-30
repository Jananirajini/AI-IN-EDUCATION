"""
AI in Education — Smart Student Analytics & Personalized Study Coach.
Predicts student final exam scores and performance tiers (At-Risk, On-Track, Excelling),
identifies key drivers, and delivers tailored study recommendations locally.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st

from src.edu_engine import EduAnalyticsEngine, load_student_data

st.set_page_config(
    page_title="AI in Education — Smart Study Coach",
    page_icon="🎓",
    layout="wide",
)

DATA_PATH = Path(__file__).parent / "data" / "student_performance.csv"


@st.cache_resource
def load_and_train(csv_mtime: float, uploaded_bytes: bytes | None = None):
    """Train and cache regression + classification models."""
    if uploaded_bytes is not None:
        df = pd.read_csv(BytesIO(uploaded_bytes))
    else:
        df = load_student_data(DATA_PATH)
    engine = EduAnalyticsEngine()
    metrics = engine.fit(df)
    return engine, metrics, df


def main() -> None:
    st.title("🎓 AI in Education — Smart Analytics & Study Coach")
    st.caption("Local ML dashboard for predicting student performance, spotting at-risk learners, and recommending study plans.")

    with st.sidebar:
        st.header("Data & Model")
        uploaded = st.file_uploader("Optional: Upload custom student CSV", type=["csv"])
        custom_bytes = uploaded.getvalue() if uploaded is not None else None
        csv_mtime = DATA_PATH.stat().st_mtime if DATA_PATH.exists() else 0.0

        try:
            engine, metrics, df = load_and_train(csv_mtime, custom_bytes)
        except Exception as exc:
            st.error(f"Could not load/train dataset: {exc}")
            st.stop()

        st.divider()
        st.metric("Score MAE", f"{metrics.mae:.2f} pts")
        st.metric("Regression R²", f"{metrics.r2:.2f}")
        st.metric("Tier Accuracy", f"{metrics.clf_accuracy:.1%}")
        st.caption(f"Loaded records: {len(df)}")

    tab_predict, tab_overview, tab_batch = st.tabs([
        "Student Predictor & Coach",
        "Cohort Analytics",
        "Batch At-Risk Scan",
    ])

    with tab_predict:
        st.subheader("Enter Student Profile")
        c1, c2, c3 = st.columns(3)
        with c1:
            subject_focus = st.selectbox("Subject Focus", sorted(df["subject_focus"].unique()))
            preferred_style = st.selectbox("Learning Style", sorted(df["preferred_style"].unique()))
            study_hours = st.slider("Study Hours / Week", 1.0, 20.0, 7.5, 0.5)
        with c2:
            attendance_pct = st.slider("Attendance (%)", 40.0, 100.0, 84.0, 1.0)
            previous_gpa = st.slider("Previous GPA (0–4.0)", 1.0, 4.0, 3.1, 0.05)
            assignments_pct = st.slider("Assignments Completed (%)", 20.0, 100.0, 80.0, 1.0)
        with c3:
            lms_logins = st.slider("LMS Logins / Week", 0, 30, 8, 1)
            quiz_avg = st.slider("Quiz Average (%)", 20.0, 100.0, 75.0, 1.0)
            participation = st.slider("Class Participation (1–10)", 1.0, 10.0, 7.0, 0.5)

        if st.button("Predict Score & Generate Study Plan", type="primary"):
            profile = {
                "subject_focus": subject_focus,
                "preferred_style": preferred_style,
                "study_hours_per_week": study_hours,
                "attendance_pct": attendance_pct,
                "previous_gpa": previous_gpa,
                "assignments_completed_pct": assignments_pct,
                "lms_logins_per_week": lms_logins,
                "quiz_avg_score": quiz_avg,
                "participation_score": participation,
            }
            result = engine.predict_student(profile)

            m1, m2, m3 = st.columns(3)
            m1.metric("Predicted Final Score", f"{result['predicted_score']:.1f} / 100")
            m2.metric("Performance Tier", str(result["predicted_tier"]))
            top_prob = max(result["class_probabilities"].values())
            m3.metric("Model Confidence", f"{top_prob:.1%}")

            st.progress(min(max(result["predicted_score"] / 100.0, 0.0), 1.0))

            st.subheader("Personalized Study Recommendations")
            for tip in result["recommendations"]:
                st.write(f"- {tip}")

    with tab_overview:
        st.subheader("Cohort Overview")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Students", len(df))
        k2.metric("Avg Final Score", f"{df['final_score'].mean():.1f}")
        k3.metric("At-Risk Count", int((df["performance_tier"] == "At-Risk").sum()))
        k4.metric("Excelling Count", int((df["performance_tier"] == "Excelling").sum()))

        col_a, col_b = st.columns(2)
        with col_a:
            st.write("**Students by Performance Tier**")
            st.bar_chart(df["performance_tier"].value_counts())
        with col_b:
            st.write("**Average Score by Subject**")
            st.bar_chart(df.groupby("subject_focus")["final_score"].mean().sort_values(ascending=False))

        st.write("**Sample Dataset Preview**")
        st.dataframe(df.head(20), use_container_width=True, hide_index=True)

    with tab_batch:
        st.subheader("At-Risk Student Export")
        st.write("Preview students currently flagged as **At-Risk** and download the intervention list.")
        at_risk_df = df[df["performance_tier"] == "At-Risk"].sort_values("final_score")
        st.dataframe(at_risk_df, use_container_width=True, hide_index=True)
        st.download_button(
            "Download At-Risk Intervention CSV",
            data=at_risk_df.to_csv(index=False).encode("utf-8"),
            file_name="at_risk_students.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
