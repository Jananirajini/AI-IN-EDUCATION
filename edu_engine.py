"""
AI in Education - Core Analytics, Prediction & Study Coach Engine.
Trains scikit-learn regression (final score) and classification (risk tier)
models and generates personalized, rule-based adaptive study recommendations.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "study_hours_per_week",
    "attendance_pct",
    "previous_gpa",
    "assignments_completed_pct",
    "lms_logins_per_week",
    "quiz_avg_score",
    "participation_score",
]
CATEGORICAL_FEATURES = ["subject_focus", "preferred_style"]


@dataclass
class TrainingMetrics:
    mae: float
    r2: float
    clf_accuracy: float
    clf_f1_macro: float


class EduAnalyticsEngine:
    """Wrapper for final score prediction, performance-tier classification, and coaching."""

    def __init__(self) -> None:
        self.reg_pipeline: Pipeline | None = None
        self.clf_pipeline: Pipeline | None = None

    @staticmethod
    def _make_preprocessor() -> ColumnTransformer:
        return ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), NUMERIC_FEATURES),
                ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ]
        )

    def fit(self, df: pd.DataFrame) -> TrainingMetrics:
        X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
        y_reg = df["final_score"].astype(float)
        y_clf = df["performance_tier"].astype(str)

        X_train, X_test, y_reg_tr, y_reg_te, y_clf_tr, y_clf_te = train_test_split(
            X, y_reg, y_clf, test_size=0.2, random_state=42, stratify=y_clf
        )

        self.reg_pipeline = Pipeline([
            ("prep", self._make_preprocessor()),
            ("model", RandomForestRegressor(n_estimators=150, random_state=42)),
        ])
        self.clf_pipeline = Pipeline([
            ("prep", self._make_preprocessor()),
            ("model", RandomForestClassifier(n_estimators=150, class_weight="balanced", random_state=42)),
        ])

        self.reg_pipeline.fit(X_train, y_reg_tr)
        self.clf_pipeline.fit(X_train, y_clf_tr)

        reg_pred = self.reg_pipeline.predict(X_test)
        clf_pred = self.clf_pipeline.predict(X_test)

        return TrainingMetrics(
            mae=float(mean_absolute_error(y_reg_te, reg_pred)),
            r2=float(r2_score(y_reg_te, reg_pred)),
            clf_accuracy=float(accuracy_score(y_clf_te, clf_pred)),
            clf_f1_macro=float(f1_score(y_clf_te, clf_pred, average="macro")),
        )

    def predict_student(self, profile: Dict[str, object]) -> Dict[str, object]:
        if self.reg_pipeline is None or self.clf_pipeline is None:
            raise RuntimeError("Models have not been trained yet.")

        row = pd.DataFrame([profile])
        pred_score = float(np.clip(self.reg_pipeline.predict(row)[0], 0, 100))
        pred_tier = str(self.clf_pipeline.predict(row)[0])
        probs = self.clf_pipeline.predict_proba(row)[0]
        class_probs = {
            cls: float(prob) for cls, prob in zip(self.clf_pipeline.classes_, probs)
        }
        tips = generate_study_recommendations(profile, pred_score)
        return {
            "predicted_score": pred_score,
            "predicted_tier": pred_tier,
            "class_probabilities": class_probs,
            "recommendations": tips,
        }


def generate_study_recommendations(profile: Dict[str, object], pred_score: float) -> List[str]:
    """Generate actionable, personalized study tips based on student habits."""
    tips: List[str] = []

    if float(profile["study_hours_per_week"]) < 6:
        tips.append("Increase weekly focused study time to at least 6–8 hours using 25-minute Pomodoro sprints.")
    if float(profile["attendance_pct"]) < 75:
        tips.append("Prioritize attending live sessions; missing >25% of classes strongly correlates with lower exam scores.")
    if float(profile["assignments_completed_pct"]) < 80:
        tips.append("Complete remaining assignments—incremental practice is one of the fastest ways to boost retention.")
    if float(profile["quiz_avg_score"]) < 70:
        tips.append("Review missed quiz topics with spaced repetition flashcards 48 hours after each quiz.")
    if int(profile["lms_logins_per_week"]) < 5:
        tips.append("Check the course LMS at least 5 times a week to stay current with notes and announcements.")
    if float(profile["participation_score"]) < 5.5:
        tips.append("Aim to ask or answer one question per class to reinforce active recall.")

    style = str(profile.get("preferred_style", "Visual"))
    style_map = {
        "Visual": "Use mind maps, diagrams, and color-coded concept charts when revising.",
        "Auditory": "Summarize key concepts aloud or explain them to a study partner.",
        "Reading/Writing": "Rewrite lecture notes into concise bullet summaries and practice essays.",
        "Kinesthetic": "Work through hands-on labs, coding exercises, and real-world case problems.",
    }
    tips.append(f"Learning style tip ({style}): {style_map.get(style, style_map['Visual'])}")

    if pred_score >= 85 and len(tips) == 1:
        tips.insert(0, "Great momentum! Challenge yourself with advanced practice problems or peer tutoring.")

    return tips


def load_student_data(csv_path: Path) -> pd.DataFrame:
    """Load and validate student performance CSV."""
    df = pd.read_csv(csv_path)
    required = set(NUMERIC_FEATURES + CATEGORICAL_FEATURES + ["final_score", "performance_tier"])
    if not required.issubset(df.columns):
        missing = sorted(required - set(df.columns))
        raise ValueError(f"Dataset is missing required columns: {missing}")
    return df
