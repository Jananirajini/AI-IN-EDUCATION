# AI in Education — Smart Analytics & Study Coach

An interactive, open-source web application that applies machine learning to educational data to predict student final scores, flag at-risk learners early, and generate personalized study recommendations.

## Overview
Educators and learners often struggle to turn raw engagement metrics (attendance, quizzes, LMS logins, study hours) into timely action. This app trains local Random Forest models on a ready-to-run student dataset and provides an intuitive Streamlit dashboard with zero paid API keys.

## Features
- **Student Score Predictor & Study Coach:** Predicts final exam score, performance tier (`At-Risk`, `On-Track`, `Excelling`), and tailored study tips based on learning style and habits.
- **Cohort Analytics Dashboard:** Visualizes performance-tier distributions and average scores by subject focus.
- **At-Risk Intervention Export:** Filters struggling learners and exports a downloadable CSV for academic advising.
- **Custom Dataset Support:** Upload your own CSV with matching columns to retrain the models live.

## Tech Stack
- Python 3.10+
- Streamlit
- scikit-learn
- pandas & NumPy

## Project Structure
```text
ai_in_education_app/
├── app.py                        # Streamlit dashboard UI
├── requirements.txt              # Python dependencies
├── README.md                     # Project documentation
├── data/
│   └── student_performance.csv   # Ready-to-run synthetic dataset (400 students)
└── src/
    ├── __init__.py
    └── edu_engine.py             # ML training pipeline & study coach logic
```

## Setup & Run
```bash
cd ai_in_education_app
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
