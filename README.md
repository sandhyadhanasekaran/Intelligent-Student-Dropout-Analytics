<<<<<<< HEAD
<<<<<<< HEAD
# 🎓 Intelligent Silent Student Dropout Analytics System (v2)

Detects students who are *silently* disengaging, explains **why**, forecasts where their risk is heading,
suggests **what support to give**, and then checks **whether the support worked**.

> **Detect → Understand → Forecast → Explain → Help → Measure the help**

## Quick start

```bash
pip install -r requirements.txt
python test_core.py            # optional 10-second self-check of the analytics engine
streamlit run app.py
```
The app opens with a synthetic demo class of 400 students. No files needed.

**Dataset + cleaning (new):** pick **Use Sample College Dataset** in the sidebar. It loads the included *raw, messy* files
(`sample_data/raw_students.csv`, `raw_weekly.csv`), cleans them automatically and analyses 1,487 students.
To use your own data choose **Upload CSV**: raw files are cleaned automatically on load.

```bash
python dataset_builder.py     # (re)create the raw sample files
python clean_data.py          # clean them -> clean_students.csv, clean_weekly.csv, cleaning_report.md
python test_cleaning.py       # proves the cleaner recovers the original data
```
See `sample_data/DATA_DICTIONARY.md` for every column and every problem that is repaired.

## What each tab does

| Tab | What you can do |
|---|---|
| 🚨 **Early Warning** | Ranked at-risk roster with filters (risk level, engagement trend, cluster, behaviour alerts), alert banners, CSV export |
| 🎯 **Student 360** | Pick a student (or enter one manually): risk %, SHAP reasons in plain language, 12-week behaviour charts, ARIMA forecast, live **What-If** sliders, AI intervention plan, one-click intervention logging |
| 📉 **Engagement & Behaviour** | Engagement Velocity, Isolation Forest anomalies, K-Means clusters with suggested support per group |
| 🔮 **Risk Forecast** | Next-N-weeks forecast for the highest-risk students; who will turn critical soon |
| 🛠️ **Interventions** | Record follow-ups, automatic before/after comparison, "which support works best" chart, demo history loader |
| 📊 **Cohort Analytics** | Gender / income / engagement breakdowns (from the original project) |
| 📂 **Batch Predictor** | Upload a class roster, get risk scores back as CSV (original feature) |
| 🔬 **Model Explainability** | Feature importance, classification report, confusion matrix |
| 📨 **Help Requests** | Messages students send, with their context; reply and mark resolved |
| 👥 **Portal & Accounts** | Publish data to students, create student logins (PINs), reset a PIN, change your password |
| 👁️ **Student Preview** | See exactly what any student sees |
| 🧹 **Data Cleaning** | Raw vs cleaned preview, before/after missing values, every fix with counts, downloads of the cleaned files and the report |
| 🎙️ **Interview Intelligence** | The Interview Intelligence Platform as a tab (needs its `modules/` folder, see below) |

## Two dashboards: teacher and student

Everyone signs in first. The app then shows the right dashboard for their role.

| | **Teacher dashboard** | **Student dashboard** |
|---|---|---|
| Sign in with | username + password (first run: `teacher` / `teacher123`, change it straight away) | Student ID + 6-digit PIN given by the teacher |
| Sees | the whole class: risk, clusters, forecasts, interventions, cleaning, help requests | **only their own page** |
| Language | analytical (risk %, labels, SHAP) | encouraging ("On track", "Keep going", "Let's talk") |

**Student page:** status card, attendance / marks / assignments / portal logins with change since a few weeks ago and the class
average, a comparison chart, strengths, top focus areas, badges, goal bars, a "what if I improve" goal-setter, support history, and
an **Ask for Help** form whose answer comes back to the same page.

**What a student never sees:** a dropout percentage, any risk label (Critical/High), cluster or anomaly names, income, gender,
teacher notes, or any other student. This is checked by `test_portal.py`.

**Teacher set-up (once):** sign in → **Portal & Accounts** → *Publish the current data* → *Create accounts* → download the PIN list
and hand the PINs out privately (they are stored hashed and shown only once). Use **Help Requests** to reply to students and
**Student Preview** to see exactly what any student sees.

Security notes: passwords/PINs are salted and hashed, 5 wrong attempts lock an account for 5 minutes, and sign-in errors never
reveal whether an ID exists. This is right for a college project or pilot. For a real public deployment, run the app over HTTPS
and put it behind your college's single sign-on.

## How the code maps to the review slides

| Slide / module | File | Technique |
|---|---|---|
| Module 1 Data collection | `preprocess.py` | student table + weekly behaviour table, demo generators |
| Module 2 Preprocessing | `data_cleaning.py`, `preprocess.py` | **data cleaning** (formats, scales, impossible values, duplicates, missing values) + engineered features (engagement score, financial stress, academic risk combo) |
| Module 3 Dropout risk prediction | `model.py` | Random Forest (also Gradient Boosting, Decision Tree, Logistic, XGBoost) |
| Module 4a Engagement analysis | `engagement.py` | **Engagement Velocity** (weekly slope of engagement) |
| Module 4b Behaviour anomalies | `engagement.py` | **Isolation Forest** |
| Module 4c Risk patterns | `engagement.py` | **K-Means** with data-driven cluster names |
| Module 5a Forecasting | `forecasting.py` | **ARIMA(1,1,1)** on each student's weekly risk series |
| Module 5b Explainable AI | `model.py`, `explain.py` | **SHAP** + plain-language summaries |
| Module 6 Intervention + dashboard | `ai_advisor.py`, `interventions.py`, `app.py` | AI advisor, What-If, effectiveness tracker (SQLite), Streamlit dashboard |

`pipeline.py` runs the whole chain once; `charts.py` holds every figure.

## Data formats

**Student CSV** (one row per student): required `age, gender, attendance, marks, parent_income, dropout`;
optional `student_id, name, lms_logins_weekly, assignments_submitted, days_since_last_login, peer_interaction_score`.

**Weekly CSV** (optional): `student_id, week, attendance` plus optional `lms_logins_weekly, assignments_submitted`
(at least 4 weeks per student; 8+ recommended for ARIMA). If you do not upload it, a weekly history is simulated from each
student's current values, and the app says so.

## Design decisions worth knowing

* **Monotonic constraints.** The model is told that more attendance, marks, LMS activity or engagement can never *raise* risk
  (and more days away can never lower it). Without this, tree models fitted noise and the What-If simulator sometimes showed
  risk going **up** when a student improved. It is now checked by `test_core.py`.
* **Engagement index** = 40% attendance + 30% LMS activity (10 logins/week = full) + 30% assignments.
* **Velocity labels** (points per week): ≤ -3 rapid decline, ≤ -1 declining, < 1 stable, otherwise improving.
* **Cluster names** come from each cluster's real statistics (for example "Silent decliners": low risk score but engagement falling fast).
* **AI advisor.** Set `ANTHROPIC_API_KEY` (or paste it in the sidebar). Model defaults to `claude-sonnet-5-5`; override with
  `ANTHROPIC_MODEL`. With no key, or if the call fails, a rule-based plan is shown and labelled as such.
* **Graceful fallbacks.** Without `statsmodels` the forecast uses a damped linear trend; without `shap` explanations use a
  model-agnostic occlusion method. The app labels which method produced each result.

## Interview Intelligence tab

The `modules/` folder contains the complete interview pipeline:
`transcription.py` (faster-whisper) → `nlp_analysis.py` (fillers, pace, vocabulary, sentiment, job match) →
`audio_analysis.py` (pitch, volume, pauses; NumPy + ffmpeg, no librosa) → `video_analysis.py` (OpenCV face presence) →
`scoring.py` (transparent weights) → `report_generator.py` (PDF).

```bash
pip install -r requirements-interview.txt
python test_interview.py          # quick check, no speech model needed
streamlit run app.py              # then open the "Interview Intelligence" tab
```
The first real transcription downloads the Whisper model (~150 MB) once; afterwards it works offline.
ffmpeg is bundled through `imageio-ffmpeg`, so mp3/m4a/mp4/mov/webm files work without a separate install.

## Honest limitations

* The sample datasets are **synthetic** (no real students); accuracy figures show the pipeline works, not real-world performance. Train on your
  institution's historical data before relying on the numbers.
* Weekly history is simulated unless you upload a weekly CSV.
* Predictions support counsellors; they should not be the only basis for any decision about a student. Handle student data
  according to your institution's privacy rules.

## Files

```
app.py  pipeline.py  charts.py  interview_tab.py  auth.py  portal.py  student_insights.py  student_view.py  data_cleaning.py  dataset_builder.py  clean_data.py
test_interview.py  test_cleaning.py  test_portal.py
preprocess.py  model.py  engagement.py  forecasting.py  explain.py  interventions.py  ai_advisor.py
test_core.py  requirements.txt  requirements-interview.txt
sample_data/ (raw_*.csv, clean_*.csv, cleaning_report.md, DATA_DICTIONARY.md, demo_*.csv, sample_job_description.txt)   modules/ (interview pipeline)
data/ (interventions.db is created here)   reports/
```
=======
# Intelligent-Student-Dropout-Analytics
AI-Based Student Dropout Prediction and Early Warning System
>>>>>>> c2a37133a72e6b3ef4ee727b1501fdcc6768f0c2
=======
# Intelligent Student Dropout Analytics

**AI-Based Student Dropout Prediction and Early Warning System**

## Project Overview

An AI-powered student analytics system designed to identify students who may be at risk of dropping out by analysing academic performance, attendance, engagement, and behavioural patterns.

The system provides early warnings, risk predictions, student insights, and intervention recommendations to support timely action.

## Key Features

- Student dropout risk prediction
- Academic performance analysis
- Attendance and engagement monitoring
- Early warning alerts
- Student 360-degree insights
- What-if risk simulator
- AI-based intervention recommendations
- Interactive Streamlit dashboard

## Technologies Used

- Python
- Streamlit
- Machine Learning
- Pandas
- NumPy
- Scikit-learn
- Data Visualisation

## How to Run

1. Clone the repository.
2. Install the required dependencies:

   `pip install -r requirements.txt`

3. Start the application:

   `streamlit run app.py`

4. Open the local URL displayed in your terminal.

## Purpose

To support educational institutions in identifying at-risk students early and making data-driven decisions to improve student retention and success.
>>>>>>> 7ed48e9fba23798db5ec58107c6f772e0c4141c4
