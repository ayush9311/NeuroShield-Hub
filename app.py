
from __future__ import annotations

import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import requests
import yagmail
from pymongo import MongoClient, ASCENDING, DESCENDING
from dotenv import load_dotenv
from pymongo.errors import DuplicateKeyError
from uuid import uuid4

from flask import (
    Flask,
    flash,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from werkzeug.security import check_password_hash, generate_password_hash


# =========================================================
# APPLICATION CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

MODEL_PATH = BASE_DIR / "models" / "stress_model.joblib"
METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"

SECRET_KEY = os.environ.get(
    "SECRET_KEY",
    "dev-neuroshield-secret-key"
)

app = Flask(__name__)
app.config["SECRET_KEY"] = SECRET_KEY

# Separate administrator credentials (configure in .env)
ADMIN_EMAIL = os.environ.get("NEUROSHIELD_ADMIN_EMAIL", "").strip().lower()
ADMIN_PASSWORD = os.environ.get("NEUROSHIELD_ADMIN_PASSWORD", "")

ML_BUNDLE: dict[str, Any] = {}

# Gmail credentials are read from environment variables.
EMAIL_USER = os.environ.get("NEUROSHIELD_EMAIL_USER", "")
EMAIL_PASS = os.environ.get("NEUROSHIELD_EMAIL_PASS", "")
FROM_NAME = os.environ.get(
    "NEUROSHIELD_FROM_NAME",
    "NeuroShield Support"
)

# Dataset model variables.
DATASET_MODEL = None
DATASET_METADATA: dict[str, Any] = {}


# =========================================================
# DATASET MODEL FEATURES
# =========================================================

DATASET_FEATURES = [
    "Age",
    "Gender",
    "Study_Hours",
    "Class_Attendance",
    "Tuition",
    "Exam_Frequency",
    "Assignment_Load",
    "Sleep_Hours",
    "Physical_Exercise",
    "Social_Media_Use",
    "Screen_Time",
    "Family_Income_Level",
    "Peer_Pressure",
    "Family_Support",
    "Anxiety_Level",
    "University_Type",
]

NUMERIC_DATASET_FEATURES = [
    "Age",
    "Study_Hours",
    "Class_Attendance",
    "Exam_Frequency",
    "Assignment_Load",
    "Sleep_Hours",
    "Social_Media_Use",
    "Screen_Time",
    "Peer_Pressure",
    "Family_Support",
    "Anxiety_Level",
]

CATEGORICAL_DATASET_FEATURES = [
    "Gender",
    "Tuition",
    "Physical_Exercise",
    "Family_Income_Level",
    "University_Type",
]


# =========================================================
# RISK LABELS AND RECOMMENDATIONS
# =========================================================

RISK_LABELS = {
    0: ("Low", "stable"),
    1: ("Moderate", "watch"),
    2: ("High", "critical"),
}

ACTIVITY_LIBRARY = {
    "Low": [
        "You seem emotionally balanced today. Maintain it with hydration, light movement, and a focused work session.",
        "Your current indicators look stable. Protect your routine with restful sleep and a short evening reset.",
        "Today looks manageable. Keep momentum with healthy food, a short walk, and a calm nighttime routine.",
    ],
    "Moderate": [
        "Your stress looks elevated. Try a 5-minute breathing break, reduce overload, and take one task at a time.",
        "You may need recovery today. Pause, hydrate, step away from screens briefly, and avoid skipping meals.",
        "Your check-in suggests some strain. Reach out to a friend or mentor and take a short rest window.",
    ],
    "High": [
        "Your check-in indicates high emotional strain. Reduce pressure, avoid isolation, and speak to someone you trust.",
        "Today may require active support. Pause non-urgent work, rest, hydrate, and connect with a counselor or senior.",
        "Your stress indicators are high. Please prioritize safety, rest, and support from a trusted person immediately.",
    ],
}


# =========================================================
# MONGODB DATABASE
# =========================================================

MONGODB_URI = os.environ.get(
    "MONGODB_URI",
    "mongodb://localhost:27017/"
)
MONGODB_DB_NAME = os.environ.get(
    "MONGODB_DB_NAME",
    "neuroshield_hub"
)

mongo_client: MongoClient | None = None
mongo_db = None


def get_db():
    """Return the configured MongoDB database."""
    global mongo_client, mongo_db

    if mongo_db is None:
        mongo_client = MongoClient(
            MONGODB_URI,
            serverSelectionTimeoutMS=5000,
        )
        mongo_db = mongo_client[MONGODB_DB_NAME]
        # Fail fast with a useful error if MongoDB is unreachable.
        mongo_client.admin.command("ping")

    return mongo_db


def init_db() -> None:
    """Create MongoDB indexes used by NeuroShield Hub."""
    db = get_db()

    db.users.create_index(
        [("email", ASCENDING)],
        unique=True,
        name="unique_user_email",
    )

    db.mood_entries.create_index(
        [("user_id", ASCENDING), ("created_at", DESCENDING)],
        name="mood_user_created",
    )

    db.dataset_assessments.create_index(
        [("user_id", ASCENDING), ("created_at", DESCENDING)],
        name="dataset_user_created",
    )

    db.emergency_contacts.create_index(
        [("user_id", ASCENDING)],
        unique=True,
        name="unique_emergency_contact_user",
    )

    db.alert_history.create_index(
        [("user_id", ASCENDING), ("created_at", DESCENDING)],
        name="alert_user_created",
    )


def new_id() -> str:
    return str(uuid4())


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_mood_entries(user_id: str, limit: int | None = None, ascending: bool = False):
    query = {"user_id": user_id}
    cursor = get_db().mood_entries.find(query).sort(
        "created_at",
        ASCENDING if ascending else DESCENDING,
    )
    if limit:
        cursor = cursor.limit(limit)
    return list(cursor)


def get_latest_mood_entry(user_id: str):
    return get_db().mood_entries.find_one(
        {"user_id": user_id},
        sort=[("created_at", DESCENDING)],
    )


def get_dataset_history(user_id: str, limit: int = 10):
    return list(
        get_db().dataset_assessments.find(
            {"user_id": user_id}
        ).sort("created_at", DESCENDING).limit(limit)
    )


def get_calendar_entries(user_id: str):
    rows = get_mood_entries(user_id, ascending=False)
    result = []
    for row in rows:
        row["day"] = str(row.get("created_at", ""))[:10]
        result.append(row)
    return result

# =========================================================
# EXISTING DAILY CHECK-IN MODEL
# =========================================================

def train_model() -> None:
    random.seed(42)
    np.random.seed(42)

    rows = []
    labels = []

    for _ in range(1800):
        mood = random.randint(1, 10)
        stress = random.randint(1, 10)
        sleep = round(random.uniform(3.5, 9.0), 1)
        energy = random.randint(1, 10)
        social = random.randint(1, 10)
        focus = random.randint(1, 10)
        text_signal_val = random.randint(0, 3)

        risk_score = (
            (11 - mood) * 1.7
            + stress * 1.8
            + max(0, 7 - sleep) * 1.4
            + (11 - energy) * 1.2
            + (11 - social) * 0.9
            + (11 - focus) * 1.1
            + text_signal_val * 1.4
        )

        if risk_score < 18:
            label = 0
        elif risk_score < 31:
            label = 1
        else:
            label = 2

        rows.append([
            mood,
            stress,
            sleep,
            energy,
            social,
            focus,
            text_signal_val,
        ])

        labels.append(label)

    X = np.array(rows)
    y = np.array(labels)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled,
        y,
        test_size=0.15,
        random_state=42,
    )

    model = LogisticRegression(max_iter=500)
    model.fit(X_train, y_train)

    accuracy = model.score(X_test, y_test)

    ML_BUNDLE.update({
        "model": model,
        "scaler": scaler,
        "accuracy": accuracy,
    })


# =========================================================
# DATASET MODEL LOADING
# =========================================================

def load_dataset_model() -> None:
    global DATASET_MODEL, DATASET_METADATA

    DATASET_MODEL = None
    DATASET_METADATA = {}

    if not MODEL_PATH.exists():
        app.logger.warning(
            "Dataset model not found at %s. "
            "Run train_model.py to generate it.",
            MODEL_PATH,
        )
        return

    try:
        DATASET_MODEL = joblib.load(MODEL_PATH)

        if METADATA_PATH.exists():
            with open(
                METADATA_PATH,
                "r",
                encoding="utf-8",
            ) as file:
                DATASET_METADATA = json.load(file)

        app.logger.info("Dataset stress model loaded successfully.")

    except Exception:
        DATASET_MODEL = None
        app.logger.exception("Could not load the dataset model.")


def get_dataset_model_accuracy() -> float | None:
    """Return model accuracy as a percentage when available."""

    possible_values = [
        DATASET_METADATA.get("accuracy"),
        DATASET_METADATA.get("test_accuracy"),
    ]

    metrics = DATASET_METADATA.get("best_test_metrics", {})

    if isinstance(metrics, dict):
        possible_values.append(metrics.get("accuracy"))

    for value in possible_values:
        try:
            if value is not None:
                number = float(value)

                if 0 <= number <= 1:
                    return round(number * 100, 2)

                if 1 < number <= 100:
                    return round(number, 2)

        except (TypeError, ValueError):
            continue

    return None


# =========================================================
# EXISTING TEXT ANALYSIS
# =========================================================

KEYWORD_WEIGHTS = {
    "overwhelmed": 3,
    "anxious": 3,
    "panic": 3,
    "lonely": 2,
    "burnout": 3,
    "burned": 2,
    "hopeless": 3,
    "sad": 2,
    "tired": 1,
    "stressed": 2,
    "confused": 1,
    "calm": -1,
    "better": -1,
    "happy": -2,
    "motivated": -2,
    "focused": -1,
}


def text_signal(text: str) -> int:
    score = 0
    lowered = text.lower()

    for word, weight in KEYWORD_WEIGHTS.items():
        if word in lowered:
            score += weight

    if score <= 0:
        return 0

    if score <= 2:
        return 1

    if score <= 5:
        return 2

    return 3


def predict_risk(
    mood: int,
    stress: int,
    sleep: float,
    energy: int,
    social: int,
    focus: int,
    journal: str,
) -> tuple[str, str, float]:

    signal = text_signal(journal or "")

    features = np.array([[
        mood,
        stress,
        sleep,
        energy,
        social,
        focus,
        signal,
    ]])

    scaled = ML_BUNDLE["scaler"].transform(features)

    probabilities = ML_BUNDLE["model"].predict_proba(scaled)[0]

    label_idx = int(np.argmax(probabilities))

    label, style = RISK_LABELS[label_idx]

    return label, style, float(np.max(probabilities))


# =========================================================
# USER AUTHENTICATION
# =========================================================

def current_user():
    user_id = session.get("user_id")

    if not user_id:
        return None

    return get_db().users.find_one({"_id": user_id})


def login_required():
    if not current_user():
        flash("Please login first.", "warning")
        return redirect(url_for("login"))

    return None


def admin_login_required():
    if not session.get("admin_logged_in"):
        return redirect(url_for("admin_login"))
    return None


# =========================================================
# RECOMMENDATIONS AND RECOVERY PLAN
# =========================================================

def generate_recommendation(
    label: str,
    weather_hint: str | None = None,
) -> str:

    base = random.choice(ACTIVITY_LIBRARY[label])

    if weather_hint:
        return f"{base} {weather_hint}"

    return base


def build_recovery_plan(
    label: str,
    mood: int | None = None,
    stress: int | None = None,
    sleep: float | None = None,
) -> dict[str, str]:

    if label == "Low":
        return {
            "morning": "Start with water, sunlight, and a calm 10-minute setup for the day.",
            "afternoon": "Maintain momentum with one focused work block and one short movement break.",
            "evening": "Keep your mind light with music, stretching, or a short walk.",
            "night": "Protect your sleep routine and avoid unnecessary late-night screen time.",
        }

    elif label == "Moderate":
        return {
            "morning": "Begin slowly. Use deep breathing for 3–5 minutes and avoid rushing into tasks.",
            "afternoon": "Reduce overload by handling one task at a time and taking a hydration break.",
            "evening": "Talk to a friend, mentor, or sibling if your stress still feels heavy.",
            "night": "Aim for early rest and avoid doom-scrolling or self-pressure.",
        }

    return {
        "morning": "Keep the morning low-pressure. Eat something light, hydrate, and avoid panic scheduling.",
        "afternoon": "Pause non-urgent work. Reach out to someone trusted and do not isolate yourself.",
        "evening": "Use a support action now: talk to a friend, counselor, senior, or family member.",
        "night": "Prioritize safety, rest, and a calm space. Reduce stimulation and avoid being alone if distressed.",
    }


# =========================================================
# CHATBOT
# =========================================================

def chatbot_reply(message: str) -> dict[str, str]:
    text = (message or "").lower().strip()

    if any(word in text for word in [
        "stress", "stressed", "pressure", "overwhelmed"
    ]):
        return {
            "title": "Stress Support",
            "reply": "It sounds like you are under pressure right now. Try slowing things down, taking one task at a time, drinking water, and stepping away for a short breathing break.",
            "tip": "Try a 4-4-6 breathing cycle for 2 minutes.",
            "cta": "If this keeps building, visit the SOS page or talk to someone you trust.",
        }

    if any(word in text for word in [
        "anxious", "anxiety", "panic", "worried"
    ]):
        return {
            "title": "Anxiety Support",
            "reply": "I am sorry that you are feeling anxious. Try a slow breathing cycle: inhale for 4 seconds, hold for 4, exhale for 6. Repeat gently a few times.",
            "tip": "Name 5 things you can see, 4 you can feel, 3 you can hear.",
            "cta": "Grounding helps bring your mind back into the present.",
        }

    if any(word in text for word in [
        "sad", "low", "hopeless", "lonely"
    ]):
        return {
            "title": "Low Mood Support",
            "reply": "I am sorry you are feeling this way. Please do not stay alone with heavy thoughts for too long. Reaching out to one trusted person can help more than it may feel right now.",
            "tip": "Send one simple message to a trusted person: 'Can we talk for a few minutes?'",
            "cta": "If your feelings become intense, open the SOS page immediately.",
        }

    if any(word in text for word in [
        "focus", "study", "concentrate", "exam"
    ]):
        return {
            "title": "Focus Recovery",
            "reply": "For focus, try a 25-minute study block followed by a 5-minute reset. Remove one distraction and start with the easiest task first.",
            "tip": "Keep only one tab or one book open during the next study block.",
            "cta": "Small focused sessions are better than forcing long distracted hours.",
        }

    if any(word in text for word in [
        "sleep", "tired", "fatigue"
    ]):
        return {
            "title": "Sleep Recovery",
            "reply": "Your body may be asking for recovery. Try reducing caffeine late in the day, dimming screens at night, and giving yourself a proper sleep window.",
            "tip": "Keep your phone away from the bed for tonight.",
            "cta": "One good night of sleep can improve mood, energy, and focus.",
        }

    if any(word in text for word in [
        "help", "support", "counselor"
    ]):
        return {
            "title": "Support Guidance",
            "reply": "You deserve support. If things feel too heavy, please talk to a counselor, teacher, parent, friend, or someone you trust today.",
            "tip": "Asking for help is a strength, not a weakness.",
            "cta": "Use the SOS page if you want immediate support steps.",
        }

    return {
        "title": "General Wellness Support",
        "reply": "Thank you for sharing that. Try a gentle reset: pause, breathe slowly, drink water, and focus only on the next small step.",
        "tip": "Do one small helpful thing for yourself in the next 10 minutes.",
        "cta": "You do not need to solve everything at once.",
    }


# =========================================================
# HOME
# =========================================================

@app.route("/")
def home():
    user = current_user()

    stats = {
        "model_accuracy": round(
            ML_BUNDLE.get("accuracy", 0) * 100,
            2,
        ),
        "support_mode": "Private & Guided",
        "care_flow": "Daily Check-In",
        "wellness_mode": "Student Wellness",
    }

    return render_template(
        "index.html",
        user=user,
        stats=stats,
    )


# =========================================================
# REGISTER
# =========================================================

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        full_name = request.form.get("full_name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        institution = request.form.get("institution", "").strip()
        course = request.form.get("course", "").strip()

        if not full_name or not email or not password:
            flash("Name, email, and password are required.", "danger")
            return redirect(url_for("register"))

        try:
            get_db().users.insert_one({
                "_id": new_id(),
                "full_name": full_name,
                "email": email,
                "password_hash": generate_password_hash(password),
                "institution": institution,
                "course": course,
                "created_at": now_iso(),
            })

            flash("Registration complete. Please log in.", "success")
            return redirect(url_for("login"))

        except DuplicateKeyError:
            flash("This email already exists.", "warning")
            return redirect(url_for("register"))

    return render_template("register.html")


# =========================================================
# LOGIN
# =========================================================

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        user = get_db().users.find_one({"email": email})

        if user and check_password_hash(
            user["password_hash"],
            password,
        ):
            session["user_id"] = user["_id"]

            flash("Welcome back.", "success")
            return redirect(url_for("dashboard"))

        flash("Invalid email or password.", "danger")

    return render_template("login.html")


# =========================================================
# LOGOUT
# =========================================================

@app.route("/logout")
def logout():
    session.pop("user_id", None)

    flash("You have been logged out.", "info")

    return redirect(url_for("home"))


# =========================================================
# DASHBOARD
# =========================================================

@app.route("/dashboard")
def dashboard():
    auth_redirect = login_required()

    if auth_redirect:
        return auth_redirect

    user = current_user()
    entries = get_mood_entries(user["_id"], limit=10)
    all_entries = get_mood_entries(user["_id"], ascending=True)

    insight = None
    latest_plan = None
    latest_label = None

    if entries:
        latest = entries[0]

        latest_label = latest["risk_label"]

        insight = generate_recommendation(
            latest["risk_label"]
        )

        latest_plan = build_recovery_plan(
            latest["risk_label"],
            latest["mood_score"],
            latest["stress_score"],
            latest["sleep_hours"],
        )

    summary = {
        "entries": len(all_entries),
        "avg_mood": round(
            sum(row["mood_score"] for row in all_entries)
            / len(all_entries),
            1,
        ) if all_entries else 0,
        "high_risk_days": sum(
            1 for row in all_entries
            if row["risk_label"] == "High"
        ),
        "streak": min(len(all_entries), 14),
    }

    return render_template(
        "dashboard.html",
        user=user,
        entries=entries,
        all_entries=all_entries,
        summary=summary,
        insight=insight,
        latest_plan=latest_plan,
        latest_label=latest_label,
    )


# =========================================================
# EXISTING DAILY ASSESSMENT
# =========================================================

@app.route("/assessment", methods=["GET", "POST"])
def assessment():
    auth_redirect = login_required()

    if auth_redirect:
        return auth_redirect

    if request.method == "POST":
        try:
            mood = int(request.form["mood_score"])
            stress = int(request.form["stress_score"])
            sleep = float(request.form["sleep_hours"])
            energy = int(request.form["energy_score"])
            social = int(request.form["social_score"])
            focus = int(request.form["focus_score"])

            journal = request.form.get(
                "journal_text",
                "",
            ).strip()

            if not all(1 <= value <= 10 for value in [
                mood, stress, energy, social, focus
            ]):
                raise ValueError(
                    "Mood, stress, energy, social, and focus "
                    "scores must be between 1 and 10."
                )

            if not 0 <= sleep <= 24:
                raise ValueError(
                    "Sleep hours must be between 0 and 24."
                )

        except (ValueError, KeyError):
            flash("Please enter valid assessment values.", "danger")
            return redirect(url_for("assessment"))

        label, style, probability = predict_risk(
            mood,
            stress,
            sleep,
            energy,
            social,
            focus,
            journal,
        )

        get_db().mood_entries.insert_one({
            "_id": new_id(),
            "user_id": session["user_id"],
            "mood_score": mood,
            "stress_score": stress,
            "sleep_hours": sleep,
            "energy_score": energy,
            "social_score": social,
            "focus_score": focus,
            "journal_text": journal,
            "risk_label": label,
            "risk_style": style,
            "risk_probability": probability,
            "created_at": now_iso(),
        })

        flash(
            f"Assessment complete. Current wellbeing status: {label} risk.",
            "success",
        )

        return redirect(url_for("dashboard"))

    return render_template("assessment.html")


# =========================================================
# NEW DATASET-BASED STRESS ASSESSMENT
# =========================================================

@app.route("/dataset-assessment", methods=["GET", "POST"])
def dataset_assessment():
    auth_redirect = login_required()

    if auth_redirect:
        return auth_redirect

    user_id = session["user_id"]

    history = get_dataset_history(user_id)

    model_accuracy = get_dataset_model_accuracy()

    model_name = DATASET_METADATA.get(
        "best_model",
        "Dataset-based Logistic Regression",
    )

    if DATASET_MODEL is None:
        flash(
            "The dataset model is not available. "
            "Check models/stress_model.joblib and restart the application.",
            "warning",
        )

        return render_template(
            "dataset_assessment.html",
            prediction=None,
            result=None,
            inputs={},
            form_data={},
            history=history,
            model_accuracy=model_accuracy,
            model_name=model_name,
            metadata=DATASET_METADATA,
        )

    if request.method == "GET":
        return render_template(
            "dataset_assessment.html",
            prediction=None,
            result=None,
            inputs={},
            history=history,
            model_accuracy=model_accuracy,
            model_name=model_name,
            metadata=DATASET_METADATA,
        )

    inputs = {}

    # These are broad validation limits, not clinical cutoffs.
    numeric_limits = {
        "Age": (16, 100),
        "Study_Hours": (0, 24),
        "Class_Attendance": (0, 100),
        "Exam_Frequency": (0, 100),
        "Assignment_Load": (0, 100),
        "Sleep_Hours": (0, 24),
        "Social_Media_Use": (0, 24),
        "Screen_Time": (0, 24),
        "Peer_Pressure": (0, 10),
        "Family_Support": (0, 10),
        "Anxiety_Level": (0, 10),
    }

    try:
        # Collect and validate numeric inputs.
        for feature in NUMERIC_DATASET_FEATURES:
            raw_value = request.form.get(feature)

            if raw_value is None:
                raw_value = request.form.get(
                    feature.lower()
                )

            if raw_value is None or raw_value.strip() == "":
                raise ValueError(
                    f"Please provide {feature.replace('_', ' ')}."
                )

            value = float(raw_value)

            if not np.isfinite(value):
                raise ValueError(
                    f"{feature.replace('_', ' ')} must be a valid number."
                )

            minimum, maximum = numeric_limits[feature]

            if not minimum <= value <= maximum:
                raise ValueError(
                    f"{feature.replace('_', ' ')} must be between "
                    f"{minimum} and {maximum}."
                )

            inputs[feature] = value

        # Collect categorical inputs.
        # Keep the values used by the form/dataset; do not invent
        # categories or convert them to numeric codes here.
        for feature in CATEGORICAL_DATASET_FEATURES:
            value = request.form.get(feature)

            if value is None:
                value = request.form.get(
                    feature.lower()
                )

            if value is None or value.strip() == "":
                raise ValueError(
                    f"Please select {feature.replace('_', ' ')}."
                )

            inputs[feature] = value.strip()

        # Preserve the feature order used during model training.
        input_data = pd.DataFrame(
            [{feature: inputs[feature] for feature in DATASET_FEATURES}],
            columns=DATASET_FEATURES,
        )

        # The saved pipeline handles preprocessing internally.
        predicted_label = DATASET_MODEL.predict(input_data)[0]
        predicted_label = str(predicted_label).strip()

        # Normalize common label formats for display.
        normalized_label = predicted_label.lower()

        label_map = {
            "low": "Low",
            "medium": "Medium",
            "moderate": "Medium",
            "high": "High",
        }

        display_label = label_map.get(
            normalized_label,
            predicted_label,
        )

        probability = None

        if hasattr(DATASET_MODEL, "predict_proba"):
            try:
                probabilities = DATASET_MODEL.predict_proba(
                    input_data
                )[0]

                probability = float(np.max(probabilities))

            except (ValueError, TypeError, AttributeError):
                probability = None

        result = {
            "level": display_label,
            "label": display_label,
            "probability": (
                round(probability * 100, 2)
                if probability is not None
                else None
            ),
            "message": {
                "Low": (
                    "The model classified your responses as Low stress. "
                    "Continue maintaining healthy routines and sufficient rest."
                ),
                "Medium": (
                    "The model classified your responses as Medium stress. "
                    "Consider balancing your workload, sleep, and support."
                ),
                "High": (
                    "The model classified your responses as High stress. "
                    "Consider talking to someone you trust or a qualified "
                    "mental health professional if you are struggling."
                ),
            }.get(
                display_label,
                "The model completed the assessment. "
                "Please review the predicted category.",
            ),
        }

        get_db().dataset_assessments.insert_one({
            "_id": new_id(),
            "user_id": user_id,
            "input_data": inputs,
            "predicted_label": display_label,
            "predicted_probability": probability,
            "created_at": now_iso(),
        })

        history = get_dataset_history(user_id)

        return render_template(
            "dataset_assessment.html",
            prediction=result,
            result=result,
            inputs=inputs,
            history=history,
            model_accuracy=model_accuracy,
            model_name=model_name,
            metadata=DATASET_METADATA,
        )

    except (ValueError, TypeError) as error:
        flash(str(error), "danger")

        return render_template(
            "dataset_assessment.html",
            prediction=None,
            result=None,
            inputs=inputs,
            history=history,
            model_accuracy=model_accuracy,
            model_name=model_name,
            metadata=DATASET_METADATA,
        )

    except Exception:
        app.logger.exception("Dataset assessment failed.")

        flash(
            "The dataset assessment failed. Verify that the form field "
            "names and values match the dataset model.",
            "danger",
        )

        return render_template(
            "dataset_assessment.html",
            prediction=None,
            result=None,
            inputs=inputs,
            history=history,
            model_accuracy=model_accuracy,
            model_name=model_name,
            metadata=DATASET_METADATA,
        )


# =========================================================
# RESOURCES
# =========================================================

@app.route("/resources")
def resources():
    auth_redirect = login_required()

    if auth_redirect:
        return auth_redirect

    resources_list = [
        {
            "title": "Calm Reset",
            "type": "Breathing",
            "desc": "A short guided breathing routine for moments of pressure, confusion, or overload.",
        },
        {
            "title": "Focus Recovery",
            "type": "Study Support",
            "desc": "Simple recovery steps to regain attention, energy, and academic stability.",
        },
        {
            "title": "Peer Support",
            "type": "Connection",
            "desc": "Gentle reminder to reach out to a trusted friend, mentor, sibling, or classmate.",
        },
        {
            "title": "Immediate Support Plan",
            "type": "Safety",
            "desc": "Suggested actions for high-stress moments when you need urgent emotional support.",
        },
    ]

    return render_template(
        "resources.html",
        resources=resources_list,
    )


# =========================================================
# ABOUT
# =========================================================

@app.route("/about")
def about():
    return render_template(
        "about.html",
        accuracy=round(
            ML_BUNDLE.get("accuracy", 0) * 100,
            2,
        ),
    )


# =========================================================
# CHATBOT
# =========================================================

@app.route("/chatbot", methods=["GET", "POST"])
def chatbot():
    auth_redirect = login_required()

    if auth_redirect:
        return auth_redirect

    result = None
    user_message = ""

    if request.method == "POST":
        user_message = request.form.get(
            "message",
            "",
        ).strip()

        if user_message:
            result = chatbot_reply(user_message)

    return render_template(
        "chatbot.html",
        result=result,
        user_message=user_message,
    )


# =========================================================
# SOS AND EMERGENCY CONTACTS
# =========================================================

@app.route("/sos", methods=["GET", "POST"])
def sos():
    auth_redirect = login_required()

    if auth_redirect:
        return auth_redirect

    user_id = session["user_id"]
    db = get_db()

    latest = get_latest_mood_entry(user_id)

    latest_label = latest["risk_label"] if latest else "Unknown"

    if request.method == "POST":
        action = request.form.get("action")

        if action == "save_contact":
            contact_name = request.form.get(
                "contact_name", ""
            ).strip()

            relation = request.form.get(
                "relation", ""
            ).strip()

            contact_phone = request.form.get(
                "contact_phone", ""
            ).strip()

            contact_email = request.form.get(
                "contact_email", ""
            ).strip()

            if not contact_name or not contact_phone:
                flash(
                    "Contact name and phone are required.",
                    "danger",
                )

                return redirect(url_for("sos"))

            now = now_iso()

            db.emergency_contacts.update_one(
                {"user_id": user_id},
                {
                    "$set": {
                        "contact_name": contact_name,
                        "relation": relation,
                        "contact_phone": contact_phone,
                        "contact_email": contact_email,
                        "updated_at": now,
                    },
                    "$setOnInsert": {
                        "_id": new_id(),
                        "user_id": user_id,
                        "created_at": now,
                    },
                },
                upsert=True,
            )

            flash(
                "Emergency contact saved successfully.",
                "success",
            )

            return redirect(url_for("sos"))

        if action == "send_alert":
            contact = db.emergency_contacts.find_one({"user_id": user_id})

            if not contact:
                flash(
                    "Please save an emergency contact first.",
                    "warning",
                )

                return redirect(url_for("sos"))

            if not contact["contact_email"]:
                flash(
                    "Emergency contact email is missing.",
                    "danger",
                )

                return redirect(url_for("sos"))

            if not EMAIL_USER or not EMAIL_PASS:
                flash(
                    "Email is not configured. Set the "
                    "NEUROSHIELD_EMAIL_USER and "
                    "NEUROSHIELD_EMAIL_PASS environment variables.",
                    "danger",
                )

                return redirect(url_for("sos"))

            user = current_user()

            alert_message = f"""
EMERGENCY ALERT - NEUROSHIELD HUB

User: {user['full_name']}
Risk Level: {latest_label}

This user may need immediate support.
Please contact them as soon as possible.

- NeuroShield Hub
""".strip()

            status = "FAILED"

            try:
                yag = yagmail.SMTP(
                    EMAIL_USER,
                    EMAIL_PASS,
                )

                yag.send(
                    to=contact["contact_email"],
                    subject="Emergency Alert - NeuroShield Hub",
                    contents=alert_message,
                    headers={
                        "From": f"{FROM_NAME} <{EMAIL_USER}>"
                    },
                )

                status = "EMAIL_SENT"

                flash(
                    "Emergency alert email sent successfully.",
                    "success",
                )

            except Exception:
                app.logger.exception("Emergency email sending failed.")

                flash(
                    "Email sending failed. Check your Gmail configuration.",
                    "danger",
                )

            db.alert_history.insert_one({
                "_id": new_id(),
                "user_id": user_id,
                "contact_name": contact["contact_name"],
                "contact_phone": contact["contact_phone"],
                "contact_email": contact["contact_email"],
                "alert_message": alert_message,
                "status": status,
                "created_at": now_iso(),
            })

            return redirect(url_for("sos"))

    contact = db.emergency_contacts.find_one({"user_id": user_id})

    alerts = list(
        db.alert_history.find({"user_id": user_id})
        .sort("created_at", DESCENDING)
        .limit(5)
    )

    return render_template(
        "sos.html",
        latest_label=latest_label,
        contact=contact,
        alerts=alerts,
    )
@app.route("/admin-sos", methods=["GET", "POST"])
def admin_sos():
    auth_redirect = admin_login_required()

    if auth_redirect:
        return auth_redirect

    db = get_db()

    # Separate SOS identity for the admin
    admin_email = session.get("admin_email", "admin")
    admin_id = f"admin:{admin_email}"

    latest_label = "Admin initiated"

    if request.method == "POST":
        action = request.form.get("action", "").strip()

        # ================= SAVE EMERGENCY CONTACT =================
        if action == "save_contact":
            contact_name = request.form.get("contact_name", "").strip()
            relation = request.form.get("relation", "").strip()
            contact_phone = request.form.get("contact_phone", "").strip()
            contact_email = request.form.get("contact_email", "").strip()

            if not contact_name or not contact_phone:
                flash("Contact name and phone are required.", "danger")
                return redirect(url_for("admin_sos"))

            now = now_iso()

            db.emergency_contacts.update_one(
                {"user_id": admin_id},
                {
                    "$set": {
                        "contact_name": contact_name,
                        "relation": relation,
                        "contact_phone": contact_phone,
                        "contact_email": contact_email,
                        "account_type": "admin",
                        "updated_at": now,
                    },
                    "$setOnInsert": {
                        "_id": new_id(),
                        "user_id": admin_id,
                        "created_at": now,
                    },
                },
                upsert=True,
            )

            flash("Emergency contact saved successfully.", "success")
            return redirect(url_for("admin_sos"))

        # ================= SEND EMERGENCY ALERT =================
        if action == "send_alert":
            contact = db.emergency_contacts.find_one(
                {"user_id": admin_id}
            )

            if not contact:
                flash("Please save an emergency contact first.", "warning")
                return redirect(url_for("admin_sos"))

            if not contact.get("contact_email"):
                flash("Emergency contact email is missing.", "danger")
                return redirect(url_for("admin_sos"))

            if not EMAIL_USER or not EMAIL_PASS:
                flash(
                    "Email is not configured. Set the "
                    "NEUROSHIELD_EMAIL_USER and "
                    "NEUROSHIELD_EMAIL_PASS environment variables.",
                    "danger",
                )
                return redirect(url_for("admin_sos"))

            alert_message = f"""
EMERGENCY ALERT - NEUROSHIELD HUB

Admin: {admin_email}

The administrator has initiated an emergency alert.

Please contact them as soon as possible.

- NeuroShield Hub
""".strip()

            status = "FAILED"

            try:
                yag = yagmail.SMTP(EMAIL_USER, EMAIL_PASS)

                yag.send(
                    to=contact["contact_email"],
                    subject="Emergency Alert - NeuroShield Hub",
                    contents=alert_message,
                    headers={
                        "From": f"{FROM_NAME} <{EMAIL_USER}>"
                    },
                )

                status = "EMAIL_SENT"

                flash(
                    "Emergency alert email sent successfully.",
                    "success",
                )

            except Exception:
                app.logger.exception(
                    "Admin emergency email sending failed."
                )

                flash(
                    "Email sending failed. Check your Gmail configuration.",
                    "danger",
                )

            db.alert_history.insert_one({
                "_id": new_id(),
                "user_id": admin_id,
                "account_type": "admin",
                "admin_email": admin_email,
                "contact_name": contact["contact_name"],
                "contact_phone": contact["contact_phone"],
                "contact_email": contact["contact_email"],
                "alert_message": alert_message,
                "status": status,
                "created_at": now_iso(),
            })

            return redirect(url_for("admin_sos"))

    # ================= LOAD CONTACT AND ALERT HISTORY =================
    contact = db.emergency_contacts.find_one(
        {"user_id": admin_id}
    )

    alerts = list(
        db.alert_history.find({"user_id": admin_id})
        .sort("created_at", DESCENDING)
        .limit(5)
    )

    return render_template(
        "sos.html",
        latest_label=latest_label,
        contact=contact,
        alerts=alerts,
    )

# =========================================================
# SEPARATE ADMIN LOGIN AND ADMIN DASHBOARD
# =========================================================

@app.route("/admin-login", methods=["GET", "POST"])
def admin_login():
    if session.get("admin_logged_in"):
        return redirect(url_for("admin_dashboard"))

    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        if not ADMIN_EMAIL or not ADMIN_PASSWORD:
            flash("Admin credentials are not configured in .env.", "danger")
            return redirect(url_for("admin_login"))

        # Use constant-time comparisons for credential checks.
        import hmac
        email_ok = hmac.compare_digest(email, ADMIN_EMAIL)
        password_ok = hmac.compare_digest(password, ADMIN_PASSWORD)

        if email_ok and password_ok:
            session["admin_logged_in"] = True
            session["admin_email"] = ADMIN_EMAIL
            flash("Admin login successful.", "success")
            return redirect(url_for("admin_dashboard"))

        flash("Invalid admin email or password.", "danger")

    return render_template("admin_login.html")


@app.route("/admin-logout")
def admin_logout():
    session.pop("admin_logged_in", None)
    session.pop("admin_email", None)
    flash("Admin logged out successfully.", "info")
    return redirect(url_for("admin_login"))

@app.route("/admin-alert/<alert_id>", methods=["POST"])
def admin_update_alert(alert_id):
    auth_redirect = admin_login_required()
    if auth_redirect:
        return auth_redirect

    db = get_db()
    action = request.form.get("action", "").strip()

    allowed_actions = {
        "acknowledge": "Acknowledged",
        "resolve": "Resolved",
    }

    if action not in allowed_actions:
        flash("Invalid SOS alert action.", "danger")
        return redirect(url_for("admin_dashboard"))

    result = db.alert_history.update_one(
        {"_id": alert_id},
        {
            "$set": {
                "admin_status": allowed_actions[action],
                "admin_updated_at": now_iso(),
                "admin_updated_by": session.get("admin_email", "Admin"),
            }
        },
    )

    if result.matched_count:
        flash(
            f"SOS alert marked as {allowed_actions[action]}.",
            "success",
        )
    else:
        flash("SOS alert not found.", "warning")

    return redirect(url_for("admin_dashboard"))
@app.route("/admin-dashboard")
def admin_dashboard():
    auth_redirect = admin_login_required()
    if auth_redirect:
        return auth_redirect

    db = get_db()

    total_users = db.users.count_documents({})
    total_entries = db.mood_entries.count_documents({})
    high_risk = db.mood_entries.count_documents({"risk_label": "High"})
    moderate_risk = db.mood_entries.count_documents({"risk_label": "Moderate"})
    low_risk = db.mood_entries.count_documents({"risk_label": "Low"})

    # Daily mood check-in volume (the chart's date labels are chronological).
    recent_docs = list(
        db.mood_entries.find({}, {"created_at": 1}).sort("created_at", ASCENDING)
    )
    daily_counts = {}
    for row in recent_docs:
        day = str(row.get("created_at", ""))[:10]
        if day:
            daily_counts[day] = daily_counts.get(day, 0) + 1

    trend_labels = sorted(daily_counts.keys())
    trend_values = [daily_counts[day] for day in trend_labels]

    # Student records use string IDs in both users and assessment collections.
    students = list(db.users.find({}, {
        "full_name": 1, "name": 1, "email": 1, "institution": 1, "course": 1
    }))
    student_performance = []

    for user in students:
        user_id = user.get("_id")
        mood_records = list(
            db.mood_entries.find({"user_id": user_id})
            .sort("created_at", DESCENDING)
        )
        ai_records = list(
            db.dataset_assessments.find({"user_id": user_id})
            .sort("created_at", DESCENDING)
        )

        latest_mood = mood_records[0] if mood_records else None
        latest_ai = ai_records[0] if ai_records else None

        student_performance.append({
            "name": user.get("full_name") or user.get("name") or "N/A",
            "email": user.get("email", "N/A"),
            "institution": user.get("institution", "N/A"),
            "course": user.get("course", ""),
            "total_checkins": len(mood_records),
            "total_assessments": len(ai_records),
            "latest_mood_risk": (latest_mood.get("risk_label", "N/A")
                                  if latest_mood else "N/A"),
            "latest_ai_result": (latest_ai.get("predicted_label", "N/A")
                                 if latest_ai else "N/A"),
        })

    # Alphabetical ordering makes the table easier to scan.
    student_performance.sort(key=lambda item: str(item["name"]).lower())

    # SOS alert monitoring for the administrator
    alert_records = list(
        db.alert_history.find().sort("created_at", DESCENDING).limit(100)
    )

    user_lookup = {
        user["_id"]: user
        for user in students
    }

    admin_alerts = []

    for alert in alert_records:
        student = user_lookup.get(alert.get("user_id"), {})

        admin_alerts.append({
            "id": alert.get("_id", ""),
            "student_name": (
                student.get("full_name")
                or student.get("name")
                or "Unknown Student"
            ),
            "student_email": student.get("email", "N/A"),
            "contact_name": alert.get("contact_name", "N/A"),
            "contact_phone": alert.get("contact_phone", "N/A"),
            "contact_email": alert.get("contact_email", "N/A"),
            "message": alert.get("alert_message", ""),
            "email_status": alert.get("status", "UNKNOWN"),
            "admin_status": alert.get("admin_status", "Pending"),
            "created_at": alert.get("created_at", ""),
            "updated_at": alert.get("admin_updated_at", ""),
        })

    return render_template(
        "admin_dashboard.html",
        total_users=total_users,
        total_entries=total_entries,
        high_risk=high_risk,
        moderate_risk=moderate_risk,
        low_risk=low_risk,
        trend_labels=trend_labels,
        trend_values=trend_values,
        student_performance=student_performance,
        admin_alerts=admin_alerts,
    )


# =========================================================
# CALENDAR
# =========================================================

@app.route("/calendar")
def calendar_view():
    auth_redirect = login_required()

    if auth_redirect:
        return auth_redirect

    rows = get_calendar_entries(session["user_id"])

    return render_template(
        "calendar.html",
        rows=rows,
    )


# =========================================================
# QUOTE API
# =========================================================

@app.route("/api/quote")
def api_quote():
    quotes = [
        "You do not need to solve everything today.",
        "Rest is part of progress.",
        "Small recovery steps still count.",
        "A calm mind supports better decisions.",
        "Your pace can be slow and still meaningful.",
    ]

    return jsonify({
        "quote": random.choice(quotes)
    })


# =========================================================
# CHART DATA API
# =========================================================

@app.route("/api/chart-data")
def api_chart_data():
    auth_redirect = login_required()

    if auth_redirect:
        return jsonify({
            "error": "Unauthorized"
        }), 401

    entries = get_mood_entries(
        session["user_id"],
        ascending=True,
    )

    return jsonify({
        "labels": [str(row.get("created_at", ""))[:10] for row in entries],
        "mood": [row["mood_score"] for row in entries],
        "stress": [row["stress_score"] for row in entries],
        "energy": [row["energy_score"] for row in entries],
    })


# =========================================================
# WEATHER API
# =========================================================

@app.route("/api/weather")
def api_weather():
    city = request.args.get(
        "city",
        "Greater Noida",
    ).strip()

    if not city:
        city = "Greater Noida"

    try:
        geo_res = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={
                "name": city,
                "count": 1,
            },
            timeout=8,
        ).json()

        if not geo_res.get("results"):
            return jsonify({"ok": False})

        location = geo_res["results"][0]

        lat = location["latitude"]
        lon = location["longitude"]

        weather_res = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current_weather": True,
            },
            timeout=8,
        ).json()

        current = weather_res.get("current_weather")

        if not current:
            return jsonify({"ok": False})

        return jsonify({
            "ok": True,
            "city": location["name"],
            "country": location.get("country", ""),
            "temperature": current["temperature"],
            "wind": current["windspeed"],
        })

    except Exception:
        app.logger.exception("Weather API request failed.")
        return jsonify({"ok": False})


# =========================================================
# GLOBAL TEMPLATE VARIABLES
# =========================================================

@app.context_processor
def inject_globals():
    return {
        "logged_user": current_user(),
        "current_year": datetime.now().year,
        "form_data": (
            request.form
            if request.endpoint == "dataset_assessment"
            and request.method == "POST"
            else {}
        ),
    }


# =========================================================
# APPLICATION STARTUP
# =========================================================

def startup() -> None:
    init_db()
    train_model()
    app.logger.info(
        "Daily wellbeing model trained; validation accuracy: %.2f%%",
        ML_BUNDLE["accuracy"] * 100,
    )
    load_dataset_model()
    if DATASET_MODEL is not None:
        app.logger.info("Saved university stress model is ready for predictions.")


startup()


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5001,
        debug=True,
        use_reloader=False
    )