# NeuroShield Hub — MongoDB Edition

NeuroShield Hub is a Flask-based student wellness intelligence platform with a premium dashboard, daily wellbeing check-ins, machine-learning stress assessment, SOS support, weather integration, charts, and admin analytics.

## Technology Stack

- **Backend:** Python + Flask
- **Database:** MongoDB / MongoDB Atlas
- **Machine Learning:** Scikit-learn
- **Frontend:** HTML, CSS, JavaScript, Jinja2
- **Charts:** Chart.js
- **External API:** Open-Meteo weather API
- **Email:** Yagmail/Gmail for optional SOS alerts

## Database upgrade

The application has been migrated from **SQLite to MongoDB**. There is no SQLite database connection in `app.py`.

MongoDB collections used by the application:

- `users`
- `mood_entries`
- `dataset_assessments`
- `emergency_contacts`
- `alert_history`

Indexes are created automatically when the application starts.

## MongoDB configuration

### Option 1 — Local MongoDB

Make sure MongoDB is running locally, then use:

```text
MONGODB_URI=mongodb://localhost:27017/
MONGODB_DB_NAME=neuroshield_hub
```

### Option 2 — MongoDB Atlas

Create a MongoDB Atlas cluster and copy its connection string. Set:

```text
MONGODB_URI=mongodb+srv://<username>:<password>@<cluster-url>/
MONGODB_DB_NAME=neuroshield_hub
```

Do not commit your real MongoDB password or `.env` file.

## Run in VS Code

### 1. Open the project

```bash
cd neuroshield_hub
```

### 2. Create and activate a virtual environment

Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

macOS/Linux:

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure MongoDB

Copy `.env.example` to `.env` and set your MongoDB URI. If you do not use a `.env` loader, export the variables in your terminal before running the application.

macOS/Linux:

```bash
export MONGODB_URI="mongodb://localhost:27017/"
export MONGODB_DB_NAME="neuroshield_hub"
```

Windows PowerShell:

```powershell
$env:MONGODB_URI="mongodb://localhost:27017/"
$env:MONGODB_DB_NAME="neuroshield_hub"
```

### 5. Run

```bash
python app.py
```

Open:

```text
http://127.0.0.1:5001
```

## Existing project features retained

- User registration and login
- Secure password hashing
- Daily wellbeing assessment
- ML-based Low / Moderate / High risk prediction
- University student stress dataset assessment
- Personal dashboard and trend charts
- Personalized recovery plan
- Wellness chatbot
- SOS and emergency contacts
- Optional emergency email alerts
- Calendar/history view
- Admin analytics
- Live weather widget
- Premium glassmorphism UI and all existing templates/assets

## Migration of an existing SQLite database

If your old project already contains `instance/neuroshield.db` and you need to preserve its users and assessment history, use:

```bash
python migrate_sqlite_to_mongodb.py
```

Set `SQLITE_PATH`, `MONGODB_URI`, and `MONGODB_DB_NAME` before running it. The migration script is separate from the application; the main application itself uses MongoDB only.

## ML model

The existing trained model remains under:

```text
models/stress_model.joblib
models/model_metadata.json
```

The dataset assessment page continues to use the saved pipeline.

## Important note

This project is for educational/showcase purposes and is not a clinical diagnosis system. High-risk results should be treated as a prompt to seek appropriate human support, not as a medical diagnosis.
