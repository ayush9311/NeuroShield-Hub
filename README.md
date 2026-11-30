# NeuroShield Hub 🧠

**A Student Wellness & Mental Health Support Platform**

NeuroShield Hub is a web-based student wellness platform designed to support emotional well-being through mood tracking, stress assessment, personalized insights, interactive dashboards, and emergency support features. It combines Flask, MongoDB, and machine learning to provide a centralized platform for monitoring and understanding student wellness.

---

## ✨ Features

- **User Authentication:** Secure student registration and login.
- **Daily Wellness Check-ins:** Record mood and wellness indicators for ongoing self-monitoring.
- **Machine Learning Insights:** Analyze wellness inputs and provide risk-related insights using a machine learning model.
- **Stress Assessment:** Assess stress-related factors through a dataset-based assessment system.
- **Interactive Dashboard:** Visualize wellness history, assessment results, trends, and insights.
- **Calendar & History:** Review and track previous wellness entries.
- **AI Support Chatbot:** Interactive chatbot interface for supportive conversations.
- **Wellness Resources:** Access supportive resources and helpful information.
- **Emergency SOS System:** Send emergency alerts through configured emergency contacts.
- **Admin Dashboard:** Monitor platform activity, student assessments, and alert records.
- **Admin SOS Management:** Dedicated admin SOS interface and alert monitoring, including alert acknowledgment and resolution tracking.

---

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Backend | Python, Flask |
| Database | MongoDB, PyMongo |
| Frontend | HTML5, CSS3, JavaScript |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Model Storage | Joblib |
| Charts | Chart.js |
| Email Alerts | yagmail |
| Configuration | python-dotenv |
| APIs | External APIs for integrated information and supportive content |

---

## 📂 Project Structure

```text
NeuroShield-Hub/
│
├── app.py
├── train_model.py
├── migrate_sqlite_to_mongodb.py
├── requirements.txt
├── run.sh
├── .env.example
├── README.md
│
├── data/
│   └── university_student_stress_dataset.csv
│
├── models/
│   ├── model_metadata.json
│   └── stress_model.joblib
│
├── static/
│   ├── css/
│   │   └── style.css
│   ├── js/
│   │   └── main.js
│   └── img/
│
└── templates/
    ├── about.html
    ├── admin_dashboard.html
    ├── admin_login.html
    ├── assessment.html
    ├── base.html
    ├── calendar.html
    ├── chatbot.html
    ├── dashboard.html
    ├── dataset_assessment.html
    ├── index.html
    ├── login.html
    ├── register.html
    ├── resources.html
    └── sos.html
```

---

## ⚙️ Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/ayush9311/NeuroShield-Hub.git
cd NeuroShield-Hub
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
```

Activate it:

**macOS/Linux:**

```bash
source .venv/bin/activate
```

**Windows:**

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure MongoDB

Ensure MongoDB is installed and running locally, or configure a MongoDB connection string.

Create a `.env` file in the project root based on `.env.example`.

Configure the following environment variables as applicable:

```env
MONGODB_URI=mongodb://localhost:27017/
MONGODB_DB_NAME=neuroshield_hub

NEUROSHIELD_ADMIN_EMAIL=your_admin_email
NEUROSHIELD_ADMIN_PASSWORD=your_admin_password

NEUROSHIELD_EMAIL_USER=your_email
NEUROSHIELD_EMAIL_PASS=your_email_app_password
NEUROSHIELD_FROM_NAME=NeuroShield Hub
```

> Never commit your `.env` file or expose credentials publicly.

### 5. Run the application

```bash
python app.py
```

Open your browser and navigate to:

```text
http://127.0.0.1:5001
```

---

## 🧠 Machine Learning

NeuroShield Hub integrates machine learning into its wellness assessment workflow to analyze student inputs and generate assessment-related insights.

- Machine learning-based analysis of wellness indicators.
- Dataset-based stress assessment.
- Model training and supporting model files.
- Assessment results integrated into the platform dashboard.

---

## 🗄️ Database

The project uses MongoDB for persistent data storage.

Database: `neuroshield_hub`

The application manages data such as:

- User accounts
- Wellness and mood assessment entries
- Dataset assessment records
- Emergency contacts
- SOS alert history

---

## 🚨 Emergency Support & Admin Monitoring

- Configurable emergency contacts.
- Email-based emergency alert functionality.
- SOS alert history tracking.
- Admin dashboard for monitoring alerts.
- Alert acknowledgment and resolution status tracking.
- Separate admin SOS interface.

---

## 🔮 Future Enhancements

- Enhanced personalized wellness recommendations.
- More advanced analytics and trend visualization.
- Expanded wellness assessment capabilities.
- Improved accessibility and responsive design.
- Additional privacy and security enhancements.

---

## ⚠️ Disclaimer

NeuroShield Hub is an educational and wellness-support project. It is not a substitute for professional medical advice, diagnosis, or treatment. Machine learning assessment outputs should not be interpreted as clinical diagnoses.

---

## 👨‍💻 Author

**Ayush Kumar Singh**

GitHub: [@ayush9311](https://github.com/ayush9311)

---

⭐ If you find this project interesting, feel free to explore the repository and share feedback.
