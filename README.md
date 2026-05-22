# ⚡ GridFault AI — Intelligent Fault Detection System

> **College Final Year Project** | Django · Scikit-learn · Chart.js · Bootstrap

A full-stack Django web application for detecting and classifying electrical faults in grid-connected renewable energy systems using Machine Learning.

---

## 📸 Pages Overview

| Page | URL | Description |
|------|-----|-------------|
| Login / Register | `/login/` | Auth with sessions |
| Dashboard | `/dashboard/` | KPIs, charts, model summary |
| Model Metrics | `/metrics/` | Accuracy, Precision, Recall, F1, Confusion Matrix |
| Model Comparison | `/comparison/` | Bar & line charts across all models |
| Visualizations | `/visualizations/` | Pie, bar, and line data charts |
| Fault Prediction | `/predict/` | Enter sensor values → get fault prediction |
| Train Models | `/train/` | Retrain Random Forest, Decision Tree, SVM |

---

## 🚀 Quick Start

### 1. Clone / Extract the project
```bash
cd renewable_fault_system
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac / Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. One-click setup (migrations + admin user + ML models)
```bash
python setup.py
```

### 5. Run the development server
```bash
python manage.py runserver
```

### 6. Open in browser
```
http://127.0.0.1:8000/
```
**Default login:** `admin` / `admin123`

---

## 📁 Project Structure

```
renewable_fault_system/
│
├── manage.py                       # Django entry point
├── setup.py                        # One-click setup script
├── requirements.txt
│
├── renewable_fault_system/         # Django project config
│   ├── settings.py
│   ├── urls.py
│   └── wsgi.py
│
├── faults/                         # Main Django app
│   ├── models.py                   # FaultRecord, ModelTrainingLog
│   ├── views.py                    # All page views
│   ├── urls.py                     # URL routing
│   ├── ml_utils.py                 # ML training, prediction, charts
│   └── templates/faults/           # HTML templates
│       ├── base.html               # Sidebar layout
│       ├── login.html
│       ├── register.html
│       ├── dashboard.html
│       ├── model_metrics.html
│       ├── model_comparison.html
│       ├── data_visualizations.html
│       ├── predict.html
│       └── train.html
│
├── dataset/
│   └── grid_connected_renewable_fault_detection_dataset.csv
│
└── trained_model/
    ├── fault_model.pkl             # Random Forest
    ├── dt_model.pkl                # Decision Tree
    ├── svm_model.pkl               # SVM
    ├── label_encoder.pkl           # LabelEncoder
    └── results.json                # Metrics cache
```

---

## 🤖 Machine Learning Details

### Dataset
- **File:** `grid_connected_renewable_fault_detection_dataset.csv`
- **Records:** 5,000
- **Features (9):** Voltage, Current, Frequency, Power Factor, THD, Temperature, Wind Speed, Solar Irradiance, Grid Stability Index
- **Target:** `Fault_Type` — 5 classes

| Fault Type | Count |
|-----------|-------|
| No Fault | 3,741 |
| Line-to-Line Fault | 1,177 |
| Overload Fault | 48 |
| Three-Phase Fault | 30 |
| Line-to-Ground Fault | 4 |

### Models & Expected Accuracy

| Model | Expected Accuracy |
|-------|------------------|
| Random Forest | ~99.7% |
| Decision Tree | ~100% (may overfit) |
| SVM | ~74–80% |

### Training Split
- 80% training / 20% testing
- Stratified split to preserve class ratios

---

## 📊 Features

- ✅ **Authentication** — Login, Register, Session management
- ✅ **Dashboard** — Live KPIs (fault count, accuracy, voltage, THD)
- ✅ **Model Metrics** — Per-model Accuracy, Precision, Recall, F1 with progress bars
- ✅ **Confusion Matrix** — Seaborn heatmap rendered via Matplotlib
- ✅ **Model Comparison** — Grouped bar chart + line chart + scatter plot
- ✅ **Data Visualizations** — Pie, bar, trend line, feature importance
- ✅ **Fault Prediction** — Enter 9 sensor values, get fault type + severity rating
- ✅ **Quick Presets** — Normal / Overload / Line Fault sample inputs
- ✅ **Recent Predictions** — Stored in SQLite, displayed in table
- ✅ **Retrain Button** — Trigger fresh training from the web interface

---

## 🛠 Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | Django 4.x / 5.x |
| ML | Scikit-learn (RF, DT, SVM) |
| Data | Pandas, NumPy |
| Charts | Matplotlib, Seaborn, Chart.js 4 |
| Database | SQLite (default) |
| Frontend | HTML5, CSS3 (custom dark theme) |

---

## 💡 Future Scope

- IoT sensor integration via Django REST Framework
- Email alerts on critical fault detection
- LSTM/CNN deep learning models
- Real-time WebSocket monitoring dashboard
- Docker deployment on Render / Railway

---

*Built for educational purposes — Final Year College Project 2025*
