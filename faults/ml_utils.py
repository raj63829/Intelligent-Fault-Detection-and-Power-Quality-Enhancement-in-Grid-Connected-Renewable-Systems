"""
ml_utils.py — Machine Learning utilities for fault detection.

This module handles model training, evaluation, and prediction for the
Grid-Connected Renewable Fault Detection System.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import base64
from io import BytesIO

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(BASE_DIR, 'dataset', 'grid_connected_renewable_fault_detection_dataset.csv')
MODEL_DIR = os.path.join(BASE_DIR, 'trained_model')
RESULTS_PATH = os.path.join(MODEL_DIR, 'results.json')

FEATURE_COLS = [
    'Voltage_V', 'Current_A', 'Frequency_Hz', 'Power_Factor',
    'THD_Percentage', 'Temperature_C', 'Wind_Speed_mps',
    'Solar_Irradiance_Wm2', 'Grid_Stability_Index'
]

FEATURE_LABELS = {
    'Voltage_V': 'Voltage (V)',
    'Current_A': 'Current (A)',
    'Frequency_Hz': 'Frequency (Hz)',
    'Power_Factor': 'Power Factor',
    'THD_Percentage': 'THD (%)',
    'Temperature_C': 'Temperature (°C)',
    'Wind_Speed_mps': 'Wind Speed (m/s)',
    'Solar_Irradiance_Wm2': 'Solar Irradiance (W/m²)',
    'Grid_Stability_Index': 'Grid Stability Index',
}

MODEL_FILES = {
    'Random Forest': 'fault_model.pkl',
    'Decision Tree': 'dt_model.pkl',
    'SVM': 'svm_model.pkl',
}


def _fig_to_base64(fig):
    """Convert a matplotlib figure to a base64 PNG string."""
    buf = BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=120, facecolor='white')
    buf.seek(0)
    img_b64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return img_b64


def load_results():
    """Load pre-computed model results from JSON."""
    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH) as f:
            return json.load(f)
    return {}


def train_all_models():
    """
    Train Random Forest, Decision Tree, and SVM on the dataset.
    Saves models and returns a dict of metrics per model.
    """
    df = pd.read_csv(DATASET_PATH)
    X = df[FEATURE_COLS]
    y = df['Fault_Type']

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )

    models = {
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'Decision Tree': DecisionTreeClassifier(random_state=42),
        'SVM': SVC(kernel='rbf', random_state=42, probability=True),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        results[name] = {
            'accuracy': round(accuracy_score(y_test, y_pred) * 100, 2),
            'precision': round(precision_score(y_test, y_pred, average='weighted', zero_division=0) * 100, 2),
            'recall': round(recall_score(y_test, y_pred, average='weighted', zero_division=0) * 100, 2),
            'f1': round(f1_score(y_test, y_pred, average='weighted', zero_division=0) * 100, 2),
            'cm': confusion_matrix(y_test, y_pred).tolist(),
        }
        pkl_name = MODEL_FILES[name]
        joblib.dump(model, os.path.join(MODEL_DIR, pkl_name))

    joblib.dump(le, os.path.join(MODEL_DIR, 'label_encoder.pkl'))

    payload = {'results': results, 'classes': list(le.classes_), 'features': FEATURE_COLS}
    with open(RESULTS_PATH, 'w') as f:
        json.dump(payload, f)

    return payload


def predict_fault(input_values: dict, model_name='Random Forest'):
    """
    Predict the fault type for given input values.

    Parameters
    ----------
    input_values : dict  keys = FEATURE_COLS values
    model_name   : str   one of MODEL_FILES keys

    Returns
    -------
    str  predicted fault label
    """
    le_path = os.path.join(MODEL_DIR, 'label_encoder.pkl')
    model_path = os.path.join(MODEL_DIR, MODEL_FILES.get(model_name, 'fault_model.pkl'))

    if not os.path.exists(model_path):
        train_all_models()

    model = joblib.load(model_path)
    le = joblib.load(le_path)

    X = np.array([[input_values[col] for col in FEATURE_COLS]])
    y_pred_enc = model.predict(X)[0]
    return le.inverse_transform([y_pred_enc])[0]


# ─── Chart generators ──────────────────────────────────────────────────────────

def generate_confusion_matrix_chart(model_name='Random Forest'):
    """Return base64 PNG of the confusion matrix for the given model."""
    data = load_results()
    if not data:
        return None

    cm = np.array(data['results'][model_name]['cm'])
    classes = data['classes']

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=classes, yticklabels=classes,
        linewidths=0.5, linecolor='#ddd', ax=ax
    )
    ax.set_xlabel('Predicted Label', fontsize=11)
    ax.set_ylabel('True Label', fontsize=11)
    ax.set_title(f'Confusion Matrix — {model_name}', fontsize=13, fontweight='bold')
    plt.xticks(rotation=30, ha='right', fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    return _fig_to_base64(fig)


def generate_model_comparison_bar():
    """Return base64 PNG bar chart comparing model metrics."""
    data = load_results()
    if not data:
        return None

    results = data['results']
    models = list(results.keys())
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score']

    x = np.arange(len(models))
    width = 0.2
    colors = ['#3B82F6', '#10B981', '#F59E0B', '#EF4444']

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (metric, label, color) in enumerate(zip(metrics, labels, colors)):
        vals = [results[m][metric] for m in models]
        bars = ax.bar(x + i * width, vals, width, label=label, color=color, alpha=0.87)
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f'{bar.get_height():.1f}%',
                ha='center', va='bottom', fontsize=8
            )

    ax.set_ylabel('Score (%)', fontsize=11)
    ax.set_title('Model Performance Comparison', fontsize=13, fontweight='bold')
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(models, fontsize=10)
    ax.set_ylim(0, 115)
    ax.legend(fontsize=9)
    ax.yaxis.grid(True, linestyle='--', alpha=0.5)
    ax.set_axisbelow(True)
    plt.tight_layout()
    return _fig_to_base64(fig)


def generate_model_comparison_line():
    """Return base64 PNG line chart comparing model metrics."""
    data = load_results()
    if not data:
        return None

    results = data['results']
    models = list(results.keys())
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    colors = ['#3B82F6', '#10B981', '#F59E0B', '#EF4444']
    markers = ['o', 's', '^', 'D']

    fig, ax = plt.subplots(figsize=(9, 5))
    for metric, label, color, marker in zip(metrics, labels, colors, markers):
        vals = [results[m][metric] for m in models]
        ax.plot(models, vals, marker=marker, label=label, color=color,
                linewidth=2.5, markersize=8)
        for i, v in enumerate(vals):
            ax.annotate(f'{v:.1f}%', (models[i], v),
                        textcoords='offset points', xytext=(0, 8),
                        ha='center', fontsize=8, color=color)

    ax.set_ylabel('Score (%)', fontsize=11)
    ax.set_title('Model Metrics Trend Line', fontsize=13, fontweight='bold')
    ax.set_ylim(0, 115)
    ax.legend(fontsize=9)
    ax.yaxis.grid(True, linestyle='--', alpha=0.5)
    ax.set_axisbelow(True)
    plt.tight_layout()
    return _fig_to_base64(fig)


def generate_fault_distribution_pie():
    """Return base64 PNG pie chart of fault type distribution."""
    df = pd.read_csv(DATASET_PATH)
    counts = df['Fault_Type'].value_counts()

    colors = ['#3B82F6', '#10B981', '#F59E0B', '#EF4444', '#8B5CF6']
    explode = [0.04] * len(counts)

    fig, ax = plt.subplots(figsize=(7, 5))
    wedges, texts, autotexts = ax.pie(
        counts.values, labels=counts.index,
        autopct='%1.1f%%', startangle=140,
        colors=colors[:len(counts)], explode=explode,
        textprops={'fontsize': 9}
    )
    for at in autotexts:
        at.set_fontweight('bold')
    ax.set_title('Fault Type Distribution', fontsize=13, fontweight='bold')
    plt.tight_layout()
    return _fig_to_base64(fig)


def generate_power_quality_pie():
    """Return base64 PNG pie chart of power quality status distribution."""
    df = pd.read_csv(DATASET_PATH)
    counts = df['Power_Quality_Status'].value_counts()

    colors = ['#10B981', '#F59E0B', '#EF4444', '#3B82F6', '#8B5CF6']

    fig, ax = plt.subplots(figsize=(7, 5))
    wedges, texts, autotexts = ax.pie(
        counts.values, labels=counts.index,
        autopct='%1.1f%%', startangle=140,
        colors=colors[:len(counts)], explode=[0.04] * len(counts),
        textprops={'fontsize': 9}
    )
    for at in autotexts:
        at.set_fontweight('bold')
    ax.set_title('Power Quality Status Distribution', fontsize=13, fontweight='bold')
    plt.tight_layout()
    return _fig_to_base64(fig)


def generate_voltage_trend():
    """Return base64 PNG line chart of voltage over time (sampled)."""
    df = pd.read_csv(DATASET_PATH)
    sample = df.sample(200, random_state=1).sort_index()

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(range(len(sample)), sample['Voltage_V'], color='#3B82F6',
            linewidth=1.2, alpha=0.85)
    ax.fill_between(range(len(sample)), sample['Voltage_V'],
                    alpha=0.12, color='#3B82F6')
    ax.axhline(230, color='#EF4444', linestyle='--', linewidth=1.2, label='Nominal 230V')
    ax.set_xlabel('Sample Index', fontsize=10)
    ax.set_ylabel('Voltage (V)', fontsize=10)
    ax.set_title('Voltage Trend (200-record sample)', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.yaxis.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()
    return _fig_to_base64(fig)


def generate_thd_bar():
    """Return base64 PNG bar chart of average THD by fault type."""
    df = pd.read_csv(DATASET_PATH)
    avg = df.groupby('Fault_Type')['THD_Percentage'].mean().sort_values(ascending=False)

    colors = ['#EF4444' if v > 5 else '#10B981' for v in avg.values]

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(avg.index, avg.values, color=colors, edgecolor='white', linewidth=0.8)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                f'{bar.get_height():.2f}%', ha='center', va='bottom', fontsize=9)
    ax.set_ylabel('Avg THD (%)', fontsize=10)
    ax.set_title('Average THD (%) by Fault Type', fontsize=12, fontweight='bold')
    ax.set_xticklabels(avg.index, rotation=20, ha='right', fontsize=9)
    ax.yaxis.grid(True, linestyle='--', alpha=0.4)
    ax.set_axisbelow(True)
    plt.tight_layout()
    return _fig_to_base64(fig)


def generate_renewable_source_bar():
    """Return base64 PNG bar chart of faults by renewable source."""
    df = pd.read_csv(DATASET_PATH)
    ct = pd.crosstab(df['Renewable_Source'], df['Fault_Type'])

    colors = ['#3B82F6', '#10B981', '#F59E0B', '#EF4444', '#8B5CF6']
    fig, ax = plt.subplots(figsize=(9, 5))
    ct.plot(kind='bar', ax=ax, color=colors[:len(ct.columns)],
            edgecolor='white', linewidth=0.6, width=0.75)
    ax.set_xlabel('Renewable Source', fontsize=10)
    ax.set_ylabel('Count', fontsize=10)
    ax.set_title('Fault Count by Renewable Source', fontsize=12, fontweight='bold')
    ax.set_xticklabels(ct.index, rotation=15, ha='right', fontsize=9)
    ax.legend(title='Fault Type', fontsize=8, title_fontsize=9)
    ax.yaxis.grid(True, linestyle='--', alpha=0.4)
    ax.set_axisbelow(True)
    plt.tight_layout()
    return _fig_to_base64(fig)


def get_dashboard_stats():
    """Return summary statistics for the dashboard home page."""
    df = pd.read_csv(DATASET_PATH)
    data = load_results()
    best_model = max(data.get('results', {}).items(),
                     key=lambda x: x[1]['accuracy'], default=('N/A', {'accuracy': 0}))
    return {
        'total_records': len(df),
        'total_faults': int((df['Fault_Type'] != 'No Fault').sum()),
        'normal_count': int((df['Fault_Type'] == 'No Fault').sum()),
        'fault_types': df['Fault_Type'].value_counts().to_dict(),
        'power_quality': df['Power_Quality_Status'].value_counts().to_dict(),
        'renewable_sources': df['Renewable_Source'].value_counts().to_dict(),
        'avg_voltage': round(df['Voltage_V'].mean(), 2),
        'avg_thd': round(df['THD_Percentage'].mean(), 2),
        'avg_stability': round(df['Grid_Stability_Index'].mean(), 3),
        'best_model': best_model[0],
        'best_accuracy': best_model[1]['accuracy'],
    }
