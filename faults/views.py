"""
views.py — All views for the Renewable Fault Detection System.
"""

from django.shortcuts import render, redirect
from django.contrib.auth.decorators import login_required
from django.contrib.auth import authenticate, login, logout
from django.contrib import messages
from django.http import JsonResponse

from .models import FaultRecord, ModelTrainingLog
from .ml_utils import (
    predict_fault, train_all_models, load_results, get_dashboard_stats,
    generate_confusion_matrix_chart, generate_model_comparison_bar,
    generate_model_comparison_line, generate_fault_distribution_pie,
    generate_power_quality_pie, generate_voltage_trend,
    generate_thd_bar, generate_renewable_source_bar,
    FEATURE_COLS, FEATURE_LABELS, MODEL_FILES
)

import json


# ─── Auth ───────────────────────────────────────────────────────────────────────

def login_view(request):
    if request.user.is_authenticated:
        return redirect('dashboard')
    if request.method == 'POST':
        username = request.POST.get('username')
        password = request.POST.get('password')
        user = authenticate(request, username=username, password=password)
        if user:
            login(request, user)
            return redirect('dashboard')
        messages.error(request, 'Invalid username or password.')
    return render(request, 'faults/login.html')


def logout_view(request):
    logout(request)
    return redirect('login')


def register_view(request):
    from django.contrib.auth.models import User
    if request.method == 'POST':
        username = request.POST.get('username')
        email = request.POST.get('email')
        password = request.POST.get('password')
        confirm = request.POST.get('confirm_password')
        if password != confirm:
            messages.error(request, 'Passwords do not match.')
        elif User.objects.filter(username=username).exists():
            messages.error(request, 'Username already taken.')
        else:
            User.objects.create_user(username=username, email=email, password=password)
            messages.success(request, 'Account created! Please log in.')
            return redirect('login')
    return render(request, 'faults/register.html')


# ─── Dashboard ──────────────────────────────────────────────────────────────────

@login_required
def dashboard(request):
    stats = get_dashboard_stats()
    data = load_results()
    model_results = data.get('results', {})
    context = {
        'stats': stats,
        'model_results': model_results,
        'fault_labels': json.dumps(list(stats['fault_types'].keys())),
        'fault_counts': json.dumps(list(stats['fault_types'].values())),
        'pq_labels': json.dumps(list(stats['power_quality'].keys())),
        'pq_counts': json.dumps(list(stats['power_quality'].values())),
        'source_labels': json.dumps(list(stats['renewable_sources'].keys())),
        'source_counts': json.dumps(list(stats['renewable_sources'].values())),
        'model_names': json.dumps(list(model_results.keys())),
        'model_accuracies': json.dumps([v['accuracy'] for v in model_results.values()]),
    }
    return render(request, 'faults/dashboard.html', context)


# ─── Model Metrics ──────────────────────────────────────────────────────────────

@login_required
def model_metrics(request):
    """Display per-model accuracy, precision, recall, F1 + confusion matrix."""
    data = load_results()
    results = data.get('results', {})
    classes = data.get('classes', [])

    selected = request.GET.get('model', 'Random Forest')
    if selected not in results:
        selected = list(results.keys())[0] if results else 'Random Forest'

    cm_chart = generate_confusion_matrix_chart(selected)

    context = {
        'results': results,
        'selected_model': selected,
        'selected_metrics': results.get(selected, {}),
        'cm_chart': cm_chart,
        'classes': classes,
        'model_names': list(results.keys()),
    }
    return render(request, 'faults/model_metrics.html', context)


# ─── Model Comparison ───────────────────────────────────────────────────────────

@login_required
def model_comparison(request):
    """Side-by-side comparison of all models with bar and line charts."""
    data = load_results()
    results = data.get('results', {})

    bar_chart = generate_model_comparison_bar()
    line_chart = generate_model_comparison_line()

    metrics_table = []
    for model_name, m in results.items():
        metrics_table.append({
            'name': model_name,
            'accuracy': m['accuracy'],
            'precision': m['precision'],
            'recall': m['recall'],
            'f1': m['f1'],
        })

    context = {
        'bar_chart': bar_chart,
        'line_chart': line_chart,
        'metrics_table': metrics_table,
        'model_names': json.dumps(list(results.keys())),
        'accuracies': json.dumps([r['accuracy'] for r in results.values()]),
        'precisions': json.dumps([r['precision'] for r in results.values()]),
        'recalls': json.dumps([r['recall'] for r in results.values()]),
        'f1s': json.dumps([r['f1'] for r in results.values()]),
    }
    return render(request, 'faults/model_comparison.html', context)


# ─── Data Visualizations ────────────────────────────────────────────────────────

@login_required
def data_visualizations(request):
    """All dataset-level charts: pie, bar, line."""
    context = {
        'fault_pie': generate_fault_distribution_pie(),
        'pq_pie': generate_power_quality_pie(),
        'voltage_trend': generate_voltage_trend(),
        'thd_bar': generate_thd_bar(),
        'source_bar': generate_renewable_source_bar(),
    }
    return render(request, 'faults/data_visualizations.html', context)


# ─── Prediction Interface ────────────────────────────────────────────────────────

@login_required
def predict_view(request):
    """User form for manual fault prediction."""
    prediction = None
    form_data = {}
    selected_model = 'Random Forest'

    if request.method == 'POST':
        selected_model = request.POST.get('model_name', 'Random Forest')
        try:
            form_data = {
                'Voltage_V': float(request.POST.get('voltage', 230)),
                'Current_A': float(request.POST.get('current', 10)),
                'Frequency_Hz': float(request.POST.get('frequency', 50)),
                'Power_Factor': float(request.POST.get('power_factor', 0.95)),
                'THD_Percentage': float(request.POST.get('thd', 2.0)),
                'Temperature_C': float(request.POST.get('temperature', 25.0)),
                'Wind_Speed_mps': float(request.POST.get('wind_speed', 5.0)),
                'Solar_Irradiance_Wm2': float(request.POST.get('solar_irradiance', 500.0)),
                'Grid_Stability_Index': float(request.POST.get('grid_stability', 0.85)),
            }
            prediction = predict_fault(form_data, model_name=selected_model)

            # Save prediction to DB
            FaultRecord.objects.create(
                voltage=form_data['Voltage_V'],
                current=form_data['Current_A'],
                frequency=form_data['Frequency_Hz'],
                power_factor=form_data['Power_Factor'],
                thd=form_data['THD_Percentage'],
                temperature=form_data['Temperature_C'],
                wind_speed=form_data['Wind_Speed_mps'],
                solar_irradiance=form_data['Solar_Irradiance_Wm2'],
                grid_stability_index=form_data['Grid_Stability_Index'],
                fault_type=prediction,
                is_prediction=True,
            )
        except (ValueError, KeyError) as e:
            messages.error(request, f'Invalid input: {e}')

    # Fault severity mapping
    severity_map = {
        'No Fault': ('success', '✅ System Normal'),
        'Line-to-Line Fault': ('warning', '⚠️ Moderate Fault'),
        'Overload Fault': ('danger', '🔴 High Severity'),
        'Three-Phase Fault': ('danger', '🔴 Critical Fault'),
        'Line-to-Ground Fault': ('warning', '⚠️ Moderate Fault'),
    }
    severity = severity_map.get(prediction, ('info', 'Unknown')) if prediction else None

    context = {
        'prediction': prediction,
        'severity': severity,
        'form_data': form_data,
        'model_names': list(MODEL_FILES.keys()),
        'selected_model': selected_model,
        'feature_labels': FEATURE_LABELS,
        'recent_predictions': FaultRecord.objects.filter(is_prediction=True)[:10],
    }
    return render(request, 'faults/predict.html', context)


# ─── Train Models ───────────────────────────────────────────────────────────────

@login_required
def train_models_view(request):
    """Trigger model retraining."""
    if request.method == 'POST':
        try:
            result = train_all_models()
            # Save logs to DB
            ModelTrainingLog.objects.all().delete()
            for name, metrics in result['results'].items():
                import json as _json
                ModelTrainingLog.objects.create(
                    model_name=name,
                    accuracy=metrics['accuracy'],
                    precision=metrics['precision'],
                    recall=metrics['recall'],
                    f1_score=metrics['f1'],
                    confusion_matrix_json=_json.dumps(metrics['cm']),
                )
            messages.success(request, 'All models trained successfully!')
        except Exception as e:
            messages.error(request, f'Training failed: {e}')
        return redirect('model_metrics')
    context = {
        'pipeline_steps': [
            'Load CSV',
            'Clean Data',
            'Encode Labels',
            'Train/Test Split',
            'Fit Models',
            'Evaluate Metrics',
            'Save .pkl Files',
            'Update Dashboard',
        ],
    }
    return render(request, 'faults/train.html', context)
