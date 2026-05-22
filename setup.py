#!/usr/bin/env python
"""
setup.py — One-click project setup script.

Run this ONCE after cloning the project:
    python setup.py

It will:
  1. Apply database migrations
  2. Create a default admin superuser (admin / admin123)
  3. Verify the ML models exist (train if missing)
"""

import os
import sys
import subprocess

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'renewable_fault_system.settings')
sys.path.insert(0, BASE_DIR)

print("=" * 55)
print(" GridFault AI — Setup Script")
print("=" * 55)

# 1. Migrations
print("\n[1/3] Running database migrations...")
subprocess.run([sys.executable, 'manage.py', 'makemigrations', '--noinput'], check=True)
subprocess.run([sys.executable, 'manage.py', 'migrate', '--noinput'], check=True)
print("      ✅ Migrations complete.")

# 2. Superuser
print("\n[2/3] Creating default admin user...")
import django
django.setup()
from django.contrib.auth.models import User
if not User.objects.filter(username='admin').exists():
    User.objects.create_superuser('admin', 'admin@gridfault.ai', 'admin123')
    print("      ✅ Superuser created  →  username: admin  /  password: admin123")
else:
    print("      ℹ️  Admin user already exists — skipped.")

# 3. Verify ML models
print("\n[3/3] Verifying ML models...")
model_dir = os.path.join(BASE_DIR, 'trained_model')
models_ok = all(
    os.path.exists(os.path.join(model_dir, f))
    for f in ['fault_model.pkl', 'dt_model.pkl', 'svm_model.pkl', 'results.json']
)
if models_ok:
    print("      ✅ Pre-trained models found — ready to go.")
else:
    print("      ⏳ Training models (this may take 30–90 seconds)...")
    sys.path.insert(0, os.path.join(BASE_DIR))
    from faults.ml_utils import train_all_models
    train_all_models()
    print("      ✅ Models trained and saved.")

print("\n" + "=" * 55)
print(" Setup complete! Start the server with:")
print("   python manage.py runserver")
print("\n Access at:  http://127.0.0.1:8000/")
print(" Login:      admin / admin123")
print("=" * 55 + "\n")
