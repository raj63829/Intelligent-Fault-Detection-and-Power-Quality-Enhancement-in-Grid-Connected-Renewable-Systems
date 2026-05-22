from django.urls import path
from . import views

urlpatterns = [
    path('', views.dashboard, name='dashboard'),
    path('login/', views.login_view, name='login'),
    path('logout/', views.logout_view, name='logout'),
    path('register/', views.register_view, name='register'),
    path('dashboard/', views.dashboard, name='dashboard'),
    path('metrics/', views.model_metrics, name='model_metrics'),
    path('comparison/', views.model_comparison, name='model_comparison'),
    path('visualizations/', views.data_visualizations, name='data_visualizations'),
    path('predict/', views.predict_view, name='predict'),
    path('train/', views.train_models_view, name='train_models'),
]
