from django.db import models


class FaultRecord(models.Model):
    """Stores individual fault detection records from the dataset or predictions."""
    voltage = models.FloatField()
    current = models.FloatField()
    frequency = models.FloatField()
    power_factor = models.FloatField()
    thd = models.FloatField()
    temperature = models.FloatField(default=25.0)
    wind_speed = models.FloatField(default=0.0)
    solar_irradiance = models.FloatField(default=0.0)
    grid_stability_index = models.FloatField(default=0.8)
    fault_type = models.CharField(max_length=100)
    power_quality_status = models.CharField(max_length=100, default='Normal')
    renewable_source = models.CharField(max_length=100, default='Solar')
    created_at = models.DateTimeField(auto_now_add=True)
    is_prediction = models.BooleanField(default=False)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return f"{self.fault_type} @ {self.created_at.strftime('%Y-%m-%d %H:%M')}"


class ModelTrainingLog(models.Model):
    """Stores training metrics for each ML model."""
    model_name = models.CharField(max_length=100)
    accuracy = models.FloatField()
    precision = models.FloatField()
    recall = models.FloatField()
    f1_score = models.FloatField()
    trained_at = models.DateTimeField(auto_now_add=True)
    confusion_matrix_json = models.TextField(default='[]')

    class Meta:
        ordering = ['-trained_at']

    def __str__(self):
        return f"{self.model_name} — Acc: {self.accuracy:.2f}%"
