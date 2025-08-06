from django.db import models

# Create your models here.

class Driver(models.Model):
    driverName = models.CharField(max_length=100)
    quali = models.IntegerField()
    avg_lap = models.FloatField()
    fastest_lap = models.FloatField()
    pit_stops = models.IntegerField()
    tyre_stints = models.IntegerField()
    temp = models.FloatField()
    rain = models.FloatField()
    dnf = models.BooleanField(default=False)