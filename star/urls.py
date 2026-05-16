"""
StarSoul — URLs do app star
"""

from django.urls import path
from . import views

app_name = "star"

urlpatterns = [
    path("", views.index, name="index"),
    path("classificar/", views.classificar, name="classificar"),
]
