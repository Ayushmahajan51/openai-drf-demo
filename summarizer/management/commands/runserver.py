"""Override Django's runserver so `python manage.py runserver` uses our defaults.

Host and port come from RUNSERVER_HOST / RUNSERVER_PORT in .env
(defaults 0.0.0.0:8080). Passing an address on the command line still wins.
"""
import os

from django.core.management.commands.runserver import Command as RunserverCommand


class Command(RunserverCommand):
    default_addr = os.getenv("RUNSERVER_HOST", "0.0.0.0")
    default_port = os.getenv("RUNSERVER_PORT", "8080")
