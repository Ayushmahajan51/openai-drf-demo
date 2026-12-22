"""Django settings for the ticket summarizer.

The app has no models, so there is no database and no auth/session apps.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

SECRET_KEY = os.getenv("DJANGO_SECRET_KEY", "dev-insecure-secret-key")
DEBUG = os.getenv("DJANGO_DEBUG", "true").lower() == "true"
ALLOWED_HOSTS = [
    h.strip()
    for h in os.getenv("DJANGO_ALLOWED_HOSTS", "localhost,127.0.0.1").split(",")
    if h.strip()
]

INSTALLED_APPS = [
    "rest_framework",
    "summarizer",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.middleware.common.CommonMiddleware",
]

ROOT_URLCONF = "config.urls"
WSGI_APPLICATION = "config.wsgi.application"
ASGI_APPLICATION = "config.asgi.application"

DATABASES: dict = {}

LANGUAGE_CODE = "en-us"
TIME_ZONE = "UTC"
USE_I18N = False
USE_TZ = True

REST_FRAMEWORK = {
    "DEFAULT_AUTHENTICATION_CLASSES": [],
    "DEFAULT_PERMISSION_CLASSES": ["rest_framework.permissions.AllowAny"],
    "UNAUTHENTICATED_USER": None,
}

# OpenAI
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-5.6-luna")

# Tool-calling agents
WEATHER_API_KEY = os.getenv("WEATHER_API_KEY", "")  # weatherapi.com, for currentWeather
WEBSITE_WORKSPACE = BASE_DIR / "generated-sites"  # website agent can only touch files here
AGENT_MAX_STEPS = int(os.getenv("AGENT_MAX_STEPS", "10"))
WEBSITE_AGENT_MAX_STEPS = int(os.getenv("WEBSITE_AGENT_MAX_STEPS", "25"))

LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,
    "handlers": {"console": {"class": "logging.StreamHandler"}},
    "root": {"handlers": ["console"], "level": "INFO"},
}
