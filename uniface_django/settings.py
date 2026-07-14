import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / '.env')

SECRET_KEY = os.environ.get('DJANGO_SECRET_KEY', 'django-insecure-uniface-dev-key-change-in-production')

DEBUG = os.environ.get('DJANGO_DEBUG', 'true').lower() == 'true'

ALLOWED_HOSTS = ['*']

if not DEBUG:
    SECURE_SSL_REDIRECT = True
    SESSION_COOKIE_SECURE = True
    CSRF_COOKIE_SECURE = True
    SECURE_HSTS_SECONDS = 31536000
    SECURE_HSTS_INCLUDE_SUBDOMAINS = True

INSTALLED_APPS = [
    'django.contrib.admin',
    'django.contrib.auth',
    'django.contrib.contenttypes',
    'django.contrib.sessions',
    'django.contrib.messages',
    'django.contrib.staticfiles',
    'channels',
    'core',
]

MIDDLEWARE = [
    'django.middleware.security.SecurityMiddleware',
    'django.contrib.sessions.middleware.SessionMiddleware',
    'django.middleware.common.CommonMiddleware',
    'django.middleware.csrf.CsrfViewMiddleware',
    'django.contrib.auth.middleware.AuthenticationMiddleware',
    'django.contrib.messages.middleware.MessageMiddleware',
    'django.middleware.clickjacking.XFrameOptionsMiddleware',
    'core.middleware.IdleTimeoutMiddleware',
    'core.middleware.PasswordExpiryMiddleware',
]

ROOT_URLCONF = 'uniface_django.urls'

TEMPLATES = [
    {
        'BACKEND': 'django.template.backends.django.DjangoTemplates',
        'DIRS': [BASE_DIR / 'templates'],
        'APP_DIRS': True,
        'OPTIONS': {
            'context_processors': [
                'django.template.context_processors.debug',
                'django.template.context_processors.request',
                'django.contrib.auth.context_processors.auth',
                'django.contrib.messages.context_processors.messages',
            ],
        },
    },
]

WSGI_APPLICATION = 'uniface_django.wsgi.application'
ASGI_APPLICATION = 'uniface_django.asgi.application'

DATABASES = {
    'default': {
        'ENGINE': 'django.db.backends.postgresql',
        'NAME': os.environ['POSTGRES_DB'],
        'USER': os.environ['POSTGRES_USER'],
        'PASSWORD': os.environ['POSTGRES_PASSWORD'],
        'HOST': os.environ.get('POSTGRES_HOST', 'localhost'),
        'PORT': os.environ.get('POSTGRES_PORT', '5432'),
    }
}

AUTH_PASSWORD_VALIDATORS = [
    {'NAME': 'django.contrib.auth.password_validation.UserAttributeSimilarityValidator'},
    {'NAME': 'django.contrib.auth.password_validation.MinimumLengthValidator', 'OPTIONS': {'min_length': 10}},
    {'NAME': 'django.contrib.auth.password_validation.CommonPasswordValidator'},
    {'NAME': 'django.contrib.auth.password_validation.NumericPasswordValidator'},
    {'NAME': 'core.validators.ComplexityValidator'},
]

LOGIN_URL = 'login'
LOGIN_REDIRECT_URL = 'rooms_list'
LOGOUT_REDIRECT_URL = 'login'
SESSION_IDLE_TIMEOUT_MINUTES = 15
PASSWORD_MAX_AGE_DAYS = 90

LANGUAGE_CODE = 'ru-ru'
TIME_ZONE = 'Europe/Moscow'
USE_I18N = True
USE_TZ = True

STATIC_URL = '/static/'
STATICFILES_DIRS = [BASE_DIR / 'static']
STATIC_ROOT = BASE_DIR / 'staticfiles'

MEDIA_URL = '/media/'
MEDIA_ROOT = BASE_DIR / 'media'

DEFAULT_AUTO_FIELD = 'django.db.models.BigAutoField'

LOGGING = {
    'version': 1,
    'disable_existing_loggers': False,
    'handlers': {
        'console': {'class': 'logging.StreamHandler'},
    },
    'root': {
        'handlers': ['console'],
        'level': 'INFO',
    },
    'loggers': {
        'core': {'handlers': ['console'], 'level': 'DEBUG', 'propagate': False},
        'core.recognition': {'handlers': ['console'], 'level': 'DEBUG', 'propagate': False},
    },
}

RECOGNITION_THRESHOLD = 0.45
RECOGNITION_DEVICE = 'auto'
GALLERY_DIR = MEDIA_ROOT / 'gallery'
LOG_SNAPSHOTS_DIR = MEDIA_ROOT / 'snapshots'
MODEL_WEIGHTS_PATH = BASE_DIR / 'models' / 'magface_ft_epoch10.pth'
GPGAIT_MODEL_WEIGHTS_PATH = BASE_DIR / 'models' / 'gpgait-40000-with11sync.pt'

GAIT_CAPTURE_SECONDS = 4.0

GAIT_IDENTIFICATION_ENABLED = True

NORM_CAPTURE_TICKS = 6
NORM_CAPTURE_TICK_SECONDS = 4.0

PFS_LIVE_INTERVAL_SECONDS = 3.0

MEDIAPIPE_FACE_MODEL_PATH = BASE_DIR / 'models' / 'mediapipe' / 'blaze_face_short_range.tflite'
MEDIAPIPE_POSE_MODEL_PATH = BASE_DIR / 'models' / 'mediapipe' / 'pose_landmarker_lite.task'
FACE_LANDMARKER_MODEL_PATH = BASE_DIR / 'models' / 'mediapipe' / 'face_landmarker.task'

DANGER_THRESHOLD = 0.6
GAIT_RISK_WINDOW = 15
GAIT_RISK_MIN_SAMPLES = 5

HEART_RATE_STALE_AFTER_MINUTES = 30

CHANNEL_LAYERS = {
    'default': {
        'BACKEND': 'channels.layers.InMemoryChannelLayer',
    },
}
