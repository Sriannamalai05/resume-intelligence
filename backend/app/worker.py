from celery import Celery
from celery.schedules import crontab

from app.config import get_settings

settings = get_settings()
celery_app = Celery("hiremolize", broker=settings.redis_url, backend=settings.redis_url, include=["app.tasks"])
celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    task_track_started=True,
    worker_prefetch_multiplier=1,
    task_acks_late=True,
    beat_schedule={
        "nightly-reconcile-stuck-resumes": {
            "task": "hiremolize.reconcile_stuck_resumes",
            "schedule": crontab(hour=2, minute=0),
        }
    },
)
