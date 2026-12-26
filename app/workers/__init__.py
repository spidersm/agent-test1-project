# 文件：app/workers/__init__.py
"""Celery 异步任务包。

业务任务在 ingest.py；Celery 实例与错峰时间函数在 celery_app.py；
任务状态与死信读写放在 status.py。
"""
