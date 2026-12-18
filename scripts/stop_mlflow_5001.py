#!/usr/bin/env python3
"""Detiene, dentro del contenedor lab, los procesos del servidor MLflow de la entrega (puerto 5001)."""
import os
import signal
import time

me, killed = os.getpid(), []
for pid in filter(str.isdigit, os.listdir("/proc")):
    if int(pid) == me:
        continue
    try:
        cmd = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ")
    except OSError:
        continue
    if b"5001" in cmd and (b"mlflow" in cmd or b"uvicorn" in cmd or b"gunicorn" in cmd) and b"stop_mlflow" not in cmd:
        os.kill(int(pid), signal.SIGTERM)
        killed.append(pid)
time.sleep(3)
print(f"SIGTERM a {len(killed)} procesos: {killed}")
