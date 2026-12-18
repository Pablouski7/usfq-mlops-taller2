FROM python:3.12-slim

WORKDIR /srv
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    RELEASE_DIR=/srv/release

COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt && \
    useradd --create-home appuser

COPY app app
COPY release release

USER appuser
EXPOSE 8000
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
