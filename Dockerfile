FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860 \
    HF_HOME=/home/app/.cache/huggingface

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-space.txt /tmp/requirements-space.txt
RUN python -m pip install --upgrade pip \
    && python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0 \
    && python -m pip install -r /tmp/requirements-space.txt

COPY app.py /app/app.py
COPY src/ /app/src/
RUN groupadd --system app \
    && useradd --system --gid app --create-home app \
    && mkdir -p /app/data/vector_db /home/app/.cache/huggingface \
    && chown -R app:app /app /home/app

USER app

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=300s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/', timeout=3)"]
CMD ["python", "app.py"]
