FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/tmp/huggingface

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-space.txt /tmp/requirements-space.txt
RUN python -m pip install --upgrade pip \
    && python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0 \
    && python -m pip install -r /tmp/requirements-space.txt

COPY app.py /app/app.py
COPY src/ /app/src/
RUN mkdir -p /app/data/vector_db

EXPOSE 7860
CMD ["python", "app.py"]
