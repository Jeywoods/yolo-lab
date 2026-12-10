FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Ultralytics берётся из submodule (training/ultralytics)
COPY ultralytics /app/ultralytics
RUN pip install --no-cache-dir /app/ultralytics

COPY train.py /app/train.py

# Параметры по заданию:
#   /data    - директория с размеченным набором данных (images/, labels/, data.yaml)
#   /results - директория для результатов обучения и логов
ENTRYPOINT ["python", "/app/train.py"]
