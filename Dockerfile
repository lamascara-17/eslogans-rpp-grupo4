# Página en tiempo real (Grupo 4) - imagen para Render
FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY pagina_tiempo_real.py catalogo_eslogans.csv ./
COPY modelo/ modelo/
ENV PYTHONUNBUFFERED=1 NUMBA_CACHE_DIR=/tmp/numba
# Render entrega el puerto en la variable PORT
CMD ["python", "pagina_tiempo_real.py"]
