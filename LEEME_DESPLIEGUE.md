# Publicar la página en Render (≈15 minutos, solo con el navegador)

Esta carpeta ya tiene todo lo necesario: `pagina_tiempo_real.py`, el modelo
entrenado (`modelo/modelo_eslogans.joblib`), el catálogo de eslóganes, el
`Dockerfile` (instala Python, ffmpeg y las librerías) y `render.yaml`.

## 1. Subir la carpeta a GitHub
1. Entrar a https://github.com con su cuenta (o crear una).
2. Botón **New** (nuevo repositorio) → nombre `eslogans-rpp-grupo4` → **Public** → **Create repository**.
3. En la página del repositorio vacío: **uploading an existing file**.
4. Arrastrar **todo el contenido** de esta carpeta `despliegue_render` (incluida la carpeta
   `modelo`) a la ventana del navegador → **Commit changes**.
5. Verificar que en GitHub se vean: `Dockerfile`, `pagina_tiempo_real.py`, `requirements.txt`,
   `render.yaml`, `catalogo_eslogans.csv` y la carpeta `modelo` con `modelo_eslogans.joblib`.

## 2. Crear el servicio en Render
1. Entrar a https://render.com → **Get Started** → **GitHub** (inicia sesión con la misma cuenta).
2. **New +** → **Web Service** → elegir el repositorio `eslogans-rpp-grupo4` → **Connect**.
3. Render detecta el `Dockerfile`. Revisar: **Language: Docker**, **Instance Type: Free**.
4. **Create Web Service**. La primera construcción tarda 5–10 minutos.
5. Cuando diga **Live**, abrir la URL (algo como `https://eslogans-rpp-grupo4.onrender.com`).

## 3. Comprobar y dejar evidencia
- Arriba a la derecha debe decir **RPP Noticias en vivo · conectado** y la hora de inicio.
- Darle ▶ al reproductor para escuchar la radio; la línea de tiempo se llena cada medio segundo.
- Pantallazo con el reloj de Windows visible → `evidencias/12_pagina_vivo.png`.
- Copiar la URL en `config.py` (`URL_PAGINA_WEB`) para que salga en el informe.

## Importante (plan gratuito)
- Si nadie visita la página durante 15 minutos, Render la "duerme". La siguiente visita la
  despierta en ~1 minuto y las estadísticas empiezan de cero desde ese momento.
- Antes de que el profesor la revise, ábranla unos minutos antes para que ya esté corriendo.
- Para que no se duerma nunca se necesita un plan de pago (Starter) o un servicio que la visite
  cada 10 minutos.
