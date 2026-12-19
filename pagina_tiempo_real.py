"""
Página web en tiempo real - Eslóganes de marcas en RPP Noticias (Grupo 4).

Un solo archivo que hace todo:
  * se conecta al streaming de RPP con ffmpeg (o a un archivo, para pruebas);
  * corta el audio en bloques de k segundos (k del modelo entrenado);
  * calcula los mismos 81 atributos del entrenamiento y clasifica cada bloque;
  * agrupa bloques consecutivos del mismo eslogan en "emisiones" y lleva las
    estadísticas (veces y tiempo por eslogan);
  * sirve la página: reproductor, línea de tiempo, tabla y registro.

Uso:
    python pagina_tiempo_real.py                          # RPP en vivo, http://localhost:8000
    python pagina_tiempo_real.py --simular audio.wav      # reproduce un archivo a velocidad real
    python pagina_tiempo_real.py --puerto 10000           # (Render usa la variable PORT)

Requisitos: ffmpeg instalado y modelo/modelo_eslogans.joblib (paso 9).
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import warnings
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, Response, jsonify, request, send_file
from scipy import stats

warnings.filterwarnings("ignore", message="Trying to estimate tuning")
RAIZ = Path(__file__).resolve().parent
STREAM_RPP = "https://mdstrm.com/audio/5fab3416b5f9ef165cfab6e9/icecast.audio"
MIN_BLOQUES_EMISION = 2          # una emisión cuenta si dura al menos 2 bloques seguidos
GRUPO = "Grupo 4 · Aguilar · Alvarez · Colonia · Llalle · Mamani"

# ----------------------------------------------------------------------------
# Atributos (copia exacta de pasos/p05_caracteristicas.py)
# ----------------------------------------------------------------------------
SR, N_FFT, HOP = 22050, 2048, 512
BANDAS_HZ = [0, 150, 300, 600, 1200, 2400, 4800, 7000, 11025]


def caracteristicas_tiempo(y, S):
    """20 atributos estadísticos de la señal en el dominio del tiempo."""
    import librosa
    eps = 1e-12
    q05, q25, q50, q75, q95 = np.percentile(y, [5, 25, 50, 75, 95])
    rms = float(np.sqrt(np.mean(y ** 2)))
    hist, _ = np.histogram(y, bins=64, range=(-1, 1))
    p = hist / max(hist.sum(), 1)
    rms_tramas = librosa.feature.rms(S=S, frame_length=N_FFT)[0]
    zcr_tramas = librosa.feature.zero_crossing_rate(y, frame_length=N_FFT, hop_length=HOP)[0]
    return {
        "t_media": float(np.mean(y)), "t_desv": float(np.std(y)), "t_varianza": float(np.var(y)),
        "t_minimo": float(np.min(y)), "t_maximo": float(np.max(y)), "t_rango": float(np.ptp(y)),
        "t_mediana": float(q50), "t_rango_intercuartil": float(q75 - q25),
        "t_percentil_05": float(q05), "t_percentil_95": float(q95),
        "t_asimetria": float(stats.skew(y)), "t_curtosis": float(stats.kurtosis(y)),
        "t_rms": rms, "t_energia_db": float(10 * np.log10(np.mean(y ** 2) + eps)),
        "t_cruces_cero": float(np.mean(np.abs(np.diff(np.signbit(y).astype(np.int8))))),
        "t_factor_cresta": float(np.max(np.abs(y)) / (rms + eps)),
        "t_desv_media_abs": float(np.mean(np.abs(y - np.mean(y)))),
        "t_entropia_amplitud": float(-np.sum(p[p > 0] * np.log2(p[p > 0]))),
        "t_rms_desv_tramas": float(np.std(rms_tramas)),
        "t_zcr_desv_tramas": float(np.std(zcr_tramas)),
    }


def caracteristicas_fft(y, sr, S):
    """16 atributos del dominio de la frecuencia (FFT de todo el segmento)."""
    eps = 1e-12
    X = np.fft.rfft(y * np.hanning(len(y)))
    mag = np.abs(X)
    pot = mag ** 2
    f = np.fft.rfftfreq(len(y), 1 / sr)
    suma_m, suma_p = mag.sum() + eps, pot.sum() + eps
    centroide = float(np.sum(f * mag) / suma_m)
    ancho = float(np.sqrt(np.sum(((f - centroide) ** 2) * mag) / suma_m))
    rolloff = float(f[min(np.searchsorted(np.cumsum(pot), 0.85 * suma_p), len(f) - 1)])
    planitud = float(np.exp(np.mean(np.log(pot + eps))) / (np.mean(pot) + eps))
    pn = pot / suma_p
    entropia = float(-np.sum(pn * np.log2(pn + eps)) / np.log2(len(pn)))
    dominante = float(f[np.argmax(mag)])
    pendiente = float(np.polyfit(f / 1000, 20 * np.log10(mag + eps), 1)[0])
    Sn = S / (S.sum(axis=0, keepdims=True) + eps)
    flujo = float(np.mean(np.sqrt(np.sum(np.diff(Sn, axis=1) ** 2, axis=0)))) if S.shape[1] > 1 else 0.0
    d = {"f_centroide": centroide, "f_ancho_banda": ancho, "f_rolloff85": rolloff,
         "f_planitud": planitud, "f_entropia": entropia, "f_dominante": dominante,
         "f_pendiente_db_khz": pendiente, "f_flujo": flujo}
    for i in range(len(BANDAS_HZ) - 1):
        sel = (f >= BANDAS_HZ[i]) & (f < BANDAS_HZ[i + 1])
        d[f"f_banda_{BANDAS_HZ[i]}_{BANDAS_HZ[i + 1]}"] = float(pot[sel].sum() / suma_p)
    return d


def caracteristicas_librosa(S, sr):
    """45 atributos de timbre y tono calculados por librosa sobre la STFT."""
    import librosa
    mel = librosa.feature.melspectrogram(S=S ** 2, sr=sr)
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=13)
    contraste = librosa.feature.spectral_contrast(S=S, sr=sr)
    croma = librosa.feature.chroma_stft(S=S ** 2, sr=sr)
    d = {}
    for i in range(13):
        d[f"mfcc{i + 1:02d}_media"] = float(mfcc[i].mean())
    for i in range(13):
        d[f"mfcc{i + 1:02d}_desv"] = float(mfcc[i].std())
    for i in range(contraste.shape[0]):
        d[f"contraste_{i + 1}"] = float(contraste[i].mean())
    notas = ["do", "do#", "re", "re#", "mi", "fa", "fa#", "sol", "sol#", "la", "la#", "si"]
    for i, n in enumerate(notas):
        d[f"croma_{n}"] = float(croma[i].mean())
    return d


def extraer_caracteristicas(y, sr=SR):
    """Vector de 81 atributos de un segmento de audio (diccionario ordenado)."""
    import librosa
    y = np.asarray(y, dtype=np.float32)
    if len(y) < N_FFT:
        y = np.pad(y, (0, N_FFT - len(y)))
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP))
    d = caracteristicas_tiempo(y, S)
    d.update(caracteristicas_fft(y, sr, S))
    d.update(caracteristicas_librosa(S, sr))
    return d


# ----------------------------------------------------------------------------
# Clasificador en tiempo real
# ----------------------------------------------------------------------------
class Monitor(threading.Thread):
    """Lee el audio, clasifica cada bloque de k s y mantiene las estadísticas."""

    def __init__(self, ruta_modelo, fuente, simulado=False, umbral=None, dir_log=None):
        super().__init__(daemon=True)
        paq = joblib.load(ruta_modelo)
        self.modelo, self.atributos = paq["modelo"], paq["atributos"]
        self.clases = list(paq["clases"])
        self.k = float(paq["k"])
        self.umbral = float(umbral if umbral is not None else paq.get("umbral", 0.55))
        self.catalogo = paq.get("catalogo") or self._catalogo_csv()
        self.fuente, self.simulado = fuente, simulado
        self.bloque_bytes = int(round(self.k * SR)) * 2
        self.lock = threading.Lock()
        self.inicio = None
        self.segmentos = deque(maxlen=2400)
        self.n = 0
        self.emisiones = []
        self.actual = None
        self.estado_conexion = "conectando"
        self.ms_proceso = deque(maxlen=200)
        eslog = sorted(c for c in self.clases if c != "OTROS")
        self.stats = {c: {"veces": 0, "tiempo": 0.0, "ultima": None} for c in eslog}
        self.dir_log = Path(dir_log or RAIZ / "resultados" / "12_tiempo_real")
        self.dir_log.mkdir(parents=True, exist_ok=True)
        sello = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_seg = self.dir_log / f"segmentos_{sello}.csv"
        self.log_emi = self.dir_log / f"emisiones_{sello}.csv"
        with open(self.log_seg, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["indice", "hora_inicio", "hora_fin", "clase", "probabilidad",
                                    "clase_modelo", "ms_proceso"])
        with open(self.log_emi, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["eslogan", "marca", "hora_inicio", "hora_fin", "duracion_s",
                                    "bloques", "probabilidad_media"])

    @staticmethod
    def _catalogo_csv():
        ruta = RAIZ / "catalogo_eslogans.csv"
        if not ruta.exists():
            return {}
        df = pd.read_csv(ruta, dtype=str).fillna("")
        return {r.codigo: {"marca": r.marca, "eslogan": r.eslogan} for r in df.itertuples()}

    def comando(self):
        cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error"]
        if self.simulado:
            cmd += ["-re", "-i", str(self.fuente)]
        else:
            cmd += ["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "10",
                    "-rw_timeout", "20000000", "-i", self.fuente]
        return cmd + ["-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"]

    def run(self):
        while True:
            try:
                proc = subprocess.Popen(self.comando(), stdout=subprocess.PIPE,
                                        stderr=subprocess.DEVNULL, bufsize=self.bloque_bytes * 4)
                self.estado_conexion = "conectado"
                while True:
                    datos = proc.stdout.read(self.bloque_bytes)
                    if len(datos) < self.bloque_bytes:
                        break
                    y = np.frombuffer(datos, dtype=np.int16).astype(np.float32) / 32768.0
                    self.procesar(y)
                proc.kill()
            except Exception as exc:  # error de red, ffmpeg, etc.
                print(f"[monitor] {exc}", flush=True)
            self.estado_conexion = "fin del archivo" if self.simulado else "reconectando"
            if self.simulado:
                return
            time.sleep(3)

    def procesar(self, y):
        t0 = time.perf_counter()
        x = pd.DataFrame([extraer_caracteristicas(y)])[self.atributos]
        proba = self.modelo.predict_proba(x)[0]
        i = int(proba.argmax())
        clase_modelo, p = self.clases[i], float(proba[i])
        clase = clase_modelo if p >= self.umbral else "OTROS"
        ms = 1000 * (time.perf_counter() - t0)
        with self.lock:
            if self.inicio is None:
                self.inicio = datetime.now() - timedelta(seconds=self.k)
            ini = self.inicio + timedelta(seconds=self.n * self.k)
            fin = ini + timedelta(seconds=self.k)
            seg = {"i": self.n, "ini": ini.strftime("%H:%M:%S.%f")[:-3], "clase": clase,
                   "p": round(p, 3), "t": round(self.n * self.k, 3)}
            self.segmentos.append(seg)
            self.ms_proceso.append(ms)
            self.n += 1
            self._emision(clase, p, ini, fin)
        with open(self.log_seg, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([seg["i"], seg["ini"], fin.strftime("%H:%M:%S.%f")[:-3], clase,
                                    round(p, 4), clase_modelo, round(ms, 1)])

    def _emision(self, clase, p, ini, fin):
        """Une bloques consecutivos del mismo eslogan en una emisión."""
        a = self.actual
        if a and a["clase"] == clase:
            a["fin"], a["bloques"], a["suma_p"] = fin, a["bloques"] + 1, a["suma_p"] + p
            if a["bloques"] == MIN_BLOQUES_EMISION:
                self._contar(a)
            elif a["bloques"] > MIN_BLOQUES_EMISION:
                self.stats[clase]["tiempo"] += self.k
            return
        if a and a["bloques"] >= MIN_BLOQUES_EMISION:
            self._cerrar(a)
        self.actual = None
        if clase != "OTROS":
            self.actual = {"clase": clase, "ini": ini, "fin": fin, "bloques": 1, "suma_p": p}

    def _contar(self, a):
        s = self.stats[a["clase"]]
        s["veces"] += 1
        s["tiempo"] += self.k * a["bloques"]
        s["ultima"] = a["ini"].strftime("%H:%M:%S")

    def _cerrar(self, a):
        dur = (a["fin"] - a["ini"]).total_seconds()
        marca = self.catalogo.get(a["clase"], {}).get("marca", "")
        e = {"clase": a["clase"], "marca": marca, "ini": a["ini"].strftime("%H:%M:%S"),
             "fin": a["fin"].strftime("%H:%M:%S"), "dur": round(dur, 1),
             "p": round(a["suma_p"] / a["bloques"], 3),
             "t": round((a["ini"] - self.inicio).total_seconds(), 1)}
        self.emisiones.append(e)
        with open(self.log_emi, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([e["clase"], marca, a["ini"].strftime("%H:%M:%S.%f")[:-3],
                                    a["fin"].strftime("%H:%M:%S.%f")[:-3], e["dur"], a["bloques"], e["p"]])

    def estado(self, desde=-1):
        with self.lock:
            segs = [s for s in self.segmentos if s["i"] > desde]
            ahora = self.inicio + timedelta(seconds=self.n * self.k) if self.inicio else None
            emis = list(self.emisiones)
            a = self.actual
            if a and a["bloques"] >= MIN_BLOQUES_EMISION:
                emis = emis + [{"clase": a["clase"], "marca": self.catalogo.get(a["clase"], {}).get("marca", ""),
                                "ini": a["ini"].strftime("%H:%M:%S"), "fin": a["fin"].strftime("%H:%M:%S"),
                                "dur": round((a["fin"] - a["ini"]).total_seconds(), 1),
                                "p": round(a["suma_p"] / a["bloques"], 3), "en_curso": True,
                                "t": round((a["ini"] - self.inicio).total_seconds(), 1)}]
            stats_ = [{"codigo": c, "marca": self.catalogo.get(c, {}).get("marca", c),
                       "eslogan": self.catalogo.get(c, {}).get("eslogan", ""),
                       "veces": s["veces"], "tiempo": round(s["tiempo"], 1), "ultima": s["ultima"]}
                      for c, s in self.stats.items()]
            return {
                "fuente": "Archivo local (simulación)" if self.simulado else "RPP Noticias en vivo",
                "conexion": self.estado_conexion, "k": self.k, "umbral": self.umbral,
                "inicio": self.inicio.strftime("%H:%M:%S") if self.inicio else None,
                "fecha": self.inicio.strftime("%d/%m/%Y") if self.inicio else None,
                "ahora": ahora.strftime("%H:%M:%S") if ahora else None,
                "transcurrido": round(self.n * self.k, 1), "bloques": self.n,
                "ms_por_bloque": round(float(np.mean(self.ms_proceso)), 1) if self.ms_proceso else None,
                "segmentos": segs, "emisiones": emis[-200:], "estadisticas": stats_,
            }


# ----------------------------------------------------------------------------
# Servidor web
# ----------------------------------------------------------------------------
def crear_app(monitor, audio_src):
    app = Flask(__name__)

    @app.get("/")
    def inicio():
        clases = [{"codigo": c, "marca": monitor.catalogo.get(c, {}).get("marca", c)}
                  for c in sorted(monitor.stats)]
        html = PAGINA.replace("__CLASES__", json.dumps(clases, ensure_ascii=False)) \
                     .replace("__AUDIO__", audio_src).replace("__GRUPO__", GRUPO) \
                     .replace("__MINB__", str(MIN_BLOQUES_EMISION))
        return Response(html, mimetype="text/html")

    @app.get("/api/estado")
    def api_estado():
        return jsonify(monitor.estado(int(request.args.get("desde", -1))))

    @app.get("/api/salud")
    def salud():
        return jsonify({"ok": True, "conexion": monitor.estado_conexion, "bloques": monitor.n})

    @app.get("/audio-local")
    def audio_local():
        return send_file(Path(monitor.fuente).resolve(), conditional=True)

    return app


PAGINA = r"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Eslóganes en tiempo real · RPP Noticias</title>
<style>
:root{--azul:#257de0;--tinta:#191919;--tinta2:#5f6368;--borde:#e3e6ea;--fondo:#f5f7fa;--otros:#3a3a3a}
*{box-sizing:border-box} body{margin:0;font-family:"Segoe UI",system-ui,-apple-system,sans-serif;color:var(--tinta);background:var(--fondo)}
header{background:#0f2f57;color:#fff;padding:14px 24px;display:flex;justify-content:space-between;align-items:center;gap:16px;flex-wrap:wrap}
header h1{font-size:20px;margin:0;font-weight:600} header .sub{font-size:13px;opacity:.8}
main{max-width:1180px;margin:0 auto;padding:18px 20px 40px}
.fila{display:grid;grid-template-columns:1.2fr 1fr;gap:16px}
.card{background:#fff;border:1px solid var(--borde);border-radius:10px;padding:14px 16px}
.card h2{font-size:13px;text-transform:uppercase;letter-spacing:.04em;color:var(--tinta2);margin:0 0 10px;font-weight:600}
audio{width:100%} .nota{font-size:12px;color:var(--tinta2);margin-top:6px}
.reloj{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}
.reloj div{background:var(--fondo);border-radius:8px;padding:8px 10px}
.reloj b{display:block;font:600 20px/1.2 Consolas,"SF Mono",monospace} .reloj span{font-size:12px;color:var(--tinta2)}
.ahora{margin-top:10px;display:flex;align-items:center;gap:10px;font-size:14px}
.chip{display:inline-flex;align-items:center;gap:6px;padding:3px 10px;border-radius:999px;font-weight:600;font-size:13px}
.punto{width:9px;height:9px;border-radius:50%;background:#bbb;display:inline-block}
.conectado .punto{background:#0ca30c} .linea{position:relative;height:74px;margin-top:6px;border-bottom:2px solid #cfd5dc;overflow:hidden}
.bloque{position:absolute;bottom:0;height:46px;border-right:1px solid #fff;display:flex;align-items:center;justify-content:center;
font:600 11px/1 "Segoe UI",sans-serif;overflow:hidden;white-space:nowrap;cursor:default}
.bloque.otros{height:12px;background:var(--otros)}
.ejes{position:relative;height:18px;font:11px Consolas,monospace;color:var(--tinta2)} .ejes span{position:absolute;transform:translateX(-50%)}
.sesion{position:relative;height:30px;background:var(--fondo);border-radius:6px;margin-top:6px}
.marca-sesion{position:absolute;top:3px;height:24px;width:4px;border-radius:2px}
table{width:100%;border-collapse:collapse;font-size:14px}
th{text-align:left;font-size:12px;color:var(--tinta2);font-weight:600;border-bottom:1px solid var(--borde);padding:6px 8px}
td{padding:7px 8px;border-bottom:1px solid #f0f2f4} td.num{text-align:right;font-variant-numeric:tabular-nums}
.barra{height:8px;border-radius:4px;background:var(--azul);min-width:2px}
.lista{max-height:300px;overflow:auto;font-size:13px} .lista div{display:grid;grid-template-columns:150px 1fr 60px 60px;gap:8px;padding:6px 4px;border-bottom:1px solid #f0f2f4}
.lista .h{font-family:Consolas,monospace;color:var(--tinta2)}
.leyenda{display:flex;flex-wrap:wrap;gap:6px 14px;font-size:12px;margin-top:8px;color:var(--tinta2)}
.leyenda i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:5px;vertical-align:-2px}
footer{text-align:right;font-size:13px;color:var(--tinta2);margin-top:18px}
#tip{position:fixed;pointer-events:none;background:#191919;color:#fff;font-size:12px;padding:6px 8px;border-radius:6px;display:none;z-index:9}
.aviso{background:#fff4e5;border:1px solid #f2a600;border-radius:8px;padding:8px 12px;font-size:13px;margin-bottom:12px;display:none}
@media (max-width:820px){.fila{grid-template-columns:1fr}.lista div{grid-template-columns:120px 1fr 50px}}
</style></head><body>
<header><div><h1>Detección de eslóganes en tiempo real · RPP Noticias</h1>
<div class="sub">Examen Final · Analítica de Datos · UNI-FIIS 2026-II</div></div>
<div id="estado" class="chip"><span class="punto"></span><span id="estadoTxt">conectando…</span></div></header>
<main>
<div id="aviso" class="aviso"></div>
<div class="fila">
  <div class="card"><h2>Escuchar la radio</h2>
    <audio id="player" controls preload="none" src="__AUDIO__"></audio>
    <div class="nota">El reproductor y el clasificador leen el mismo audio; puede haber unos segundos de desfase entre lo que se escucha y la línea de tiempo.</div>
  </div>
  <div class="card"><h2>Sesión</h2>
    <div class="reloj"><div><span>Hora de inicio</span><b id="hIni">--:--:--</b></div>
      <div><span>Tiempo transcurrido</span><b id="hTra">00:00:00</b></div>
      <div><span>Hora del audio</span><b id="hAho">--:--:--</b></div></div>
    <div class="ahora">Ahora: <span id="ahoraChip" class="chip" style="background:#eee">—</span><span id="ahoraP" style="color:#5f6368"></span></div>
  </div>
</div>
<div class="card" style="margin-top:16px"><h2>Línea de tiempo de los segmentos (último minuto)</h2>
  <div id="linea" class="linea"></div><div id="ejes" class="ejes"></div>
  <div class="leyenda" id="leyenda"></div>
</div>
<div class="card" style="margin-top:16px"><h2>Emisiones detectadas en toda la sesión</h2>
  <div id="sesion" class="sesion"></div><div id="ejesSesion" class="ejes"></div>
</div>
<div class="fila" style="margin-top:16px">
  <div class="card"><h2>Tiempo de cada eslogan</h2>
    <table><thead><tr><th>Eslogan</th><th>Marca</th><th style="text-align:right">Veces</th><th style="text-align:right">Tiempo</th><th style="width:28%"></th><th>Última</th></tr></thead>
    <tbody id="tabla"></tbody></table></div>
  <div class="card"><h2>Últimas emisiones</h2><div id="lista" class="lista"><div style="display:block;color:#5f6368">Aún no se detecta ningún eslogan.</div></div></div>
</div>
<footer>__GRUPO__</footer>
</main><div id="tip"></div>
<script>
const CLASES = __CLASES__;
const PALETA = ["#257de0","#f47230","#00b894","#f2a600","#ee7fac","#008a17","#6a4ce2","#ec4647"];
const COLOR = {}; CLASES.forEach((c,i)=>{COLOR[c.codigo]={c:PALETA[i%8], trama:i>=8}});
const MARCA = {}; CLASES.forEach(c=>MARCA[c.codigo]=c.marca);
function fondo(cod){const x=COLOR[cod]; if(!x) return "#3a3a3a";
  return x.trama?`repeating-linear-gradient(45deg,${x.c}99,${x.c}99 5px,#ffffff 5px,#ffffff 8px)`:x.c;}
function tinta(cod){const x=COLOR[cod]; if(x&&x.trama) return "#191919";
  const h=(x||{c:"#3a3a3a"}).c.slice(1); const r=parseInt(h.substr(0,2),16),g=parseInt(h.substr(2,2),16),b=parseInt(h.substr(4,2),16);
  return (0.299*r+0.587*g+0.114*b)>150?"#191919":"#ffffff";}
const MIN_BLOQUES = __MINB__;
const hms = s => { s=Math.max(0,Math.round(s)); return [Math.floor(s/3600),Math.floor(s%3600/60),s%60].map(v=>String(v).padStart(2,"0")).join(":"); };
document.getElementById("leyenda").innerHTML = CLASES.map(c=>`<span><i style="background:${fondo(c.codigo)}"></i>${c.codigo} ${c.marca}</span>`).join("")
  + `<span><i style="background:#3a3a3a;height:5px;vertical-align:2px"></i>Otros</span>`
  + `<span><i style="background:#257de0;opacity:.3"></i>Bloque aislado (no cuenta)</span>`;
let segs=[], ultimo=-1, K=0.5;
const tip=document.getElementById("tip");
function mostrarTip(e,txt){tip.innerHTML=txt;tip.style.display="block";tip.style.left=(e.clientX+12)+"px";tip.style.top=(e.clientY+12)+"px";}
document.addEventListener("mousemove",e=>{const t=e.target.closest("[data-tip]"); if(t) mostrarTip(e,t.dataset.tip); else tip.style.display="none";});
function dibujarLinea(){
  const cont=document.getElementById("linea"), W=cont.clientWidth, ventana=60, nmax=Math.round(ventana/K);
  const vis=segs.slice(-nmax); if(!vis.length) return;
  const t0=vis[vis.length-1].t+K-ventana, px=W/ventana;
  let html="", i=0;
  while(i<vis.length){ let j=i; while(j+1<vis.length && vis[j+1].clase===vis[i].clase) j++;
    const a=vis[i], izq=(a.t-t0)*px, ancho=(vis[j].t+K-a.t)*px, otros=a.clase==="OTROS";
    const pm=(vis.slice(i,j+1).reduce((s,x)=>s+x.p,0)/(j-i+1)*100).toFixed(0);
    const corto=!otros && (j-i+1)<MIN_BLOQUES;
    const txt=`${a.ini.slice(0,8)} · ${otros?"Otros":a.clase+" "+(MARCA[a.clase]||"")} · ${(j-i+1)*K} s · p ${pm}%${corto?" · no cuenta como emisión (muy corto)":""}`;
    html+=`<div class="bloque ${otros?"otros":""}" data-tip="${txt}" style="left:${izq}px;width:${Math.max(ancho,1)}px;${otros?"":"background:"+fondo(a.clase)+";color:"+tinta(a.clase)+(corto?";opacity:.3;height:30px":"")}">${!otros&&!corto&&ancho>34?a.clase:""}</div>`;
    i=j+1; }
  cont.innerHTML=html;
  let ej=""; for(let s=0;s<=ventana;s+=10){ const seg=vis.find(x=>x.t>=t0+s-K/2); ej+=`<span style="left:${s*px}px">${s===0?"−60 s":(s===ventana?"ahora":"−"+(ventana-s)+" s")}</span>`;}
  document.getElementById("ejes").innerHTML=ej;
}
function dibujarSesion(st){
  const cont=document.getElementById("sesion"), W=cont.clientWidth, T=Math.max(st.transcurrido,60);
  cont.innerHTML=st.emisiones.map(e=>`<div class="marca-sesion" data-tip="${e.ini} · ${e.clase} ${e.marca} · ${e.dur} s · p ${(e.p*100).toFixed(0)}%" style="left:${Math.min(W-4,e.t/T*W)}px;background:${fondo(e.clase)}"></div>`).join("");
  const ej=[0,.25,.5,.75,1].map(f=>`<span style="left:${f*W}px">${hms(f*T)}</span>`).join("");
  document.getElementById("ejesSesion").innerHTML=ej;
}
async function actualizar(){
  try{
    const r=await fetch("api/estado?desde="+ultimo); const st=await r.json(); K=st.k;
    const e=document.getElementById("estado"); e.className="chip "+(st.conexion==="conectado"?"conectado":"");
    document.getElementById("estadoTxt").textContent=st.fuente+" · "+st.conexion;
    if(st.segmentos.length){segs=segs.concat(st.segmentos).slice(-2400); ultimo=segs[segs.length-1].i;}
    document.getElementById("hIni").textContent=st.inicio||"--:--:--";
    document.getElementById("hTra").textContent=hms(st.transcurrido);
    document.getElementById("hAho").textContent=st.ahora||"--:--:--";
    const u=segs[segs.length-1];
    if(u){const c=document.getElementById("ahoraChip"); const o=u.clase==="OTROS";
      c.textContent=o?"Otros (sin eslogan)":u.clase+" · "+(MARCA[u.clase]||""); c.style.background=o?"#eceff3":fondo(u.clase); c.style.color=o?"#191919":tinta(u.clase);
      document.getElementById("ahoraP").textContent="p = "+(u.p*100).toFixed(0)+" %";}
    const maxT=Math.max(1,...st.estadisticas.map(x=>x.tiempo));
    document.getElementById("tabla").innerHTML=st.estadisticas.map(x=>`<tr><td><span class="chip" style="background:${fondo(x.codigo)};color:${tinta(x.codigo)}">${x.codigo}</span></td>
      <td>${x.marca}</td><td class="num">${x.veces}</td><td class="num">${hms(x.tiempo).slice(3)}</td>
      <td><div class="barra" style="width:${x.tiempo/maxT*100}%"></div></td><td class="num" style="color:#5f6368">${x.ultima||"—"}</td></tr>`).join("");
    if(st.emisiones.length) document.getElementById("lista").innerHTML=st.emisiones.slice().reverse().map(e=>`<div><span class="h">${e.ini}–${e.fin}</span>
      <span><b>${e.clase}</b> ${e.marca}${e.en_curso?" <i style='color:#0ca30c'>(en curso)</i>":""}</span><span>${e.dur} s</span><span>${(e.p*100).toFixed(0)} %</span></div>`).join("");
    dibujarLinea(); dibujarSesion(st);
    document.getElementById("aviso").style.display="none";
  }catch(err){const a=document.getElementById("aviso"); a.textContent="Sin conexión con el servidor; reintentando…"; a.style.display="block";}
}
setInterval(actualizar,1000); actualizar(); window.addEventListener("resize",()=>{dibujarLinea();});
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser(description="Página de eslóganes en tiempo real (RPP)")
    ap.add_argument("--stream", default=os.environ.get("STREAM_URL", STREAM_RPP))
    ap.add_argument("--simular", default=None, help="archivo de audio para probar sin internet")
    ap.add_argument("--modelo", default=str(RAIZ / "modelo" / "modelo_eslogans.joblib"))
    ap.add_argument("--puerto", type=int, default=int(os.environ.get("PORT", 8000)))
    ap.add_argument("--umbral", type=float, default=None)
    a = ap.parse_args()
    if shutil.which("ffmpeg") is None:
        sys.exit("Falta ffmpeg (Windows: winget install Gyan.FFmpeg).")
    if not Path(a.modelo).exists():
        sys.exit(f"No se encontró el modelo {a.modelo}. Ejecute el paso 9 (mainProcess.py).")
    simulado = a.simular is not None
    monitor = Monitor(a.modelo, a.simular if simulado else a.stream, simulado, a.umbral)
    monitor.start()
    app = crear_app(monitor, "audio-local" if simulado else a.stream)
    print(f"Página en http://localhost:{a.puerto}  (k = {monitor.k} s, umbral = {monitor.umbral})")
    app.run(host="0.0.0.0", port=a.puerto, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
