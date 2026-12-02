r"""Mide la conversación por VOZ: cada pregunta de evaluación se dice en voz alta (voz
sintética de Piper), se transcribe con Whisper y se responde; se comprueba que la
respuesta traiga los datos correctos (como ``evaluar_consultas.py``).

Opcionalmente se agrega ruido de fondo (``--ruido 15`` = relación señal/ruido de 15 dB,
como un salón con murmullo). La voz sintética es más clara que una persona en un salón:
estas cifras son un techo; con personas reales conviene probar en el lugar.

    .\.venv\Scripts\python herramientas/evaluar_voz.py
    .\.venv\Scripts\python herramientas/evaluar_voz.py --ruido 15 --errores
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from agrovision import consultas as nl, voz        # noqa: E402
import evaluar_consultas as ev                    # noqa: E402


def con_ruido(audio: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Ruido de fondo tipo murmullo (ruido rosa) con la relación señal/ruido pedida."""
    blanco = rng.standard_normal(len(audio))
    rosa = np.cumsum(blanco)
    rosa = rosa - np.convolve(rosa, np.ones(400) / 400, mode="same")          # sin la deriva lenta
    rosa /= np.std(rosa) + 1e-9
    p_senal = np.mean(audio ** 2) + 1e-12
    escala = np.sqrt(p_senal / (10 ** (snr_db / 10)))
    return (audio + escala * rosa).astype(np.float32)


def _mismas_frutas(texto: str) -> str:
    """Sinónimos de una fruta como la misma palabra: si Whisper oye «bananas» en vez de
    «bananos», la respuesta usa esa palabra y sigue siendo correcta."""
    t = ev._normal(texto)
    for forma, canon in (("platanos", "bananos"), ("platano", "banano"), ("bananas", "bananos"),
                         ("banana", "banano"), ("guineos", "bananos"), ("guineo", "banano"),
                         ("jitomates", "tomates"), ("jitomate", "tomate")):
        t = t.replace(forma, canon)
    return t


def cumple_voz(respuesta: str, contiene: str, no_contiene: str = "") -> bool:
    return ev.cumple(_mismas_frutas(respuesta), _mismas_frutas(contiene), _mismas_frutas(no_contiene))


def evaluar(grupos, ruido_db: float | None = None, limite: int | None = None) -> pd.DataFrame:
    boca, oido = voz.Boca(), voz.Oido()
    rng = np.random.default_rng(0)
    filas = []
    for grupo in grupos:
        preguntas = pd.read_csv(ev.DIR_DATOS / f"preguntas_{grupo}.csv", encoding="utf-8", dtype=str,
                                keep_default_na=False)
        if limite:
            preguntas = preguntas.head(limite)
        for p in preguntas.itertuples():
            R = nl.Resultados.desde_csv(ev.DIR_DATOS / f"{p.escena}.csv")
            audio, fr = boca.sintetizar(p.pregunta)
            x = voz.a_16k(audio, fr)
            if ruido_db is not None:
                x = con_ruido(x, ruido_db, rng)
            t0 = time.time()
            oido_txt = oido.transcribir(x)
            seg = time.time() - t0
            respuesta = nl.Conversacion(R).preguntar(oido_txt)
            filas.append({"grupo": grupo, "pregunta": p.pregunta, "transcripcion": oido_txt,
                          "igual": nl.normalizar(oido_txt) == nl.normalizar(p.pregunta),
                          "ok": cumple_voz(respuesta, p.contiene, p.no_contiene), "segundos": seg,
                          "respuesta": respuesta})
    return pd.DataFrame(filas)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split(chr(10))[0])
    ap.add_argument("--ruido", type=float, default=None, help="relación señal/ruido en dB (p. ej. 15)")
    ap.add_argument("--grupo", choices=ev.GRUPOS + ["todos"], default="todos")
    ap.add_argument("--limite", type=int, default=None, help="solo las primeras N preguntas de cada grupo")
    ap.add_argument("--errores", action="store_true")
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    grupos = ev.GRUPOS if a.grupo == "todos" else [a.grupo]
    d = evaluar(grupos, a.ruido, a.limite)
    n = len(d)
    titulo = "sin ruido" if a.ruido is None else f"con ruido de fondo (señal/ruido {a.ruido:g} dB)"
    print(f"VOZ {titulo}: {n} preguntas dichas en voz alta (voz sintética)")
    print(f"  transcripción idéntica a la pregunta : {d['igual'].sum()}/{n} ({100 * d['igual'].mean():.1f} %)")
    print(f"  respuesta con los datos correctos    : {d['ok'].sum()}/{n} ({100 * d['ok'].mean():.1f} %)")
    print(f"  tiempo de transcripción              : {d['segundos'].median():.2f} s (mediana)")
    if a.errores:
        for r in d[~d["ok"]].itertuples():
            print(f"  ✗ dijo: {r.pregunta}\n    oyó : {r.transcripcion}\n    resp: {r.respuesta[:150]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
