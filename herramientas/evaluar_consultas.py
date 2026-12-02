r"""Mide qué tan bien responde el sistema de consultas en lenguaje natural.

Cada pregunta de ``tests/datos/consultas/preguntas_*.csv`` se hace sobre una escena fija
(tabla de resultados de una foto real guardada en ``tests/datos/consultas/<escena>.csv``)
y se comprueba:

* **Intención**: si se entendió QUÉ se pregunta (conteo, medida, madurez, posición...).
* **Respuesta**: si la respuesta trae los datos correctos. ``contiene`` lista lo que debe
  aparecer (separado por ``|``; alternativas con ``~``; ``num:7.9`` = ese número con ±0.11).

Hay dos grupos: ``desarrollo`` (con el que se ajustaron las reglas) y ``prueba`` (escrito
aparte y medido al final, sin ajustar las reglas con él).

    .\.venv\Scripts\python herramientas/evaluar_consultas.py              # los dos grupos
    .\.venv\Scripts\python herramientas/evaluar_consultas.py --grupo prueba --errores
"""
from __future__ import annotations

import argparse
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agrovision import consultas as nl          # noqa: E402

DIR_DATOS = Path(__file__).resolve().parent.parent / "tests" / "datos" / "consultas"


def _normal(texto: str) -> str:
    t = unicodedata.normalize("NFD", str(texto).lower())
    return "".join(ch for ch in t if unicodedata.category(ch) != "Mn")


def cumple(respuesta: str, contiene: str, no_contiene: str = "") -> bool:
    r = _normal(respuesta)
    numeros = [float(x.replace(",", ".")) for x in re.findall(r"\d+(?:,\d+)?", r)]
    for item in [i for i in str(contiene or "").split("|") if i.strip()]:
        ok = False
        for alt in item.split("~"):
            alt = alt.strip()
            if alt.startswith("num:"):
                v = float(alt[4:])
                ok = any(abs(n - v) <= 0.11 for n in numeros)
            else:
                ok = _normal(alt) in r
            if ok:
                break
        if not ok:
            return False
    for item in [i for i in str(no_contiene or "").split("|") if i.strip() and i != "nan"]:
        if _normal(item) in r:
            return False
    return True


def evaluar(grupo: str) -> pd.DataFrame:
    preguntas = pd.read_csv(DIR_DATOS / f"preguntas_{grupo}.csv", encoding="utf-8", dtype=str,
                            keep_default_na=False)
    escenas = {}
    filas = []
    for p in preguntas.itertuples():
        if p.escena not in escenas:
            escenas[p.escena] = nl.Resultados.desde_csv(DIR_DATOS / f"{p.escena}.csv")
        partes = nl._dividir(p.pregunta)
        intencion = nl.interpretar(partes[0]).intencion
        respuesta = nl.Conversacion(escenas[p.escena]).preguntar(p.pregunta)
        filas.append({"escena": p.escena, "pregunta": p.pregunta, "esperada": p.intencion,
                      "intencion": intencion, "ok_intencion": intencion == p.intencion,
                      "ok_respuesta": cumple(respuesta, p.contiene, p.no_contiene),
                      "contiene": p.contiene, "respuesta": respuesta})
    d = pd.DataFrame(filas)
    d["ok"] = d["ok_intencion"] & d["ok_respuesta"]
    return d


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split(chr(10))[0])
    ap.add_argument("--grupo", choices=["desarrollo", "prueba", "validacion", "final", "todos"], default="todos")
    ap.add_argument("--errores", action="store_true", help="mostrar cada pregunta que falló")
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    grupos = ["desarrollo", "prueba", "validacion", "final"] if a.grupo == "todos" else [a.grupo]
    for g in grupos:
        d = evaluar(g)
        n = len(d)
        print(f"\n== {g.upper()}: {n} preguntas")
        print(f"  intención bien entendida : {d['ok_intencion'].sum()}/{n} ({100 * d['ok_intencion'].mean():.1f} %)")
        print(f"  respuesta con datos bien : {d['ok_respuesta'].sum()}/{n} ({100 * d['ok_respuesta'].mean():.1f} %)")
        print(f"  las dos cosas bien       : {d['ok'].sum()}/{n} ({100 * d['ok'].mean():.1f} %)")
        por = d.groupby("esperada")["ok"].agg(["sum", "count"])
        print("  por intención: " + ", ".join(f"{i} {int(s)}/{int(k)}" for i, (s, k) in por.iterrows()))
        if a.errores:
            for r in d[~d["ok"]].itertuples():
                print(f"\n  ✗ [{r.escena}] {r.pregunta}\n    esperada {r.esperada}, entendida {r.intencion}; "
                      f"debe contener: {r.contiene}\n    respuesta: {r.respuesta}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
