r"""Preguntas en lenguaje natural (español) sobre los frutos de una foto.

Analiza la foto (reconoce cada fruto, su madurez y su tamaño) y luego responde
preguntas escritas como se hablan, sin internet: "¿cuántas manzanas hay?", "¿cuánto
mide el plátano?", "¿cuál es el mango más grande?", "¿dónde está la manzana verde?",
"¿qué porcentaje está maduro?", "¿cuál debo comer primero?", "resume la foto"...

    .\.venv\Scripts\python herramientas/preguntar.py cedula_juntas_1.jpeg
    .\.venv\Scripts\python herramientas/preguntar.py cedula_juntas_1.jpeg -p "¿cuántas manzanas hay?" -p "¿y cuánto miden?"

Sin ``-p`` se abre una conversación en la terminal (``salir`` para terminar); con ``-p``
se responden esas preguntas en orden (la conversación recuerda de qué se venía hablando).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agrovision import config as cfg, consultas, resumen   # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Preguntas en lenguaje natural sobre los frutos de una foto")
    ap.add_argument("foto", help="ruta de la foto, o solo el nombre si está en data/imagenes")
    ap.add_argument("-p", "--pregunta", action="append", default=[], help="pregunta (se puede repetir)")
    ap.add_argument("--sin-resumen", action="store_true", help="no imprimir el resumen del análisis")
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    ruta = Path(a.foto)
    if not ruta.exists():
        ruta = cfg.ruta_imagen(a.foto)
    if not ruta.exists():
        print(f"No existe la foto '{a.foto}'. Disponibles en data/imagenes:")
        for p in cfg.listar_imagenes(cfg.DIR_IMAGENES):
            print("  ", p.name)
        return 1
    print(f"Analizando {ruta.name}...")
    analisis = resumen.analizar_foto(ruta)
    if not a.sin_resumen:
        print(resumen.texto_resumen(analisis))
    resultados = consultas.Resultados.desde_analisis(analisis)
    if a.pregunta:
        conv = consultas.Conversacion(resultados)
        for p in a.pregunta:
            print(f"\nPregunta: {p}\nRespuesta: {conv.preguntar(p)}")
        return 0
    consultas.conversar_en_terminal(resultados)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
