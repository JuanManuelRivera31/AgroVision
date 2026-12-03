r"""Preguntas en lenguaje natural (español) sobre los frutos de una foto: escritas o POR VOZ.

Analiza la foto (reconoce cada fruto, su madurez y su tamaño) y luego responde preguntas
como se hablan, sin internet: "¿cuántas manzanas hay?", "¿cuánto mide el plátano?",
"¿cuál es el mango más grande?", "¿dónde está la manzana verde?", "¿qué porcentaje está
maduro?", "¿cuál debo comer primero?", "resume la foto"...

    .\.venv\Scripts\python herramientas/preguntar.py cedula_juntas_1.jpeg --voz            # ENTER y hablar
    .\.venv\Scripts\python herramientas/preguntar.py cedula_juntas_1.jpeg --manos-libres   # solo hablar
    .\.venv\Scripts\python herramientas/preguntar.py cedula_juntas_1.jpeg                  # escribiendo
    .\.venv\Scripts\python herramientas/preguntar.py ultima --voz       # la foto más reciente (p. ej. la recién tomada)
    .\.venv\Scripts\python herramientas/preguntar.py cedula_juntas_1.jpeg -p "¿cuántas manzanas hay?" -p "¿y cuánto miden?"

Por voz: se pregunta al micrófono y el sistema responde en voz alta (y en pantalla). Con
``--voz`` se presiona ENTER antes de hablar (lo más seguro en un salón con ruido); con
``--manos-libres`` escucha sin parar. «salir» (dicho o escrito) termina. Con ``-p`` se
responden esas preguntas en orden (con ``--voz`` además se dicen en voz alta).

Otro micrófono (p. ej. unos audífonos con micrófono): ``--dispositivos`` los lista y
``--microfono <número o parte del nombre>`` elige uno.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agrovision import config as cfg, consultas, resumen   # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Preguntas en lenguaje natural (texto o voz) sobre una foto")
    ap.add_argument("foto", nargs="?",
                    help="ruta de la foto, el nombre si está en data/imagenes, o «ultima» (la más reciente)")
    ap.add_argument("-p", "--pregunta", action="append", default=[], help="pregunta (se puede repetir)")
    ap.add_argument("--voz", action="store_true", help="preguntar hablando (ENTER y hablar) y oír la respuesta")
    ap.add_argument("--manos-libres", action="store_true", help="por voz, escuchando sin parar")
    ap.add_argument("--microfono", help="micrófono a usar: número o parte del nombre (ver --dispositivos)")
    ap.add_argument("--dispositivos", action="store_true", help="listar los micrófonos y salir")
    ap.add_argument("--sin-resumen", action="store_true", help="no imprimir el resumen del análisis")
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    if a.dispositivos:
        from agrovision import voz
        import sounddevice as sd
        actual = sd.query_devices(kind="input")["name"]
        print("Micrófonos disponibles (use --microfono <número o parte del nombre>):")
        for i, nombre in voz.microfonos():
            print(f"  {i:3d}  {nombre}" + ("   <- predeterminado" if nombre == actual else ""))
        return 0
    if a.microfono:
        from agrovision import voz
        voz.MICROFONO = voz.elegir_microfono(a.microfono)
    ruta = cfg.resolver_foto(a.foto or "ultima")          # sin foto: la más reciente
    if not ruta.is_file():
        print(f"No existe la foto '{a.foto}'. Disponibles en data/imagenes:")
        for p in cfg.listar_imagenes(cfg.DIR_IMAGENES):
            print("  ", p.name)
        return 1
    print(f"Analizando {ruta.name}...")
    analisis = resumen.analizar_foto(ruta)
    if not a.sin_resumen:
        print(resumen.texto_resumen(analisis))
    resultados = consultas.Resultados.desde_analisis(analisis)
    por_voz = a.voz or a.manos_libres
    if a.pregunta:
        conv = consultas.Conversacion(resultados)
        boca = None
        if por_voz:
            from agrovision import voz
            boca = voz.Boca()
        for p in a.pregunta:
            r = conv.preguntar(p)
            print(f"\nPregunta: {p}\nRespuesta: {r}")
            if boca is not None:
                boca.decir(r)
        return 0
    if por_voz:
        from agrovision import voz
        voz.conversar_por_voz(resultados, manos_libres=a.manos_libres)
    else:
        consultas.conversar_en_terminal(resultados)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
