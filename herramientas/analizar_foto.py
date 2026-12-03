r"""Analiza una foto YA GUARDADA (sin cámara): reconoce la fruta, cuenta, madurez y tamaño.

    .\.venv\Scripts\python herramientas/analizar_foto.py data/imagenes/mangos.jpg
    .\.venv\Scripts\python herramientas/analizar_foto.py mangos.jpg --sin-ventana
    .\.venv\Scripts\python herramientas/analizar_foto.py cedula_juntas_1.jpeg --preguntar
    .\.venv\Scripts\python herramientas/analizar_foto.py cedula_juntas_1.jpeg --voz
    .\.venv\Scripts\python herramientas/analizar_foto.py ultima --voz     # la foto más reciente

Imprime el resumen en la terminal, guarda la imagen del resultado en
resultados/detecciones/ y (salvo --sin-ventana) la muestra en una ventana. Con
--preguntar, después se pueden hacer preguntas en español sobre la foto ("salir" termina).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agrovision import config as cfg, resumen              # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Analiza una foto guardada (sin cámara)")
    ap.add_argument("foto", help="ruta de la foto, el nombre si está en data/imagenes, o «ultima» (la más reciente)")
    ap.add_argument("--sin-ventana", action="store_true", help="no abrir la ventana con el resultado")
    ap.add_argument("--preguntar", action="store_true",
                    help="después del resumen, hacer preguntas en lenguaje natural sobre la foto")
    ap.add_argument("--voz", action="store_true",
                    help="después del resumen, preguntas POR VOZ (ENTER y hablar; responde en voz alta)")
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    ruta = cfg.resolver_foto(a.foto)
    if not ruta.is_file():
        print(f"No existe la foto '{a.foto}'. Disponibles en data/imagenes:")
        for p in cfg.listar_imagenes(cfg.DIR_IMAGENES):
            print("  ", p.name)
        return 1

    cfg.crear_estructura()
    print(f"Analizando {ruta.name}...")
    analisis = resumen.analizar_foto(ruta)
    print(resumen.texto_resumen(analisis))
    resumen.guardar_resumen(analisis)
    salida = resumen.guardar_imagen_resultado(analisis)
    print(f"\nImagen del resultado guardada en: {salida}")
    if not a.sin_ventana:
        from agrovision.captura import mostrar_ventana
        if a.voz or a.preguntar:
            print("Mírela y ciérrela (cualquier tecla o la X) para pasar a las preguntas.")
        mostrar_ventana(resumen.imagen_resultado(analisis), "AgroVision - resultado (cualquier tecla para cerrar)")
    if a.voz:
        from agrovision import consultas, voz
        voz.conversar_por_voz(consultas.Resultados.desde_analisis(analisis))
    elif a.preguntar:
        from agrovision import consultas
        consultas.conversar_en_terminal(consultas.Resultados.desde_analisis(analisis))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
