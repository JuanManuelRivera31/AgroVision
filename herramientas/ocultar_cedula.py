r"""Tapa los datos personales de la cédula (nombre, número, foto y código QR) en fotos.

La cédula sirve de referencia para medir, pero es un documento con datos personales.
Esta herramienta rellena el interior de la tarjeta con su mismo color claro y deja el
borde, que es lo único que usa el sistema: la escala medida no cambia (lo comprueban
las pruebas). Las fotos que toma ``tomar_foto.py`` y las que agrega
``entrenar_con_fotos.py`` ya se tapan solas; esta herramienta es para fotos copiadas a
mano en ``data/imagenes``.

    .\.venv\Scripts\python herramientas/ocultar_cedula.py                # todas las de data/imagenes
    .\.venv\Scripts\python herramientas/ocultar_cedula.py foto1.jpg ...  # solo esas

Las fotos se modifican EN SU SITIO: si quiere conservar el original, guarde una copia
fuera del proyecto antes de ejecutarla.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agrovision import config as cfg                # noqa: E402
from agrovision import procesamiento as proc       # noqa: E402
from agrovision import referencia as ref           # noqa: E402

EXTENSIONES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def guardar_como_original(ruta: Path, img: np.ndarray) -> None:
    """Guarda con el mismo formato (JPEG en calidad alta para no degradar la foto)."""
    params = [cv2.IMWRITE_JPEG_QUALITY, 95] if ruta.suffix.lower() in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ruta.suffix, img, params)
    if not ok:
        raise ValueError(f"No se pudo guardar {ruta}")
    buf.tofile(str(ruta))


def ocultar_en_archivo(ruta: Path) -> bool:
    """Tapa la cédula de una foto (en su sitio). True si había cédula."""
    img = proc.cargar_imagen(ruta)
    tapada, tarjeta = ref.ocultar_datos_tarjeta(img)
    if tarjeta is None:
        return False
    guardar_como_original(ruta, tapada)
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split(chr(10))[0])
    ap.add_argument("fotos", nargs="*", help="fotos a tapar (por defecto, todas las de data/imagenes)")
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    rutas = [Path(f) for f in a.fotos] or sorted(p for p in cfg.DIR_IMAGENES.iterdir()
                                                  if p.suffix.lower() in EXTENSIONES)
    tapadas = 0
    for ruta in rutas:
        if not ruta.is_file():
            print(f"No existe: {ruta}")
            continue
        if ocultar_en_archivo(ruta):
            tapadas += 1
            print(f"  tapada: {ruta.name}")
    print(f"{tapadas} de {len(rutas)} fotos tenían cédula y quedaron tapadas.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
