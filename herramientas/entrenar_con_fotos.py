r"""Agrega fotos propias al entrenamiento del reconocedor de frutas y lo vuelve a entrenar.

Es la forma de SEGUIR ENTRENANDO el sistema con fotos de las frutas objetivo. Cuantas más
fotos propias (con la misma cámara, la cédula y el lugar donde se va a usar), mejor
reconoce. Lo que más ayuda hoy: fotos de MANZANAS y de MANGOS, y fotos con frutas mezcladas.

Fotos de UNA sola fruta (lo más fácil; 5 a 10 fotos por fruta, en distintas posiciones):

    .\.venv\Scripts\python herramientas/entrenar_con_fotos.py --fruta manzana data/imagenes/foto_2026*.png

Fotos con frutas MEZCLADAS (el sistema propone la fruta de cada objeto y usted corrige):

    .\.venv\Scripts\python herramientas/entrenar_con_fotos.py --fruta mezcla foto_mezcla_1.png

Para cada foto se abre una ventana con las cajas propuestas, numeradas, y en la terminal:

* ENTER        -> aceptar todas las cajas tal como se proponen
* 1 3 4        -> aceptar solo esas cajas (las demás se toman como "no es fruta")
* 2=mango 5=x  -> (en fotos mezcladas) corregir la fruta de una caja; x = no es fruta
* s            -> saltar esta foto

Un fruto que no tenga caja no importa para entrenar (simplemente no se usa). Al final se
agregan las cajas a ``data/anotaciones_cajas.csv`` (y la fruta de la foto a
``data/referencias_frutas.csv``) y se reentrena el reconocedor; solo se miden las fotos
nuevas (las demás vienen de la caché). Con ``--sin-ventana`` se aceptan las propuestas sin
preguntar (conviene revisar después la imagen que se guarda en resultados/entrenamiento/).
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agrovision import config as cfg                # noqa: E402
from agrovision import procesamiento as proc       # noqa: E402
from agrovision import reconocimiento as rec       # noqa: E402
from agrovision import referencia as ref           # noqa: E402
from agrovision import segmentacion as seg         # noqa: E402
from agrovision.evaluacion import iou              # noqa: E402
from ocultar_cedula import ocultar_en_archivo      # noqa: E402

ATAJOS = {"t": "tomate", "b": "banano", "p": "banano", "m": "mango", "z": "manzana", "x": rec.NO_FRUTA}


def proponer(img: np.ndarray, fruta: str, modelo, columnas) -> list[tuple]:
    """Cajas propuestas [(x, y, w, h, fruta)] en píxeles de ``img`` (resolución de trabajo)."""
    tarjeta = ref.detectar_tarjeta(img)
    excluir = tarjeta.mascara(img.shape) if tarjeta else None
    if fruta == "mezcla":
        det = rec.detectar_frutas(img, modelo, columnas, tarjeta=tarjeta)
        return [(*o.deteccion.bbox, o.fruta) for o in det.objetos]
    propias = [d.bbox for d in seg.segmentar(img, cfg.cargar_perfil(fruta).segmentacion, excluir).detecciones]
    genericas = [d.bbox for d in seg.segmentar_fondo(img, None, excluir).detecciones]
    genericas = [g for g in genericas if all(iou(g, p) < 0.3 for p in propias)]
    return [(*b, fruta) for b in propias + genericas]


def vista(img: np.ndarray, cajas: list) -> np.ndarray:
    v = img.copy()
    for k, (x, y, w, h, f) in enumerate(cajas, start=1):
        cv2.rectangle(v, (x, y), (x + w, y + h), (0, 255, 0), 3)
        texto = f"{k} {f}"
        cv2.putText(v, texto, (x + 6, y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5)
        cv2.putText(v, texto, (x + 6, y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
    return v


def interpretar(respuesta: str, cajas: list) -> list | None:
    """Aplica la respuesta del usuario. None = saltar la foto."""
    r = respuesta.strip().lower()
    if r == "s":
        return None
    if not r:
        return cajas
    elegidas, cambios = set(), {}
    for parte in r.replace(",", " ").split():
        if "=" in parte:
            num, f = parte.split("=", 1)
            cambios[int(num)] = ATAJOS.get(f, f)
        elif parte.isdigit():
            elegidas.add(int(parte))
    salida = []
    for k, (x, y, w, h, f) in enumerate(cajas, start=1):
        if k in cambios:
            salida.append((x, y, w, h, cambios[k]))
        elif not elegidas or k in elegidas:
            salida.append((x, y, w, h, f))
        else:
            salida.append((x, y, w, h, rec.NO_FRUTA))
    return salida


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split(chr(10))[0])
    ap.add_argument("fotos", nargs="+", help="fotos (rutas o nombres en data/imagenes)")
    ap.add_argument("--fruta", required=True, choices=[*cfg.listar_perfiles(), "mezcla"])
    ap.add_argument("--sin-ventana", action="store_true", help="aceptar las propuestas sin preguntar")
    ap.add_argument("--sin-entrenar", action="store_true", help="solo anotar, sin reentrenar")
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    cfg.crear_estructura()
    modelo, columnas = rec.cargar_modelo() if a.fruta == "mezcla" else (None, None)
    dir_vistas = cfg.RESULTADOS / "entrenamiento"
    dir_vistas.mkdir(parents=True, exist_ok=True)

    nuevas, refs_nuevas = [], []
    for texto in a.fotos:
        ruta = Path(texto)
        if not ruta.is_file():
            ruta = cfg.ruta_imagen(texto)
        if not ruta.is_file():
            print(f"No existe: {texto}")
            continue
        if ruta.parent.resolve() not in (cfg.DIR_IMAGENES.resolve(), cfg.DIR_ENTRENAMIENTO.resolve()):
            destino = cfg.DIR_IMAGENES / ruta.name
            shutil.copy2(ruta, destino)
            ruta = destino
            # La copia del proyecto se guarda con los datos de la cédula tapados.
            if ocultar_en_archivo(ruta):
                print(f"{ruta.name}: cédula tapada en la copia de data/imagenes (el original no cambia).")
        original = proc.cargar_imagen(ruta)
        img, esc = proc.redimensionar(original, rec.LADO_TRABAJO, ampliar=True)
        cajas = proponer(img, a.fruta, modelo, columnas)
        v = vista(img, cajas)
        proc.guardar_imagen(dir_vistas / f"{ruta.stem}_cajas.jpg", v)
        print(f"\n{ruta.name}: {len(cajas)} cajas propuestas " + ", ".join(f"{k}={c[4]}" for k, c in enumerate(cajas, 1)))
        if a.sin_ventana:
            elegidas = cajas
        else:
            f = 1000 / max(v.shape[:2])
            cv2.imshow("AgroVision - cajas propuestas", cv2.resize(v, None, fx=f, fy=f))
            cv2.waitKey(300)
            elegidas = interpretar(input("ENTER = todas | números = solo esas | 2=mango 5=x = corregir | s = saltar: "), cajas)
            cv2.destroyAllWindows()
            cv2.waitKey(1)
        if elegidas is None:
            continue
        for x, y, w, h, f in elegidas:
            nuevas.append({"imagen": ruta.name, "x": round(x / esc), "y": round(y / esc), "w": round(w / esc),
                           "h": round(h / esc), "categoria": np.nan, "fruta": f})
        if a.fruta != "mezcla":
            refs_nuevas.append({"imagen": ruta.name, "fruta": a.fruta})

    if not nuevas:
        print("No se agregó ninguna caja.")
        return 0
    anot = pd.read_csv(cfg.ARCHIVO_ANOTACIONES, encoding="utf-8-sig")
    nuevas = pd.DataFrame(nuevas)
    anot = pd.concat([anot[~anot["imagen"].isin(nuevas["imagen"])], nuevas], ignore_index=True)
    anot.to_csv(cfg.ARCHIVO_ANOTACIONES, index=False, encoding="utf-8-sig")
    if refs_nuevas:
        refs = pd.read_csv(rec.ARCHIVO_REFERENCIAS, encoding="utf-8-sig")
        refs_nuevas = pd.DataFrame(refs_nuevas)
        refs = pd.concat([refs[~refs["imagen"].isin(refs_nuevas["imagen"])], refs_nuevas], ignore_index=True)
        refs.to_csv(rec.ARCHIVO_REFERENCIAS, index=False, encoding="utf-8-sig")
    frutos = nuevas[nuevas["fruta"] != rec.NO_FRUTA]["fruta"].value_counts().to_dict()
    print(f"\nAnotadas {nuevas['imagen'].nunique()} fotos: {frutos} (+ {int((nuevas['fruta'] == rec.NO_FRUTA).sum())} "
          f"objetos que no son fruta). Vistas en {dir_vistas.relative_to(cfg.RAIZ)}.")
    if a.sin_entrenar:
        return 0
    print("Reentrenando el reconocedor...")
    _, df = rec.entrenar()
    print(f"Listo: {df['imagen'].nunique()} fotos, {len(df)} ejemplos ({df['fruta'].value_counts().to_dict()}).")
    print("Para medir qué tan bien reconoce: .\\.venv\\Scripts\\python herramientas/evaluar_reconocedor.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
