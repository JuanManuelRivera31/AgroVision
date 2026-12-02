r"""Evalúa el reconocedor de frutas con fotos que NO vio al entrenar.

No forma parte del sistema: mide qué tan bien funciona. Dos modos:

* **Por foto** (por defecto). Las fotos reales anotadas (``data/anotaciones_cajas.csv``)
  se reparten en grupos; para cada grupo se entrena con las demás fotos (y sus
  variantes aumentadas) y se prueba con las fotos del grupo, sin aumentar. Las escenas
  sintéticas (``mezcla_*``) solo entran al entrenamiento si NINGUNA de las fotos de las
  que salieron está en el grupo de prueba (así un mismo fruto nunca está en los dos lados).
* **Mezclas** (``--mezclas``). Las fotos reales se parten en dos mitades. Con los frutos
  y fondos de una mitad se arman escenas con frutas mezcladas (como
  ``generar_mezclas.py``) y se prueban con un modelo entrenado con la otra mitad.

Se reporta, con IoU >= 0.5 entre la caja anotada y el objeto aceptado:

* **Objetos** (solo modo por foto): exactitud de la SVM sobre los candidatos.
* **Detección**: un fruto anotado está "bien" si un objeto aceptado lo cubre y la
  fruta coincide. Precisión, recall y F1 por fruta; objetos que no son fruto aceptados.
* **Madurez**: en los frutos bien reconocidos que tienen la etapa anotada.

    .\.venv\Scripts\python herramientas/evaluar_reconocedor.py
    .\.venv\Scripts\python herramientas/evaluar_reconocedor.py --mezclas --escenas 40
"""
from __future__ import annotations

import argparse
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from agrovision import config as cfg              # noqa: E402
from agrovision import reconocimiento as rec     # noqa: E402
from agrovision import resumen                   # noqa: E402
from agrovision.evaluacion import iou            # noqa: E402

_MODELO = {}


def evaluar_imagen(tarea: tuple) -> list[dict]:
    """(nombre, imagen BGR o None, cajas [(x,y,w,h,fruta,categoria)] en px ORIGINALES, ruta del modelo).

    Devuelve una fila por fruto anotado y por objeto aceptado que no corresponde a ninguno.
    """
    import joblib
    nombre, img, cajas, ruta_modelo = tarea
    if ruta_modelo not in _MODELO:
        _MODELO[ruta_modelo] = joblib.load(ruta_modelo)
    m = _MODELO[ruta_modelo]
    if img is None:
        img = rec.cargar_imagen(cfg.ruta_imagen(nombre))
    a = resumen.analizar_imagen(img, nombre, modelo=m["modelo"], columnas=m["columnas"])
    # Escala foto original -> resolución de trabajo (la de las cajas detectadas).
    esc = max(a.imagen.shape[:2]) / max(img.shape[:2])
    gt = [(tuple(int(round(v * esc)) for v in c[:4]), c[4], c[5]) for c in cajas
          if c[4] not in (rec.NO_FRUTA, rec.IGNORAR)]
    ign = [tuple(int(round(v * esc)) for v in c[:4]) for c in cajas if c[4] == rec.IGNORAR]
    filas_t = a.tabla.set_index("id") if len(a.tabla) else None
    pred = [(d.bbox, filas_t.at[d.id, "fruta"], filas_t.at[d.id, "categoria"]) for d in a.detecciones]
    pares = sorted(((iou(p[0], g[0]), i, j) for i, p in enumerate(pred) for j, g in enumerate(gt)), reverse=True)
    usados_p, usados_g, filas = set(), set(), []
    for v, i, j in pares:
        if v < 0.5:
            break
        if i in usados_p or j in usados_g:
            continue
        usados_p.add(i)
        usados_g.add(j)
        filas.append({"imagen": nombre, "real": gt[j][1], "pred": pred[i][1], "iou": v,
                      "madurez_real": gt[j][2], "madurez_pred": pred[i][2]})
    for j, g in enumerate(gt):
        if j not in usados_g:
            filas.append({"imagen": nombre, "real": g[1], "pred": "(no detectado)", "iou": 0.0,
                          "madurez_real": g[2], "madurez_pred": np.nan})
    for i, p in enumerate(pred):
        if i in usados_p or any(iou(p[0], c) >= 0.3 or rec._frac_dentro(p[0], c) >= 0.5 for c in ign):
            continue                                     # objeto ambiguo: ni acierto ni error
        filas.append({"imagen": nombre, "real": "(nada)", "pred": p[1], "iou": 0.0,
                      "madurez_real": np.nan, "madurez_pred": p[2]})
    return filas


def reportar(d: pd.DataFrame, titulo: str) -> None:
    print(f"\n{titulo}")
    resumen_f = []
    for f in sorted(set(d["real"]) - {"(nada)"}):
        real = d[d["real"] == f]
        tp = int((real["pred"] == f).sum())
        fp = int(((d["pred"] == f) & (d["real"] != f)).sum())
        p = tp / (tp + fp) if tp + fp else np.nan
        r = tp / len(real) if len(real) else np.nan
        resumen_f.append({"fruta": f, "anotados": len(real),
                          "encontrados": int((real["pred"] != "(no detectado)").sum()),
                          "bien reconocidos": tp, "falsos": fp, "precision": round(p, 3), "recall": round(r, 3),
                          "F1": round(2 * p * r / (p + r), 3) if p and r else np.nan})
    tot = pd.DataFrame(resumen_f)
    print(tot.to_string(index=False))
    tp, n = tot["bien reconocidos"].sum(), tot["anotados"].sum()
    fp = int((d["pred"].isin(rec.cargar_anotaciones()["fruta"].unique()) & (d["pred"] != d["real"])).sum())
    P, R = tp / max(tp + fp, 1), tp / max(n, 1)
    print(f"TOTAL: {tp}/{n} frutos bien encontrados y reconocidos | precisión {P:.3f} | recall {R:.3f} | "
          f"F1 {2 * P * R / max(P + R, 1e-9):.3f} | objetos que no son fruto aceptados como fruto: "
          f"{int((d['real'] == '(nada)').sum())}")
    enc = d[(d["real"] != "(nada)") & (d["pred"] != "(no detectado)")]
    if len(enc):
        print("Confusión de fruta (frutos encontrados):")
        print(pd.crosstab(enc["real"], enc["pred"]).to_string())
    # Solo etapas de madurez de verdad ("Fruto" en anotaciones viejas no es una etapa).
    etapas = {f: set(cfg.cargar_perfil(f).madurez.categorias) for f in cfg.listar_perfiles()}
    mad = d[(d["real"] == d["pred"]) & d["madurez_real"].notna()]
    mad = mad[[m in etapas.get(f, set()) for f, m in zip(mad["real"], mad["madurez_real"])]]
    if len(mad):
        print(f"MADUREZ (frutos bien reconocidos con etapa anotada): exactitud "
              f"{np.mean(mad['madurez_real'] == mad['madurez_pred']):.3f} (n = {len(mad)})")
        print(pd.crosstab(mad["real"] + " " + mad["madurez_real"], mad["madurez_pred"]).to_string())


def serie(nombre: str) -> str:
    """Serie de fotos de la misma escena: ``cedula_manzana_roja_3.jpeg`` -> ``cedula_manzana_roja``.

    Las fotos de una serie muestran los MISMOS frutos movidos de lugar; para una prueba
    exigente se dejan todas juntas del mismo lado (entrenamiento o prueba).
    """
    stem = Path(nombre).stem
    return stem if stem.startswith(("foto_", "wm_")) else re.sub(r"_\d+$", "", stem)


def cajas_de(anot: pd.DataFrame, nombre: str) -> list:
    a = anot[anot["imagen"] == nombre]
    return [(f["x"], f["y"], f["w"], f["h"], f["fruta"], f["categoria"]) for _, f in a.iterrows()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split(chr(10))[0])
    ap.add_argument("--grupos", type=int, default=5)
    ap.add_argument("--mezclas", action="store_true", help="evaluar con escenas de frutas mezcladas")
    ap.add_argument("--escenas", type=int, default=40, help="escenas mezcladas de prueba por mitad")
    ap.add_argument("--retener", help="prefijos de fotos (separados por coma) que se dejan FUERA del "
                                      "entrenamiento y se usan como prueba, p. ej. cedula_mezcla_,cedula_juntas_")
    ap.add_argument("--por-serie", action="store_true",
                    help="agrupar las fotos de una misma serie (cedula_manzana_roja_1, _2, ...) en el mismo grupo")
    ap.add_argument("--csv", help="guardar el detalle por fruto en este CSV")
    ap.add_argument("--procesos", type=int, default=8)
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    import joblib
    from concurrent.futures import ProcessPoolExecutor
    from sklearn.metrics import confusion_matrix
    from sklearn.model_selection import StratifiedGroupKFold

    df = rec.tabla_entrenamiento()
    cols = rec.columnas_caracteristicas(df)
    anot = rec.cargar_anotaciones()
    refs = pd.read_csv(rec.ARCHIVO_REFERENCIAS, encoding="utf-8-sig")
    fruta_foto = dict(zip(refs["imagen"], refs["fruta"]))
    fuentes = {}
    if rec.ARCHIVO_FUENTES.is_file():
        fu = pd.read_csv(rec.ARCHIVO_FUENTES, encoding="utf-8-sig")
        fuentes = {r["imagen"]: set(r["fuentes"].split(";")) for _, r in fu.iterrows()}
    fotos = sorted(n for n in df["imagen"].unique() if n not in fuentes)
    y_foto = [fruta_foto.get(f, "otra") for f in fotos]
    tmp = Path(tempfile.mkdtemp(prefix="agrovision_eval_"))

    def entrenar_sin(prueba: set, k: int) -> str:
        mezclas_ok = {m for m, src in fuentes.items() if not (src & prueba)}
        ent = df[(df["imagen"].isin(set(fotos) - prueba)) | df["imagen"].isin(mezclas_ok)]
        modelo = rec.nuevo_clasificador().fit(ent[cols], ent["fruta"])
        ruta = tmp / f"modelo_{k}.joblib"
        joblib.dump({"modelo": modelo, "columnas": cols}, ruta)
        print(f"  modelo {k}: {ent['imagen'].nunique()} fotos de entrenamiento "
              f"({len(mezclas_ok)} escenas sintéticas)")
        return str(ruta), modelo

    tareas = []
    if a.retener:
        prefijos = tuple(p.strip() for p in a.retener.split(",") if p.strip())
        prueba = {f for f in fotos if f.startswith(prefijos)}
        ruta, _ = entrenar_sin(prueba, 0)
        tareas += [(n, None, cajas_de(anot, n), ruta) for n in sorted(prueba)]
        titulo = (f"DETECCIÓN EN {len(prueba)} FOTOS RETENIDAS ({', '.join(prefijos)}), "
                  f"CON UN MODELO QUE NO LAS VIO (IoU >= 0.5)")
    elif not a.mezclas:
        obj_real, obj_pred = [], []
        cv = StratifiedGroupKFold(n_splits=a.grupos, shuffle=True, random_state=0)
        grupos = [serie(f) for f in fotos] if a.por_serie else fotos
        for k, (_, idx) in enumerate(cv.split(fotos, y_foto, groups=grupos)):
            prueba = {fotos[i] for i in idx}
            ruta, modelo = entrenar_sin(prueba, k)
            pr = df[df["imagen"].isin(prueba) & (df["variante"] == 0)]
            obj_real += list(pr["fruta"])
            obj_pred += list(modelo.predict(pr[cols]))
            tareas += [(n, None, cajas_de(anot, n), ruta) for n in sorted(prueba)]
        clases = sorted(set(obj_real) | set(obj_pred))
        obj_real, obj_pred = np.array(obj_real), np.array(obj_pred)
        print(f"\nOBJETOS (candidatos de fotos no vistas): exactitud {np.mean(obj_real == obj_pred):.3f} "
              f"(n = {len(obj_real)})")
        print(pd.DataFrame(confusion_matrix(obj_real, obj_pred, labels=clases),
                           index=[f"real {c}" for c in clases], columns=clases).to_string())
        titulo = "DETECCIÓN COMPLETA EN FOTOS REALES NO VISTAS (IoU >= 0.5)"
    else:
        import generar_mezclas as gm
        rng = np.random.default_rng(1)
        cv = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=1)
        for k, (_, idx) in enumerate(cv.split(fotos, y_foto, groups=fotos)):
            prueba = {fotos[i] for i in idx}
            ruta, _ = entrenar_sin(prueba, k)
            recortes = gm.cargar_recortes(anot, prueba, verbose=True)
            fondos, limpios = gm.fondos_disponibles(anot, prueba)
            for e in range(a.escenas):
                limpio = bool(limpios) and (e % 2 == 1 or not fondos)
                lista = limpios if limpio else fondos
                if not lista:
                    continue
                escena = gm.generar_escena(lista[e % len(lista)], limpio, recortes, anot, rng)
                if escena is not None:
                    img, cajas, _ = escena
                    tareas.append((f"prueba{k}_{e:02d}", img, cajas, ruta))
        titulo = f"DETECCIÓN EN {len(tareas)} ESCENAS MEZCLADAS ARMADAS CON FOTOS NO VISTAS (IoU >= 0.5)"

    with ProcessPoolExecutor(a.procesos) as ex:
        filas = [f for lista in ex.map(evaluar_imagen, tareas) for f in lista]
    d = pd.DataFrame(filas)
    reportar(d, titulo)
    malos = d[d["real"] != d["pred"]]
    if len(malos):
        print("\nFotos con errores:")
        print(malos.groupby("imagen").apply(lambda g: ", ".join(f"{r}->{p}" for r, p in zip(g["real"], g["pred"])),
                                            include_groups=False).to_string())
    if a.csv:
        Path(a.csv).parent.mkdir(parents=True, exist_ok=True)
        d.to_csv(a.csv, index=False, encoding="utf-8-sig")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
