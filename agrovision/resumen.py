"""Análisis completo de UNA foto (frutas, conteo, madurez, tamaño) y resumen en texto.

Una foto puede traer varias frutas mezcladas: cada objeto se reconoce por separado
(``reconocimiento.detectar_frutas``), se clasifica en madurez con las reglas de SU fruta
y se mide con la cédula si aparece (``referencia.py``); si no hay cédula, con la altura
fija del celular (aproximado).

Usa las mismas funciones que AgroVision.ipynb, así que el resumen de la terminal
coincide con lo que muestra el notebook. Sirve para ver el resultado apenas se toma la
foto (``herramientas/tomar_foto.py``) o con una foto guardada (``analizar_foto.py``).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import caracteristicas as car
from . import clasificacion as clas
from . import config as cfg
from . import estereo as est
from . import procesamiento as proc
from . import reconocimiento as rec
from . import referencia as ref
from . import segmentacion as seg

MARCO_INCOMPLETO = 0.02          # fruto con más de 2 % de su contorno sobre el marco: medida incompleta


@dataclass
class Analisis:
    ruta: Path
    frutas: list                     # frutas presentes, de la más abundante a la menos
    reconocida: bool                 # True si las frutas se reconocieron solas (no se forzó)
    perfiles: dict                   # {fruta: PerfilFruta}
    imagen: np.ndarray               # foto a la resolución de trabajo (la de las medidas en px)
    detecciones: list                # [Deteccion] con el id de la tabla
    tabla: pd.DataFrame              # una fila por fruto: fruta, madurez, medidas
    tarjeta: ref.Tarjeta | None      # cédula encontrada (o None)
    metodo_medida: str               # "cédula", "altura fija" o "sin medida"
    segundos: float
    altura_cm: float | None
    deteccion: rec.DeteccionFrutas | None = None   # detalle del reconocimiento (candidatos)

    # --- compatibilidad con el análisis de una sola fruta -------------------
    @property
    def fruta(self) -> str | None:
        return self.frutas[0] if self.frutas else None

    @property
    def perfil(self) -> cfg.PerfilFruta | None:
        return self.perfiles.get(self.fruta)

    @property
    def puntajes(self) -> pd.DataFrame | None:
        if not self.reconocida:
            return None
        c = self.tabla["fruta"].value_counts() if len(self.tabla) else pd.Series(dtype=int)
        return pd.DataFrame({"fruta": c.index, "objetos": c.values,
                             "puntaje": (c / max(c.sum(), 1)).round(3).values})

    @property
    def resultado(self) -> seg.ResultadoSegmentacion:
        return seg.ResultadoSegmentacion(self.imagen, 1.0, {}, self.detecciones, [])


def focal_px(img: np.ndarray) -> float:
    """Focal aproximada (px) del celular para una imagen de este tamaño (focal equivalente)."""
    lado_mayor, lado_menor = max(img.shape[:2]), min(img.shape[:2])
    return float(est.calibracion_por_fov((lado_mayor, lado_menor),
                                         est.fov_horizontal_desde_f35(cfg.F35_CELULAR)).K[0, 0])


def _tabla_de_fruta(img, etapas, detecciones, perfil) -> pd.DataFrame:
    r = seg.ResultadoSegmentacion(img, 1.0, etapas, detecciones, [])
    return clas.aplicar_reglas(car.extraer_caracteristicas(r, perfil.madurez), perfil.madurez)


def analizar_imagen(original: np.ndarray, ruta: Path | str = "foto", fruta: str | None = None,
                    altura_cm: float | None = cfg.ALTURA_CELULAR_CM, usar_tarjeta: bool = True,
                    modelo=None, columnas=None) -> Analisis:
    """Analiza una imagen BGR ya cargada. Ver ``analizar_foto``."""
    t0 = time.perf_counter()
    img, _ = proc.redimensionar(original, rec.LADO_TRABAJO, ampliar=True)
    tarjeta = ref.detectar_tarjeta(img) if usar_tarjeta else None
    excluir = tarjeta.mascara(img.shape) if tarjeta is not None else None
    deteccion = None
    if fruta is None:                                   # varias frutas, cada objeto por separado
        deteccion = rec.detectar_frutas(img, modelo, columnas, tarjeta=tarjeta, usar_tarjeta=usar_tarjeta)
        objetos = [(o.fruta, o.probabilidad, o.deteccion) for o in deteccion.objetos]
        etapas = deteccion.etapas
    else:                                               # fruta indicada a mano: solo su perfil
        res = seg.segmentar(img, cfg.cargar_perfil(fruta).segmentacion, excluir)
        objetos = [(fruta, np.nan, d) for d in res.detecciones]
        etapas = res.etapas

    frutas_area: dict = {}
    for f, _, d in objetos:
        frutas_area[f] = frutas_area.get(f, 0.0) + cv2.contourArea(d.contorno)
    frutas = sorted(frutas_area, key=frutas_area.get, reverse=True)
    perfiles = {f: cfg.cargar_perfil(f) for f in frutas}
    if fruta is not None:
        perfiles.setdefault(fruta, cfg.cargar_perfil(fruta))
        frutas = frutas or [fruta]

    tablas = []
    for f in frutas:
        dets = [d for g, _, d in objetos if g == f]
        if not dets:
            continue
        t = _tabla_de_fruta(img, etapas, dets, perfiles[f])
        prob = {d.id: p for g, p, d in objetos if g == f}
        t.insert(1, "fruta", f)
        t.insert(2, "prob_fruta", t["id"].map(prob))
        tablas.append(t)
    tabla = pd.concat(tablas, ignore_index=True).sort_values("id").reset_index(drop=True) \
        if tablas else pd.DataFrame(columns=["id", "fruta", "prob_fruta", "categoria"])
    detecciones = sorted((d for _, _, d in objetos), key=lambda d: d.id)

    metodo = "sin medida"
    if len(tabla):
        f_px = focal_px(img)
        tabla["frac_marco"] = [seg.fraccion_en_marco(d.contorno, img.shape) for d in detecciones]
        tabla["incompleto"] = tabla["frac_marco"] > MARCO_INCOMPLETO
        if tarjeta is not None:
            med = ref.medir_con_tarjeta(detecciones, tarjeta, f_px).drop(columns="tamano_relativo")
            metodo = "cédula"
        elif altura_cm:
            med = est.medir_por_altura(tabla, altura_cm * 10, f_px).drop(columns="tamano_relativo")
            metodo = "altura fija"
        else:
            med = None
        if med is not None:
            tabla = tabla.merge(med, on="id")
        # Pequeño / Mediano / Grande frente a los demás frutos de SU MISMA fruta.
        base = "diametro_equiv_mm" if med is not None else "diametro_equiv_px"
        rel = tabla[base] / tabla.groupby("fruta")[base].transform("median")
        tabla["tamano_relativo"] = np.select([rel < 0.9, rel > 1.1], ["Pequeño", "Grande"], "Mediano")
    return Analisis(Path(ruta), frutas if len(tabla) else [], fruta is None, perfiles, img, detecciones,
                    tabla, tarjeta, metodo, time.perf_counter() - t0, altura_cm, deteccion)


def analizar_foto(ruta: Path, fruta: str | None = None,
                  altura_cm: float | None = cfg.ALTURA_CELULAR_CM, usar_tarjeta: bool = True) -> Analisis:
    """Reconoce las frutas (si ``fruta`` es None), las cuenta, clasifica y mide.

    Con la cédula en la foto la medida es exacta en el plano de la mesa; sin ella se
    usa ``altura_cm`` (altura fija del celular, aproximada).
    """
    ruta = Path(ruta)
    return analizar_imagen(proc.cargar_imagen(ruta), ruta, fruta, altura_cm, usar_tarjeta)


# ---------------------------------------------------------------------------
# Texto
# ---------------------------------------------------------------------------
def _cm(v) -> str:
    return "  -  " if pd.isna(v) else f"{v / 10:.1f}"


def texto_resumen(a: Analisis) -> str:
    """Resumen legible: frutas, conteo, madurez y tamaño de cada fruto."""
    t = a.tabla
    barra = "=" * 72
    L = [barra, f"  AGROVISION - RESULTADO   ({a.ruta.name})", barra]
    origen = "reconocidas solas" if a.reconocida else "indicada a mano"
    if t.empty:
        L += [f"Frutos contados : 0 ({origen})", "",
              "No se detectó ningún fruto. Revise la luz, el fondo y que los frutos no se tapen.", barra]
        return "\n".join(L)
    conteo = t["fruta"].value_counts()
    L.append("Frutas          : " + ", ".join(f"{n} {f.upper()}" for f, n in conteo.items()) + f"  ({origen})")
    L.append(f"Frutos contados : {len(t)}")
    if a.metodo_medida == "cédula":
        hc = ref.altura_camara_mm(a.tarjeta, focal_px(a.imagen)) / 10
        L.append(f"Medida          : con la cédula de referencia (8.56 x 5.40 cm); "
                 f"celular a ~{hc:.0f} cm de la mesa")
    elif a.metodo_medida == "altura fija":
        L.append(f"Medida          : APROXIMADA (no se vio la cédula): celular a {a.altura_cm:.1f} cm "
                 "de la mesa. Ponga la cédula junto a los frutos para medir bien.")
    else:
        L.append("Medida          : sin medida en cm (no se vio la cédula)")
    medido = "diametro_equiv_mm" in t and t["diametro_equiv_mm"].notna().any()
    for f in conteo.index:
        tf = t[t["fruta"] == f]
        etapas = a.perfiles[f].madurez.categorias
        c = tf["categoria"].value_counts().reindex(etapas, fill_value=0)
        linea = f"  {f.upper():<9}: " + "   ".join(f"{e} {n}" for e, n in c.items())
        if medido:
            if (tf["largo_mm"] / tf["grosor_mm"]).median() > 1.6:     # fruto alargado (plátano)
                linea += f"   | largo medio {tf['largo_mm'].mean() / 10:.1f} cm"
            else:
                linea += f"   | diámetro medio {tf['diametro_equiv_mm'].mean() / 10:.1f} cm"
        L.append(linea)
    L.append("")
    cab = f"{'#':>2}  {'Fruta':<9}{'Madurez':<13}"
    if medido:
        cab += f"{'Largo x grosor (cm)':<21}{'Diám. (cm)':<11}"
    cab += f"{'Tamaño':<9}Seguridad"
    L += [cab, "-" * len(cab)]
    for _, f in t.iterrows():
        fila = f"{int(f['id']):>2}  {f['fruta']:<9}{f['categoria']:<13}"
        if medido:
            fila += f"{_cm(f['largo_mm']):>6} x {_cm(f['grosor_mm']):<12}{_cm(f['diametro_equiv_mm']):<11}"
        fila += f"{f.get('tamano_relativo', '-'):<9}"
        fila += "  -" if pd.isna(f.get("prob_fruta")) else f"{f['prob_fruta']:.0%}"
        if f.get("incompleto", False):
            fila += "   (*)"
        L.append(fila)
    if t.get("incompleto", pd.Series(False)).any():
        L.append("(*) cortado por el borde de la foto: se ve solo una parte, la medida es incompleta.")
    L += ["", f"Tiempo de análisis: {a.segundos:.1f} s", barra]
    return "\n".join(L)


def guardar_resumen(a: Analisis) -> Path:
    """Guarda el resumen junto a los demás resultados."""
    cfg.DIR_RES_ESTADISTICAS.mkdir(parents=True, exist_ok=True)
    ruta = cfg.DIR_RES_ESTADISTICAS / f"{a.ruta.stem}_resumen.txt"
    ruta.write_text(texto_resumen(a), encoding="utf-8")
    return ruta


# ---------------------------------------------------------------------------
# Imagen
# ---------------------------------------------------------------------------
def _texto(img, texto, pos, escala, color):
    cv2.putText(img, texto, pos, cv2.FONT_HERSHEY_SIMPLEX, escala, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(img, texto, pos, cv2.FONT_HERSHEY_SIMPLEX, escala, color, 2, cv2.LINE_AA)


def imagen_resultado(a: Analisis) -> np.ndarray:
    """Foto con cada fruto (contorno del color de su etapa), su número, fruta, madurez y medida."""
    salida = ref.dibujar_tarjeta(a.imagen, a.tarjeta)
    if a.tabla.empty:
        return salida
    filas = a.tabla.set_index("id")
    escala = max(0.55, a.imagen.shape[1] / 2000)
    medido = "diametro_equiv_mm" in a.tabla and a.tabla["diametro_equiv_mm"].notna().any()
    for d in a.detecciones:
        f = filas.loc[d.id]
        color = a.perfiles[f["fruta"]].madurez.colores_bgr.get(f["categoria"], (255, 255, 0))
        cv2.drawContours(salida, [d.contorno], -1, color, 3)
        x, y, w, h = d.bbox
        _texto(salida, f"{d.id} {f['fruta']}", (x + 4, max(y - 30, 18)), escala, (255, 255, 255))
        _texto(salida, f"{f['categoria']}", (x + 4, max(y - 6, 40)), escala, color)
        if medido:
            alargado = f["largo_mm"] > 1.6 * f["grosor_mm"]
            med = f"L={f['largo_mm'] / 10:.1f} cm" if alargado else f"D={f['diametro_equiv_mm'] / 10:.1f} cm"
            if f.get("incompleto", False):
                med += " (*)"
            _texto(salida, med, (x + 6, y + h - 10), escala, (255, 255, 255))
    return salida


def guardar_imagen_resultado(a: Analisis) -> Path:
    ruta = cfg.DIR_RES_DETECCIONES / f"{a.ruta.stem}_resultado.png"
    proc.guardar_imagen(ruta, imagen_resultado(a))
    return ruta
