"""Reconocimiento de frutas OBJETO POR OBJETO: una foto puede traer varias frutas mezcladas.

Idea (visión clásica + SVM):

1. **Candidatos.** La foto se segmenta con el perfil de CADA fruta (tomate, banano,
   mango, manzana). Cada perfil propone "objetos candidatos" con la forma que espera
   de su fruta: frutos de verdad, pero también trozos de mesa, de silla o de la caja.
2. **Descripción.** De cada candidato se mide un vector que no depende del perfil:
   color (histograma de tono, saturación, brillo, a*, b*), forma (alargamiento,
   circularidad, solidez), textura (desviación local a dos escalas, densidad de
   bordes), manchas oscuras, brillos y cuánto de su contorno toca el marco de la foto.
3. **Clasificación.** Una SVM decide qué es cada candidato: una de las frutas o
   ``no_fruta`` (madera, plástico, tela, cables...). Se entrena con las cajas de
   ``data/anotaciones_cajas.csv`` (columna ``fruta``; las cajas ``no_fruta`` y todo lo
   que no cae en ninguna caja de fruto son ejemplos negativos).
4. **Selección.** Se acepta el candidato si la SVM dice que es la misma fruta que
   busca el perfil que lo encontró (ese perfil sabe recortar bien esa fruta). Si dos
   candidatos se pisan (el mismo fruto hallado por dos perfiles) queda el más probable.
5. **Por fruta.** Cada objeto se clasifica en madurez con las reglas de SU fruta y se
   mide (con la cédula, ver ``referencia.py``).

**Pocos datos → aumento de datos.** Cada foto de entrenamiento se usa también girada,
en espejo, recortada, con otra luz, otro balance de color, desenfocada y comprimida
(JPEG); así una foto da varios ejemplos distintos de cada fruto. Los objetos medidos
se guardan en ``modelos/cache_objetos/`` para no recalcularlos al reentrenar.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field, replace

import cv2
import numpy as np
import pandas as pd

from . import config as cfg
from .evaluacion import iou
from .procesamiento import cargar_imagen, desviacion_local, redimensionar
from .segmentacion import (Deteccion, ResultadoSegmentacion, ajuste_elipse, fraccion_en_marco,
                           metricas_contorno, segmentar, segmentar_fondo)

NO_FRUTA = "no_fruta"
IGNORAR = "ignorar"            # en las anotaciones: objeto ambiguo que no se usa para entrenar
FONDO = "fondo"                # "perfil" del detector genérico (lo que no es fondo)
ARCHIVO_REFERENCIAS = cfg.DATA / "referencias_frutas.csv"
ARCHIVO_MODELO = cfg.DIR_MODELOS / "reconocedor_frutas.joblib"
DIR_CACHE = cfg.DIR_MODELOS / "cache_objetos"
# Escenas mezcladas sintéticas (herramientas/generar_mezclas.py): de qué fotos salió cada una.
ARCHIVO_FUENTES = cfg.DIR_ENTRENAMIENTO / "mezclas" / "fuentes.csv"
VERSION_CARACTERISTICAS = "v6"
BINS_TONO = 18                 # histograma de tono en 18 franjas de 10 (H de OpenCV: 0-179)
LADO_TRABAJO = 1280
AUMENTOS_POR_FOTO = 3          # variantes aumentadas de cada foto (además de la original)

# Selección de objetos (ver detectar_frutas)
PROB_MIN_PROPIO = 0.45         # prob. mínima si la fruta coincide con el perfil que lo halló
PROB_MIN_AJENO = 0.80          # si lo halló el perfil de otra fruta, se exige más
SOLAPE_MAX = 0.30              # dos objetos que se pisan más que esto son el mismo fruto
AREA_REL_MIN = 0.30            # trozos menores que 0.3 x el fruto típico de su fruta se descartan
# Largo máximo (mm, tal como se ve en la foto con la cédula) de UN fruto de cada fruta: un
# candidato más largo es de dos frutos juntos y no puede reemplazar a sus trozos.
LARGO_MAX_MM = {"tomate": 115.0, "manzana": 125.0, "mango": 190.0, "banano": 300.0}
# Largo mínimo (mm) de un fruto ENTERO: con la cédula en la foto, un objeto más chico es
# un trozo (el borde rojo de un mango, un pedazo de tela roja), no un fruto. Medidos en
# las fotos propias: tomate >= 57, manzana >= 68, mango >= 110, plátano >= 141 mm.
LARGO_MIN_MM = {"tomate": 35.0, "manzana": 40.0, "mango": 55.0, "banano": 70.0}
ALARGAMIENTO_MAX_REDONDO = 1.5  # sin cédula, para tomate y manzana (dos frutos juntos dan ~2)
USAR_CONSENSO = True           # la fruta de cada objeto = promedio de los recortes casi iguales
# Forma de UN fruto en mm (con la cédula), para unir dos partes aceptadas del mismo fruto:
# (largo máximo, ancho máximo, largo/ancho máximo). Dos frutos juntos no caben aquí.
FORMA_UN_FRUTO_MM = {"tomate": (115.0, 115.0, 1.35), "manzana": (125.0, 125.0, 1.35),
                     "mango": (190.0, 140.0, 1.9), "banano": (300.0, 75.0, 8.0)}


# ---------------------------------------------------------------------------
# Características de un objeto
# ---------------------------------------------------------------------------
def caracteristicas_objeto(img: np.ndarray, det: Deteccion) -> dict:
    """Vector de color, forma y textura de una detección (no depende del perfil)."""
    x, y, w, h = det.bbox
    roi = img[y:y + h, x:x + w]
    m = det.mascara_local > 0
    if not m.any():
        m = np.ones(det.mascara_local.shape, bool)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)
    gris = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    H, S, V = (hsv[..., i][m].astype(np.float32) for i in range(3))
    validos = (S > 40) & (V > 40)
    Hv = H[validos] if validos.sum() > 20 else H
    ang = Hv * (2 * np.pi / 180)               # el tono es circular (el rojo está en 0 y en 180)
    hist = np.histogram(Hv, bins=BINS_TONO, range=(0, 180))[0] / max(len(Hv), 1)
    a, b = lab[..., 1][m] - 128, lab[..., 2][m] - 128

    # Textura a dos escalas y bordes dentro del objeto (sin el contorno exterior).
    interior = cv2.erode(det.mascara_local, np.ones((7, 7), np.uint8)) > 0
    if interior.sum() < 20:
        interior = m
    canny = cv2.Canny(cv2.GaussianBlur(gris, (3, 3), 0), 50, 150) > 0

    (_, _), (lado1, lado2), _ = cv2.minAreaRect(det.contorno)
    mc = metricas_contorno(det.contorno)
    # Vetas y pecas de color (manzana: rayas rojas sobre amarillo) frente a color
    # parejo (tomate) o degradado suave (mango): desviación local de a* y b*.
    a_img, b_img = lab[..., 1], lab[..., 2]
    vetas_a = desviacion_local(a_img, 7)[interior].mean()
    vetas_b = desviacion_local(b_img, 7)[interior].mean()
    # Forma: hendiduras (tallo de la manzana, "riñón" del mango) y momentos de Hu.
    defecto = 0.0
    hull_idx = cv2.convexHull(det.contorno, returnPoints=False)
    if hull_idx is not None and len(hull_idx) > 3 and len(det.contorno) > 5:
        try:
            dd = cv2.convexityDefects(det.contorno, hull_idx)
            if dd is not None:
                defecto = float(dd.reshape(-1, 4)[:, 3].max() / 256.0 / max(np.sqrt(mc["area"]), 1.0))
        except cv2.error:
            pass
    hu = cv2.HuMoments(cv2.moments(det.contorno)).ravel()
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)
    dispersion_tono = 1.0 - float(np.hypot(np.cos(ang).mean(), np.sin(ang).mean()))
    return {
        "tono_cos": float(np.cos(ang).mean()), "tono_sin": float(np.sin(ang).mean()),
        "tono_dispersion": dispersion_tono,
        "l_std": float(lab[..., 0][m].std()),
        "vetas_a": float(vetas_a), "vetas_b": float(vetas_b),
        "elipse": float(ajuste_elipse(det.contorno, det.bbox)),
        "hendidura": defecto,
        "hu1": float(hu[0]), "hu2": float(min(hu[1], 15)), "hu3": float(min(hu[2], 15)),
        "s_media": float(S.mean()), "s_std": float(S.std()),
        "v_media": float(V.mean()), "v_std": float(V.std()),
        "a_media": float(a.mean()), "a_std": float(a.std()),
        "b_media": float(b.mean()), "b_std": float(b.std()),
        **{f"hist_{i:02d}": float(v) for i, v in enumerate(hist)},
        "frac_color": float(validos.mean()),                 # poco color = blanco, gris, negro
        "frac_oscuro": float((V < 70).mean()),               # manchas (plátano), sombras
        "frac_brillo": float(((V > 230) & (S < 60)).mean()),  # reflejos de piel lisa
        "textura_5": float(desviacion_local(gris, 5)[interior].mean()),
        "textura_15": float(desviacion_local(gris, 15)[interior].mean()),
        "bordes": float(canny[interior].mean()),             # vetas de madera, tejidos
        "alargamiento": float(max(lado1, lado2) / max(min(lado1, lado2), 1)),
        "circularidad": float(mc["circularidad"]), "solidez": float(mc["solidez"]),
        "frac_marco": fraccion_en_marco(det.contorno, img.shape),
    }


COLUMNAS_MM = ("mm_largo", "mm_ancho", "mm_diam")


def medidas_mm(det: Deteccion, tarjeta) -> dict:
    """Tamaño real del objeto (mm) con la cédula de la foto; NaN si no hay cédula.

    Es la característica que mejor separa frutas de color parecido y tamaño distinto
    (manzana verde de 7-8 cm frente a mango verde de 11-14 cm; tomate frente a mango).
    """
    if tarjeta is None:
        return dict.fromkeys(COLUMNAS_MM, np.nan)
    c = tarjeta.a_mm(det.contorno).astype(np.float32)
    (_, _), (l1, l2), _ = cv2.minAreaRect(c)
    return {"mm_largo": float(max(l1, l2)), "mm_ancho": float(min(l1, l2)),
            "mm_diam": float(2 * np.sqrt(abs(cv2.contourArea(c)) / np.pi))}


def columnas_caracteristicas(df: pd.DataFrame) -> list[str]:
    fuera = {"perfil", "id", "area", "x", "y", "w", "h", "imagen", "variante", "fruta"}
    return [c for c in df.columns if c not in fuera]


# ---------------------------------------------------------------------------
# Candidatos
# ---------------------------------------------------------------------------
def perfiles_deteccion() -> dict:
    """Los perfiles tal como se usan para proponer candidatos en fotos mezcladas.

    Sin área mínima relativa: en una foto con plátanos y tomates, el "fruto típico"
    del perfil del tomate lo fijarían los plátanos y se perderían los tomates. El
    filtro de tamaño relativo se aplica después, ya separado por fruta. Con separación
    por color: dos frutos distintos que se tocan dan candidatos separados.
    """
    return {f: cfg.cargar_perfil(f, area_min_rel=0.0, partir_por_color=True) for f in cfg.listar_perfiles()}


def cargar_trabajo(ruta) -> tuple[np.ndarray, float]:
    """Foto a la resolución de trabajo (lado mayor 1280 px) y su escala respecto al original."""
    return redimensionar(cargar_imagen(ruta), LADO_TRABAJO, ampliar=True)


def generar_candidatos(img: np.ndarray, perfiles: dict | None = None,
                       excluir: np.ndarray | None = None, con_fondo: bool = True,
                       tarjeta=None) -> tuple[pd.DataFrame, dict]:
    """Segmenta ``img`` (ya a la resolución de trabajo) con cada perfil y mide cada objeto.

    Además de los perfiles de fruta, con ``con_fondo`` se usa el detector genérico
    (``segmentar_fondo``: lo que se aparta del color del fondo), que encuentra frutos
    en fondos o con colores para los que no se ajustó ningún perfil. Con ``tarjeta``
    (la cédula de ESA imagen) se agrega el tamaño real de cada objeto en mm.
    Devuelve (tabla de candidatos, {perfil: ResultadoSegmentacion}).
    """
    perfiles = perfiles or perfiles_deteccion()
    filas, segs = [], {}
    fuentes = [(f, p.segmentacion) for f, p in perfiles.items()] + ([(FONDO, None)] if con_fondo else [])
    for fruta, params in fuentes:
        res = segmentar(img, params, excluir) if params is not None else segmentar_fondo(img, None, excluir)
        segs[fruta] = res
        for d in res.detecciones:
            x, y, w, h = d.bbox
            filas.append({"perfil": fruta, "id": d.id, "area": float(cv2.contourArea(d.contorno)),
                          "x": x, "y": y, "w": w, "h": h,
                          **caracteristicas_objeto(res.imagen, d), **medidas_mm(d, tarjeta)})
    return pd.DataFrame(filas), segs


# ---------------------------------------------------------------------------
# Anotaciones (verdad de referencia)
# ---------------------------------------------------------------------------
def cargar_anotaciones() -> pd.DataFrame:
    """Cajas anotadas a mano (en píxeles de la foto ORIGINAL) con su fruta.

    Si una fila no trae ``fruta``, se toma la de la foto en ``referencias_frutas.csv``.
    ``fruta = no_fruta`` marca un objeto que NO es fruto (ejemplo negativo).
    """
    if not cfg.ARCHIVO_ANOTACIONES.is_file():
        return pd.DataFrame(columns=["imagen", "x", "y", "w", "h", "categoria", "fruta"])
    a = pd.read_csv(cfg.ARCHIVO_ANOTACIONES, encoding="utf-8-sig")
    if "fruta" not in a:
        a["fruta"] = np.nan
    if ARCHIVO_REFERENCIAS.is_file():
        refs = pd.read_csv(ARCHIVO_REFERENCIAS, encoding="utf-8-sig")
        por_foto = dict(zip(refs["imagen"], refs["fruta"]))
        a["fruta"] = a["fruta"].fillna(a["imagen"].map(por_foto))
    return a.dropna(subset=["fruta"]).reset_index(drop=True)


def etiquetar(cajas_cand: list[tuple], gt: list[tuple]) -> list:
    """Etiqueta cada caja candidata con la fruta de la caja anotada que le corresponde.

    ``gt``: [(bbox, fruta)] de la foto (se supone que TODOS los frutos están anotados).
    * IoU >= 0.5 con una caja -> su fruta (o ``no_fruta``).
    * Trozo de un fruto (>= 70 % de su área dentro de la caja de un fruto) -> esa fruta.
    * Casi nada de su área (< 15 %) sobre frutos anotados -> ``no_fruta``.
    * Dos o más frutos fundidos en una región (cada uno con >= 60 % de su caja dentro)
      -> ``no_fruta``: el reconocedor aprende que eso NO es un fruto (si no, una región
      con un tomate y una manzana pegados salía como un "mango" grande).
    * Lo demás -> None (no se usa).
    Una caja ``ignorar`` (objeto ambiguo) hace que lo que la toque no se use.
    """
    salida = []
    frutos = [g for g, f in gt if f not in (NO_FRUTA, IGNORAR)]
    for c in cajas_cand:
        cx, cy, cw, ch = c
        area_c = max(cw * ch, 1)
        if any(iou(c, g) >= 0.3 or _frac_dentro(c, g) >= 0.5 for g, f in gt if f == IGNORAR):
            salida.append(None)
            continue
        if sum(_frac_dentro(g, c) >= 0.6 for g in frutos) >= 2:
            salida.append(NO_FRUTA)
            continue
        mejor = max(gt, key=lambda g: iou(c, g[0]), default=None)
        if mejor is not None and iou(c, mejor[0]) >= 0.5:
            salida.append(mejor[1])
            continue
        dentro_fruto, max_dentro, fruta_dentro = 0.0, 0.0, None
        for (gx, gy, gw, gh), fruta in gt:
            ix = max(0, min(cx + cw, gx + gw) - max(cx, gx))
            iy = max(0, min(cy + ch, gy + gh) - max(cy, gy))
            frac = ix * iy / area_c
            if fruta not in (NO_FRUTA, IGNORAR):
                dentro_fruto += frac
                if frac > max_dentro:
                    max_dentro, fruta_dentro = frac, fruta
        if max_dentro >= 0.7:
            salida.append(fruta_dentro)
        elif dentro_fruto < 0.15:
            salida.append(NO_FRUTA)
        else:
            salida.append(None)
    return salida


def _frac_dentro(c: tuple, g: tuple) -> float:
    """Fracción del área de la caja ``c`` que cae dentro de la caja ``g``."""
    ix = max(0, min(c[0] + c[2], g[0] + g[2]) - max(c[0], g[0]))
    iy = max(0, min(c[1] + c[3], g[1] + g[3]) - max(c[1], g[1]))
    return ix * iy / max(c[2] * c[3], 1)


# ---------------------------------------------------------------------------
# Aumento de datos
# ---------------------------------------------------------------------------
def aumentar(img: np.ndarray, semilla: int) -> tuple[np.ndarray, np.ndarray]:
    """Variante de la foto (geometría + color). Devuelve (imagen, M 3x3: punto viejo -> nuevo).

    Geometría: recorte (acercamiento), espejo y giros de 90°. Color: brillo, contraste,
    saturación, un leve corrimiento de tono, balance de blancos; además desenfoque,
    ruido y compresión JPEG. Las cajas anotadas se llevan a la variante con M.
    """
    rng = np.random.default_rng(semilla)
    M = np.eye(3)
    h, w = img.shape[:2]
    if rng.random() < 0.5:                                  # recorte (acercamiento)
        cw, ch = int(w * rng.uniform(0.75, 1.0)), int(h * rng.uniform(0.75, 1.0))
        x0, y0 = int(rng.integers(0, w - cw + 1)), int(rng.integers(0, h - ch + 1))
        img = img[y0:y0 + ch, x0:x0 + cw]
        M = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], float) @ M
    if rng.random() < 0.5:                                  # espejo horizontal
        w_ = img.shape[1]
        img = img[:, ::-1]
        M = np.array([[-1, 0, w_ - 1], [0, 1, 0], [0, 0, 1]], float) @ M
    for _ in range(int(rng.integers(0, 4))):                # giros de 90° antihorarios
        w_ = img.shape[1]
        img = np.rot90(img)
        M = np.array([[0, 1, 0], [-1, 0, w_ - 1], [0, 0, 1]], float) @ M
    img = np.ascontiguousarray(img)

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-3, 3)) % 180
    hsv[..., 1] *= rng.uniform(0.8, 1.2)
    hsv[..., 2] *= rng.uniform(0.7, 1.25)
    img = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    img *= rng.uniform(0.92, 1.08, size=3)                  # balance de blancos
    media = img.mean()
    img = (img - media) * rng.uniform(0.85, 1.15) + media   # contraste
    if rng.random() < 0.3:
        img += rng.normal(0, rng.uniform(2, 6), img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        img = cv2.GaussianBlur(img, (5, 5), 0)
    if rng.random() < 0.5:
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(45, 90))])
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return img, M


def _transformar_caja(caja: tuple, M: np.ndarray) -> tuple:
    x, y, w, h = caja
    pts = np.array([[x, y, 1], [x + w, y, 1], [x, y + h, 1], [x + w, y + h, 1]], float) @ M.T
    x0, y0 = pts[:, 0].min(), pts[:, 1].min()
    return (int(round(x0)), int(round(y0)), int(round(pts[:, 0].max() - x0)), int(round(pts[:, 1].max() - y0)))


# ---------------------------------------------------------------------------
# Entrenamiento
# ---------------------------------------------------------------------------
def _firma_perfiles() -> str:
    """Cambia si cambia la SEGMENTACIÓN de algún perfil (no la madurez) o el código de características."""
    h = hashlib.sha1(VERSION_CARACTERISTICAS.encode())
    for p in sorted(cfg.DIR_PERFILES.glob("*.json")):
        seg_ = json.loads(p.read_text(encoding="utf-8")).get("segmentacion", {})
        h.update(p.stem.encode() + json.dumps(seg_, sort_keys=True).encode())
    return h.hexdigest()[:12]


def _firma() -> str:
    """Cambia si cambian anotaciones, referencias, fotos o perfiles -> reentrenar."""
    h = hashlib.sha1(_firma_perfiles().encode())
    for archivo in (cfg.ARCHIVO_ANOTACIONES, ARCHIVO_REFERENCIAS, ARCHIVO_FUENTES):
        if archivo.is_file():
            h.update(archivo.read_bytes())
    for nombre in sorted(cargar_anotaciones()["imagen"].unique()):
        ruta = cfg.ruta_imagen(nombre)
        h.update(f"{nombre}:{ruta.stat().st_size if ruta.is_file() else 0}".encode())
    h.update(str(AUMENTOS_POR_FOTO).encode())
    return h.hexdigest()


def _ruta_cache(nombre: str, variante: int) -> tuple:
    ruta = cfg.ruta_imagen(nombre)
    clave = hashlib.sha1(f"{nombre}:{ruta.stat().st_size}:{variante}:{_firma_perfiles()}".encode()).hexdigest()[:16]
    base = DIR_CACHE / f"{ruta.stem}__v{variante}__{clave}"
    return base.with_suffix(".csv"), base.with_suffix(".json")


def objetos_de_variante(tarea: tuple) -> tuple:
    """Candidatos de una foto (variante 0 = original). Usa la caché si existe.

    Devuelve (nombre, variante, tabla, M) con M = foto de trabajo original -> variante.
    """
    nombre, variante = tarea
    ruta_csv, ruta_json = _ruta_cache(nombre, variante)
    if ruta_csv.is_file() and ruta_json.is_file():
        try:
            df = pd.read_csv(ruta_csv)
        except pd.errors.EmptyDataError:                # foto (o variante) sin ningún candidato
            df = pd.DataFrame()
        M = np.array(json.loads(ruta_json.read_text())["M"], float)
        return nombre, variante, df, M
    img, _ = cargar_trabajo(cfg.ruta_imagen(nombre))
    M = np.eye(3)
    if variante > 0:
        semilla = int(hashlib.sha1(f"{nombre}:{variante}".encode()).hexdigest()[:8], 16)
        img, M = aumentar(img, semilla)
        img, esc = redimensionar(img, LADO_TRABAJO, ampliar=True)
        M = np.diag([esc, esc, 1.0]) @ M
    from .referencia import detectar_tarjeta
    tarjeta = detectar_tarjeta(img)
    excluir = tarjeta.mascara(img.shape) if tarjeta else None
    df, _ = generar_candidatos(img, excluir=excluir, tarjeta=tarjeta)
    DIR_CACHE.mkdir(parents=True, exist_ok=True)
    df.to_csv(ruta_csv, index=False)
    ruta_json.write_text(json.dumps({"M": M.tolist()}))
    return nombre, variante, df, M


def tabla_entrenamiento(aumentos: int = AUMENTOS_POR_FOTO, procesos: int | None = None,
                        imagenes: list | None = None, verbose: bool = True) -> pd.DataFrame:
    """Candidatos de todas las fotos anotadas (y sus variantes) con su etiqueta."""
    anot = cargar_anotaciones()
    nombres = imagenes or sorted(n for n in anot["imagen"].unique() if cfg.ruta_imagen(n).is_file())
    tareas = [(n, v) for n in nombres for v in range(aumentos + 1)]
    faltan = [t for t in tareas if not _ruta_cache(*t)[0].is_file()]
    procesos = procesos if procesos is not None else max(1, min(8, (os.cpu_count() or 2) - 1))
    if verbose and faltan:
        print(f"Midiendo objetos de {len(faltan)} fotos/variantes nuevas "
              f"({procesos} procesos; las demás vienen de la caché)...")
    resultados = []
    if faltan and procesos > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(procesos) as ex:
            resultados += list(ex.map(objetos_de_variante, faltan, chunksize=2))
    hechos = {(n, v) for n, v, _, _ in resultados}
    resultados += [objetos_de_variante(t) for t in tareas if t not in hechos]

    tablas = []
    for nombre, variante, df, M in resultados:
        if df.empty:
            continue
        _, esc = cargar_escala(nombre)
        a = anot[anot["imagen"] == nombre]
        gt = [(_transformar_caja(tuple(int(round(v * esc)) for v in f[["x", "y", "w", "h"]]), M), f["fruta"])
              for _, f in a.iterrows()]
        df = df.copy()
        df["fruta"] = etiquetar(list(zip(df["x"], df["y"], df["w"], df["h"])), gt)
        df["imagen"], df["variante"] = nombre, variante
        tablas.append(df.dropna(subset=["fruta"]))
    return pd.concat(tablas, ignore_index=True) if tablas else pd.DataFrame()


_ESCALAS: dict = {}


def cargar_escala(nombre: str) -> tuple:
    """(tamaño original, escala a la resolución de trabajo) de una foto, sin decodificarla dos veces."""
    if nombre not in _ESCALAS:
        img = cargar_imagen(cfg.ruta_imagen(nombre))
        h, w = img.shape[:2]
        _ESCALAS[nombre] = ((w, h), LADO_TRABAJO / max(h, w))
    return _ESCALAS[nombre]


def nueva_svm():
    """SVM (núcleo RBF) con clases balanceadas y probabilidades (Platt).

    Hay muchos más ejemplos de tomate y de ``no_fruta`` que de las demás frutas: sin
    balancear, casi todo saldría de las clases grandes.
    """
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    # Las probabilidades salen de una calibración sigmoide (Platt) con validación cruzada.
    return make_pipeline(StandardScaler(), CalibratedClassifierCV(
        SVC(C=10, gamma="scale", class_weight="balanced"), method="sigmoid", ensemble=False))


class ClasificadorConEscala:
    """Dos SVM: una con color, forma y textura (sirve para cualquier foto) y otra que
    además usa el TAMAÑO REAL en mm, para los objetos de fotos con la cédula.

    Se usa como un clasificador de scikit-learn (``fit``, ``predict_proba``,
    ``predict``, ``classes_``) sobre la tabla de candidatos completa: cada SVM toma
    sus columnas. La de tamaño solo se entrena si hay suficientes ejemplos con cédula
    de todas las clases.
    """

    def fit(self, X: pd.DataFrame, y) -> "ClasificadorConEscala":
        X, y = pd.DataFrame(X), np.asarray(y)
        self.cols_base = [c for c in X.columns if c not in COLUMNAS_MM]
        self.cols_mm = list(X.columns)
        self.base = nueva_svm().fit(X[self.cols_base], y)
        self.classes_ = self.base.classes_
        con = self._con_escala(X)
        self.usa_mm = bool(con.sum() >= 100 and set(y[con]) == set(y))
        self.con_mm = nueva_svm().fit(X.loc[con, self.cols_mm], y[con]) if self.usa_mm else None
        return self

    @staticmethod
    def _con_escala(X: pd.DataFrame) -> np.ndarray:
        if not all(c in X for c in COLUMNAS_MM):
            return np.zeros(len(X), bool)
        return X[list(COLUMNAS_MM)].notna().all(axis=1).to_numpy()

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        X = pd.DataFrame(X)
        p = self.base.predict_proba(X[self.cols_base])
        con = self._con_escala(X)
        if self.usa_mm and con.any():
            p[con] = self.con_mm.predict_proba(X.loc[con, self.cols_mm])   # mismas clases y orden
        return p

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def nuevo_clasificador() -> ClasificadorConEscala:
    return ClasificadorConEscala()


def entrenar(guardar: bool = True, df: pd.DataFrame | None = None):
    """Entrena la SVM con todas las fotos anotadas. Devuelve (modelo, tabla de entrenamiento)."""
    import joblib
    df = tabla_entrenamiento() if df is None else df
    cols = columnas_caracteristicas(df)
    modelo = nuevo_clasificador().fit(df[cols], df["fruta"])
    if guardar:
        cfg.DIR_MODELOS.mkdir(parents=True, exist_ok=True)
        joblib.dump({"modelo": modelo, "columnas": cols, "firma": _firma(),
                     "n_ejemplos": df["fruta"].value_counts().to_dict(),
                     "n_fotos": int(df["imagen"].nunique())}, ARCHIVO_MODELO)
    return modelo, df


def cargar_modelo():
    """El modelo guardado, o uno nuevo si cambió algo desde que se entrenó."""
    import joblib
    # joblib (pickle) solo carga el archivo que genera este mismo módulo en
    # modelos/ (igual que el clasificador de madurez); no cargar modelos ajenos.
    if ARCHIVO_MODELO.is_file():
        datos = joblib.load(ARCHIVO_MODELO)
        if datos.get("firma") == _firma():
            return datos["modelo"], datos["columnas"]
        # Las fotos con la cédula (datos personales) no se suben al repositorio: en una
        # copia sin ellas no se puede reentrenar igual, así que se usa el modelo guardado.
        faltan = [n for n in cargar_anotaciones()["imagen"].unique() if not cfg.ruta_imagen(n).is_file()]
        if faltan:
            print(f"Faltan {len(faltan)} fotos de entrenamiento en esta copia (las fotos con cédula no se "
                  "comparten): se usa el reconocedor ya entrenado de modelos/.")
            return datos["modelo"], datos["columnas"]
    print("Entrenando el reconocedor de frutas con data/anotaciones_cajas.csv ...")
    modelo, df = entrenar()
    return modelo, columnas_caracteristicas(df)


# ---------------------------------------------------------------------------
# Detección de frutas mezcladas
# ---------------------------------------------------------------------------
@dataclass
class ObjetoFruta:
    id: int
    fruta: str
    probabilidad: float          # probabilidad de esa fruta según la SVM
    perfil: str                  # perfil de fruta que lo segmentó
    deteccion: Deteccion


@dataclass
class DeteccionFrutas:
    imagen: np.ndarray                     # foto a la resolución de trabajo
    escala: float                          # imagen = original * escala
    objetos: list                          # [ObjetoFruta] aceptados, en orden de lectura
    candidatos: pd.DataFrame               # todos los candidatos con su decisión
    segmentaciones: dict                   # {perfil: ResultadoSegmentacion}
    tarjeta: object = None                 # referencia.Tarjeta o None
    etapas: dict = field(default_factory=dict)

    @property
    def frutas(self) -> list[str]:
        """Frutas presentes, de la más abundante (por área) a la menos."""
        area: dict = {}
        for o in self.objetos:
            area[o.fruta] = area.get(o.fruta, 0) + cv2.contourArea(o.deteccion.contorno)
        return sorted(area, key=area.get, reverse=True)

    @property
    def fruta_principal(self) -> str | None:
        return self.frutas[0] if self.objetos else None

    def conteo(self) -> pd.Series:
        return pd.Series([o.fruta for o in self.objetos], dtype=object).value_counts()

    def resultado(self, fruta: str) -> ResultadoSegmentacion:
        """Los frutos de UNA fruta como ResultadoSegmentacion (para características y madurez)."""
        dets = [o.deteccion for o in self.objetos if o.fruta == fruta]
        return ResultadoSegmentacion(self.imagen, 1.0, self.etapas, dets, [])


def _solape(a: Deteccion, b: Deteccion) -> float:
    """Intersección de las dos máscaras / área de la menor (0 = no se tocan, 1 = una dentro de otra)."""
    ax, ay, aw, ah = a.bbox
    bx, by, bw, bh = b.bbox
    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    ma = a.mascara_local[y0 - ay:y1 - ay, x0 - ax:x1 - ax] > 0
    mb = b.mascara_local[y0 - by:y1 - by, x0 - bx:x1 - bx] > 0
    inter = np.count_nonzero(ma & mb)
    menor = min(np.count_nonzero(a.mascara_local), np.count_nonzero(b.mascara_local))
    return inter / max(menor, 1)


def _dentro_de(a: Deteccion, b: Deteccion) -> float:
    """Fracción de la máscara de ``a`` que cae dentro de la de ``b``."""
    ax, ay, aw, ah = a.bbox
    bx, by, bw, bh = b.bbox
    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    ma = a.mascara_local[y0 - ay:y1 - ay, x0 - ax:x1 - ax] > 0
    mb = b.mascara_local[y0 - by:y1 - by, x0 - bx:x1 - bx] > 0
    return np.count_nonzero(ma & mb) / max(np.count_nonzero(a.mascara_local), 1)


def _un_solo_fruto(df: pd.DataFrame, j) -> bool:
    """¿El candidato ``j`` tiene el tamaño (con cédula) o la forma (sin ella) de UN fruto?"""
    fruta = df.at[j, "clase"]
    largo = df.at[j, "mm_largo"] if "mm_largo" in df else np.nan
    if pd.notna(largo):
        return largo <= LARGO_MAX_MM.get(fruta, np.inf)
    if fruta in ("tomate", "manzana"):
        return df.at[j, "alargamiento"] <= ALARGAMIENTO_MAX_REDONDO
    return True


def _forma_de_un_fruto(det: Deteccion, fruta: str, tarjeta) -> bool:
    """¿Una región (p. ej. la unión de dos partes) mide en mm lo que UN fruto de ``fruta``?"""
    if tarjeta is None or fruta not in FORMA_UN_FRUTO_MM:
        return False
    largo_max, ancho_max, razon_max = FORMA_UN_FRUTO_MM[fruta]
    m = medidas_mm(det, tarjeta)
    return (m["mm_largo"] <= largo_max and m["mm_ancho"] <= ancho_max
            and m["mm_largo"] / max(m["mm_ancho"], 1e-6) <= razon_max)


def _unir_partes(df: pd.DataFrame, aceptados: list, dets: dict, det_de, tarjeta) -> list:
    """Une dos objetos aceptados de la misma fruta que se tocan si juntos miden (en mm,
    con la cédula) lo que UN fruto: p. ej. un plátano partido a lo largo en su cara
    clara y su cara oscura. Dos plátanos o dos tomates juntos no se unen (el ancho o
    la proporción de la unión no es la de un fruto). Sin cédula no hace nada.
    """
    if tarjeta is None:
        return aceptados
    aceptados = list(aceptados)
    k = np.ones((5, 5), np.uint8)
    cambio = True
    while cambio:
        cambio = False
        for a, i in enumerate(aceptados):
            for j in aceptados[a + 1:]:
                if df.at[i, "clase"] != df.at[j, "clase"]:
                    continue
                union = _union_detecciones(det_de(i), det_de(j), k)
                if union is None or not _forma_de_un_fruto(union, df.at[j, "clase"], tarjeta):
                    continue
                b = det_de(j)
                dets[(df.at[j, "perfil"], int(df.at[j, "id"]))] = replace(union, id=b.id)
                df.at[j, "area"] = float(cv2.contourArea(union.contorno))
                df.at[j, "x"], df.at[j, "y"], df.at[j, "w"], df.at[j, "h"] = union.bbox
                df.at[i, "decision"] = "unido"
                aceptados.remove(i)
                cambio = True
                break
            if cambio:
                break
    return aceptados


def _unir_trozos(df: pd.DataFrame, aceptados: list, dets: dict, det_de) -> list:
    """Une a su vecino de la misma fruta los objetos aceptados mucho menores que el típico.

    Modifica ``dets`` (el vecino pasa a ser la unión) y ``df`` (decisión "unido").
    """
    aceptados = list(aceptados)
    k = np.ones((5, 5), np.uint8)
    cambio = True
    while cambio:
        cambio = False
        for fruta in df.loc[aceptados, "clase"].unique():
            idx = [i for i in aceptados if df.at[i, "clase"] == fruta]
            if len(idx) < 2:
                continue
            mediana = float(np.median(df.loc[idx, "area"]))
            perfil = cfg.cargar_perfil(fruta).segmentacion if fruta in cfg.listar_perfiles() else None
            for i in sorted(idx, key=lambda i: df.at[i, "area"]):
                if df.at[i, "area"] >= 0.6 * mediana or perfil is None:
                    continue
                a = det_de(i)
                for j in idx:
                    if j == i:
                        continue
                    b = det_de(j)
                    union = _union_detecciones(a, b, k)
                    if union is None:
                        continue                                  # no se tocan
                    m = metricas_contorno(union.contorno)
                    # Dos frutos vecinos juntos dan una figura con entrantes (menos sólida que
                    # el mayor); un fruto con su punta o su mancha, no.
                    if m["solidez"] < max(0.95 * perfil.solidez_min,
                                          0.97 * metricas_contorno(b.contorno)["solidez"])                             or m["aspecto"] > perfil.aspecto_max:
                        continue
                    dets[(df.at[j, "perfil"], int(df.at[j, "id"]))] = replace(union, id=b.id)
                    df.at[j, "area"] = float(cv2.contourArea(union.contorno))
                    df.at[j, "x"], df.at[j, "y"], df.at[j, "w"], df.at[j, "h"] = union.bbox
                    df.at[i, "decision"] = "unido"
                    aceptados.remove(i)
                    cambio = True
                    break
                if cambio:
                    break
            if cambio:
                break
    return aceptados


def _union_detecciones(a: Deteccion, b: Deteccion, k: np.ndarray) -> Deteccion | None:
    """Unión de dos detecciones que se tocan (o casi); None si están separadas."""
    x0, y0 = min(a.bbox[0], b.bbox[0]), min(a.bbox[1], b.bbox[1])
    x1 = max(a.bbox[0] + a.bbox[2], b.bbox[0] + b.bbox[2])
    y1 = max(a.bbox[1] + a.bbox[3], b.bbox[1] + b.bbox[3])
    ma = np.zeros((y1 - y0, x1 - x0), np.uint8)
    mb = np.zeros_like(ma)
    ma[a.bbox[1] - y0:a.bbox[1] - y0 + a.bbox[3], a.bbox[0] - x0:a.bbox[0] - x0 + a.bbox[2]] = a.mascara_local
    mb[b.bbox[1] - y0:b.bbox[1] - y0 + b.bbox[3], b.bbox[0] - x0:b.bbox[0] - x0 + b.bbox[2]] = b.mascara_local
    if not np.any(cv2.dilate(ma, k) & mb):
        return None
    u = cv2.morphologyEx(ma | mb, cv2.MORPH_CLOSE, k)
    cs, _ = cv2.findContours(u, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    bx, by, bw, bh = cv2.boundingRect(c)
    local = np.zeros((bh, bw), np.uint8)
    cv2.drawContours(local, [c - np.array([bx, by])], -1, 255, cv2.FILLED)
    return Deteccion(b.id, (c + np.array([x0, y0])).astype(np.int32), (bx + x0, by + y0, bw, bh), local,
                     max(a.fraccion_distintiva, b.fraccion_distintiva), a.por_watershed or b.por_watershed)


def detectar_frutas(img_bgr: np.ndarray, modelo=None, columnas=None, usar_tarjeta: bool = True,
                    tarjeta=None, frutas: list | None = None) -> DeteccionFrutas:
    """Encuentra TODOS los frutos de la foto y dice de qué fruta es cada uno.

    ``img_bgr`` de cualquier tamaño (se lleva a 1280 px de lado mayor). La cédula, si
    aparece, se excluye (no es fruto) y queda en ``.tarjeta`` para medir.
    ``frutas`` limita las frutas buscadas (por defecto, todos los perfiles).
    """
    from .referencia import detectar_tarjeta
    if modelo is None:
        modelo, columnas = cargar_modelo()
    img, escala = redimensionar(img_bgr, LADO_TRABAJO, ampliar=True)
    if tarjeta is None and usar_tarjeta:
        tarjeta = detectar_tarjeta(img)
    excluir = tarjeta.mascara(img.shape) if tarjeta is not None else None
    perfiles = perfiles_deteccion()
    if frutas:
        perfiles = {f: p for f, p in perfiles.items() if f in frutas}
    df, segs = generar_candidatos(img, perfiles, excluir, tarjeta=tarjeta)
    etapas = {k: v for k, v in next(iter(segs.values())).etapas.items() if k in ("hsv", "lab")} if segs else {}
    if df.empty:
        return DeteccionFrutas(img, escala, [], df, segs, tarjeta, etapas)

    clases = list(modelo.classes_)
    proba = modelo.predict_proba(df[columnas])
    df["clase"] = [clases[i] for i in proba.argmax(axis=1)]
    df["prob_clase"] = proba.max(axis=1)
    df["prob_perfil"] = [proba[i, clases.index(p)] if p in clases else 0.0 for i, p in enumerate(df["perfil"])]
    df["prob_no_fruta"] = proba[:, clases.index(NO_FRUTA)] if NO_FRUTA in clases else 0.0

    # 1) Candidatos aceptables: la SVM dice fruta (no "no_fruta") con probabilidad
    #    suficiente. Si coincide con el perfil que lo encontró (que sabe recortar esa
    #    fruta) o lo halló el detector genérico, basta PROB_MIN_PROPIO; si lo halló el
    #    perfil de OTRA fruta, se exige PROB_MIN_AJENO. A igual probabilidad gana el
    #    recorte del perfil propio, luego el genérico y por último el ajeno.
    es_fruta = df["clase"] != NO_FRUTA
    propio = es_fruta & (df["clase"] == df["perfil"]) & (df["prob_clase"] >= PROB_MIN_PROPIO)
    generico = es_fruta & (df["perfil"] == FONDO) & (df["prob_clase"] >= PROB_MIN_PROPIO)
    ajeno = es_fruta & ~propio & ~generico & (df["perfil"] != FONDO) & (df["prob_clase"] >= PROB_MIN_AJENO)
    df["puntaje"] = np.select([propio, generico, ajeno],
                              [df["prob_clase"], 0.95 * df["prob_clase"], 0.9 * df["prob_clase"]], 0.0)
    df["decision"] = np.where(~es_fruta, "no es fruta",
                              np.where(propio | generico | ajeno, "", "dudoso"))
    # 1b) Con la cédula se conoce el tamaño: lo que es mucho más chico que un fruto
    #     entero de su fruta es un trozo (el borde de otro fruto, un pedazo de tela).
    if "mm_largo" in df:
        minimo = df["clase"].map(LARGO_MIN_MM).fillna(0.0)
        chico = (df["puntaje"] > 0) & df["mm_largo"].notna() & (df["mm_largo"] < minimo)
        df.loc[chico, "puntaje"] = 0.0
        df.loc[chico, "decision"] = "muy pequeño"

    # 2) Supresión de repetidos: el mismo fruto hallado por varios perfiles. Primero
    #    van los candidatos del perfil PROPIO de su fruta (su segmentación está hecha
    #    para recortar esa fruta entera), luego los del detector genérico y al final los
    #    de perfiles ajenos (suelen ser trozos). Dentro de cada grupo gana el MÁS GRANDE:
    #    todos ya superan la probabilidad mínima y cada fuente da regiones que casi no se
    #    pisan, así que entre dos que se pisan, el menor es un trozo del mayor (la
    #    envolvente convexa de un fruto puede cubrir trozos sueltos del mismo fruto).
    dets = {}
    for fruta, res in segs.items():
        for d in res.detecciones:
            dets[(fruta, d.id)] = d
    det_de = lambda i: dets[(df.at[i, "perfil"], int(df.at[i, "id"]))]     # noqa: E731
    df["grupo"] = np.select([propio, generico], [0, 1], 2)
    orden = df[df["puntaje"] > 0].sort_values(["grupo", "area"], ascending=[True, False]).index
    aceptados = []
    for i in orden:
        if any(_solape(det_de(i), det_de(j)) > SOLAPE_MAX for j in aceptados):
            df.at[i, "decision"] = "repetido"
            continue
        aceptados.append(i)
        df.at[i, "decision"] = "aceptado"

    # 2b) Trozo en vez del fruto entero: si un objeto aceptado está casi todo dentro de
    #     un candidato descartado de la misma fruta, más grande (1.3 a 3 veces) y que no
    #     pisa a ningún otro objeto aceptado, se queda el candidato completo.
    for k, i in enumerate(list(aceptados)):
        a_i = det_de(i)
        area_i = max(np.count_nonzero(a_i.mascara_local), 1)
        mejor = None
        for j in df.index[(df["decision"] == "repetido") & (df["clase"] == df.at[i, "clase"])]:
            b_j = det_de(j)
            area_j = np.count_nonzero(b_j.mascara_local)
            if not 1.3 * area_i <= area_j <= 4 * area_i or _solape(a_i, b_j) < 0.8:
                continue
            if not _un_solo_fruto(df, j) or \
                    any(_dentro_de(det_de(o), b_j) > 0.15 for o in aceptados if o != i):
                continue
            clave = (df.at[j, "grupo"] == 0, df.at[j, "prob_clase"])
            if mejor is None or clave > mejor[0]:
                mejor = (clave, j)
        if mejor is not None:
            j = mejor[1]
            aceptados[aceptados.index(i)] = j
            df.at[i, "decision"], df.at[j, "decision"] = "trozo", "aceptado"

    # 2b') Un fruto partido en VARIOS trozos aceptados (manzana roja con rayas, brillos o
    #      etiqueta): si otro perfil o el detector genérico lo halló entero (misma fruta),
    #      ese candidato contiene a los trozos, no pisa a ningún otro objeto y tiene el
    #      tamaño y la forma de UN fruto, reemplaza a todos los trozos.
    reemplazos = df.index[(df["decision"] == "repetido") & (df["clase"] != NO_FRUTA)
                          & (df["prob_clase"] >= PROB_MIN_PROPIO)]
    for j in sorted(reemplazos, key=lambda j: -df.at[j, "area"]):
        if df.at[j, "decision"] != "repetido":
            continue
        b_j = det_de(j)
        trozos = [i for i in aceptados if df.at[i, "clase"] == df.at[j, "clase"]
                  and _solape(det_de(i), b_j) >= 0.7]
        if len(trozos) < 2 or not _un_solo_fruto(df, j):
            continue
        # Que no se coma a otro fruto: ninguno puede quedar dentro en más de un 15 %.
        if any(_dentro_de(det_de(o), b_j) > 0.15 for o in aceptados if o not in trozos):
            continue
        area_j = np.count_nonzero(b_j.mascara_local)
        if sum(np.count_nonzero(det_de(i).mascara_local) for i in trozos) < 0.35 * area_j:
            continue
        for i in trozos:
            aceptados.remove(i)
            df.at[i, "decision"] = "trozo"
        aceptados.append(j)
        df.at[j, "decision"] = "aceptado"

    # 2c) Un fruto partido en dos por su perfil (p. ej. la punta con manchas de un banano):
    #     un objeto pequeño que toca a otro de la misma fruta se une a él si la unión
    #     sigue teniendo la forma de esa fruta (solidez y alargamiento de su perfil).
    aceptados = _unir_trozos(df, aceptados, dets, det_de)
    # 2d) Con la cédula: dos partes del mismo fruto (p. ej. las dos caras de un plátano).
    aceptados = _unir_partes(df, aceptados, dets, det_de, tarjeta)

    # 3) Trozos: mucho menores que el fruto típico de SU fruta en esta foto.
    for fruta in df.loc[aceptados, "clase"].unique():
        idx = [i for i in aceptados if df.at[i, "clase"] == fruta]
        if len(idx) >= 2:
            mediana = float(np.median(df.loc[idx, "area"]))
            for i in idx:
                if df.at[i, "area"] < AREA_REL_MIN * mediana:
                    df.at[i, "decision"] = "trozo pequeño"
                    aceptados.remove(i)

    # 3b) Consenso: el mismo fruto suele salir recortado por varios perfiles (y por el
    #     detector genérico) casi igual; cada recorte "vota" con sus probabilidades y la
    #     fruta del objeto es la del promedio (un recorte raro no decide solo).
    cajas = list(zip(df["x"], df["y"], df["w"], df["h"]))
    for i in (list(aceptados) if USAR_CONSENSO else []):
        mismos = [k for k, c in enumerate(cajas) if iou(cajas[df.index.get_loc(i)], c) >= 0.7]
        voto = proba[mismos].mean(axis=0)
        clase = clases[int(voto.argmax())]
        if clase == NO_FRUTA:
            aceptados.remove(i)
            df.at[i, "decision"] = "no es fruta (consenso)"
            continue
        df.at[i, "clase"], df.at[i, "prob_clase"] = clase, float(voto.max())

    # 4) Identificadores en orden de lectura (filas de arriba a abajo).
    fila = max(1, img.shape[0] // 12)
    aceptados.sort(key=lambda i: (df.at[i, "y"] // fila, df.at[i, "x"]))
    df["id_final"] = np.nan
    objetos = []
    for nuevo_id, i in enumerate(aceptados, start=1):
        d = dets[(df.at[i, "perfil"], int(df.at[i, "id"]))]
        objetos.append(ObjetoFruta(nuevo_id, df.at[i, "clase"], float(df.at[i, "prob_clase"]),
                                   df.at[i, "perfil"], replace(d, id=nuevo_id)))
        df.at[i, "id_final"] = nuevo_id
    return DeteccionFrutas(img, escala, objetos, df, segs, tarjeta, etapas)


# ---------------------------------------------------------------------------
# Compatibilidad: "¿qué fruta hay en la foto?" (la más abundante)
# ---------------------------------------------------------------------------
@dataclass
class Reconocimiento:
    fruta: str
    puntajes: pd.DataFrame          # una fila por fruta: objetos hallados y parte del área (0-1)
    segmentaciones: dict            # {fruta: ResultadoSegmentacion}
    deteccion: DeteccionFrutas | None = None


def reconocer_fruta(img: np.ndarray, modelo=None, columnas=None) -> Reconocimiento:
    """La fruta principal de la foto (la de más área). Ver ``detectar_frutas`` para todas."""
    det = detectar_frutas(img, modelo, columnas)
    frutas = cfg.listar_perfiles()
    area = {f: 0.0 for f in frutas}
    objetos = {f: 0 for f in frutas}
    for o in det.objetos:
        area[o.fruta] += cv2.contourArea(o.deteccion.contorno)
        objetos[o.fruta] += 1
    tabla = pd.DataFrame({"fruta": frutas, "objetos": [objetos[f] for f in frutas],
                          "puntaje": [area[f] for f in frutas]})
    total = tabla["puntaje"].sum()
    if total > 0:
        tabla["puntaje"] = (tabla["puntaje"] / total).round(3)
    elif not det.candidatos.empty:              # ningún objeto aceptado: la fruta más probable
        c = det.candidatos
        prob = {f: float(c.loc[c["perfil"] == f, "prob_perfil"].max()) if (c["perfil"] == f).any() else 0.0
                for f in frutas}
        tabla["puntaje"] = [round(prob[f], 3) for f in frutas]
    tabla = tabla.sort_values("puntaje", ascending=False).reset_index(drop=True)
    return Reconocimiento(tabla.loc[0, "fruta"], tabla, det.segmentaciones, det)
