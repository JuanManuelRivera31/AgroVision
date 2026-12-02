"""Medida en centímetros con una tarjeta de referencia (la cédula) junto a los frutos.

La cédula de ciudadanía colombiana (y cualquier tarjeta bancaria o carné) tiene el
formato ID-1 de la norma ISO/IEC 7810: **85.60 x 53.98 mm**. Si aparece en la foto,
apoyada sobre la misma superficie que los frutos, da la escala exacta del plano de
la mesa, sin depender de la altura del celular ni de su focal.

Pasos:

1. **Detectar la tarjeta.** Es la región clara y poco saturada (blanca, beige o
   celeste) con forma de rectángulo de proporción 85.60 / 53.98 = 1.586. El texto y
   el código QR que lleva dentro se tapan rellenando el contorno.
2. **Esquinas precisas.** Las esquinas de la cédula son redondeadas, así que no se
   usan los vértices del contorno: se ajusta una recta (``cv2.fitLine``) a la parte
   central de cada lado y las esquinas son las intersecciones de esas rectas.
3. **Homografía** (``cv2.getPerspectiveTransform``) de esas 4 esquinas a un
   rectángulo de 85.60 x 53.98 mm. Lleva cualquier punto de la mesa a milímetros
   y corrige la inclinación del celular (si no está perfectamente cenital).
4. **Medir cada fruto**: su contorno se pasa a milímetros con la homografía
   (``cv2.perspectiveTransform``) y ahí se miden área, diámetro equivalente, largo
   (siguiendo la curva, útil en el plátano) y grosor.
5. **Corrección por la altura del fruto.** La tarjeta está en la mesa, pero el
   contorno que ve la cámara de un fruto apoyado está a media altura del fruto
   (h = grosor / 2), más cerca del lente, y por eso se ve más grande. Con la altura
   de la cámara Hc (que sale de la propia tarjeta: Hc = f · mm_por_px) el factor es
   (Hc - h) / Hc. Para un tomate de 5.5 cm a 30 cm del lente es ~9 %.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd

LARGO_TARJETA_MM = 85.60
ANCHO_TARJETA_MM = 53.98
ASPECTO_TARJETA = LARGO_TARJETA_MM / ANCHO_TARJETA_MM          # 1.586


@dataclass
class Tarjeta:
    """Tarjeta encontrada en la imagen (coordenadas de ESA imagen, en píxeles)."""
    esquinas: np.ndarray         # (4, 2) float32: recorren el lado largo primero
    contorno: np.ndarray         # contorno de la región detectada
    homografia: np.ndarray       # 3x3: píxel -> mm sobre el plano de la mesa
    mm_por_px: float             # escala media en la tarjeta
    largo_px: float              # lado largo medido (media de los dos lados largos)
    ancho_px: float              # lado corto medido
    rectangularidad: float       # área de la región / área del cuadrilátero (1 = rectángulo)

    @property
    def aspecto(self) -> float:
        return self.largo_px / max(self.ancho_px, 1e-6)

    def mascara(self, forma: tuple, margen_px: int = 6) -> np.ndarray:
        """Máscara 0/255 de la tarjeta (con margen) para excluirla de la detección de frutos."""
        m = np.zeros(forma[:2], np.uint8)
        cv2.fillConvexPoly(m, self.esquinas.astype(np.int32), 255)
        if margen_px > 0:
            m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                        (2 * margen_px + 1, 2 * margen_px + 1)))
        return m

    def a_mm(self, puntos_px: np.ndarray) -> np.ndarray:
        """Puntos (N, 2) o contorno (N, 1, 2) en píxeles -> (N, 2) en mm sobre la mesa."""
        p = np.asarray(puntos_px, np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(p, self.homografia).reshape(-1, 2)

    def escalada(self, factor: float) -> "Tarjeta":
        """La misma tarjeta para una imagen reescalada por ``factor``."""
        S = np.diag([1 / factor, 1 / factor, 1.0])
        return Tarjeta(self.esquinas * factor, (self.contorno * factor).astype(np.int32),
                       self.homografia @ S, self.mm_por_px / factor, self.largo_px * factor,
                       self.ancho_px * factor, self.rectangularidad)


# ---------------------------------------------------------------------------
# Detección
# ---------------------------------------------------------------------------
def _ordenar_esquinas(q: np.ndarray) -> np.ndarray:
    """Ordena 4 puntos en sentido horario empezando por el de arriba a la izquierda."""
    q = np.asarray(q, np.float32).reshape(4, 2)
    centro = q.mean(axis=0)
    ang = np.arctan2(q[:, 1] - centro[1], q[:, 0] - centro[0])
    q = q[np.argsort(ang)]                                  # horario en coordenadas de imagen
    inicio = int(np.argmin(q.sum(axis=1)))
    return np.roll(q, -inicio, axis=0)


def _interseccion(l1, l2):
    (vx1, vy1, x1, y1), (vx2, vy2, x2, y2) = l1, l2
    A = np.array([[vx1, -vx2], [vy1, -vy2]], np.float64)
    if abs(np.linalg.det(A)) < 1e-9:
        return None
    t, _ = np.linalg.solve(A, np.array([x2 - x1, y2 - y1], np.float64))
    return np.array([x1 + t * vx1, y1 + t * vy1], np.float32)


def _refinar_esquinas(contorno: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Esquinas como intersección de rectas ajustadas a la parte central de cada lado.

    Las esquinas de la cédula son redondeadas: los vértices del contorno quedan
    hacia adentro. Ajustando cada lado (sin sus extremos) se recupera la esquina real.
    """
    pts = contorno.reshape(-1, 2).astype(np.float32)
    lineas = []
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        ab = b - a
        largo = float(np.hypot(*ab))
        if largo < 5:
            return quad
        u = ab / largo
        n = np.array([-u[1], u[0]], np.float32)
        rel = pts - a
        t = rel @ u / largo                                  # 0..1 a lo largo del lado
        d = np.abs(rel @ n)                                  # distancia a la recta
        sel = pts[(t > 0.15) & (t < 0.85) & (d < max(4.0, 0.03 * largo))]
        if len(sel) < 10:
            return quad
        vx, vy, x0, y0 = cv2.fitLine(sel, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lineas.append((vx, vy, x0, y0))
    esquinas = []
    for i in range(4):
        p = _interseccion(lineas[i - 1], lineas[i])
        if p is None:
            return quad
        esquinas.append(p)
    esquinas = np.array(esquinas, np.float32)
    # Las esquinas refinadas no pueden alejarse mucho de las aproximadas.
    if np.max(np.linalg.norm(esquinas - quad, axis=1)) > 0.15 * np.linalg.norm(quad[0] - quad[2]):
        return quad
    return esquinas


def _construir(contorno: np.ndarray, esquinas: np.ndarray, rect: float) -> Tarjeta:
    q = _ordenar_esquinas(esquinas)
    lados = [float(np.linalg.norm(q[(i + 1) % 4] - q[i])) for i in range(4)]
    if lados[0] + lados[2] >= lados[1] + lados[3]:          # q0->q1 es un lado largo
        destino = [[0, 0], [LARGO_TARJETA_MM, 0], [LARGO_TARJETA_MM, ANCHO_TARJETA_MM], [0, ANCHO_TARJETA_MM]]
        largo, ancho = (lados[0] + lados[2]) / 2, (lados[1] + lados[3]) / 2
    else:
        q = np.roll(q, -1, axis=0)                           # que el primer lado sea el largo
        destino = [[0, 0], [LARGO_TARJETA_MM, 0], [LARGO_TARJETA_MM, ANCHO_TARJETA_MM], [0, ANCHO_TARJETA_MM]]
        largo, ancho = (lados[1] + lados[3]) / 2, (lados[0] + lados[2]) / 2
    Hm = cv2.getPerspectiveTransform(q.astype(np.float32), np.float32(destino))
    mm_px = (LARGO_TARJETA_MM / largo + ANCHO_TARJETA_MM / ancho) / 2
    return Tarjeta(q, contorno, Hm, mm_px, largo, ancho, rect)


def _apoyo_lados(contorno: np.ndarray, quad: np.ndarray) -> list:
    """Fracción de cada lado del cuadrilátero que tiene contorno pegado a él (0..1).

    Un lado tapado por un fruto tiene poco apoyo; un borde recto real, casi 1.
    """
    pts = contorno.reshape(-1, 2).astype(np.float32)
    apoyo = []
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        largo = float(np.hypot(*(b - a)))
        if largo < 5:
            return [0.0] * 4
        u = (b - a) / largo
        n = np.array([-u[1], u[0]], np.float32)
        rel = pts - a
        t, d = rel @ u / largo, np.abs(rel @ n)
        cerca = (t >= 0) & (t <= 1) & (d < max(4.0, 0.035 * largo))
        tramos = np.zeros(20, bool)
        tramos[np.clip((t[cerca] * 20).astype(int), 0, 19)] = True
        apoyo.append(float(tramos.mean()))
    return apoyo


def _candidatas(mascara: np.ndarray, area_img: float, tol_aspecto: float, rect_min: float) -> list:
    """Regiones con forma de tarjeta en una máscara binaria: [(puntaje, contorno, quad, rect)].

    Acepta también la cédula TAPADA EN PARTE por un fruto (pasa al poner los frutos
    junto a ella): se toma el rectángulo mínimo de su envolvente y se exige que sus
    lados estén apoyados en bordes rectos reales (al menos un tramo de cada lado y la
    mayor parte del perímetro). Las esquinas salen después de las rectas de los lados.
    """
    salida = []
    alto, ancho = mascara.shape[:2]
    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for c in contornos:
        area = cv2.contourArea(c)
        if not (0.002 * area_img <= area <= 0.25 * area_img):
            continue
        # La cédula tiene que verse completa: lo que toca el marco de la foto es fondo
        # (una pared, una bolsa, el borde de la mesa) aunque tenga forma de rectángulo.
        bx, by, bw, bh = cv2.boundingRect(c)
        if bx <= 2 or by <= 2 or bx + bw >= ancho - 2 or by + bh >= alto - 2:
            continue
        (cx, cy), (w, h), ang = cv2.minAreaRect(c)
        if min(w, h) < 15:
            continue
        hull = cv2.convexHull(c)
        aprox = cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True)
        quad = aprox.reshape(-1, 2).astype(np.float32) if len(aprox) == 4 else \
            cv2.boxPoints(((cx, cy), (w, h), ang)).astype(np.float32)
        quad = _ordenar_esquinas(quad)
        area_quad = cv2.contourArea(quad)
        if area_quad <= 0:
            continue
        rect = area / area_quad
        aspecto = _aspecto_quad(quad)
        if abs(aspecto - ASPECTO_TARJETA) <= tol_aspecto and rect >= rect_min and _angulos_rectos(quad):
            # Puntaje: lo más rectangular y lo más parecido a 1.586; a igualdad, la más grande.
            puntaje = rect - abs(aspecto - ASPECTO_TARJETA) + 0.05 * np.sqrt(area / area_img)
            salida.append((puntaje, c, quad, rect))
            continue
        # ¿Tarjeta tapada en parte? Rectángulo mínimo de la envolvente + lados rectos reales.
        caja = _ordenar_esquinas(cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.float32))
        area_caja = cv2.contourArea(caja)
        if area_caja <= 0:
            continue
        rect_t, aspecto_t = area / area_caja, _aspecto_quad(caja)
        apoyo = _apoyo_lados(c, caja)
        if (abs(aspecto_t - ASPECTO_TARJETA) <= tol_aspecto and rect_t >= 0.6
                and min(apoyo) >= 0.25 and sum(apoyo) >= 2.6
                and cv2.contourArea(hull) / area_caja >= 0.85):
            puntaje = rect_t - abs(aspecto_t - ASPECTO_TARJETA) - 0.2 + 0.05 * np.sqrt(area / area_img)
            salida.append((puntaje, c, caja, rect_t))
    return salida


def _angulos_rectos(quad: np.ndarray, tol_grados: float = 25.0) -> bool:
    """Las 4 esquinas cerca de 90° (la inclinación del celular las deforma poco)."""
    for i in range(4):
        u, v = quad[i - 1] - quad[i], quad[(i + 1) % 4] - quad[i]
        cos = float(u @ v) / max(float(np.linalg.norm(u) * np.linalg.norm(v)), 1e-9)
        if abs(np.degrees(np.arccos(np.clip(cos, -1, 1))) - 90) > tol_grados:
            return False
    return True


def _aspecto_quad(quad: np.ndarray) -> float:
    lados = [np.linalg.norm(quad[(i + 1) % 4] - quad[i]) for i in range(4)]
    a1, a2 = (lados[0] + lados[2]) / 2, (lados[1] + lados[3]) / 2
    return float(max(a1, a2) / max(min(a1, a2), 1e-6))


def detectar_tarjeta(img_bgr: np.ndarray, v_min: int = 135, s_max: int = 95,
                     tol_aspecto: float = 0.35, rect_min: float = 0.88) -> Tarjeta | None:
    """Busca la cédula (tarjeta ID-1) en la foto. Devuelve None si no la encuentra.

    Estrategia 1 (la habitual): región clara y poco saturada con forma de tarjeta.
    Estrategia 2 (respaldo, p. ej. cédula sobre una mesa clara): contornos cerrados
    de los bordes de Canny con forma de tarjeta.

    La proporción admitida (1.586 ± ``tol_aspecto``) deja margen para fotos tomadas
    algo inclinadas, en las que la tarjeta se ve más alargada; la homografía corrige
    luego esa inclinación. Las esquinas tienen que quedar cerca de 90°.
    """
    alto, ancho = img_bgr.shape[:2]
    area_img = float(alto * ancho)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    k = max(5, int(0.012 * max(alto, ancho)) | 1)
    nucleo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    def mejor(mascara: np.ndarray) -> Tarjeta | None:
        rellena = np.zeros_like(mascara)               # tapa el texto y el QR de la tarjeta
        cs, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(rellena, cs, -1, 255, cv2.FILLED)
        cands = _candidatas(rellena, area_img, tol_aspecto, rect_min)
        for _, c, quad, rect in sorted(cands, key=lambda t: -t[0]):
            esquinas = _refinar_esquinas(c, quad)
            if _angulos_rectos(esquinas) and abs(_aspecto_quad(esquinas) - ASPECTO_TARJETA) <= tol_aspecto:
                return _construir(c, esquinas, rect)
        return None

    clara = cv2.inRange(hsv, (0, 0, v_min), (179, s_max, 255))
    clara = cv2.morphologyEx(clara, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    clara = cv2.morphologyEx(clara, cv2.MORPH_CLOSE, nucleo)
    tarjeta = mejor(clara)
    if tarjeta is None:
        gris = cv2.GaussianBlur(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        bordes = cv2.dilate(cv2.Canny(gris, 40, 120), np.ones((3, 3), np.uint8))
        tarjeta = mejor(cv2.morphologyEx(bordes, cv2.MORPH_CLOSE, nucleo))
    return tarjeta


def ocultar_datos_tarjeta(img_bgr: np.ndarray, tarjeta: Tarjeta | None = None,
                          margen_mm: float = 1.5) -> tuple:
    """Copia de la foto con el interior de la cédula tapado (nombre, número, foto y QR).

    La cédula es un documento con datos personales: las fotos que se guardan o se
    comparten no deben dejarlos legibles. Se rellena todo el interior de la tarjeta
    (salvo un borde de ``margen_mm``) con el color claro de la propia tarjeta,
    conservando su degradado de luz. El contorno no cambia, así que la tarjeta se
    sigue detectando y midiendo igual (lo comprueban las pruebas).

    Devuelve ``(imagen, tarjeta)``; si no hay tarjeta, la imagen sin cambios y None.
    """
    t = tarjeta if tarjeta is not None else detectar_tarjeta(img_bgr)
    salida = img_bgr.copy()
    if t is None:
        return salida, None
    alto, ancho = img_bgr.shape[:2]
    m = margen_mm
    interior_mm = np.float32([[m, m], [LARGO_TARJETA_MM - m, m],
                              [LARGO_TARJETA_MM - m, ANCHO_TARJETA_MM - m], [m, ANCHO_TARJETA_MM - m]])
    interior_px = cv2.perspectiveTransform(interior_mm.reshape(-1, 1, 2),
                                           np.linalg.inv(t.homografia)).reshape(-1, 2)
    tapar = np.zeros((alto, ancho), np.uint8)
    cv2.fillConvexPoly(tapar, np.round(interior_px).astype(np.int32), 255)
    # Un fruto apoyado ENCIMA de la tarjeta no se pinta: es una mancha de color GRANDE
    # que está sobre todo fuera de la tarjeta y entra en ella con el mismo color. Los
    # reflejos y el texto de la cédula no cumplen eso y se tapan siempre.
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    color = ((hsv[..., 1] > 70) & (hsv[..., 2] > 40)).astype(np.uint8)
    color = cv2.morphologyEx(color, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    fuera = cv2.dilate(t.mascara((alto, ancho), 0), np.ones((9, 9), np.uint8)) == 0
    area_tarjeta = float(cv2.contourArea(t.esquinas.astype(np.float32)))
    n, etiquetas = cv2.connectedComponents(color)
    tono = hsv[..., 0].astype(np.int16)
    for k in np.unique(etiquetas[(tapar > 0) & (color > 0)]):
        if k == 0:
            continue
        comp = etiquetas == k
        dentro_k, fuera_k = comp & (tapar > 0), comp & fuera
        if fuera_k.sum() < max(dentro_k.sum(), 0.1 * area_tarjeta):
            continue
        # Solo los píxeles de dentro con el mismo tono que la parte de afuera.
        t_fuera = np.median(tono[fuera_k])
        dif = np.abs(tono - t_fuera)
        tapar[dentro_k & (np.minimum(dif, 180 - dif) <= 12)] = 0
    # Color de relleno: los píxeles más claros de la tarjeta (el fondo, sin letras),
    # con un plano por canal para conservar el degradado de la luz.
    gris = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    dentro = tapar > 0
    claros = dentro & (gris >= np.percentile(gris[dentro], 60))
    ys, xs = np.nonzero(claros)
    A = np.column_stack([np.ones(len(xs)), xs / ancho, ys / alto])
    ys_t, xs_t = np.nonzero(dentro)
    B = np.column_stack([np.ones(len(xs_t)), xs_t / ancho, ys_t / alto])
    rng = np.random.default_rng(0)
    for c in range(3):
        coef, *_ = np.linalg.lstsq(A, img_bgr[ys, xs, c].astype(np.float64), rcond=None)
        salida[ys_t, xs_t, c] = np.clip(B @ coef + rng.normal(0, 1.5, len(xs_t)), 0, 255).astype(np.uint8)
    return salida, t


# ---------------------------------------------------------------------------
# Medidas
# ---------------------------------------------------------------------------
def altura_camara_mm(tarjeta: Tarjeta, f_px: float) -> float:
    """Distancia del lente a la mesa: Hc = f · (mm por píxel en la tarjeta)."""
    return float(f_px * tarjeta.mm_por_px)


def largo_por_eje(contorno_mm: np.ndarray, paso_mm: float = 1.0) -> float:
    """Largo del fruto siguiendo su eje, aunque sea curvo (plátano).

    Se orienta el contorno con su eje principal (PCA), se corta en franjas
    perpendiculares de ``paso_mm`` y se unen los puntos medios de cada franja: la
    longitud de esa línea es el largo "por dentro" del fruto. En un fruto redondo
    coincide con el diámetro; en un plátano curvo es mayor que la cuerda.
    """
    return _eje_y_grosor(contorno_mm, paso_mm)[0]


def grosor_maximo(contorno_mm: np.ndarray, paso_mm: float = 0.5) -> float:
    """Grosor del fruto: diámetro del mayor círculo que cabe dentro (transformada de distancia).

    En un fruto redondo es su diámetro; en un mango, su eje menor; en un plátano, su
    parte más gruesa. (El lado corto del rectángulo mínimo exagera en frutos curvos.)
    """
    return _eje_y_grosor(contorno_mm, paso_mm)[1]


def _eje_y_grosor(contorno_mm: np.ndarray, paso_mm: float = 1.0) -> tuple:
    pts = np.asarray(contorno_mm, np.float64).reshape(-1, 2)
    if len(pts) < 5:
        return float("nan"), float("nan")
    centro = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - centro, full_matrices=False)
    local = (pts - centro) @ vt.T                       # eje 0 = eje principal
    escala = 1.0 / paso_mm
    x0, y0 = local.min(axis=0)
    lienzo_pts = np.round((local - [x0, y0]) * escala).astype(np.int32) + 2
    w, h = lienzo_pts.max(axis=0) + 3
    m = np.zeros((int(h), int(w)), np.uint8)
    cv2.fillPoly(m, [lienzo_pts.reshape(-1, 1, 2)], 255)
    grosor = 2 * float(cv2.distanceTransform(m, cv2.DIST_L2, 5).max()) / escala
    medios = []
    for x in range(m.shape[1]):
        ys = np.flatnonzero(m[:, x])
        if len(ys):
            medios.append((x, (ys[0] + ys[-1]) / 2))
    if len(medios) < 2:
        return float("nan"), grosor
    medios = np.array(medios, np.float64)
    # Suaviza la línea media (los bordes pixelados la hacen zigzaguear).
    if len(medios) >= 7:
        k = np.ones(5) / 5
        medios[2:-2, 1] = np.convolve(medios[:, 1], k, mode="valid")
    return float(np.sum(np.hypot(*np.diff(medios, axis=0).T)) / escala + paso_mm), grosor


def medir_con_tarjeta(detecciones: list, tarjeta: Tarjeta, f_px: float | None = None,
                      corregir_altura: bool = True) -> pd.DataFrame:
    """Medidas en mm de cada detección. ``tarjeta`` y ``detecciones`` en la MISMA imagen.

    ``f_px`` (focal en píxeles de esa imagen) solo se usa para la corrección por la
    altura del fruto; sin ella se devuelven las medidas sobre el plano de la mesa.
    """
    Hc = altura_camara_mm(tarjeta, f_px) if (corregir_altura and f_px) else None
    filas = []
    for d in detecciones:
        c_mm = tarjeta.a_mm(d.contorno)
        area = float(cv2.contourArea(c_mm.reshape(-1, 1, 2).astype(np.float32)))
        (_, _), (l1, l2), _ = cv2.minAreaRect(c_mm.reshape(-1, 1, 2).astype(np.float32))
        largo_eje, grosor_plano = _eje_y_grosor(c_mm)
        largo_plano = max(largo_eje, max(l1, l2))
        if not np.isfinite(grosor_plano):
            grosor_plano = min(l1, l2)
        diam_plano = float(np.sqrt(4 * area / np.pi))
        if Hc:
            # El contorno está a media altura del fruto (h = grosor / 2): se ve aumentado
            # Hc / (Hc - h). grosor = grosor_plano · (Hc - grosor/2) / Hc, despejado:
            grosor = grosor_plano / (1 + grosor_plano / (2 * Hc))
            k = (Hc - grosor / 2) / Hc
        else:
            grosor, k = grosor_plano, 1.0
        filas.append({
            "id": d.id,
            "diametro_equiv_mm": diam_plano * k,
            "largo_mm": largo_plano * k,
            "grosor_mm": grosor,
            "area_mm2": area * k * k,
            "profundidad_mm": (Hc - grosor / 2) if Hc else np.nan,
        })
    df = pd.DataFrame(filas, columns=["id", "diametro_equiv_mm", "largo_mm", "grosor_mm",
                                      "area_mm2", "profundidad_mm"])
    if len(df):
        rel = df["diametro_equiv_mm"] / df["diametro_equiv_mm"].median()
        df["tamano_relativo"] = np.select([rel < 0.9, rel > 1.1], ["Pequeño", "Grande"], "Mediano")
    return df


def dibujar_tarjeta(img: np.ndarray, tarjeta: Tarjeta | None) -> np.ndarray:
    """Marca la tarjeta de referencia y su escala sobre la imagen."""
    salida = img.copy()
    if tarjeta is None:
        return salida
    q = tarjeta.esquinas.astype(np.int32)
    cv2.polylines(salida, [q], True, (255, 0, 255), 3, cv2.LINE_AA)
    for p in q:
        cv2.circle(salida, tuple(int(v) for v in p), 6, (255, 0, 255), -1)
    x, y = int(q[:, 0].min()), int(q[:, 1].min())
    texto = f"Cedula 8.56 x 5.40 cm ({1 / tarjeta.mm_por_px:.2f} px/mm)"
    escala_txt = max(0.5, img.shape[1] / 2000)
    pos = (x, max(y - 10, 20))
    cv2.putText(salida, texto, pos, cv2.FONT_HERSHEY_SIMPLEX, escala_txt, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(salida, texto, pos, cv2.FONT_HERSHEY_SIMPLEX, escala_txt, (255, 0, 255), 2, cv2.LINE_AA)
    return salida
