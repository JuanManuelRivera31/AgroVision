r"""Genera escenas SINTÉTICAS con frutas mezcladas para entrenar (y evaluar) el reconocedor.

No forma parte del sistema: es aumento de datos para llenar vacíos (hay pocas fotos de
manzana y de mango en el escenario real del proyecto, y ninguna foto real con frutas
mezcladas).

1. **Recortes.** De cada fruto anotado (``data/anotaciones_cajas.csv``) que no toca el
   borde de su foto se saca su silueta con GrabCut dentro de su caja.
2. **Fondos.** Fotos reales del proyecto con la cédula (``cedula_*``): tapete negro,
   tela, caja plástica. En la mitad de las escenas sus frutos se conservan; en la otra
   mitad se usan las fotos del tapete con los frutos borrados (``fondo_limpio``), donde
   caben frutos grandes (mango, plátano) junto a los demás.
3. **Pegado.** En los huecos libres del fondo se pegan 2 a 5 frutos de otras fotos, a
   tamaño real (la cédula del fondo da los mm por píxel; rangos amplios de ``LARGO_MM``:
   tomate 5.5-11 cm, manzana 6.5-11.5 cm, mango 10-17 cm de largo, plátano 15-25 cm),
   girados al azar, con borde suavizado y una sombra leve.
4. Se guarda la escena en ``data/entrenamiento/mezclas/``, sus cajas (las del fondo y las
   pegadas, cada una con su fruta) en ``data/anotaciones_cajas.csv`` y de qué fotos salió
   en ``mezclas/fuentes.csv`` (la evaluación lo usa para no mezclar entrenamiento y prueba).

    .\.venv\Scripts\python herramientas/generar_mezclas.py --n 60
"""
from __future__ import annotations

import argparse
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

DIR_MEZCLAS = cfg.DIR_ENTRENAMIENTO / "mezclas"
FRUTAS = ("tomate", "banano", "mango", "manzana")
# Largo (mm) del eje mayor de cada fruta TAL COMO SE VE en la foto con la cédula (el
# contorno de un fruto apoyado está más cerca del lente que la cédula y se ve ~10-20 %
# más grande). Rangos amplios que se pisan entre frutas (tomates grandes, manzanas
# pequeñas): así el reconocedor no puede fiarse solo del tamaño. Medido en las fotos
# propias: tomate 57-115, manzana 68-139, mango 110-220, plátano 141-245.
LARGO_MM = {"tomate": (55, 110), "manzana": (65, 115), "mango": (100, 170), "banano": (150, 250)}
# Se pegan algo más manzanas y mangos (las que más se confunden entre sí y con el tomate).
PESO_FRUTA = {"manzana": 0.30, "mango": 0.30, "tomate": 0.20, "banano": 0.20}


def recortar(img: np.ndarray, caja: tuple) -> tuple | None:
    """Silueta del fruto dentro de su caja (GrabCut). Devuelve (recorte BGR, máscara) o None."""
    x, y, w, h = caja
    H, W = img.shape[:2]
    mx, my = int(0.15 * w) + 4, int(0.15 * h) + 4
    x0, y0, x1, y1 = max(0, x - mx), max(0, y - my), min(W, x + w + mx), min(H, y + h + my)
    roi = img[y0:y1, x0:x1]
    m = np.zeros(roi.shape[:2], np.uint8)
    try:
        cv2.grabCut(roi, m, (x - x0, y - y0, w, h), np.zeros((1, 65)), np.zeros((1, 65)), 5,
                    cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return None
    fg = np.where((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(fg)
    if n < 2:
        return None
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    fg = ((lab == k) * 255).astype(np.uint8)
    cs, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    fg = np.zeros_like(fg)
    cv2.drawContours(fg, cs, -1, 255, cv2.FILLED)          # sin huecos
    frac = cv2.countNonZero(fg) / float(w * h)
    if not 0.35 <= frac <= 0.97:
        return None
    bx, by, bw, bh = cv2.boundingRect(fg)
    # La silueta tiene que ser el fruto ENTERO: que llene su caja y sea maciza (GrabCut a
    # veces se queda con una cuña de un fruto que llena la foto).
    c = max(cs, key=cv2.contourArea)
    solidez = cv2.contourArea(c) / max(cv2.contourArea(cv2.convexHull(c)), 1)
    if bw < 0.85 * w or bh < 0.85 * h or solidez < 0.9:
        return None
    return roi[by:by + bh, bx:bx + bw].copy(), fg[by:by + bh, bx:bx + bw].copy()


def girar(recorte: np.ndarray, mascara: np.ndarray, angulo: float, escala: float) -> tuple:
    h, w = mascara.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angulo, escala)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos) + 2, int(h * cos + w * sin) + 2
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    r = cv2.warpAffine(recorte, M, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    m = cv2.warpAffine(mascara, M, (nw, nh), flags=cv2.INTER_LINEAR)
    return r, m


def pegar(fondo: np.ndarray, recorte: np.ndarray, mascara: np.ndarray, x: int, y: int,
          rng: np.random.Generator) -> None:
    """Pega con borde suavizado y una sombra leve desplazada (modifica ``fondo``)."""
    h, w = mascara.shape
    zona = fondo[y:y + h, x:x + w].astype(np.float32)
    lado = max(5, int(0.08 * max(h, w)) | 1)
    sombra = cv2.GaussianBlur(mascara, (lado, lado), 0).astype(np.float32) / 255
    dx, dy = int(rng.integers(2, 6)), int(rng.integers(3, 8))
    sombra = np.roll(np.roll(sombra, dy, axis=0), dx, axis=1)
    zona *= (1 - 0.35 * sombra)[..., None]
    alfa = cv2.GaussianBlur(mascara, (3, 3), 0).astype(np.float32)[..., None] / 255
    zona = alfa * recorte.astype(np.float32) + (1 - alfa) * zona
    fondo[y:y + h, x:x + w] = np.clip(zona, 0, 255).astype(np.uint8)


def fondo_limpio(img: np.ndarray, cajas: list, tarjeta_mask: np.ndarray, rng: np.random.Generator,
                 margen: int = 28) -> np.ndarray:
    """Quita los frutos de una foto (sus cajas) y deja el tapete vacío con la cédula.

    Cada zona se rellena con la iluminación del fondo (polinomio de grado 2 ajustado a
    los píxeles libres del tapete) más textura fina real copiada de zonas libres.
    """
    H, W = img.shape[:2]
    quitar = np.zeros((H, W), np.uint8)
    for x, y, w, h in cajas:
        cv2.rectangle(quitar, (x - margen, y - margen), (x + w + margen + 10, y + h + margen + 10), 255, -1)
    quitar[tarjeta_mask > 0] = 0
    libre = (quitar == 0) & (tarjeta_mask == 0)
    # Solo el fondo "parecido" al de alrededor de los frutos (el tapete, no la madera del borde).
    anillo = cv2.dilate(quitar, np.ones((61, 61), np.uint8)) & ~quitar & ~tarjeta_mask
    ref_px = img[anillo > 0].astype(np.float32)
    media = np.median(ref_px, axis=0)
    cerca = libre & (np.linalg.norm(img.astype(np.float32) - media, axis=2) < 28)
    cerca = cv2.erode(cerca.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    ys, xs = np.nonzero(cerca)
    sel = rng.choice(len(ys), min(len(ys), 20000), replace=False)
    ys, xs = ys[sel], xs[sel]
    def base(xx, yy):
        u, v = xx / W, yy / H
        return np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], axis=-1)
    A = base(xs.astype(np.float32), ys.astype(np.float32))
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    B = base(xx, yy)
    salida = img.astype(np.float32).copy()
    suave = np.zeros_like(salida)
    for c in range(3):
        coef, *_ = np.linalg.lstsq(A, img[ys, xs, c].astype(np.float32), rcond=None)
        suave[..., c] = B @ coef
    # Textura: residuo (img - suave) de zonas libres, copiado en mosaico.
    resid = img.astype(np.float32)
    resid = resid - cv2.GaussianBlur(resid, (0, 0), 6)      # solo la textura fina (media cero)
    resid[~cerca] = 0
    tex = np.zeros_like(salida)
    paso = 64
    for y0 in range(0, H, paso):
        for x0 in range(0, W, paso):
            for _ in range(30):
                sy, sx = rng.integers(0, H - paso), rng.integers(0, W - paso)
                if cerca[sy:sy + paso, sx:sx + paso].all():
                    break
            hh, ww = min(paso, H - y0), min(paso, W - x0)
            tex[y0:y0 + hh, x0:x0 + ww] = resid[sy:sy + hh, sx:sx + ww]
    relleno = np.clip(suave + tex, 0, 255)
    alfa = cv2.GaussianBlur(quitar, (31, 31), 0).astype(np.float32)[..., None] / 255
    alfa[tarjeta_mask > 0] = 0
    salida = alfa * relleno + (1 - alfa) * salida
    return np.clip(salida, 0, 255).astype(np.uint8)


def cargar_recortes(anot: pd.DataFrame, permitidas: set | None = None, verbose: bool = True) -> dict:
    """Siluetas de los frutos anotados (solo de las fotos ``permitidas``, si se dan)."""
    reales = anot[anot["fruta"].isin(FRUTAS) & ~anot["imagen"].str.startswith("mezcla_")]
    if permitidas is not None:
        reales = reales[reales["imagen"].isin(permitidas)]
    recortes: dict = {f: [] for f in FRUTAS}
    imagenes: dict = {}
    for _, f in reales.iterrows():
        ruta = cfg.ruta_imagen(f["imagen"])
        if not ruta.is_file():
            continue
        if f["imagen"] not in imagenes:
            imagenes[f["imagen"]] = proc.cargar_imagen(ruta)
        img = imagenes[f["imagen"]]
        H, W = img.shape[:2]
        x, y, w, h = int(f["x"]), int(f["y"]), int(f["w"]), int(f["h"])
        if x <= 3 or y <= 3 or x + w >= W - 3 or y + h >= H - 3:
            continue                                     # cortado por el marco
        r = recortar(img, (x, y, w, h))
        if r is not None:
            recortes[f["fruta"]].append((f["imagen"], *r))
    if verbose:
        print("  recortes:", {k: len(v) for k, v in recortes.items()})
    return recortes


def generar_escena(nombre_fondo: str, limpio: bool, recortes: dict, anot: pd.DataFrame,
                   rng: np.random.Generator) -> tuple | None:
    """Una escena mezclada. Devuelve (imagen, [(x, y, w, h, fruta, categoria)], fotos de origen) o None."""
    fondo = proc.cargar_imagen(cfg.ruta_imagen(nombre_fondo)).copy()
    H, W = fondo.shape[:2]
    tarjeta = ref.detectar_tarjeta(fondo)
    if tarjeta is None:
        return None
    ocupado = np.zeros((H, W), np.uint8)
    cajas_fondo = anot[(anot["imagen"] == nombre_fondo) & anot["fruta"].notna()]
    if limpio:                                      # se borran sus frutos: queda el tapete vacío
        cajas = [(int(f["x"]), int(f["y"]), int(f["w"]), int(f["h"])) for _, f in cajas_fondo.iterrows()]
        fondo = fondo_limpio(fondo, cajas, tarjeta.mascara((H, W), 8), rng)
        cajas_fondo = cajas_fondo.iloc[0:0]
        # El tapete ocupa casi toda la foto; fuera de él (madera, piso) no se pega nada.
        cv2.rectangle(ocupado, (0, int(0.88 * H)), (W, H), 255, -1)
    for _, f in cajas_fondo.iterrows():
        x, y, w, h = int(f["x"]), int(f["y"]), int(f["w"]), int(f["h"])
        cv2.rectangle(ocupado, (x - 12, y - 12), (x + w + 12, y + h + 12), 255, -1)
    ocupado |= tarjeta.mascara((H, W), 15)
    m = 12
    ocupado[:m], ocupado[-m:], ocupado[:, :m], ocupado[:, -m:] = 255, 255, 255, 255

    frutas = [f for f in PESO_FRUTA if recortes.get(f)]
    pesos = np.array([PESO_FRUTA[f] for f in frutas])
    cajas_gt = [(int(f["x"]), int(f["y"]), int(f["w"]), int(f["h"]), f["fruta"], f["categoria"])
                for _, f in cajas_fondo.iterrows()]
    origenes, pegados = [nombre_fondo], 0
    for _ in range(int(rng.integers(4, 9)) if limpio else int(rng.integers(2, 6))):
        if not frutas:
            break
        fruta = str(rng.choice(frutas, p=pesos / pesos.sum()))
        origen, recorte, mascara = recortes[fruta][int(rng.integers(len(recortes[fruta])))]
        (_, _), (l1, l2), _ = cv2.minAreaRect(cv2.findNonZero(mascara))
        largo_px = rng.uniform(*LARGO_MM[fruta]) / tarjeta.mm_por_px
        r, mk = girar(recorte, mascara, rng.uniform(0, 360), largo_px / max(l1, l2, 1))
        mk = (mk > 127).astype(np.uint8) * 255
        h, w = mk.shape
        if h >= H - 2 * m or w >= W - 2 * m:
            continue
        for _ in range(60):                         # busca un hueco libre
            x, y = int(rng.integers(m, W - w - m)), int(rng.integers(m, H - h - m))
            if not ocupado[y:y + h, x:x + w].any():
                break
        else:
            continue
        # Un poco de variación de luz para que no todos los recortes se vean iguales.
        r = np.clip(r.astype(np.float32) * rng.uniform(0.85, 1.1), 0, 255).astype(np.uint8)
        pegar(fondo, r, mk, x, y, rng)
        bx, by, bw, bh = cv2.boundingRect(mk)
        cv2.rectangle(ocupado, (x + bx - 12, y + by - 12), (x + bx + bw + 12, y + by + bh + 12), 255, -1)
        cajas_gt.append((x + bx, y + by, bw, bh, fruta, np.nan))
        origenes.append(origen)
        pegados += 1
    if not pegados:
        return None
    return fondo, cajas_gt, list(dict.fromkeys(origenes))


def fondos_disponibles(anot: pd.DataFrame, permitidas: set | None = None) -> tuple:
    fondos = sorted(n for n in anot["imagen"].unique() if n.startswith("cedula_")
                    and (permitidas is None or n in permitidas))
    # Fondos "limpios" (se borran sus frutos): la mesa de los plátanos y el tapete negro liso.
    return fondos, [n for n in fondos if n.startswith(("cedula_banano_mesa", "cedula_manzana_verde"))]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split(chr(10))[0])
    ap.add_argument("--n", type=int, default=60, help="número de escenas")
    ap.add_argument("--semilla", type=int, default=0)
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    rng = np.random.default_rng(a.semilla)

    anot = pd.read_csv(cfg.ARCHIVO_ANOTACIONES, encoding="utf-8-sig")
    anot = anot[~anot["imagen"].str.startswith("mezcla_")]
    print("Recortando frutos (GrabCut)...")
    recortes = cargar_recortes(anot)
    fondos, limpios = fondos_disponibles(anot)
    DIR_MEZCLAS.mkdir(parents=True, exist_ok=True)
    for viejo in DIR_MEZCLAS.glob("mezcla_*.jpg"):
        viejo.unlink()
    filas, fuentes = [], []
    for k in range(a.n):
        limpio = k % 2 == 1
        nombre_fondo = limpios[(k // 2) % len(limpios)] if limpio else fondos[(k // 2) % len(fondos)]
        escena = generar_escena(nombre_fondo, limpio, recortes, anot, rng)
        if escena is None:
            continue
        img, cajas, origenes = escena
        nombre = f"mezcla_{k:03d}.jpg"
        cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(str(DIR_MEZCLAS / nombre))
        filas += [{"imagen": nombre, "x": x, "y": y, "w": w, "h": h, "categoria": c, "fruta": f}
                  for x, y, w, h, f, c in cajas]
        fuentes.append({"imagen": nombre, "fuentes": ";".join(origenes)})

    total = pd.concat([pd.read_csv(cfg.ARCHIVO_ANOTACIONES, encoding="utf-8-sig").query(
        "~imagen.str.startswith('mezcla_')", engine="python"), pd.DataFrame(filas)], ignore_index=True)
    total.to_csv(cfg.ARCHIVO_ANOTACIONES, index=False, encoding="utf-8-sig")
    pd.DataFrame(fuentes).to_csv(rec.ARCHIVO_FUENTES, index=False, encoding="utf-8-sig")
    pegadas = pd.DataFrame(filas)
    pegadas = pegadas[pegadas["categoria"].isna()]["fruta"].value_counts().to_dict()
    print(f"{len(fuentes)} escenas en {DIR_MEZCLAS.relative_to(cfg.RAIZ)}; frutos pegados: {pegadas}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
