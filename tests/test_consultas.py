"""Pruebas de las consultas en lenguaje natural (agrovision/consultas.py).

Usan tablas de resultados guardadas de fotos reales (tests/datos/consultas/*.csv), así que
no necesitan las fotos ni el reconocedor.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "herramientas"))

from agrovision import consultas as nl                     # noqa: E402

DATOS = RAIZ / "tests" / "datos" / "consultas"


def escena(nombre: str) -> nl.Resultados:
    return nl.Resultados.desde_csv(DATOS / f"{nombre}.csv")


@pytest.mark.parametrize("grupo", ["desarrollo", "prueba", "validacion", "final"])
def test_grupos_de_preguntas(grupo):
    """Regresión: las 306 preguntas de evaluación se entienden y se responden bien."""
    import evaluar_consultas as ev
    d = ev.evaluar(grupo)
    malas = d[~d["ok"]]
    assert malas.empty, "\n".join(f"{r.pregunta} -> {r.intencion}: {r.respuesta}" for r in malas.itertuples())


def test_robusto_a_tildes_mayusculas_y_errores_de_tipeo():
    """Las 306 preguntas escritas sin tildes, en mayúsculas y con un error de tipeo."""
    import evaluar_consultas as ev
    d = ev.robustez()
    por_variante = d.groupby("variante")["ok"].mean()
    assert (por_variante >= 0.97).all(), por_variante.to_dict()


def test_normaliza_tildes_abreviaturas_y_errores_de_escritura():
    assert nl.normalizar("¿Cuántas MANSANAS hay?") == "cuantas manzanas hay"
    assert nl.normalizar("kuantos platanos ay") == "cuantos platanos hay"
    assert nl.normalizar("q frutas hay") == "que frutas hay"
    assert nl.normalizar("mide 7,5 cm") == "mide 7.5 cm"
    # Palabras comunes que no se "corrigen".
    assert "esten" in nl.normalizar("que no estén verdes")


def test_interpreta_fruta_etapa_negacion_umbral_y_numero_de_fruto():
    c = nl.interpretar("¿Cuántos plátanos no están maduros?")
    assert c.intencion == "conteo" and c.frutas == ["banano"] and c.etapas == ["maduro"] and c.negar_etapa
    assert c.terminos["banano"] == "plátano"
    c = nl.interpretar("¿qué tomates miden más de 6,5 cm?")
    assert c.umbral == ("principal", ">", 65.0)
    c = nl.interpretar("háblame del fruto 3")
    assert c.intencion == "detalle" and c.ids == [3]
    c = nl.interpretar("dime todo sobre el tercer plátano")
    assert c.ordinal == 3 and c.frutas == ["banano"]
    c = nl.interpretar("¿cuál es el mango más grande?")
    assert c.intencion == "extremo" and c.superlativo == ("tamano", "max")


def test_concordancia_de_genero_y_numero():
    R = escena("cedula_juntas_1")
    assert "una manzana madura" in nl.preguntar("¿cuántas manzanas maduras hay?", R)
    assert "2 manzanas" in nl.preguntar("¿cuántas manzanas hay?", R)
    assert "un mango" in nl.preguntar("¿cuántos mangos hay?", R)
    assert "3 frutas maduras" in nl.preguntar("¿cuántas frutas están maduras?", R)
    assert "3 frutos maduros" in nl.preguntar("¿cuántos frutos están maduros?", R)
    # Usa la palabra del usuario: plátano, guineo.
    assert "guineos verdes" in nl.preguntar("¿cuántos guineos verdes hay?", escena("cedula_banano_mesa_2"))


def test_nunca_inventa_lo_que_no_mide():
    R = escena("cedula_juntas_1")
    assert "no pesa" in nl.preguntar("¿cuánto pesa el mango?", R)
    assert "no reconoce" in nl.preguntar("¿cuántas peras hay?", R)
    assert "No entendí" in nl.preguntar("¿cuál es la capital de Francia?", R)
    # Sin cédula, las medidas se dan como aproximadas.
    assert "aproximad" in nl.preguntar("¿cuánto mide el mango 1?", escena("mango_mochila_1"))


def test_conversacion_recuerda_de_que_se_hablaba():
    conv = nl.Conversacion(escena("cedula_juntas_1"))
    assert "un mango" in conv.preguntar("¿cuántos mangos hay?")
    assert "13,7" in conv.preguntar("¿y cuánto miden?")
    assert "arriba" in conv.preguntar("¿dónde está?")
    r = conv.preguntar("¿y las manzanas?")
    assert "fruto 4" in r and "fruto 5" in r
    # Después de un superlativo, "¿dónde está?" es el ganador.
    conv.preguntar("¿cuál es el fruto más largo?")
    assert "banano" in conv.preguntar("¿dónde está?")
    # Una pregunta general no hereda el tema anterior.
    assert "banano" in conv.preguntar("¿cuál debo comer primero?")
    # Dos preguntas en una frase.
    r = conv.preguntar("¿cuántas frutas hay maduras y cuántas verdes?")
    assert "3 frutas maduras" in r and "una fruta verde" in r


def test_preguntas_raras_y_escenas_vacias_no_fallan():
    vacia = nl.Resultados(pd.DataFrame(columns=["id", "fruta", "etapa", "etapa_texto", "largo_cm", "grosor_cm",
                                                "diametro_cm", "area_cm2", "tamano", "seguridad", "incompleto",
                                                "x", "y"]), "cédula", "vacia.png", 30.0, 1.0)
    sin_medida = escena("mango_mochila_1")
    sin_medida.metodo_medida = "sin medida"
    sin_medida.frutos[["largo_cm", "grosor_cm", "diametro_cm", "area_cm2"]] = np.nan
    preguntas = ["", "?", "123", "😀", "asdfgh", "x" * 300, "manzana " * 40, "¿cuál es el más grande?",
                 "¿dónde está el banano?", "háblame del fruto 9", "entre 6 y 8 cm", "fruto 0", "el último tomate",
                 "¿qué porcentaje está maduro?", "¿hay más mangos que bananos?", "resume", "¿y cuánto miden?"]
    for R in (vacia, sin_medida, escena("cedula_mezcla_2")):
        conv = nl.Conversacion(R)
        for p in preguntas:
            r = conv.preguntar(p)
            assert isinstance(r, str) and r.strip(), p
    assert "ningún fruto" in nl.preguntar("¿cuántas frutas hay?", vacia)
    assert "no tiene medidas" in nl.preguntar("¿cuánto mide el mango 1?", sin_medida)
    assert "No hay un fruto 9" in nl.preguntar("háblame del fruto 9", escena("cedula_mezcla_2"))


def test_resultados_desde_un_analisis():
    """Convierte la tabla de resumen.analizar_imagen (mm, px) a cm y posiciones 0-1."""
    tabla = pd.DataFrame({"id": [1, 2], "fruta": ["tomate", "manzana"], "categoria": ["Maduro", "Madura"],
                          "largo_mm": [70.0, 82.0], "grosor_mm": [60.0, 75.0], "diametro_equiv_mm": [65.0, 79.0],
                          "area_mm2": [3300.0, 4900.0], "tamano_relativo": ["Mediano", "Grande"],
                          "prob_fruta": [0.9, 0.8], "incompleto": [False, True],
                          "centroide_x": [100.0, 900.0], "centroide_y": [100.0, 1100.0]})
    a = SimpleNamespace(tabla=tabla, imagen=np.zeros((1280, 960, 3), np.uint8), tarjeta=None,
                        metodo_medida="altura fija", altura_cm=27.4, ruta=Path("foto.png"), segundos=1.5)
    R = nl.Resultados.desde_analisis(a)
    assert list(R.frutos["etapa"]) == ["maduro", "maduro"]
    assert R.frutos["diametro_cm"].tolist() == [6.5, 7.9]
    assert R.frutos["x"].iloc[1] == pytest.approx(900 / 960)
    assert "abajo a la derecha" in nl.preguntar("¿dónde está la manzana?", R)
    assert "cortad" in nl.preguntar("¿hay frutos cortados?", R)


def test_sesion_en_la_terminal():
    entradas = iter(["¿cuántos tomates hay?", "", "salir"])
    salidas = []
    n = nl.conversar_en_terminal(escena("cedula_tomate_caja_1"), entrada=lambda _: next(entradas),
                                 salida=salidas.append)
    assert n == 1
    assert any("5 tomates" in s for s in salidas) and salidas[-1] == "Hasta luego."


@pytest.mark.skipif(not (RAIZ / "data" / "imagenes" / "cedula_juntas_1.jpeg").is_file(),
                    reason="sin las fotos con cédula")
def test_preguntas_sobre_una_foto_real_analizada():
    from agrovision import config as cfg, resumen
    R = nl.Resultados.desde_analisis(resumen.analizar_foto(cfg.DIR_IMAGENES / "cedula_juntas_1.jpeg"))
    conv = nl.Conversacion(R)
    assert "5 frutos" in conv.preguntar("resume la foto")
    assert "2 manzanas" in conv.preguntar("¿cuántas manzanas hay?")
    assert "sobremadur" in conv.preguntar("¿en qué estado está el plátano?")
    assert "cédula" in conv.preguntar("¿cómo mediste?")
