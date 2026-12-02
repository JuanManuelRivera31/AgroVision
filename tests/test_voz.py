"""Pruebas de la conversación por voz (agrovision/voz.py).

Las primeras no usan micrófono, parlantes ni modelos (todo simulado). La última hace la
ida y vuelta real voz -> texto -> respuesta y se salta si los modelos no están descargados.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from agrovision import consultas as nl, voz           # noqa: E402

DATOS = RAIZ / "tests" / "datos" / "consultas"


def test_texto_adaptado_para_leerse_en_voz_alta():
    t = voz.para_voz("El plátano (fruto 2) mide 20,8 cm de largo; 8,9 × 7,3 cm.")
    assert t == "El plátano, fruto 2, mide 20 coma 8 centímetros de largo. 8 coma 9 por 7 coma 3 centímetros."
    assert voz.para_voz("El 60 % de los frutos (3 de 5).") == "El 60 por ciento de los frutos, 3 de 5."
    assert "«" not in voz.para_voz("Puede preguntar «ayuda»")


def test_corrige_confusiones_de_la_voz_y_descarta_frases_fantasma():
    assert voz.corregir_transcripcion("¿Qué mando es el más grande?") == "¿Qué mango es el más grande?"
    assert voz.corregir_transcripcion("¿Qué proporción son más sanas?") == "¿Qué proporción son manzanas?"
    assert voz.corregir_transcripcion("¿Cuánto miren los mangos?") == "¿Cuánto miden los mangos?"
    assert voz.corregir_transcripcion("Cuántos plátanos ver desay") == "Cuántos plátanos verdes hay"
    assert voz.corregir_transcripcion("Gracias por ver el video.") == ""
    # No toca lo que ya está bien.
    assert voz.corregir_transcripcion("¿Cuántas manzanas maduras hay?") == "¿Cuántas manzanas maduras hay?"
    # Whisper a veces escribe la frase dos veces.
    assert voz.sin_repeticiones("¿Cuánto mide el plátano? ¿Cuánto mide el plátano?") == "¿Cuánto mide el plátano?"
    assert voz.sin_repeticiones("¿Cuántos mangos hay? ¿Y cuánto miden?") == "¿Cuántos mangos hay? ¿Y cuánto miden?"


def test_ganancia_automatica_de_un_microfono_bajo():
    x = (np.sin(np.linspace(0, 300, 16000)) * 0.004).astype(np.float32)     # voz 100 veces más baja
    y = voz.normalizar_volumen(x)
    assert abs(np.abs(y).max() - 0.6) < 0.05 and voz.ULTIMO_PICO == pytest.approx(0.004, rel=0.05)


def test_detecta_el_tramo_con_voz_por_energia():
    bloque = 0.03
    energias = [0.002] * 20 + [0.05] * 30 + [0.002] * 40          # silencio, frase, silencio
    ini, fin = voz.segmentar_voz(energias, ruido=0.002, bloque_s=bloque, silencio_s=1.0)
    assert ini <= 20 <= 23 and 49 <= fin <= 55
    assert voz.segmentar_voz([0.002] * 100, ruido=0.002, bloque_s=bloque) is None   # nadie habló
    # Una pausa corta en medio de la frase no la corta.
    energias = [0.002] * 10 + [0.05] * 20 + [0.002] * 10 + [0.05] * 20 + [0.002] * 40
    ini, fin = voz.segmentar_voz(energias, ruido=0.002, bloque_s=bloque, silencio_s=1.0)
    assert fin >= 59


def test_elegir_microfono_por_numero_o_nombre(monkeypatch):
    monkeypatch.setattr(voz, "microfonos", lambda: [(1, "Microphone Array (Realtek)"), (7, "Auriculares USB")])
    assert voz.elegir_microfono(None) is None
    assert voz.elegir_microfono("7") == 7
    assert voz.elegir_microfono("auriculares") == 7
    with pytest.raises(ValueError):
        voz.elegir_microfono("no existe")


def test_audio_a_16_khz():
    x = (np.sin(np.linspace(0, 100, 22050)) * 10000).astype(np.int16)    # 1 s a 22050 Hz
    y = voz.a_16k(x, 22050)
    assert y.dtype == np.float32 and len(y) == 16000 and np.abs(y).max() <= 1.0


class OidoFalso:
    modelo = object()

    def __init__(self, frases):
        self.frases = list(frases)

    def transcribir(self, audio):
        return self.frases.pop(0) if self.frases else "salir"


class BocaFalsa:
    def __init__(self):
        self.dicho = []
        self.voz = object()

    def decir(self, texto):
        self.dicho.append(texto)


def test_conversacion_por_voz_simulada():
    R = nl.Resultados.desde_csv(DATOS / "cedula_juntas_1.csv")
    oido = OidoFalso(["¿Cuántos mangos hay?", "¿Y cuánto miden?", "", "Salir"])
    boca = BocaFalsa()
    salidas = []
    n = voz.conversar_por_voz(R, manos_libres=False, entrada=lambda _: "", salida=salidas.append,
                              oido=oido, boca=boca, escuchar_fn=lambda avisar=print: np.zeros(16000, np.float32))
    assert n == 2
    assert boca.dicho[0].startswith("Listo")
    assert "un mango" in boca.dicho[1] and "13,7" in boca.dicho[2]
    assert "repetir" in boca.dicho[3]                       # no entendió una frase vacía
    assert boca.dicho[-1] == "Hasta luego."
    assert any(s.startswith("Usted dijo: ¿Cuántos mangos hay?") for s in salidas)


def test_por_voz_tambien_se_puede_escribir_y_sin_microfono_no_falla():
    R = nl.Resultados.desde_csv(DATOS / "cedula_mezcla_2.csv")
    boca = BocaFalsa()
    escritos = iter(["¿cuántos tomates hay?", "salir"])
    voz.conversar_por_voz(R, entrada=lambda _: next(escritos), salida=lambda s: None, oido=OidoFalso([]),
                          boca=boca, escuchar_fn=lambda avisar=print: None)
    assert "3 tomates" in boca.dicho[1]

    def sin_microfono(avisar=print):
        raise OSError("no hay micrófono")
    escritos = iter(["", "¿cuántas manzanas hay?", "salir"])
    salidas = []
    voz.conversar_por_voz(R, entrada=lambda _: next(escritos), salida=salidas.append, oido=OidoFalso([]),
                          boca=BocaFalsa(), escuchar_fn=sin_microfono)
    assert any("micrófono" in s for s in salidas)


@pytest.mark.skipif(not (voz.ruta_voz().is_file() and (voz.DIR_VOZ / "whisper").is_dir()),
                    reason="modelos de voz no descargados (python -m agrovision.voz)")
def test_ida_y_vuelta_real_voz_texto_respuesta():
    boca, oido = voz.Boca(), voz.Oido()
    R = nl.Resultados.desde_csv(DATOS / "cedula_juntas_1.csv")
    conv = nl.Conversacion(R)
    for dicho, esperado in [("¿Cuántas manzanas hay?", "2 manzanas"),
                            ("¿Cuánto mide el plátano?", "20,8"),
                            ("¿Cuál es la fruta más grande?", "mango")]:
        audio, fr = boca.sintetizar(dicho)
        texto = oido.transcribir(voz.a_16k(audio, fr))
        assert esperado in conv.preguntar(texto), (dicho, texto)
