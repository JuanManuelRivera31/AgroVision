"""Pruebas del flujo «foto con el celular (DroidCam) -> preguntas por voz», sin celular.

Cubren lo que hace la opción 3 de EJECUTAR.bat antes y después de la cámara: fallar en
segundos si la IP no responde (OpenCV tardaba ~90 s), pedir la IP y recordarla en
celular.txt, y elegir la foto más reciente con solo ENTER.
"""
from __future__ import annotations

import importlib.util
import os
import socket
import sys
import time
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from agrovision import config as cfg                      # noqa: E402
from agrovision.captura import comprobar_red              # noqa: E402


def _puerto_cerrado() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    puerto = s.getsockname()[1]
    s.close()
    return puerto


def test_celular_que_no_responde_falla_en_segundos():
    t = time.perf_counter()
    with pytest.raises(RuntimeError, match="DroidCam no está abierta"):
        comprobar_red(f"http://127.0.0.1:{_puerto_cerrado()}/video")
    with pytest.raises(RuntimeError, match="no responde"):
        comprobar_red("http://192.0.2.1:4747/video", espera=0.5)     # IP reservada: nunca responde
    assert time.perf_counter() - t < 5
    comprobar_red("video_de_prueba.mp4")                              # un archivo no se comprueba


def test_la_ip_que_funciona_queda_en_celular_txt(tmp_path, monkeypatch):
    archivo = tmp_path / "celular.txt"
    archivo.write_text("# IP del celular con DroidCam\n#   192.168.1.5\n172.27.29.21\n", encoding="utf-8")
    monkeypatch.setattr(cfg, "ARCHIVO_CELULAR", archivo)
    monkeypatch.setattr(cfg, "ORIGEN_CELULAR", cfg.ORIGEN_CELULAR)    # se restaura al terminar
    cfg.guardar_origen_celular("192.168.1.40")
    assert archivo.read_text(encoding="utf-8") == "# IP del celular con DroidCam\n#   192.168.1.5\n192.168.1.40\n"
    assert cfg.ORIGEN_CELULAR == "http://192.168.1.40:4747/video"


def test_solo_enter_elige_la_foto_mas_reciente(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "DIR_IMAGENES", tmp_path)
    vieja, nueva = tmp_path / "cedula_juntas_1.jpeg", tmp_path / "foto_20261203_101500.png"
    vieja.write_bytes(b"x")
    nueva.write_bytes(b"x")
    os.utime(vieja, (time.time() - 3600, time.time() - 3600))
    for texto in ("ultima", "Última", "", '"ultima"'):
        assert cfg.resolver_foto(texto) == nueva
    assert cfg.resolver_foto("cedula_juntas_1.jpeg") == vieja
    assert cfg.resolver_foto(f'"{vieja}"') == vieja                   # ruta arrastrada a la consola


def _modulo_tomar_foto():
    spec = importlib.util.spec_from_file_location("tomar_foto_cli", RAIZ / "herramientas" / "tomar_foto.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_si_el_celular_no_responde_pide_la_ip_y_la_recuerda(tmp_path, monkeypatch, capsys):
    mod = _modulo_tomar_foto()
    archivo = tmp_path / "celular.txt"
    archivo.write_text("172.27.29.21\n", encoding="utf-8")
    monkeypatch.setattr(cfg, "ARCHIVO_CELULAR", archivo)
    monkeypatch.setattr(cfg, "ORIGEN_CELULAR", "http://172.27.29.21:4747/video")
    intentos = []

    def tomar_foto_falsa(origen, carpeta):
        intentos.append(origen)
        if "172.27" in origen:
            raise RuntimeError("172.27.29.21:4747 no responde")
        return tmp_path / "foto_nueva.png"

    monkeypatch.setattr(mod, "tomar_foto", tomar_foto_falsa)
    ruta, conecto = mod._foto_del_celular(None, entrada=lambda _: "192.168.1.40")
    assert conecto and ruta.name == "foto_nueva.png"
    assert intentos == ["http://172.27.29.21:4747/video", "http://192.168.1.40:4747/video"]
    assert archivo.read_text(encoding="utf-8").strip() == "192.168.1.40"
    assert "WiFi IP" in capsys.readouterr().out

    # Solo ENTER (o sin teclado) cancela sin quedarse esperando.
    monkeypatch.setattr(mod, "tomar_foto", lambda o, c: (_ for _ in ()).throw(TimeoutError("sin imagen")))
    assert mod._foto_del_celular(None, entrada=lambda _: "") == (None, False)
