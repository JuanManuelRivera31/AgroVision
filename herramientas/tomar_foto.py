r"""Toma una foto con el celular (DroidCam) y la guarda en data/imagenes/.

Usa la IP guardada en celular.txt. Si el celular no responde (en otra red WiFi la IP
cambia), lo dice en unos segundos y pide la IP que muestra la app; la que funciona
queda guardada para la próxima vez.

ESPACIO toma la foto; se ve congelada y se elige: g / ENTER = guardar,
r = repetir. Al guardar, el análisis (reconocer la fruta, contar, madurez, tamaño)
se ejecuta SOLO en AgroVision.ipynb y los resultados quedan escritos en el
notebook: no hay que darle "Ejecutar todo" (que volvería a abrir la cámara).
VS Code recarga el notebook solo; si tenía cambios sin guardar, ciérrelo y ábralo.
Con --sin-notebook solo se guarda la foto.

Uso desde la raíz del proyecto:

    .\.venv\Scripts\python herramientas/tomar_foto.py
    .\.venv\Scripts\python herramientas/tomar_foto.py 192.168.1.5    # IP que muestra DroidCam
    .\.venv\Scripts\python herramientas/tomar_foto.py 1        # DroidCam Client (cámara 1)
    .\.venv\Scripts\python herramientas/tomar_foto.py --preguntar   # y luego preguntas en español
    .\.venv\Scripts\python herramientas/tomar_foto.py --voz         # y luego preguntas POR VOZ
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agrovision import config as cfg                        # noqa: E402
from agrovision.captura import tomar_foto                   # noqa: E402


def analizar_en_notebook(nombre_foto: str, notebook: Path | None = None) -> Path:
    """Ejecuta AgroVision.ipynb con la foto dada y deja las salidas escritas en el archivo.

    El notebook se ejecuta con TOMAR_FOTO = False y NOMBRE_IMAGEN = la foto, pero solo
    en memoria: el código guardado en el notebook no cambia, solo sus resultados.
    """
    import nbformat
    from jupyter_client import KernelManager
    from nbclient import NotebookClient

    notebook = notebook or cfg.RAIZ / "AgroVision.ipynb"
    nb = nbformat.read(notebook, as_version=4)
    original = {i: c.source for i, c in enumerate(nb.cells) if c.cell_type == "code"}
    for c in nb.cells:
        if c.cell_type == "code" and re.search(r"^TOMAR_FOTO\s*=", c.source, re.M):
            c.source = re.sub(r"^TOMAR_FOTO\s*=\s*\w+", "TOMAR_FOTO = False", c.source, flags=re.M)
            c.source = re.sub(r"^NOMBRE_IMAGEN\s*=\s*[^#\n]+", f"NOMBRE_IMAGEN = {nombre_foto!r} ",
                              c.source, flags=re.M)
    km = KernelManager(kernel_name="python3")
    km.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
    NotebookClient(nb, km=km, timeout=600, resources={"metadata": {"path": str(cfg.RAIZ)}}).execute()
    for i, src in original.items():                    # el código queda como estaba
        nb.cells[i].source = src
    nbformat.write(nb, notebook)
    return notebook


def _mostrar(imagen, ruta: Path) -> None:
    """Ventana con los frutos separados y medidos; se cierra con cualquier tecla o con la X."""
    from agrovision.captura import mostrar_ventana
    print(f"\nImagen del resultado guardada en: {ruta}")
    print("Mírela y ciérrela (cualquier tecla o la X) para pasar a las preguntas.")
    mostrar_ventana(imagen, "AgroVision - resultado (cualquier tecla para cerrar)")


def _foto_del_celular(origen_texto: str | None, entrada=input) -> tuple[Path | None, bool]:
    """Abre DroidCam y toma la foto. Si el celular no responde, pide otra IP y reintenta.

    Devuelve (ruta de la foto o None si se canceló, True si se pudo conectar).
    """
    origen = cfg.normalizar_origen(origen_texto) if origen_texto else cfg.ORIGEN_CELULAR
    while True:
        print(f"Conectando con el celular ({origen})...")
        try:
            ruta = tomar_foto(origen, cfg.DIR_IMAGENES)
        except (RuntimeError, TimeoutError) as e:
            print(f"\nNo llega imagen del celular: {e}.")
            print("Revise: la app DroidCam abierta y con la pantalla encendida, el celular en la MISMA red WiFi")
            print("que este PC, y la IP: es la que la app muestra como «WiFi IP» (p. ej. 192.168.1.5).")
            try:
                texto = entrada("Escriba la IP que muestra DroidCam (o solo ENTER para cancelar): ").strip()
            except EOFError:
                texto = ""
            if not texto:
                return None, False
            origen_texto, origen = texto, cfg.normalizar_origen(texto)
            continue
        if origen_texto and isinstance(origen, str) and origen != cfg.ORIGEN_CELULAR:   # solo IPs
            cfg.guardar_origen_celular(origen_texto)
            print(f"(IP guardada en celular.txt para la próxima vez: {origen_texto})")
        return ruta, True


def main() -> int:
    ap = argparse.ArgumentParser(description="Foto con DroidCam (guardar o repetir) y análisis en el notebook")
    ap.add_argument("--solo-notebook", metavar="FOTO", help=argparse.SUPPRESS)   # uso interno
    ap.add_argument("--sin-notebook", action="store_true", help="solo guardar la foto, sin analizarla")
    ap.add_argument("--preguntar", action="store_true",
                    help="después del resumen, hacer preguntas en lenguaje natural sobre la foto")
    ap.add_argument("--voz", action="store_true",
                    help="después del resumen, preguntas POR VOZ (ENTER y hablar; responde en voz alta)")
    ap.add_argument("origen", nargs="?",
                    help="IP que muestra DroidCam, URL o índice de cámara (por defecto, la de celular.txt)")
    a = ap.parse_args()
    if a.solo_notebook:                                 # proceso hijo: solo ejecuta el notebook
        analizar_en_notebook(a.solo_notebook)
        return 0

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    cfg.crear_estructura()
    ruta, conecto = _foto_del_celular(a.origen)
    if not conecto:
        print("No se tomó la foto. Con DroidCam Client instalado en el PC (Start) también sirve: "
              "herramientas/tomar_foto.py 1")
        return 1
    if ruta is None:
        print("Cancelado: no se guardó ninguna foto.")
        return 0
    print(f"Foto guardada: {ruta.name}")
    if a.sin_notebook:
        print("Ahora ejecute el notebook (TOMAR_FOTO = False para no abrir la cámara otra vez).")
        return 0
    # El notebook se ejecuta en otro proceso, al mismo tiempo que se calcula y se muestra el
    # resumen: cuando se cierra la ventana del resultado, el notebook ya suele estar listo.
    import subprocess
    nb_proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--solo-notebook", ruta.name],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("Analizando la foto (el notebook se escribe en paralelo)...")
    try:                                                # resumen en la terminal (mismas funciones del notebook)
        from agrovision import resumen
        analisis = resumen.analizar_foto(ruta)
        print(resumen.texto_resumen(analisis))
        resumen.guardar_resumen(analisis)
        _mostrar(resumen.imagen_resultado(analisis), resumen.guardar_imagen_resultado(analisis))
        if a.voz:                                       # mientras tanto el notebook se sigue escribiendo
            from agrovision import consultas, voz
            voz.conversar_por_voz(consultas.Resultados.desde_analisis(analisis))
        elif a.preguntar:
            from agrovision import consultas
            consultas.conversar_en_terminal(consultas.Resultados.desde_analisis(analisis))
    except Exception as e:                              # noqa: BLE001
        print(f"No se pudo calcular el resumen ({type(e).__name__}: {e}).")
    if nb_proc.poll() is None:
        print("Terminando de escribir AgroVision.ipynb...")
    if nb_proc.wait() != 0:
        print("No se pudo ejecutar el notebook solo. Ejecútelo a mano con TOMAR_FOTO = False.")
        return 1
    print("Listo: el análisis completo (gráficas) ya está en AgroVision.ipynb "
          "(si VS Code no lo recarga, ciérrelo y ábralo).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
