"""Conversación por VOZ: se pregunta hablando y el sistema responde en voz alta (español).

Todo funciona SIN internet (los modelos se descargan una sola vez, ``preparar()``):

1. **Escuchar** (``escuchar``): micrófono a 16 kHz mono con ``sounddevice``. Primero se
   mide el ruido del lugar; la grabación empieza cuando la energía de la señal supera
   4 veces ese ruido y termina tras ~1 s de silencio (o a los 12 s). Luego se ajusta el
   volumen (``normalizar_volumen``): el micrófono de un portátil entrega la voz muy baja.
2. **Entender lo dicho** (``Oido``): Whisper (``faster-whisper``, modelo ``base``, en la
   CPU) transcribe en español, con preguntas de ejemplo como contexto para que escriba
   bien las palabras del tema. Después se corrigen confusiones típicas ("mando" -> mango),
   frases repetidas y frases que Whisper inventa en el silencio.
3. **Responder**: la misma ``consultas.Conversacion`` que por texto (mismas reglas, mismos
   datos: nunca se inventa un número).
4. **Hablar** (``Boca``): Piper, voz neuronal en español (``es_MX-claude-high``). Antes, el
   texto se adapta para leerse bien (``para_voz``: "20,8 cm" -> "20 coma 8 centímetros",
   "%" -> "por ciento", sin paréntesis).

Uso: ``herramientas/preguntar.py <foto> --voz`` (ENTER para hablar) o ``--manos-libres``.
"""
from __future__ import annotations

import re
import sys
import time
import urllib.request
import wave
from pathlib import Path

import numpy as np

from . import config as cfg

DIR_VOZ = cfg.DIR_MODELOS / "voz"
VOZ_PIPER = "es_MX-claude-high"
URL_PIPER = "https://huggingface.co/rhasspy/piper-voices/resolve/main/es/es_MX/claude/high/"
MODELO_WHISPER = "base"           # "small" es más lento y en las pruebas no fue mejor
FRECUENCIA = 16000                # Hz de la grabación (la que usa Whisper)
# Contexto para Whisper: preguntas de ejemplo (así escribe bien las palabras del tema y los
# signos de pregunta). Se comparó con una lista de palabras y con nada: con 306 preguntas
# habladas, las preguntas de ejemplo dieron más aciertos (95 % frente a 92-93 %), y la
# palabra "cédula" en el contexto hacía que a veces oyera "cédula" en vez de "qué".
CONTEXTO_WHISPER = ("¿Cuántas manzanas maduras hay? ¿Qué tomates están pintones? ¿Cuánto mide el plátano? "
                    "¿Hay mangos verdes o sobremaduros? ¿Cuál es el más grande?")


# ---------------------------------------------------------------------------
# Modelos (descarga única)
# ---------------------------------------------------------------------------
def ruta_voz() -> Path:
    return DIR_VOZ / f"{VOZ_PIPER}.onnx"


def preparar(verbose: bool = True) -> bool:
    """Deja listos los modelos de voz (descarga lo que falte). True si todo quedó listo."""
    DIR_VOZ.mkdir(parents=True, exist_ok=True)
    ok = True
    for nombre in (f"{VOZ_PIPER}.onnx", f"{VOZ_PIPER}.onnx.json"):
        destino = DIR_VOZ / nombre
        if destino.is_file() and destino.stat().st_size > 0:
            continue
        local = Path.home() / ".piper" / "models" / nombre          # si ya estaba en el PC
        try:
            if local.is_file():
                destino.write_bytes(local.read_bytes())
            else:
                if verbose:
                    print(f"Descargando la voz en español ({nombre})...")
                urllib.request.urlretrieve(URL_PIPER + nombre, destino)
        except Exception as e:                                       # noqa: BLE001
            ok = False
            if verbose:
                print(f"No se pudo obtener {nombre}: {e}")
    try:
        if verbose:
            print("Preparando el reconocimiento de voz (Whisper, una sola vez)...")
        Oido().modelo
    except Exception as e:                                           # noqa: BLE001
        ok = False
        if verbose:
            print(f"No se pudo preparar Whisper: {e}")
    if verbose:
        print("Voz lista." if ok else "La voz no quedó lista (se puede seguir por texto).")
    return ok


# ---------------------------------------------------------------------------
# Texto -> forma de leerlo en voz alta
# ---------------------------------------------------------------------------
def para_voz(texto: str) -> str:
    """Adapta una respuesta escrita para que la voz la lea bien."""
    t = texto
    t = re.sub(r"(\d+),(\d+)", r"\1 coma \2", t)                     # 20,8 -> 20 coma 8
    t = re.sub(r"(\d+)\.(\d+)", r"\1 punto \2", t)
    t = re.sub(r"\s*×\s*", " por ", t)
    t = re.sub(r"(\d)\s*%", r"\1 por ciento", t)
    t = re.sub(r"\bcm\b", "centímetros", t)
    t = re.sub(r"\bmm\b", "milímetros", t)
    t = re.sub(r"\bcm2\b", "centímetros cuadrados", t)
    t = t.replace("«", "").replace("»", "").replace('"', "")
    t = re.sub(r"\s*\(\s*", ", ", t)                                 # los paréntesis se leen como pausas
    t = re.sub(r"\s*\)\s*", ", ", t)
    t = t.replace(";", ".").replace(":", ",")
    t = re.sub(r"\s*,\s*([.,])", r"\1", t)                           # ", ." -> "."
    t = re.sub(r",\s*,", ",", t)
    t = re.sub(r"\s+", " ", t).strip(" ,")
    return t


# ---------------------------------------------------------------------------
# Hablar (Piper)
# ---------------------------------------------------------------------------
class Boca:
    """Voz en español (Piper, sin internet)."""

    def __init__(self, ruta_modelo: Path | None = None):
        self.ruta = Path(ruta_modelo or ruta_voz())
        self._voz = None

    @property
    def voz(self):
        if self._voz is None:
            from piper import PiperVoice
            if not self.ruta.is_file():
                preparar(verbose=True)
            self._voz = PiperVoice.load(str(self.ruta))
        return self._voz

    def sintetizar(self, texto: str) -> tuple[np.ndarray, int]:
        """Audio int16 y su frecuencia (Hz)."""
        trozos = [c.audio_int16_array for c in self.voz.synthesize(para_voz(texto))]
        audio = np.concatenate(trozos) if trozos else np.zeros(0, np.int16)
        return audio, int(self.voz.config.sample_rate)

    def a_wav(self, texto: str, ruta) -> Path:
        audio, fr = self.sintetizar(texto)
        ruta = Path(ruta)
        with wave.open(str(ruta), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(fr)
            w.writeframes(audio.tobytes())
        return ruta

    def decir(self, texto: str) -> None:
        """Lo dice por los parlantes y espera a que termine."""
        import sounddevice as sd
        audio, fr = self.sintetizar(texto)
        if len(audio):
            sd.play(audio, fr)
            sd.wait()


# ---------------------------------------------------------------------------
# Escuchar (micrófono) y entender (Whisper)
# ---------------------------------------------------------------------------
def a_16k(audio: np.ndarray, frecuencia: int) -> np.ndarray:
    """Audio (int16 o float) a float32 de 16 kHz, como lo pide Whisper."""
    x = audio.astype(np.float32)
    if audio.dtype == np.int16:
        x /= 32768.0
    if x.ndim > 1:
        x = x.mean(axis=1)
    if frecuencia != FRECUENCIA and len(x):
        n = int(round(len(x) * FRECUENCIA / frecuencia))
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
    return x


MICROFONO = None       # None = el micrófono predeterminado de Windows; o número / parte del nombre
ULTIMO_PICO = 0.0      # volumen máximo de la última frase grabada (para avisar si se oye muy bajo)


def microfonos() -> list:
    """[(número, nombre)] de los dispositivos de entrada (para elegir con --microfono)."""
    import sounddevice as sd
    vistos, salida = set(), []
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0 and d["name"] not in vistos:
            vistos.add(d["name"])
            salida.append((i, d["name"]))
    return salida


def elegir_microfono(valor: str | int | None):
    """Número o parte del nombre -> lo que entiende sounddevice (None = predeterminado)."""
    if valor in (None, ""):
        return None
    if isinstance(valor, int) or str(valor).isdigit():
        return int(valor)
    for i, nombre in microfonos():
        if str(valor).lower() in nombre.lower():
            return i
    raise ValueError(f"No hay un micrófono que se llame «{valor}». Use --dispositivos para verlos.")
PICO_BAJO = 0.01       # por debajo, se pide hablar más cerca o subir el volumen del micrófono


def segmentar_voz(energias: list, ruido: float, bloque_s: float, silencio_s: float = 1.0,
                  factor: float = 4.0, minimo: float = 0.0003) -> tuple | None:
    """(inicio, fin) en bloques de la parte con voz, o None si no se habló.

    Hay voz cuando la energía (RMS) de un bloque supera ``factor`` veces el ruido del
    lugar (y un mínimo absoluto muy bajo: hay micrófonos de portátil con poca ganancia
    en los que la voz llega a 0.0005). Termina tras ``silencio_s`` seguidos sin voz.
    """
    umbral = max(minimo, factor * ruido)
    inicio, ultimo = None, None
    sin_voz = int(round(silencio_s / bloque_s))
    for k, e in enumerate(energias):
        if e > umbral:
            if inicio is None:
                inicio = k
            ultimo = k
        elif inicio is not None and k - ultimo >= sin_voz:
            break
    if inicio is None:
        return None
    return max(0, inicio - 3), ultimo + 4                                  # un poco de margen


def escuchar(max_s: float = 12.0, espera_max_s: float = 8.0, silencio_s: float = 1.0,
             avisar=print) -> np.ndarray | None:
    """Graba del micrófono la siguiente frase. None si nadie habló en ``espera_max_s``."""
    import sounddevice as sd
    bloque_s = 0.03
    n_bloque = int(FRECUENCIA * bloque_s)
    bloques, energias = [], []
    ruido = None
    umbral_ok = False
    with sd.InputStream(samplerate=FRECUENCIA, channels=1, dtype="float32", blocksize=n_bloque,
                        device=MICROFONO) as flujo:
        # Ruido del lugar: los primeros 0.3 s (percentil bajo: si la persona ya empezó a
        # hablar, su voz no sube la estimación del ruido).
        calib = [flujo.read(n_bloque)[0][:, 0] for _ in range(int(0.3 / bloque_s))]
        ruido = float(np.percentile([np.sqrt(np.mean(b ** 2)) for b in calib], 20)) if calib else 0.0001
        avisar("(escuchando...)")
        t0 = time.time()
        while True:
            b = flujo.read(n_bloque)[0][:, 0].copy()
            bloques.append(b)
            energias.append(float(np.sqrt(np.mean(b ** 2))))
            seg = segmentar_voz(energias, ruido, bloque_s, silencio_s)
            dur = time.time() - t0
            if seg is None:
                if dur > espera_max_s:
                    return None
                continue
            umbral_ok = True
            ini, fin = seg
            if fin < len(energias) - 1 or dur > max_s:                  # ya hubo silencio al final
                break
    if not umbral_ok:
        return None
    ini, fin = segmentar_voz(energias, ruido, bloque_s, silencio_s)
    return normalizar_volumen(np.concatenate(bloques[ini:fin + 1]).astype(np.float32))


def normalizar_volumen(audio: np.ndarray, pico_objetivo: float = 0.6, ganancia_max: float = 300.0) -> np.ndarray:
    """Ganancia automática: lleva la voz a un volumen cómodo para Whisper (un micrófono de
    portátil puede entregarla 100 veces más baja). Guarda el volumen original en ULTIMO_PICO."""
    global ULTIMO_PICO
    x = audio - float(np.mean(audio))                        # sin componente continua
    pico = float(np.abs(x).max()) if len(x) else 0.0
    ULTIMO_PICO = pico
    if pico <= 0:
        return x.astype(np.float32)
    return np.clip(x * min(pico_objetivo / pico, ganancia_max), -1, 1).astype(np.float32)


PALABRAS_DOMINIO = ["mango", "mangos", "manzana", "manzanas", "tomate", "tomates", "platano", "platanos",
                    "banano", "bananos", "guineo", "guineos", "pinton", "pintones", "pintona", "pintonas",
                    "maduro", "maduros", "madura", "maduras", "sobremaduro", "sobremaduros", "biche", "biches",
                    "cedula", "fruto", "frutos"]
# Confusiones típicas del reconocimiento de voz en este tema (palabra oída -> palabra dicha).
CONFUSIONES = {"mando": "mango", "mandos": "mangos", "manco": "mango", "mancos": "mangos", "manga": "mango",
               "mangas": "mangos", "manso": "mango", "mansana": "manzana", "mansanas": "manzanas",
               "más sanas": "manzanas", "mas sanas": "manzanas", "más sana": "manzana", "mas sana": "manzana",
               "platanó": "plátano", "pintó": "pintón", "pinto": "pintón", "pintos": "pintones",
               "pintor": "pintón", "pintores": "pintones", "sobre maduro": "sobremaduro",
               "sobre maduros": "sobremaduros", "cedulas": "cédulas", "frutó": "fruto",
               "miren": "miden", "mire": "mide", "midan": "miden", "pese": "pesa", "me diste": "mediste",
               "ver desay": "verdes hay", "ver de say": "verdes hay", "verde say": "verdes hay",
               "verdes ay": "verdes hay", "verde sai": "verdes hay", "ver desai": "verdes hay",
               "van a nos": "bananos", "van a no": "banano", "ba nanos": "bananos", "vineos": "guineos",
               "vineo": "guineo", "bancos": "mangos", "banco": "mango", "velve": "verde", "velves": "verdes",
               "piñes": "piñas", "tola": "hola", "biómetro": "diámetro", "biometro": "diámetro",
               "por sentaje": "porcentaje", "porsentaje": "porcentaje", "se puro": "seguro",
               "cuánto stomates": "cuántos tomates", "cuanto stomates": "cuántos tomates",
               "stomates": "tomates", "stomate": "tomate"}
# Frases que Whisper a veces "oye" en el silencio o el ruido (no las dijo nadie).
FANTASMAS = ["gracias por ver", "suscribete", "subtitulos realizados", "subtitulado por", "amara.org",
             "gracias por su atencion", "musica", "aplausos"]


def sin_repeticiones(texto: str) -> str:
    """Quita frases repetidas seguidas (Whisper a veces escribe la pregunta dos veces)."""
    from .consultas import normalizar
    frases = [f.strip() for f in re.findall(r"[^.?!]+[.?!]*", texto) if f.strip()]
    salida = []
    for f in frases:
        if salida and normalizar(f) == normalizar(salida[-1]):
            continue
        salida.append(f)
    return " ".join(salida).strip()


def corregir_transcripcion(texto: str) -> str:
    """Corrige confusiones típicas de la voz en las palabras del tema ("mando" -> "mango")
    y descarta las frases que Whisper inventa en el silencio ("gracias por ver el video")."""
    from .consultas import normalizar
    if any(f in normalizar(texto) for f in FANTASMAS) and len(normalizar(texto).split()) <= 8:
        return ""
    t = texto
    for oido_mal, bien in sorted(CONFUSIONES.items(), key=lambda kv: -len(kv[0])):
        t = re.sub(r"(?i)(?<![\wáéíóúñ])" + re.escape(oido_mal) + r"(?![\wáéíóúñ])", bien, t)
    return t


class Oido:
    """Reconocimiento de voz en español (Whisper, sin internet tras la primera descarga)."""

    def __init__(self, tamano: str = MODELO_WHISPER):
        self.tamano = tamano
        self._modelo = None

    @property
    def modelo(self):
        if self._modelo is None:
            import warnings
            from faster_whisper import WhisperModel
            DIR_VOZ.mkdir(parents=True, exist_ok=True)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self._modelo = WhisperModel(self.tamano, device="cpu", compute_type="int8",
                                            download_root=str(DIR_VOZ / "whisper"))
        return self._modelo

    def transcribir(self, audio_16k: np.ndarray) -> str:
        if audio_16k is None or len(audio_16k) < FRECUENCIA * 0.2:
            return ""
        segmentos, _ = self.modelo.transcribe(audio_16k, language="es", beam_size=5, vad_filter=True,
                                              initial_prompt=CONTEXTO_WHISPER, condition_on_previous_text=False)
        return corregir_transcripcion(sin_repeticiones(" ".join(s.text.strip() for s in segmentos)))


# ---------------------------------------------------------------------------
# Conversación por voz
# ---------------------------------------------------------------------------
def conversar_por_voz(resultados, manos_libres: bool = False, entrada=input, salida=print,
                      oido: Oido | None = None, boca: Boca | None = None, escuchar_fn=escuchar) -> int:
    """Pregunta hablando, responde hablando. Devuelve cuántas preguntas se respondieron.

    Sin ``manos_libres``: ENTER = hablar (o escribir la pregunta, como en el chat).
    Con ``manos_libres``: escucha sin parar; «salir», «terminar» o «adiós» terminan.
    """
    from . import consultas
    oido = oido or Oido()
    boca = boca or Boca()
    salida("Preparando la voz (la primera vez tarda unos segundos)...")
    try:
        _ = oido.modelo, boca.voz
    except Exception as e:                                              # noqa: BLE001
        salida(f"No se pudo preparar la voz ({e}). Se sigue por texto.")
        return consultas.conversar_en_terminal(resultados, entrada=entrada, salida=salida)

    def decir(texto: str) -> None:
        salida(f"Respuesta: {texto}")
        try:
            boca.decir(texto)
        except Exception as e:                                          # noqa: BLE001
            salida(f"(no se pudo reproducir el audio: {e})")

    conv = consultas.Conversacion(resultados)
    saludo = "Listo. Pregúnteme lo que quiera sobre los frutos de la foto."
    if manos_libres:
        salida("Manos libres: hable cuando vea (escuchando...). Diga «salir» para terminar.")
    else:
        salida("ENTER = hablar (o escriba la pregunta). «salir» = terminar.")
    decir(saludo)
    try:
        return _bucle_voz(conv, manos_libres, entrada, salida, oido, decir, escuchar_fn)
    except KeyboardInterrupt:                                          # Ctrl+C: salir sin errores
        salida("\nHasta luego.")
        return 0


def _bucle_voz(conv, manos_libres, entrada, salida, oido, decir, escuchar_fn) -> int:
    from . import consultas
    n, fallos_seguidos = 0, 0
    while True:
        texto = ""
        if not manos_libres:
            try:
                escrito = entrada("\n[ENTER = hablar] ")
            except (EOFError, KeyboardInterrupt):
                salida("")
                break
            texto = escrito.strip()
        if not texto:
            try:
                audio = escuchar_fn(avisar=salida)
            except Exception as e:                                      # noqa: BLE001
                salida(f"No se pudo usar el micrófono ({e}). Escriba la pregunta.")
                if manos_libres:
                    return n
                continue
            if audio is None:
                if manos_libres:
                    fallos_seguidos += 1
                    if fallos_seguidos == 4:                           # ~30 s callado: un recordatorio
                        salida("(sigo escuchando; diga «salir» o presione Ctrl+C para terminar)")
                    continue
                salida("(no se escuchó nada: presione ENTER y hable, o escriba la pregunta)")
                continue
            texto = oido.transcribir(audio)
            if 0 < ULTIMO_PICO < PICO_BAJO:
                salida("(se oye muy bajo: hable más cerca del micrófono o suba su volumen en Windows: "
                       "Configuración > Sistema > Sonido > Entrada)")
            if not texto:
                decir("No le entendí. ¿Puede repetir la pregunta?")
                continue
            salida(f"Usted dijo: {texto}")
        fallos_seguidos = 0
        if consultas.normalizar(texto) in consultas.PALABRAS_SALIR or \
                re.search(r"\b(salir|terminar|adios|hasta luego|chao)\b", consultas.normalizar(texto)):
            decir("Hasta luego.")
            break
        decir(conv.preguntar(texto))
        n += 1
    return n


def leer_wav(ruta) -> np.ndarray:
    """WAV (16 bits) a float32 de 16 kHz."""
    with wave.open(str(ruta), "rb") as w:
        fr, canales = w.getframerate(), w.getnchannels()
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16)
    if canales > 1:
        x = x.reshape(-1, canales).mean(axis=1).astype(np.int16)
    return a_16k(x, fr)


if __name__ == "__main__":                                             # python -m agrovision.voz
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    sys.exit(0 if preparar() else 1)
