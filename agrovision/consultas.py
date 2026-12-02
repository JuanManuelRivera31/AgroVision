"""Consultas en lenguaje natural (español) sobre el resultado del análisis de una foto.

Se escribe una pregunta como se hablaría ("¿cuántas manzanas maduras hay?", "¿cuánto
mide el plátano?", "¿cuál es el mango más grande?", "¿dónde está la manzana verde?") y
el sistema responde con los datos de la tabla de resultados. Funciona sin internet y
sin modelos externos: la pregunta se interpreta con reglas y las respuestas se arman
SOLO con los números medidos (nunca se inventa un dato; lo que el sistema no mide, como
el peso, se dice que no se mide).

Cómo funciona
1. **Normalizar**: minúsculas, sin tildes ni signos, abreviaturas ("q" -> "que") y
   errores de escritura corregidos por parecido con el vocabulario ("mansanas" ->
   "manzanas", "kuantos" -> "cuantos").
2. **Extraer** lo que se pregunta (``Consulta``): frutas (con sinónimos: plátano,
   guineo, banana...), etapas de madurez (biche, pintón, pasado, listo para comer,
   rojo...), negaciones ("no están maduras"), números de fruto ("fruto 3", "el tercer
   plátano", "#5"), umbrales ("más de 10 cm", "más del 90 % de seguridad"),
   superlativos ("el más grande", "el más maduro", "el más a la derecha"), medidas
   (largo, grosor, diámetro), promedios, posiciones y tamaño (grande, pequeño).
3. **Decidir la intención** con reglas en orden de prioridad (conteo, presencia,
   listado, medida, superlativo, madurez, verificación sí/no, porcentaje,
   comparación, prioridad de consumo, posición, seguridad, medición con la cédula,
   frutos cortados por el borde, detalle de un fruto, resumen, ayuda...).
4. **Responder** con concordancia de género y número ("una manzana madura", "2
   tomates maduros") y avisando cuando la medida es aproximada (sin cédula).

Una ``Conversacion`` recuerda de qué frutas se venía hablando: "¿cuántos mangos hay?" y
luego "¿y cuánto miden?" se refiere a los mangos.
"""
from __future__ import annotations

import difflib
import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Vocabulario
# ---------------------------------------------------------------------------
FRUTAS = ("tomate", "banano", "mango", "manzana")
GENERO = {"tomate": "m", "banano": "m", "mango": "m", "manzana": "f"}
NOMBRE = {"tomate": ("tomate", "tomates"), "banano": ("banano", "bananos"),
          "mango": ("mango", "mangos"), "manzana": ("manzana", "manzanas")}

SINONIMOS_FRUTA = {
    "tomate": {"tomate": "tomate", "tomates": "tomate", "jitomate": "jitomate", "jitomates": "jitomate",
               "tomatico": "tomatico", "tomaticos": "tomatico", "tomatito": "tomatito", "tomatitos": "tomatito"},
    "banano": {"banano": "banano", "bananos": "banano", "platano": "plátano", "platanos": "plátano",
               "banana": "banana", "bananas": "banana", "guineo": "guineo", "guineos": "guineo",
               "cambur": "cambur", "cambures": "cambur", "bananito": "bananito", "bananitos": "bananito"},
    "mango": {"mango": "mango", "mangos": "mango", "manguito": "manguito", "manguitos": "manguito"},
    "manzana": {"manzana": "manzana", "manzanas": "manzana", "manzanita": "manzanita",
                "manzanitas": "manzanita"},
}
# Género de las palabras que se pueden usar como nombre de la fruta.
GENERO_TERMINO = {"banana": "f", "manzanita": "f"}
# Plural de un término que el usuario usó ("plátano" -> "plátanos").
PLURAL_TERMINO = {"cambur": "cambures"}

GENERICOS = {"fruta": "f", "frutas": "f", "fruto": "m", "frutos": "m", "objeto": "m", "objetos": "m",
             "elemento": "m", "elementos": "m", "pieza": "f", "piezas": "f", "unidad": "f",
             "unidades": "f", "frutica": "f", "fruticas": "f"}

# Frutas que el sistema NO reconoce (para decirlo en vez de responder cualquier cosa).
FUERA_DE_ALCANCE = {
    "pera": "peras", "naranja": "naranjas", "limon": "limones", "uva": "uvas", "fresa": "fresas",
    "pina": "piñas", "papaya": "papayas", "aguacate": "aguacates", "sandia": "sandías",
    "melon": "melones", "durazno": "duraznos", "kiwi": "kiwis", "guayaba": "guayabas",
    "mandarina": "mandarinas", "lulo": "lulos", "maracuya": "maracuyás", "granadilla": "granadillas",
    "cereza": "cerezas", "coco": "cocos", "papa": "papas", "cebolla": "cebollas",
    "zanahoria": "zanahorias", "pepino": "pepinos", "pimenton": "pimentones", "mora": "moras",
    "ciruela": "ciruelas", "higo": "higos", "toronja": "toronjas", "feijoa": "feijoas",
    "uchuva": "uchuvas", "pitahaya": "pitahayas", "tomate de arbol": "tomates de árbol",
}
_FUERA_FORMAS = {**{k: k for k in FUERA_DE_ALCANCE},
                 **{re.sub(r"(es|s)$", "", v.replace("ñ", "n").replace("í", "i").replace("á", "a")): k
                    for k, v in FUERA_DE_ALCANCE.items()},
                 "limones": "limon", "melones": "melon", "pimentones": "pimenton",
                 "peras": "pera", "naranjas": "naranja", "uvas": "uva", "fresas": "fresa", "pinas": "pina",
                 "papayas": "papaya", "aguacates": "aguacate", "sandias": "sandia", "duraznos": "durazno",
                 "kiwis": "kiwi", "guayabas": "guayaba", "mandarinas": "mandarina", "lulos": "lulo",
                 "maracuyas": "maracuya", "granadillas": "granadilla", "cerezas": "cereza", "cocos": "coco",
                 "papas": "papa", "cebollas": "cebolla", "zanahorias": "zanahoria", "pepinos": "pepino",
                 "moras": "mora", "ciruelas": "ciruela", "higos": "higo", "toronjas": "toronja",
                 "feijoas": "feijoa", "uchuvas": "uchuva", "pitahayas": "pitahaya",
                 "tomates de arbol": "tomate de arbol"}

# Etapas de madurez (orden de maduración) y cómo se dicen.
ETAPAS = ("verde", "pinton", "maduro", "sobremaduro")
ORDEN_ETAPA = {e: i for i, e in enumerate(ETAPAS)}
FRASES_ETAPA = {
    "sobremaduro": ["sobremaduro", "sobremaduros", "sobremadura", "sobremaduras", "sobre maduro",
                    "sobre maduros", "sobre madura", "sobre maduras", "muy maduro", "muy maduros",
                    "muy madura", "muy maduras", "demasiado maduro", "demasiado maduros",
                    "demasiado madura", "demasiado maduras", "pasado", "pasados", "pasada", "pasadas",
                    "para botar", "podrido", "podridos", "podrida", "podridas", "danado", "danados",
                    "danada", "danadas", "negro", "negros", "negra", "negras", "cafe", "cafes"],
    "pinton": ["pinton", "pintona", "pintones", "pintonas", "a medio madurar", "medio maduro",
               "medio maduros", "medio madura", "medio maduras", "semimaduro", "semimaduros",
               "semimadura", "semimaduras", "casi maduro", "casi maduros", "casi madura", "casi maduras",
               "a medias de madurar", "en transicion"],
    "maduro": ["maduro", "maduros", "madura", "maduras", "listo para comer", "listos para comer",
               "lista para comer", "listas para comer", "listo para consumir", "listos para consumir",
               "lista para consumir", "listas para consumir", "en su punto", "a punto", "en punto",
               "listo", "listos", "lista", "listas"],
    "verde": ["verde", "verdes", "inmaduro", "inmaduros", "inmadura", "inmaduras", "biche", "biches",
              "sin madurar", "tierno", "tiernos", "tierna", "tiernas", "verdecito", "verdecitos"],
}
# Colores que equivalen a una etapa según la fruta ("manzana roja" = madura).
COLORES = {"rojo": {"tomate": "maduro", "manzana": "maduro", "mango": "maduro", "banano": "maduro"},
           "amarillo": {"tomate": "pinton", "manzana": "pinton", "mango": "maduro", "banano": "maduro"},
           "naranja": {"tomate": "pinton", "manzana": "pinton", "mango": "maduro", "banano": "maduro"},
           "anaranjado": {"tomate": "pinton", "manzana": "pinton", "mango": "maduro", "banano": "maduro"}}
FORMAS_COLOR = {"rojo": "rojo", "roja": "rojo", "rojos": "rojo", "rojas": "rojo", "colorado": "rojo",
                "colorada": "rojo", "colorados": "rojo", "coloradas": "rojo", "amarillo": "amarillo",
                "amarilla": "amarillo", "amarillos": "amarillo", "amarillas": "amarillo",
                "anaranjado": "anaranjado", "anaranjada": "anaranjado", "anaranjados": "anaranjado",
                "anaranjadas": "anaranjado"}

TAMANOS = {"Grande": ["grande", "grandes", "grandote", "grandotes", "grandota", "grandotas"],
           "Pequeño": ["pequeno", "pequenos", "pequena", "pequenas", "chico", "chicos", "chica", "chicas",
                       "pequenito", "pequenitos", "pequenita", "pequenitas", "chiquito", "chiquitos",
                       "chiquita", "chiquitas"],
           "Mediano": ["mediano", "medianos", "mediana", "medianas"]}

# Superlativos: (criterio, sentido). Se buscan ANTES que las etapas y los tamaños.
SUPERLATIVOS = [
    (["mas a la derecha"], ("x", "max")), (["mas a la izquierda"], ("x", "min")),
    (["mas arriba", "mas alto en la foto"], ("y", "min")), (["mas abajo"], ("y", "max")),
    (["mas grande", "mas grandes", "mayor tamano", "mas gordo", "mas gorda", "mas voluminoso",
      "mas voluminosa", "mas grandote", "mas grandota"], ("tamano", "max")),
    (["mas pequeno", "mas pequena", "mas pequenos", "mas pequenas", "mas chico", "mas chica",
      "menor tamano", "mas diminuto", "mas diminuta", "mas chiquito", "mas chiquita"], ("tamano", "min")),
    (["mas largo", "mas larga", "mas largos", "mas largas", "mayor largo", "mayor longitud"], ("largo", "max")),
    (["mas corto", "mas corta", "mas cortos", "mas cortas", "menor largo", "menor longitud", "menos largo",
      "menos larga"], ("largo", "min")),
    (["mas grueso", "mas gruesa", "mas ancho", "mas ancha", "mayor grosor", "mayor diametro"], ("grosor", "max")),
    (["mas delgado", "mas delgada", "mas angosto", "mas angosta", "mas flaco", "mas flaca", "menor grosor",
      "menor diametro"], ("grosor", "min")),
    (["mas maduro", "mas madura", "mas maduros", "mas maduras", "mas pasado", "mas pasada"], ("madurez", "max")),
    (["mas verde", "mas verdes", "menos maduro", "menos madura", "menos maduros", "menos maduras",
      "mas biche", "mas inmaduro", "mas inmadura"], ("madurez", "min")),
    (["mas seguro", "mas segura", "mayor seguridad", "mayor confianza", "mas confiable", "mas probable"],
     ("seguridad", "max")),
    (["menos seguro", "menos segura", "menor seguridad", "menor confianza", "menos confiable", "mas dudoso",
      "mas dudosa", "menos probable"], ("seguridad", "min")),
    (["mide mas", "miden mas", "mas mide", "mas miden", "mide mayor"], ("tamano", "max")),
    (["mide menos", "miden menos", "menos mide", "menos miden"], ("tamano", "min")),
    (["el mayor", "la mayor", "los mayores", "las mayores"], ("tamano", "max")),
    (["el menor", "la menor", "los menores", "las menores"], ("tamano", "min")),
]

MEDIDAS = {"largo": ["largo", "larga", "largos", "largas", "longitud", "longitudes"],
           "grosor": ["grosor", "grosores", "grueso", "gruesa", "gruesos", "gruesas", "ancho", "ancha",
                      "anchos", "anchas", "anchura", "espesor"],
           "diametro": ["diametro", "diametros"],
           "area": ["area", "areas", "superficie"]}
PALABRAS_TAMANO = ["tamano", "tamanos", "mide", "miden", "mida", "midan", "medida", "medidas", "dimension",
                   "dimensiones", "que tan grande", "que tan grandes", "cm", "centimetro", "centimetros",
                   "milimetro", "milimetros", "mm", "grande es", "grandes son", "medicion", "medir"]

ORDINALES = {"primer": 1, "primero": 1, "primera": 1, "segundo": 2, "segunda": 2, "tercer": 3, "tercero": 3,
             "tercera": 3, "cuarto": 4, "cuarta": 4, "quinto": 5, "quinta": 5, "sexto": 6, "sexta": 6,
             "septimo": 7, "septima": 7, "octavo": 8, "octava": 8, "noveno": 9, "novena": 9, "decimo": 10,
             "decima": 10, "ultimo": -1, "ultima": -1}
NUMEROS = {"un": 1, "uno": 1, "una": 1, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5, "seis": 6, "siete": 7,
           "ocho": 8, "nueve": 9, "diez": 10, "once": 11, "doce": 12, "trece": 13, "catorce": 14,
           "quince": 15, "dieciseis": 16, "diecisiete": 17, "dieciocho": 18, "diecinueve": 19,
           "veinte": 20, "treinta": 30, "cuarenta": 40, "cincuenta": 50, "sesenta": 60, "setenta": 70,
           "ochenta": 80, "noventa": 90, "cien": 100}

# Palabras que disparan cada intención.
P = {
    "conteo": ["cuantos", "cuantas", "cuanto hay", "cuantos hay", "numero de", "cantidad de", "cuenta",
               "contar", "conteo", "contaste", "cuantas hay", "total de frutos", "total de frutas"],
    "tipos": ["distintas", "distintos", "diferentes", "tipos", "tipo de", "clases", "clase de", "variedades",
              "especies"],
    "presencia": ["hay", "existe", "existen", "aparece", "aparecen", "se ve", "se ven", "tiene", "tienes",
                  "encontraste", "detectaste alguno", "detectaste alguna"],
    "listado": ["que frutas", "que frutos", "que fruta", "que fruto", "cuales", "cual de", "lista", "listar",
                "listado", "enumera", "enumerar", "muestrame", "muestra", "dime los", "dime las", "que tipos",
                "que tipo", "que clase", "que clases", "que variedades", "detectaste", "detecto",
                "reconociste", "reconocio", "identificaste", "encontraste"],
    "resumen": ["resumen", "resume", "resumeme", "resumir", "describe", "describeme", "descripcion",
                "que ves", "que viste", "que hay en la foto", "que hay en la imagen", "informe", "reporte",
                "analisis completo", "dame todo", "todo sobre la foto", "que hay aqui", "que observas",
                "como quedo", "como salio", "resultado", "resultados"],
    "madurez": ["madurez", "maduracion", "estado", "etapa", "etapas", "que tan maduro", "que tan madura",
                "que tan maduros", "que tan maduras", "como esta", "como estan", "color", "colores",
                "punto de madurez", "nivel de madurez", "grado de madurez"],
    "porcentaje": ["porcentaje", "por ciento", "proporcion", "fraccion", "que parte"],
    "comparacion": ["que fruta hay mas", "que fruta hay menos", "que fruto hay mas", "que fruto hay menos",
                    "cual abunda", "que abunda", "abunda mas", "abundan mas", "predomina", "predominan",
                    "la mayoria", "mas abundante", "mas comun", "hay mas", "hay menos", "cual hay mas",
                    "cual hay menos", "de cual hay mas", "de cual hay menos", "de que hay mas",
                    "de que hay menos", "que hay mas", "que hay menos"],
    "prioridad": ["comer primero", "consumir primero", "consumir pronto", "comer pronto", "comerse pronto",
                  "consumirse pronto", "vender primero", "se va a danar", "se van a danar", "se danan",
                  "se dana", "guardar", "guardarse", "almacenar", "durar", "duran", "aguantan", "aguanta",
                  "pueden esperar", "puede esperar", "cosechar", "para vender", "urgente", "primero",
                  "prioridad", "despues", "mas tiempo"],
    "posicion": ["donde", "ubicacion", "ubicado", "ubicada", "ubicados", "ubicadas", "posicion",
                 "izquierda", "derecha", "arriba", "abajo", "centro", "esquina", "en medio"],
    "confianza": ["seguro", "segura", "seguros", "seguras", "seguridad", "confianza", "certeza",
                  "probabilidad", "fiable", "confiable", "confias", "acierto", "aciertas"],
    "medicion": ["cedula", "tarjeta", "referencia", "como mediste", "como se midio", "como midio",
                 "como mide", "como se mide", "como mides", "altura", "distancia", "camara", "celular",
                 "escala", "precision", "precisa", "precisas", "preciso", "precisos", "exacta", "exactas",
                 "exacto", "exactos", "exactitud", "error de la medida", "calibr", "fiables las medidas",
                 "aproximada", "aproximadas", "aproximado", "aproximados", "aproximacion"],
    "incompletos": ["cortado", "cortados", "cortada", "cortadas", "incompleto", "incompletos", "incompleta",
                    "incompletas", "borde", "se sale", "se salen", "partido", "partida", "a medias"],
    "peso": ["pesa", "pesan", "peso", "gramos", "kilos", "kilogramos", "libras"],
    "tiempo": ["demoro", "demora", "tardo", "tarda", "tiempo de analisis", "cuanto tiempo", "segundos",
               "que tan rapido", "velocidad"],
    "ayuda": ["ayuda", "que puedo preguntar", "que puedo preguntarte", "ejemplos", "como funciona",
              "como te uso", "como se usa", "opciones", "que sabes hacer", "que preguntas", "comandos"],
    "detalle": ["hablame", "habla", "info", "informacion", "dime todo", "todo sobre", "detalle", "detalles",
                "datos", "que es el", "que es la", "cuentame", "describe el", "describe la"],
    "saludo": ["hola", "buenas", "buenos dias", "buenas tardes", "buenas noches", "gracias", "muchas gracias",
               "chao", "adios", "hasta luego", "listo gracias", "ok gracias", "perfecto", "genial", "excelente"],
    "verbo_estado": ["esta", "estan", "es", "son", "ya esta", "ya estan", "estara", "estaran"],
    "todos": ["todos", "todas", "toda", "todo"],
    "promedio": ["promedio", "promedios", "en promedio", "media", "medio", "tipico", "normalmente",
                 "promediando"],
    "total": ["total", "en total", "suma", "sumados", "sumadas", "entre todos", "entre todas"],
}
ABREVIATURAS = {"q": "que", "k": "que", "xq": "porque", "pq": "porque", "ay": "hay", "ai": "hay",
                "cuantoss": "cuantos", "nro": "numero", "num": "numero", "n": "numero", "x": "por",
                "tmb": "tambien", "tb": "tambien", "pls": "", "porfa": "", "porfavor": "", "xfa": "",
                "d": "de", "fotico": "foto", "fotografia": "foto", "imagen": "foto"}


# ---------------------------------------------------------------------------
# Normalización
# ---------------------------------------------------------------------------
def _sin_tildes(texto: str) -> str:
    t = unicodedata.normalize("NFD", texto)
    return "".join(c for c in t if unicodedata.category(c) != "Mn")


def _vocabulario() -> set:
    voc = set()
    for d in SINONIMOS_FRUTA.values():
        voc |= set(d)
    for frases in list(FRASES_ETAPA.values()) + list(TAMANOS.values()) + list(MEDIDAS.values()) + list(P.values()):
        for f in frases:
            voc |= set(f.split())
    for frases, _ in SUPERLATIVOS:
        for f in frases:
            voc |= set(f.split())
    voc |= set(GENERICOS) | set(PALABRAS_TAMANO) | set(FORMAS_COLOR) | set(_FUERA_FORMAS)
    voc |= {"cuantos", "cuantas", "cuanto", "que", "cual", "cuales", "donde", "hay", "foto", "mango",
            "manzanas", "tomates", "platanos", "bananos", "maduros", "maduras", "verdes", "mide", "miden"}
    return {v for v in voc if len(v) >= 5}


_VOCAB = sorted(_vocabulario())
# Palabras comunes que NUNCA se "corrigen" (no son errores aunque no estén en el vocabulario).
PROTEGIDAS = {
    "algun", "alguien", "esten", "estes", "estas", "estos", "estoy", "estamos", "estuvo", "estuviera", "estuvieran", "sean",
    "seria", "serian", "tienen", "tiene", "tengo", "tienes", "hayan", "haya", "habia", "puedo", "puede",
    "pueden", "podria", "quiero", "quisiera", "saber", "decir", "dime", "dame", "entre", "sobre", "desde",
    "hasta", "cuando", "tambien", "porque", "alguno", "alguna", "algunos", "algunas", "ninguno", "ninguna",
    "ningun", "mucho", "muchos", "mucha", "muchas", "otros", "otras", "mismo", "misma", "mismos", "usted",
    "ustedes", "favor", "bueno", "buena", "buenos", "encuentra", "encuentran", "quedan", "queda", "salio",
    "salieron", "mostrar", "cosas", "cuanta", "cuantas", "despues", "antes", "ahora", "todavia", "siempre",
    "nunca", "veces", "parte", "partes", "lugar", "forma", "manera", "puedes", "podrias", "necesito",
    "ayudame", "explica", "explicame", "contame", "cuentame", "segun", "acerca", "imagen", "fotos", "mesa",
    "tabla", "datos", "mostro", "salen", "hacer", "hiciste", "tomaste", "tome", "tomar", "medir", "mediste",
    "debo", "deberia", "debería", "conviene", "comer", "comerse", "venderse", "vender", "botar", "estado"}


def normalizar(texto: str) -> str:
    """Minúsculas, sin tildes ni signos, abreviaturas y errores de escritura corregidos."""
    t = _sin_tildes(texto.lower())
    t = t.replace("%", " % ").replace("#", " # ")
    t = re.sub(r"(\d),(\d)", r"\1.\2", t)                      # 7,5 -> 7.5
    t = re.sub(r"[^a-z0-9.%#ñ ]+", " ", t)
    t = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", t)                   # puntos que no son decimales
    palabras = []
    for p in t.split():
        p = ABREVIATURAS.get(p, p)
        if p and len(p) >= 5 and not p.isdigit() and p not in _VOCAB and p not in PROTEGIDAS:
            cerca = difflib.get_close_matches(p, _VOCAB, n=1, cutoff=0.82)
            if cerca:
                p = cerca[0]
        if p:
            palabras.append(p)
    return " ".join(palabras)


def _buscar(frase: str, s: str) -> re.Match | None:
    return re.search(r"(?<![a-z0-9])" + re.escape(frase) + r"(?![a-z0-9])", s)


def _tiene(s: str, frases) -> bool:
    return any(_buscar(f, s) for f in frases)


def _quitar(s: str, m: re.Match) -> str:
    return s[:m.start()] + " " * (m.end() - m.start()) + s[m.end():]


# ---------------------------------------------------------------------------
# Interpretación
# ---------------------------------------------------------------------------
@dataclass
class Consulta:
    """Lo que se entendió de una pregunta."""
    texto: str
    normal: str
    intencion: str = "no_entendido"
    frutas: list = field(default_factory=list)          # frutas canónicas pedidas
    terminos: dict = field(default_factory=dict)        # fruta -> palabra que usó el usuario
    generico: str | None = None                         # "frutas"/"frutos" si se usó
    etapas: list = field(default_factory=list)          # etapas canónicas
    negar_etapa: bool = False                           # "que NO están maduras"
    color: str | None = None                            # rojo/amarillo... (se resuelve por fruta)
    tamanos: list = field(default_factory=list)         # Grande / Mediano / Pequeño
    ids: list = field(default_factory=list)             # números de fruto
    ordinal: int | None = None                          # "el tercer plátano"
    medida: str | None = None                           # largo / grosor / diametro / area
    pide_tamano: bool = False                           # la pregunta habla de tamaño o medidas
    superlativo: tuple | None = None                    # (criterio, "max"/"min")
    agregado: str | None = None                         # promedio / total
    umbral: tuple | None = None                         # (criterio, op, valor) con valor en mm o 0-1
    umbral_conteo: tuple | None = None                  # ("hay más de 2 tomates") -> (op, n)
    posicion: str | None = None                         # izquierda / derecha / arriba / abajo / centro
    todos: bool = False
    fuera: list = field(default_factory=list)           # frutas que el sistema no reconoce
    pide_tipos: bool = False                            # "frutas distintas", "tipos de fruta"
    pide_ubicacion: bool = False                        # "dónde"


def interpretar(texto: str) -> Consulta:
    s0 = normalizar(texto)
    c = Consulta(texto=texto, normal=s0)
    s = f" {s0} "

    # Frutas que el sistema no reconoce (antes de buscar las demás palabras).
    for forma in sorted(_FUERA_FORMAS, key=len, reverse=True):
        m = _buscar(forma, s)
        if m:
            c.fuera.append(_FUERA_FORMAS[forma])
            s = _quitar(s, m)

    # Números de fruto: "fruto 3", "#5", "numero 2", "el tomate 3", "el tercer plátano".
    pal_fruta = "|".join(sorted({w for d in SINONIMOS_FRUTA.values() for w in d}, key=len, reverse=True))
    num_palabras = "|".join(sorted(NUMEROS, key=len, reverse=True))
    patron_id = (r"(?:fruto|fruta|objeto|numero|#|n|elemento|item|" + pal_fruta + r")\s+(?:numero\s+|#\s*)?"
                 r"(\d+|" + num_palabras + r")(?![.\d]|\s*(?:cm|mm|centimetro|milimetro|%))")
    for m in list(re.finditer(patron_id, s)):
        tok = m.group(1)
        n = int(tok) if tok.isdigit() else NUMEROS.get(tok)
        if n and not (tok in ("un", "una", "uno") and not re.search(r"(fruto|fruta|numero|#)\s+(un|una|uno)\b", m.group(0))):
            c.ids.append(n)
            # Se deja la palabra de la fruta (para saber de qué fruta se habla) y se quita el número.
            s = s[:m.start(1)] + " " * (m.end(1) - m.start(1)) + s[m.end(1):]
    sustantivos = pal_fruta + "|" + "|".join(GENERICOS)
    for palabra, n in ORDINALES.items():
        m = re.search(r"(?<![a-z])" + palabra + r"\s+(?:" + sustantivos + r")\b", s) or \
            re.search(r"\b(?:el|la)\s+" + palabra + r"\s*$", s)
        if m:
            c.ordinal = n
            s = s[:m.start()] + s[m.start():m.end()].replace(palabra, " " * len(palabra), 1) + s[m.end():]
            break

    # Umbrales: "más de 10 cm", "menos de 6 cm", "más del 90 % de seguridad", "entre 6 y 8 cm".
    num = r"(\d+(?:\.\d+)?|" + num_palabras + r")"
    unidad = r"\s*(cm|centimetros?|mm|milimetros?|%|por ciento)?"
    def _valor(tok):
        return float(tok) if re.match(r"\d", tok) else float(NUMEROS[tok])
    m = re.search(r"entre\s+(?:el\s+)?" + num + unidad + r"\s+y\s+(?:el\s+)?" + num + unidad, s)
    if m:
        u = m.group(4) or m.group(2) or ""
        a, b = sorted((_valor(m.group(1)), _valor(m.group(3))))
        c.umbral = _construir_umbral("entre", (a, b), u, s)
        s = _quitar(s, m)
    else:
        ops = {">": r"mas\s+(?:de|del|que)|mayor(?:es)?\s+(?:a|que|de)|por\s+encima\s+(?:de|del)|superior(?:es)?\s+a|sobre",
               "<": r"menos\s+(?:de|del|que)|menor(?:es)?\s+(?:a|que|de)|por\s+debajo\s+(?:de|del)|inferior(?:es)?\s+a|bajo",
               ">=": r"al\s+menos|como\s+minimo|minimo|mínimo|por\s+lo\s+menos",
               "<=": r"como\s+maximo|maximo|a\s+lo\s+sumo|hasta"}
        for op, patron in ops.items():
            m = re.search(r"(?:" + patron + r")\s+(?:el\s+|la\s+|un\s+|una\s+)?" + num + unidad, s)
            if m:
                valor, u = _valor(m.group(1)), m.group(2) or ""
                resto = s[m.end():]
                es_conteo = not u and re.match(r"\s*(" + pal_fruta + "|" + "|".join(GENERICOS) + r")\b", resto)
                if es_conteo or (not u and not _tiene(s, PALABRAS_TAMANO + sum(MEDIDAS.values(), [])
                                                        + P["confianza"])):
                    c.umbral_conteo = (op, int(valor))
                else:
                    c.umbral = _construir_umbral(op, valor, u, s)
                s = _quitar(s, m)
                break

    # Superlativos ("el más grande", "el más maduro", "el más a la derecha").
    for frases, sup in SUPERLATIVOS:
        for f in sorted(frases, key=len, reverse=True):
            m = _buscar(f, s)
            if m:
                c.superlativo = sup
                s = _quitar(s, m)
                break
        if c.superlativo:
            break

    # Etapas de madurez (frases largas primero) y negación ("que no están maduras").
    hallazgos = []
    for etapa, frases in FRASES_ETAPA.items():
        for f in frases:
            for m in re.finditer(r"(?<![a-z0-9])" + re.escape(f) + r"(?![a-z0-9])", s):
                hallazgos.append((m.start(), m.end(), etapa))
    hallazgos.sort(key=lambda h: (-(h[1] - h[0]), h[0]))
    ocupado = np.zeros(len(s), bool)
    for ini, fin, etapa in hallazgos:
        if ocupado[ini:fin].any():
            continue
        # "listo/lista" solo es etapa si no es "listo gracias" o "lista los frutos".
        frase = s[ini:fin].strip()
        if frase in ("listo", "listos", "lista", "listas") and not re.search(
                r"(esta|estan|son|es|ya|cuales|cuantos|cuantas|hay)\s+(\w+\s+)?" + frase + r"\b", s):
            continue
        ocupado[ini:fin] = True
        if etapa not in c.etapas:
            c.etapas.append(etapa)
        antes = s[max(0, ini - 24):ini]
        verbos = r"(esta|estan|este|esten|es|son|sea|sean|se\s+ve|se\s+ven|estuviera|estuvieran|)"
        if re.search(r"\bno\s+" + verbos + r"\s*$", antes) or \
                re.search(r"\bno\s+" + verbos + r"\s+\w*\s*$", antes):
            c.negar_etapa = True
    s = "".join(" " if ocupado[i] else ch for i, ch in enumerate(s))

    # Colores ("manzana roja"): se resuelven a etapa con la fruta, más abajo.
    for forma, color in FORMAS_COLOR.items():
        m = _buscar(forma, s)
        if m:
            c.color = color
            s = _quitar(s, m)
            break

    # Frutas (con la palabra que usó el usuario), en el orden en que aparecen.
    halladas = []
    for fruta, formas in SINONIMOS_FRUTA.items():
        for forma in sorted(formas, key=len, reverse=True):
            m = _buscar(forma, s)
            if m:
                halladas.append((m.start(), fruta, formas[forma]))
                s = _quitar(s, m)
    for _, fruta, termino in sorted(halladas):
        if fruta not in c.frutas:
            c.frutas.append(fruta)
            c.terminos[fruta] = termino
    for forma, gen in GENERICOS.items():
        if _buscar(forma, s):
            c.generico = "frutas" if gen == "f" else "frutos"
            break
    if not c.frutas and c.generico != "frutas":
        # "¿cuántas están maduras?" habla de frutas; "¿cuántos están maduros?", de frutos.
        if _tiene(s0, ["cuantas", "todas", "algunas", "ningunas", "cuales estan maduras", "las maduras",
                       "las verdes", "las pintonas", "maduras", "pintonas", "sobremaduras", "pasadas"]):
            c.generico = "frutas"

    # Tamaño relativo, medidas, promedios, posición.
    if not c.superlativo:
        for tam, frases in TAMANOS.items():
            if _tiene(s, frases) and not _tiene(s, ["que tan grande", "que tan grandes", "grande es",
                                                    "grandes son", "tan grande", "tan grandes"]):
                c.tamanos.append(tam)
    for medida, frases in MEDIDAS.items():
        if _tiene(s, frases):
            c.medida = medida
            break
    c.pide_tamano = bool(c.medida) or _tiene(s, PALABRAS_TAMANO) or _tiene(s, ["tan grande", "tan grandes",
                                                                                "tan largo", "tan larga",
                                                                                "tan grueso", "tan gruesa"])
    if _tiene(s, P["promedio"]):
        c.agregado = "promedio"
    elif _tiene(s, P["total"]) and c.pide_tamano:
        c.agregado = "total"
    for pos, frases in (("izquierda", ["izquierda"]), ("derecha", ["derecha"]), ("arriba", ["arriba", "parte de arriba", "parte superior"]),
                        ("abajo", ["abajo", "parte de abajo", "parte inferior"]), ("centro", ["centro", "en medio"])):
        if _tiene(s, frases):
            c.posicion = pos
            break
    c.pide_ubicacion = _tiene(s, ["donde", "ubicacion", "ubicado", "ubicada", "ubicados", "ubicadas", "posicion"])
    c.todos = _tiene(s, P["todos"])
    c.pide_tipos = _tiene(s, P["tipos"])
    c.intencion = _intencion(c, s)
    if c.intencion == "madurez" and _tiene(s0, ["que tan maduro", "que tan madura", "que tan maduros",
                                                "que tan maduras", "que tan pasado", "que tan pasada",
                                                "que tan verde", "que tan verdes"]):
        c.etapas, c.negar_etapa = [], False
    return c


def _construir_umbral(op, valor, unidad: str, s: str) -> tuple:
    """(criterio, op, valor): criterio = seguridad (0-1) o una medida (valor en mm)."""
    if unidad in ("%", "por ciento") or _tiene(s, P["confianza"]):
        v = tuple(x / 100 for x in valor) if isinstance(valor, tuple) else valor / 100
        return ("seguridad", op, v)
    factor = 1.0 if unidad.startswith(("mm", "milimetro")) else 10.0
    v = tuple(x * factor for x in valor) if isinstance(valor, tuple) else valor * factor
    medida = next((m for m, frases in MEDIDAS.items() if _tiene(s, frases)), None)
    return (medida or "principal", op, v)


def _intencion(c: Consulta, s: str) -> str:
    """Intención de la pregunta, por reglas en orden de prioridad."""
    t = c.normal
    hay_objeto = bool(c.frutas or c.generico or c.etapas or c.ids or c.tamanos or c.color or c.umbral)
    if not t.strip():
        return "ayuda"
    if _tiene(t, P["ayuda"]):
        return "ayuda"
    if c.fuera and not c.frutas:
        return "fuera_alcance"
    if _tiene(t, P["peso"]):
        return "peso"
    if _tiene(t, P["tiempo"]) and not hay_objeto:
        return "tiempo"
    if _tiene(t, ["en que parte", "que parte de la foto", "en que lugar", "en que zona", "en que sitio"]):
        return "posicion"
    if c.pide_ubicacion and not _tiene(t, ["cuantos", "cuantas"]) and not (c.superlativo and c.superlativo[0]
                                                                            not in ("x", "y")):
        return "posicion"
    if _tiene(t, P["porcentaje"]) and not (c.umbral and c.umbral[0] == "seguridad"):
        return "porcentaje"
    es_conteo = _tiene(t, P["conteo"])
    # La cámara, la cédula y la escala son siempre preguntas de cómo se midió, y también
    # "¿las medidas son confiables / exactas?" (no la seguridad del reconocimiento).
    if _tiene(t, ["camara", "celular", "altura", "distancia", "cedula", "tarjeta", "escala"]) and not c.frutas \
            and not c.ids:
        return "medicion"
    if _tiene(t, ["medida", "medidas", "medicion", "mediciones"]) and \
            _tiene(t, P["confianza"] + ["confiables", "fiables", "exactas", "exactos", "precisas", "precisos"]):
        return "medicion"
    if _tiene(t, P["medicion"]) and not es_conteo and not (_tiene(t, ["listo para", "lista para"])):
        # "¿qué tan seguro...?" no es medición; "¿la medida es exacta?" sí.
        return "medicion"
    # "¿se detectó algún tomate?", "¿encontraste alguna manzana?": pregunta de sí o no.
    if _tiene(t, ["algun", "alguna", "algunos", "algunas"]) and (c.frutas or c.etapas or c.generico) \
            and not es_conteo and _tiene(t, ["detecto", "detectaste", "detectado", "encontraste", "encontro",
                                             "reconocio", "reconociste", "se ve", "se ven", "aparece",
                                             "aparecen", "hay", "existe", "tiene", "tienes"]) \
            and not c.superlativo and not c.pide_tamano and not _tiene(t, P["incompletos"]):
        return "presencia"
    if c.superlativo and c.superlativo[0] in ("x", "y"):
        return "posicion"
    if c.superlativo and c.superlativo[0] == "seguridad":
        return "confianza"
    if _es_comparacion(c, t):
        return "comparacion"
    if _tiene(t, P["prioridad"]) and not es_conteo and not c.ids:
        return "prioridad"
    if es_conteo:
        return "conteo"
    if c.superlativo:
        return "extremo"
    if c.pide_ubicacion or (c.posicion and not c.etapas):
        return "posicion"
    if _tiene(t, P["confianza"]):
        return "confianza"
    if _tiene(t, P["incompletos"]):
        return "incompletos"
    if (c.ids or c.ordinal) and _tiene(t, P["detalle"]):
        return "detalle"
    if _tiene(t, ["que tan maduro", "que tan madura", "que tan maduros", "que tan maduras", "que tan pasado",
                  "que tan pasada", "que tan verde", "que tan verdes", "en que estado", "que estado",
                  "en que etapa", "que etapa", "que color", "de que color"]):
        return "madurez"
    if _tiene(t, ["lista", "listado", "listar", "enumera", "enumerar"]):
        return "listado"
    if _tiene(t, ["que frutas", "que fruta", "que frutos", "que fruto", "que tipos", "que tipo", "que clase",
                  "que clases", "que variedades"]) and not c.etapas and not c.umbral and not c.tamanos \
            and not (c.pide_tamano or c.posicion):
        return "listado"
    # "¿qué tomates miden menos de 6 cm?": una lista filtrada por medida.
    if c.umbral and re.search(r"\b(que|cuales|cual)\b", t) and not c.agregado:
        return "listado"
    # "¿cuál es el tomate pintón?", "¿cuál mango está maduro?": señalar cuál (una lista).
    if (c.etapas or c.color or c.tamanos) and re.match(r"\s*(cual|cuales)\b", t) and not c.pide_tamano:
        return "listado"
    verbo = _tiene(t, P["verbo_estado"]) or _tiene(t, ["ya"])
    if c.etapas and verbo and not c.pide_tamano and not _tiene(t, ["cuales", "cual de", "que frutas", "que frutos", "que fruta",
                                             "que fruto", "dime", "lista", "muestra", "muestrame"]) \
            and not re.search(r"\b(que|cuales)\s+(" + "|".join(w for d in SINONIMOS_FRUTA.values() for w in d)
                              + r")\b", t) and (c.frutas or c.ids or c.todos):
        return "verificar"
    if c.pide_tamano or c.medida or c.agregado:
        return "medida"
    if _tiene(t, P["madurez"]):
        return "madurez"
    if c.umbral_conteo or (_tiene(t, P["presencia"]) and (hay_objeto or c.fuera)):
        if _tiene(t, ["que hay", "que tiene", "que encontraste"]) and not hay_objeto:
            return "resumen"
        return "presencia"
    if c.ids and (_tiene(t, P["detalle"]) or not (c.etapas or c.pide_tamano)):
        return "detalle"
    if _tiene(t, P["resumen"]):
        return "resumen"
    if _tiene(t, P["listado"]) and (hay_objeto or c.pide_tipos or _tiene(t, ["que frutas", "que fruta",
                                                                               "que frutos", "lista"])):
        return "listado"
    if _tiene(t, ["que hay", "que encontraste", "que detectaste"]):
        return "resumen"
    if _tiene(t, P["saludo"]):
        return "saludo"
    if hay_objeto:
        return "listado"
    # Algo sobre "la foto" que no se entendió del todo (p. ej. por voz, "resúmeme la foto"
    # oído como "¿eso me la foto?"): lo más útil es el resumen.
    if _tiene(t, ["foto", "fotos", "imagen"]) and len(t.split()) <= 6:
        return "resumen"
    return "no_entendido"


def _es_comparacion(c: Consulta, t: str) -> bool:
    if len(c.frutas) >= 2 and re.search(r"\b(mas|menos|tantos|tantas|igual)\b", t) and not c.pide_tamano \
            and not c.superlativo:
        return True
    return _tiene(t, ["que fruta hay mas", "que fruta hay menos", "que fruto hay mas", "que fruto hay menos",
                      "cual abunda", "que abunda", "abunda mas", "abundan mas", "predomina", "predominan",
                      "la mayoria", "mas abundante", "mas comun", "cual hay mas", "cual hay menos",
                      "de cual hay mas", "de cual hay menos", "de que hay mas", "de que hay menos",
                      "que hay mas", "que hay menos", "fruta hay mas", "fruta hay menos", "mayor cantidad",
                      "menor cantidad", "mas cantidad", "menos cantidad", "mas numerosa", "mas numerosas"])


# ---------------------------------------------------------------------------
# Resultados de una foto (lo que se consulta)
# ---------------------------------------------------------------------------
@dataclass
class Resultados:
    """Tabla de frutos de una foto, lista para consultar (en cm y posiciones 0-1)."""
    frutos: pd.DataFrame        # id, fruta, etapa, etapa_texto, largo/grosor/diametro_cm, area_cm2,
                                # tamano, seguridad, incompleto, x, y
    metodo_medida: str          # "cédula", "altura fija" o "sin medida"
    foto: str = "foto"
    altura_camara_cm: float | None = None
    segundos: float | None = None

    @staticmethod
    def _desde_tabla(t: pd.DataFrame, ancho: int, alto: int, **meta) -> "Resultados":
        t = t.reset_index(drop=True)
        def col(nombre, defecto=np.nan):
            return t[nombre] if nombre in t else pd.Series([defecto] * len(t))
        f = pd.DataFrame({
            "id": col("id").astype(int) if len(t) else pd.Series(dtype=int),
            "fruta": col("fruta"),
            "etapa": [_etapa_canonica(e) for e in col("categoria", "")],
            "etapa_texto": col("categoria", ""),
            "largo_cm": col("largo_mm") / 10, "grosor_cm": col("grosor_mm") / 10,
            "diametro_cm": col("diametro_equiv_mm") / 10, "area_cm2": col("area_mm2") / 100,
            "tamano": col("tamano_relativo", ""), "seguridad": col("prob_fruta"),
            "incompleto": col("incompleto", False).fillna(False).astype(bool),
            "x": col("centroide_x") / max(ancho, 1), "y": col("centroide_y") / max(alto, 1),
        })
        return Resultados(f, **meta)

    @classmethod
    def desde_analisis(cls, a) -> "Resultados":
        """Desde ``resumen.Analisis`` (lo que devuelven analizar_foto / analizar_imagen)."""
        hc = a.altura_cm
        if a.tarjeta is not None:
            from . import referencia as ref
            from .resumen import focal_px
            hc = ref.altura_camara_mm(a.tarjeta, focal_px(a.imagen)) / 10
        alto, ancho = a.imagen.shape[:2]
        return cls._desde_tabla(a.tabla, ancho, alto, metodo_medida=a.metodo_medida,
                                foto=Path(str(a.ruta)).name, altura_camara_cm=hc, segundos=a.segundos)

    @classmethod
    def desde_csv(cls, ruta_csv) -> "Resultados":
        """Desde una tabla guardada (CSV) y su JSON de datos de la foto (mismo nombre)."""
        ruta_csv = Path(ruta_csv)
        meta = json.loads(ruta_csv.with_suffix(".json").read_text(encoding="utf-8"))
        t = pd.read_csv(ruta_csv)
        return cls._desde_tabla(t, meta["ancho"], meta["alto"], metodo_medida=meta["metodo_medida"],
                                foto=meta.get("foto", ruta_csv.stem),
                                altura_camara_cm=meta.get("altura_camara_cm"), segundos=meta.get("segundos"))


def _etapa_canonica(categoria) -> str:
    e = _sin_tildes(str(categoria)).lower().strip()
    return {"madura": "maduro", "sobremadura": "sobremaduro", "pintona": "pinton"}.get(e, e)


# ---------------------------------------------------------------------------
# Redacción (concordancia de género y número)
# ---------------------------------------------------------------------------
def _num(x: float, dec: int = 1) -> str:
    return f"{x:.{dec}f}".replace(".", ",")


def _cm(x: float) -> str:
    return f"{_num(x)} cm"


def _y(items: list) -> str:
    items = [i for i in items if i]
    if not items:
        return ""
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " y " + items[-1]


def _termino(c: Consulta, fruta: str, plural: bool) -> str:
    """Nombre de la fruta como lo dijo el usuario (plátano, guineo...) o el del sistema."""
    t = c.terminos.get(fruta) if c else None
    if not t:
        return NOMBRE[fruta][1 if plural else 0]
    if not plural:
        return t
    if t in PLURAL_TERMINO:
        return PLURAL_TERMINO[t]
    return t + ("es" if t.endswith(("n", "r", "l")) and not t.endswith("ón") else "s")


def _genero(c: Consulta | None, fruta: str | None) -> str:
    if fruta is None:
        return "f" if (c and c.generico == "frutas") else "m"
    t = c.terminos.get(fruta) if c else None
    return GENERO_TERMINO.get(t, GENERO[fruta])


def _sust(c: Consulta | None, fruta: str | None, n: int) -> str:
    if fruta is None:
        base = (c.generico if c and c.generico else "frutos")
        return base if n != 1 else base[:-1]
    return _termino(c, fruta, n != 1)


def _cuantos(c: Consulta | None, fruta: str | None, n: int, adjetivo: str = "") -> str:
    """'un tomate', 'una manzana madura', '3 frutos maduros' (n > 0)."""
    g = _genero(c, fruta)
    art = ("un" if g == "m" else "una") if n == 1 else str(n)
    return f"{art} {_sust(c, fruta, n)}" + (f" {adjetivo}" if adjetivo else "")


def _ninguno(c: Consulta | None, fruta: str | None, adjetivo: str = "") -> str:
    """'no hay tomates verdes'."""
    return f"no hay {_sust(c, fruta, 2)}" + (f" {adjetivo}" if adjetivo else "")


def _adj_etapa(etapa: str, genero: str, n: int) -> str:
    plural = n != 1
    if etapa == "verde":
        return "verdes" if plural else "verde"
    base = {"pinton": ("pintón", "pintona", "pintones", "pintonas"),
            "maduro": ("maduro", "madura", "maduros", "maduras"),
            "sobremaduro": ("sobremaduro", "sobremadura", "sobremaduros", "sobremaduras")}.get(etapa)
    if base is None:
        return etapa
    return base[(2 if plural else 0) + (1 if genero == "f" else 0)]


def _adj_tamano(tam: str, genero: str, n: int) -> str:
    base = {"Grande": ("grande", "grande", "grandes", "grandes"),
            "Pequeño": ("pequeño", "pequeña", "pequeños", "pequeñas"),
            "Mediano": ("mediano", "mediana", "medianos", "medianas")}[tam]
    return base[(2 if n != 1 else 0) + (1 if genero == "f" else 0)]


def _el(c: Consulta | None, fruta: str) -> str:
    return ("la " if _genero(c, fruta) == "f" else "el ") + _termino(c, fruta, False)


def _ref(c: Consulta | None, r) -> str:
    """'el mango (fruto 1)'."""
    return f"{_el(c, r.fruta)} (fruto {int(r.id)})"


def _ids(filas) -> str:
    ids = [int(i) for i in filas["id"]]
    return f"fruto {ids[0]}" if len(ids) == 1 else "frutos " + _y([str(i) for i in ids])


def _lugar(r) -> str:
    if pd.isna(r.x) or pd.isna(r.y):
        return "en la foto"
    v = "arriba" if r.y < 0.4 else "abajo" if r.y > 0.6 else "a media altura"
    h = "a la izquierda" if r.x < 0.4 else "a la derecha" if r.x > 0.6 else "al centro"
    if v == "a media altura" and h == "al centro":
        return "en el centro"
    return f"{v} {h}"


def _etapa_de(c: Consulta | None, r) -> str:
    return _adj_etapa(r.etapa, _genero(c, r.fruta), 1)


def _medida_principal(fruta: str) -> str:
    return "largo" if fruta in ("banano", "mango") else "diametro"


def _valor_medida(r, medida: str) -> float:
    m = _medida_principal(r.fruta) if medida == "principal" else medida
    return {"largo": r.largo_cm, "grosor": r.grosor_cm, "diametro": r.diametro_cm,
            "area": r.area_cm2}.get(m, np.nan)


def _nombre_medida(medida: str, fruta: str | None = None) -> str:
    m = _medida_principal(fruta) if (medida == "principal" and fruta) else medida
    return {"largo": "de largo", "grosor": "de grosor", "diametro": "de diámetro",
            "area": "de área", "principal": ""}.get(m, "")


def _medidas_texto(r, aviso: str = "") -> str:
    """Las medidas de un fruto, como en la tabla del resumen."""
    if pd.isna(r.largo_cm):
        return "sin medida"
    if r.fruta == "banano":
        txt = f"{_cm(r.largo_cm)} de largo (siguiendo su curva) y {_cm(r.grosor_cm)} de grosor"
    elif r.fruta == "mango":
        txt = f"{_cm(r.largo_cm)} de largo y {_cm(r.grosor_cm)} de grosor (diámetro equivalente {_cm(r.diametro_cm)})"
    else:
        txt = f"{_cm(r.diametro_cm)} de diámetro ({_num(r.largo_cm)} × {_cm(r.grosor_cm)})"
    if r.incompleto:
        txt += "; está cortado por el borde de la foto, así que la medida es parcial"
    return txt


# ---------------------------------------------------------------------------
# Respuestas
# ---------------------------------------------------------------------------
@dataclass
class Respuesta:
    texto: str
    consulta: Consulta
    filas: pd.DataFrame | None = None       # frutos usados para responder


def _etapas_resueltas(c: Consulta, frutas_presentes: list) -> list:
    """Etapas pedidas, incluidos los colores ("manzana roja" -> madura)."""
    etapas = list(c.etapas)
    if c.color:
        destino = c.frutas or frutas_presentes
        for f in destino:
            e = COLORES.get(c.color, {}).get(f)
            if e and e not in etapas:
                etapas.append(e)
    return etapas


def _filtrar(c: Consulta, R: Resultados, usar_etapa: bool = True, usar_umbral: bool = True) -> pd.DataFrame:
    f = R.frutos
    if c.ids:
        f = f[f["id"].isin(c.ids)]
    if c.frutas:
        f = f[f["fruta"].isin(c.frutas)]
    if c.ordinal and not c.ids:
        orden = f.sort_values("id")
        k = c.ordinal - 1 if c.ordinal > 0 else len(orden) - 1
        f = orden.iloc[[k]] if 0 <= k < len(orden) else orden.iloc[0:0]
    if usar_etapa:
        etapas = _etapas_resueltas(c, list(f["fruta"].unique()))
        if etapas:
            m = f["etapa"].isin(etapas)
            f = f[~m] if c.negar_etapa else f[m]
    if c.tamanos:
        f = f[f["tamano"].isin(c.tamanos)]
    if c.posicion and c.intencion != "posicion":
        f = f[_mascara_posicion(f, c.posicion)]
    if usar_umbral and c.umbral:
        f = f[_mascara_umbral(f, c.umbral)]
    return f


def _mascara_posicion(f: pd.DataFrame, pos: str) -> pd.Series:
    return {"izquierda": f["x"] < 0.4, "derecha": f["x"] > 0.6, "arriba": f["y"] < 0.4,
            "abajo": f["y"] > 0.6,
            "centro": f["x"].between(0.3, 0.7) & f["y"].between(0.3, 0.7)}[pos]


def _mascara_umbral(f: pd.DataFrame, umbral: tuple) -> pd.Series:
    criterio, op, v = umbral
    if criterio == "seguridad":
        valores = f["seguridad"]
    else:
        valores = pd.Series([_valor_medida(r, criterio) * (100 if criterio == "area" else 10)
                             for r in f.itertuples()], index=f.index, dtype=float)
        if criterio == "area":
            valores = valores / 100
    if op == "entre":
        return valores.between(*v)
    return {">": valores > v, "<": valores < v, ">=": valores >= v, "<=": valores <= v}[op]


def _texto_umbral(c: Consulta) -> str:
    criterio, op, v = c.umbral
    palabra = {">": "más de", "<": "menos de", ">=": "al menos", "<=": "como máximo"}.get(op, "entre")
    if criterio == "seguridad":
        if op == "entre":
            return f"con seguridad entre {_num(v[0] * 100, 0)} % y {_num(v[1] * 100, 0)} %"
        return f"con {palabra} {_num(v * 100, 0)} % de seguridad"
    med = "" if criterio == "principal" else " " + _nombre_medida(criterio)
    if op == "entre":
        return f"que miden entre {_cm(v[0] / 10)} y {_cm(v[1] / 10)}{med}"
    return f"que miden {palabra} {_cm(v / 10)}{med}"


def _aviso_medida(R: Resultados) -> str:
    if R.metodo_medida == "cédula":
        return ""
    if R.metodo_medida == "altura fija":
        return (" (medida aproximada: no se vio la cédula, se supuso el celular a "
                f"{_num(R.altura_camara_cm or 0, 0)} cm de la mesa)")
    return " (esta foto no tiene medidas en centímetros)"


def _desc_adjetivos(c: Consulta, fruta: str | None, n: int, etapas: list) -> str:
    """Adjetivos de la consulta para el sustantivo: 'maduros', 'verdes pequeños'..."""
    g = _genero(c, fruta)
    partes = []
    if etapas:
        adj = " o ".join(_adj_etapa(e, g, n) for e in etapas)
        partes.append(("que no están " if n != 1 else "que no está ") + adj if c.negar_etapa else adj)
    for t in c.tamanos:
        partes.append(_adj_tamano(t, g, n))
    return " ".join(partes)


def _lista_frutos(c: Consulta, filas: pd.DataFrame, con_etapa: bool = False, con_medida: str | None = None,
                  nombrar: bool = True, agrupar: bool = False) -> str:
    """'el mango (fruto 1), el tomate (fruto 3)...'. Con ``agrupar``, los de la misma fruta
    van juntos ('los 2 bananos (frutos 2 y 3)'); sin ``nombrar``, 'el fruto 4 y el fruto 5'."""
    if agrupar and not con_etapa and not con_medida:
        out = []
        for fruta, sub in filas.groupby("fruta", sort=False):
            if len(sub) == 1:
                out.append(f"{_el(c, fruta)} (fruto {int(sub['id'].iloc[0])})")
            else:
                art = "las" if _genero(c, fruta) == "f" else "los"
                out.append(f"{art} {len(sub)} {_termino(c, fruta, True)} ({_ids(sub)})")
        return _y(out)
    out = []
    for r in filas.itertuples():
        extra = []
        if con_etapa:
            extra.append(_etapa_de(c, r))
        if con_medida:
            val = _valor_medida(r, con_medida)
            if not pd.isna(val):
                extra.append(f"{_cm(val)} {_nombre_medida(con_medida, r.fruta)}".strip())
        if nombrar:
            out.append(f"{_el(c, r.fruta)} (fruto {int(r.id)}" + (", " + ", ".join(extra) if extra else "") + ")")
        else:
            out.append(f"el fruto {int(r.id)}" + (f" ({', '.join(extra)})" if extra else ""))
    return _y(out)


def _resp_conteo(c: Consulta, R: Resultados) -> str:
    total = R.frutos
    if c.pide_tipos and not c.etapas and not c.color:
        tipos = list(total["fruta"].value_counts().index)
        return (f"Hay {len(tipos)} {'frutas distintas' if len(tipos) != 1 else 'fruta'}: "
                f"{_y([NOMBRE[t][0] for t in tipos])}.")
    filas = _filtrar(c, R)
    etapas = _etapas_resueltas(c, list(total["fruta"].unique()))
    frutas = c.frutas or ([None] if (etapas or c.tamanos or c.umbral or c.ids or c.posicion) else [])
    if not frutas:                                              # "¿cuántas frutas hay?"
        n = len(total)
        if n == 0:
            return "No se reconoció ningún fruto en la foto."
        partes = [_cuantos(c, f, k) for f, k in total["fruta"].value_counts().items()]
        return f"En la foto hay {_cuantos(c, None, n)}: {_y(partes)}."
    frases = []
    for fruta in frutas:
        sub = filas if fruta is None else filas[filas["fruta"] == fruta]
        n = len(sub)
        adj = _desc_adjetivos(c, fruta, n if n else 2, etapas)
        if c.umbral:
            adj = (adj + " " + _texto_umbral(c)).strip()
        if n == 0:
            frase = _ninguno(c, fruta, adj)
            frase = frase[0].upper() + frase[1:]
            # Contexto útil: qué hay en cambio.
            base = total if fruta is None else total[total["fruta"] == fruta]
            if len(base) and etapas:
                otras = base["etapa"].value_counts()
                frase += "; hay " + _y([_cuantos(c, fruta, k, _adj_etapa(e, _genero(c, fruta), k))
                                         for e, k in otras.items()])
            elif fruta is not None and not len(base):
                frase = f"No hay {_sust(c, fruta, 2)} en la foto"
            frases.append(frase + ".")
            continue
        frase = f"Hay {_cuantos(c, fruta, n, adj)}"
        if fruta is None or c.umbral or c.posicion:
            frase += ": " + _lista_frutos(c, sub, con_medida=(c.umbral[0] if c.umbral and c.umbral[0] != "seguridad" else None))
        elif etapas or c.tamanos:
            base = total[total["fruta"] == fruta]
            frase += f" (de {_cuantos(c, fruta, len(base))})" if len(base) > n else ""
        frases.append(frase + ".")
    texto = " ".join(frases)
    if c.umbral_conteo:
        texto = _resp_umbral_conteo(c, R) + " " + texto
    # "¿cuántos están maduros?": avisar si además hay sobremaduros.
    if etapas == ["maduro"] and not c.negar_etapa:
        base = total if not c.frutas else total[total["fruta"].isin(c.frutas)]
        sobre = base[base["etapa"] == "sobremaduro"]
        if len(sobre) and "sobremadur" not in _sin_tildes(texto.lower()):
            texto += f" Además hay {_cuantos(c, c.frutas[0] if len(c.frutas) == 1 else None, len(sobre), _adj_etapa('sobremaduro', _genero(c, c.frutas[0] if len(c.frutas) == 1 else None), len(sobre)))}: {_lista_frutos(c, sobre)}."
    return texto


def _resp_umbral_conteo(c: Consulta, R: Resultados) -> str:
    op, k = c.umbral_conteo
    n = len(_filtrar(c, R))
    ok = {">": n > k, "<": n < k, ">=": n >= k, "<=": n <= k}.get(op, False)
    return "Sí." if ok else "No."


def _resp_presencia(c: Consulta, R: Resultados) -> str:
    if c.fuera and not c.frutas:
        return _resp_fuera(c)
    filas = _filtrar(c, R)
    etapas = _etapas_resueltas(c, list(R.frutos["fruta"].unique()))
    if c.umbral_conteo:
        op, k = c.umbral_conteo
        n = len(filas)
        ok = {">": n > k, "<": n < k, ">=": n >= k, "<=": n <= k}[op]
        fruta = c.frutas[0] if len(c.frutas) == 1 else None
        return f"{'Sí' if ok else 'No'}: hay {_cuantos(c, fruta, n) if n else 'ninguno'}."
    frutas = c.frutas or [None]
    partes, alguno = [], False
    for fruta in frutas:
        sub = filas if fruta is None else filas[filas["fruta"] == fruta]
        n = len(sub)
        adj = _desc_adjetivos(c, fruta, n if n else 2, etapas)
        if n:
            alguno = True
            det = _lista_frutos(c, sub) if (fruta is None or n <= 3) else _ids(sub)
            partes.append(f"hay {_cuantos(c, fruta, n, adj)}: {det}" if fruta is None
                          else f"hay {_cuantos(c, fruta, n, adj)} ({_ids(sub)})")
        else:
            partes.append(_ninguno(c, fruta, adj))
    texto = ("Sí, " if alguno else "No, ") + "; ".join(partes) + "."
    if not alguno and etapas:
        base = R.frutos if not c.frutas else R.frutos[R.frutos["fruta"].isin(c.frutas)]
        if len(base):
            cuenta = base["etapa"].value_counts()
            fr = c.frutas[0] if len(c.frutas) == 1 else None
            texto += " Hay " + _y([_cuantos(c, fr, k, _adj_etapa(e, _genero(c, fr), k)) for e, k in cuenta.items()]) + "."
    return texto


def _resp_listado(c: Consulta, R: Resultados) -> str:
    filas = _filtrar(c, R)
    etapas = _etapas_resueltas(c, list(R.frutos["fruta"].unique()))
    hay_filtro = bool(etapas or c.tamanos or c.umbral or c.ids or c.posicion)
    if not len(R.frutos):
        return "No se reconoció ningún fruto en la foto."
    if not hay_filtro and (c.pide_tipos or (not c.frutas and not _tiene(c.normal, ["lista", "listar", "enumera",
                                                                                     "cada", "uno por uno",
                                                                                     "con su", "todos los"]))):
        tipos = R.frutos["fruta"].value_counts()
        return (f"En la foto hay {_y([NOMBRE[t][0] for t in tipos.index])} "
                f"({_y([_cuantos(c, t, k) for t, k in tipos.items()])}; {_cuantos(c, None, len(R.frutos))} en total).")
    if not len(filas):
        fr = c.frutas[0] if len(c.frutas) == 1 else None
        return _ninguno(c, fr, _desc_adjetivos(c, fr, 2, etapas)).capitalize() + "."
    con_medida = c.umbral[0] if c.umbral and c.umbral[0] != "seguridad" else (c.medida if c.pide_tamano else None)
    detalle = []
    for r in filas.itertuples():
        partes = [_etapa_de(c, r)]
        if con_medida:
            v = _valor_medida(r, con_medida)
            if not pd.isna(v):
                partes.append(f"{_cm(v)} {_nombre_medida(con_medida, r.fruta)}".strip())
        detalle.append(f"fruto {int(r.id)}: {_termino(c, r.fruta, False)}, " + ", ".join(partes))
    if hay_filtro:
        fr = c.frutas[0] if len(c.frutas) == 1 else None
        n = len(filas)
        encabezado = f"{_cuantos(c, fr, n, _desc_adjetivos(c, fr, n, etapas))}"
        if c.umbral:
            encabezado += " " + _texto_umbral(c)
        # Si ya se filtró por etapa, no se repite; sí la etapa cuando el filtro es otro.
        items = _lista_frutos(c, filas, con_etapa=not etapas, con_medida=con_medida,
                              nombrar=fr is None or filas["fruta"].nunique() > 1)
        return encabezado[0].upper() + encabezado[1:] + ": " + items + "."
    return "; ".join(d[0].upper() + d[1:] for d in detalle) + "."


def _resp_medida(c: Consulta, R: Resultados) -> str:
    filas = _filtrar(c, R)
    if R.metodo_medida == "sin medida" or R.frutos["largo_cm"].isna().all():
        return "Esta foto no tiene medidas en centímetros (no se vio la cédula ni se indicó la altura del celular)."
    if not len(filas):
        fr = c.frutas[0] if len(c.frutas) == 1 else None
        return _ninguno(c, fr, _desc_adjetivos(c, fr, 2, _etapas_resueltas(c, []))).capitalize() + "."
    aviso = _aviso_medida(R)
    medida = c.medida
    if c.agregado in ("promedio", "total") and len(filas) >= 1:
        fruta = filas["fruta"].iloc[0] if filas["fruta"].nunique() == 1 else None
        med = medida or ("principal" if fruta else "diametro")
        valores = np.array([_valor_medida(r, med) for r in filas.itertuples()], float)
        nombre = _nombre_medida(med, fruta)
        quien = (f"los {_sust(c, fruta, 2)}" if _genero(c, fruta) == "m" else f"las {_sust(c, fruta, 2)}") \
            if fruta else ("las frutas" if c.generico == "frutas" else "los frutos")
        if c.agregado == "total":
            return f"Sumados, {quien} miden {_cm(np.nansum(valores))} {nombre} ({len(valores)} en total){aviso}."
        if len(valores) == 1:
            return f"Solo hay {_cuantos(c, fruta, 1)}: mide {_cm(valores[0])} {nombre}{aviso}."
        return (f"{quien[0].upper() + quien[1:]} miden en promedio {_cm(np.nanmean(valores))} {nombre} "
                f"(de {_num(np.nanmin(valores))} a {_cm(np.nanmax(valores))}; {_cuantos(c, fruta, len(valores))}){aviso}.")
    if len(filas) == 1:
        r = next(filas.itertuples())
        if medida:
            return f"{(_el(c, r.fruta) + ' (fruto ' + str(int(r.id)) + ')').capitalize()} mide {_cm(_valor_medida(r, medida))} {_nombre_medida(medida)}{aviso}."
        return f"{(_el(c, r.fruta) + ' (fruto ' + str(int(r.id)) + ')').capitalize()} mide {_medidas_texto(r)}{aviso}."
    lineas = []
    for r in filas.itertuples():
        if medida:
            lineas.append(f"fruto {int(r.id)} ({_termino(c, r.fruta, False)}): {_cm(_valor_medida(r, medida))} {_nombre_medida(medida)}")
        else:
            lineas.append(f"fruto {int(r.id)} ({_termino(c, r.fruta, False)}): {_medidas_texto(r)}")
    return "Medidas" + aviso + ": " + "; ".join(lineas) + "."


def _resp_extremo(c: Consulta, R: Resultados) -> str:
    criterio, sentido = c.superlativo
    filas = _filtrar(c, R, usar_etapa=criterio != "madurez")
    if not len(filas):
        fr = c.frutas[0] if len(c.frutas) == 1 else None
        return _ninguno(c, fr).capitalize() + " para comparar."
    if criterio == "madurez":
        valores = filas["etapa"].map(ORDEN_ETAPA).astype(float)
    elif criterio == "seguridad":
        valores = filas["seguridad"].astype(float)
    elif criterio == "tamano":
        medida = c.medida or ("area" if filas["area_cm2"].notna().any() else "diametro")
        valores = pd.Series([_valor_medida(r, medida) for r in filas.itertuples()], index=filas.index)
    else:
        valores = filas[f"{criterio}_cm"].astype(float)
    if valores.isna().all():
        return "No hay medidas para comparar en esta foto."
    objetivo = valores.max() if sentido == "max" else valores.min()
    ganadores = filas[np.isclose(valores, objetivo)]
    fr = c.frutas[0] if len(c.frutas) == 1 else None
    g = _genero(c, fr)
    sust = _sust(c, fr, 1) if (fr or c.generico) else ("fruto" if not c.generico else c.generico[:-1])
    adjetivo = {("tamano", "max"): "más grande", ("tamano", "min"): "más pequeño",
                ("largo", "max"): "más largo", ("largo", "min"): "más corto",
                ("grosor", "max"): "más grueso", ("grosor", "min"): "más delgado",
                ("madurez", "max"): "más maduro", ("madurez", "min"): "más verde",
                ("seguridad", "max"): "más seguro", ("seguridad", "min"): "menos seguro"}[(criterio, sentido)]
    if g == "f":
        adjetivo = adjetivo.replace("pequeño", "pequeña").replace("largo", "larga").replace("corto", "corta") \
            .replace("grueso", "gruesa").replace("delgado", "delgada").replace("maduro", "madura") \
            .replace("seguro", "segura")
    art = "La" if g == "f" else "El"
    def _dato(r):
        if criterio == "madurez":
            return f"está {_etapa_de(c, r)}"
        if criterio == "seguridad":
            return f"{_num(r.seguridad * 100, 0)} % de seguridad"
        if criterio == "tamano":
            if c.medida:
                return f"{_cm(_valor_medida(r, c.medida))} {_nombre_medida(c.medida)}"
            return _medidas_texto(r)
        return f"{_cm(getattr(r, criterio + '_cm'))} {_nombre_medida(criterio)}"
    extra = ""
    if c.pide_ubicacion:
        extra = "; está " + _y([_lugar(r) for r in ganadores.itertuples()])
    aviso = _aviso_medida(R) if criterio in ("tamano", "largo", "grosor") else ""
    if len(ganadores) == 1:
        r = next(ganadores.itertuples())
        quien = _ref(c, r) if fr is None else f"el fruto {int(r.id)}"
        return f"{art} {sust} {adjetivo} es {quien}: {_dato(r)}{extra}{aviso}."
    nombres = _y([_ref(c, r) for r in ganadores.itertuples()])
    return f"Empatan {nombres}: {_dato(next(ganadores.itertuples()))}{extra}{aviso}."


def _resp_madurez(c: Consulta, R: Resultados) -> str:
    filas = _filtrar(c, R)
    if not len(filas):
        fr = c.frutas[0] if len(c.frutas) == 1 else None
        return _ninguno(c, fr).capitalize() + "."
    if len(filas) == 1:
        r = next(filas.itertuples())
        return f"{_ref(c, r)[0].upper() + _ref(c, r)[1:]} está {_etapa_de(c, r)}."
    lineas = []
    for fruta, sub in filas.groupby("fruta", sort=False):
        cuenta = sub["etapa"].value_counts()
        g = _genero(c, fruta)
        partes = []
        for e, k in sorted(cuenta.items(), key=lambda t: -t[1]):
            ids = sub[sub["etapa"] == e]
            partes.append(f"{k if k > 1 else ('una' if g == 'f' else 'un')} {_adj_etapa(e, g, k)} ({_ids(ids)})")
        nombre = _sust(c, fruta, 2)
        lineas.append(f"{nombre[0].upper() + nombre[1:]}: {_y(partes)}")
    return ". ".join(lineas) + "."


def _resp_verificar(c: Consulta, R: Resultados) -> str:
    base = _filtrar(c, R, usar_etapa=False)
    etapas = _etapas_resueltas(c, list(base["fruta"].unique()))
    if not len(base):
        fr = c.frutas[0] if len(c.frutas) == 1 else None
        return _ninguno(c, fr).capitalize() + " en la foto."
    cumple = base["etapa"].isin(etapas)
    if c.negar_etapa:
        cumple = ~cumple
    fr = c.frutas[0] if len(c.frutas) == 1 else None
    g = _genero(c, fr)
    pedido = " o ".join(_adj_etapa(e, g, 1) for e in etapas)
    if len(base) == 1:
        r = next(base.itertuples())
        if cumple.all():
            return f"Sí, {_ref(c, r)} está {_etapa_de(c, r)}."
        return f"No, {_ref(c, r)} no está {pedido}: está {_etapa_de(c, r)}."
    n, k = len(base), int(cumple.sum())
    todos_nombre = (f"las {n} {_sust(c, fr, n)}" if g == "f" else f"los {n} {_sust(c, fr, n)}")
    if k == n:
        return f"Sí, {todos_nombre} están {_adj_etapa(etapas[0], g, n) if len(etapas) == 1 else pedido}."
    if k == 0:
        cuenta = base["etapa"].value_counts()
        return f"No: {todos_nombre} están " + _y([f"{m} {_adj_etapa(e, g, m)}" if len(cuenta) > 1 else _adj_etapa(e, g, m)
                                                  for e, m in cuenta.items()]) + "."
    si, no = base[cumple], base[~cumple]
    if k == 1 and n == 2 and not c.todos:
        r_si, r_no = next(si.itertuples()), next(no.itertuples())
        return (f"Una sí y otra no: {_ref(c, r_si)} está {_etapa_de(c, r_si)} y "
                f"{_ref(c, r_no)} está {_etapa_de(c, r_no)}.")
    resto = _y([f"{_cuantos(c, fr, m, _adj_etapa(e, g, m))} ({_ids(no[no['etapa'] == e])})"
                for e, m in no["etapa"].value_counts().items()])
    return f"No todos: {k} de {n} están {_adj_etapa(etapas[0], g, k) if len(etapas) == 1 else pedido}; hay {resto}."


def _resp_porcentaje(c: Consulta, R: Resultados) -> str:
    etapas = _etapas_resueltas(c, list(R.frutos["fruta"].unique()))
    total = R.frutos
    if not len(total):
        return "No se reconoció ningún fruto en la foto."
    if etapas or c.tamanos or c.umbral:
        base = total[total["fruta"].isin(c.frutas)] if c.frutas else total
        sel = _filtrar(c, R)
        fr = c.frutas[0] if len(c.frutas) == 1 else None
        g = _genero(c, fr)
        quien = (f"de las {_sust(c, fr, 2)}" if g == "f" else f"de los {_sust(c, fr, 2)}")
        verbo = "está" if len(sel) == 1 else "están"
        desc = _desc_adjetivos(c, fr, len(sel) if len(sel) else 2, etapas)
        if not len(base):
            return _ninguno(c, fr).capitalize() + " en la foto."
        pct = 100 * len(sel) / len(base)
        return f"El {_num(pct, 0)} % {quien} {verbo} {desc} ({len(sel)} de {len(base)})."
    if c.frutas:
        sel = total[total["fruta"].isin(c.frutas)]
        pct = 100 * len(sel) / len(total)
        nombres = _y([_sust(c, f, 2) for f in c.frutas])
        quien = "de las frutas" if c.generico == "frutas" else "de los frutos"
        return f"El {_num(pct, 0)} % {quien} son {nombres} ({len(sel)} de {len(total)})."
    partes = [f"{_sust(c, f, 2)} {_num(100 * k / len(total), 0)} %" for f, k in total["fruta"].value_counts().items()]
    return "De los frutos de la foto: " + _y(partes) + "."


def _resp_comparacion(c: Consulta, R: Resultados) -> str:
    cuenta = R.frutos["fruta"].value_counts()
    if not len(cuenta):
        return "No se reconoció ningún fruto en la foto."
    t = c.normal
    if len(c.frutas) >= 2:
        a, b = c.frutas[0], c.frutas[1]
        na, nb = int(cuenta.get(a, 0)), int(cuenta.get(b, 0))
        def cnt(f, n):
            return _cuantos(c, f, n) if n else _ninguno(c, f)
        if na == nb:
            return (f"Hay tantos {_sust(c, a, 2)} como {_sust(c, b, 2)}: "
                    f"{('uno' if GENERO[a] == 'm' else 'una') if na == 1 else na} de cada {('uno' if GENERO[a] == GENERO[b] == 'm' else 'una' if GENERO[a] == GENERO[b] == 'f' else 'uno')}.")
        pide_menos = re.search(r"\bmenos\b", t) is not None
        mayor, menor = (a, b) if na > nb else (b, a)
        verdad = (na < nb) if pide_menos else (na > nb)
        return f"{'Sí' if verdad else 'No'}: hay {cnt(a, na)} y {cnt(b, nb)} (hay más {_sust(c, mayor, 2)})."
    pide_menos = re.search(r"\bmenos\b", t) is not None
    objetivo = cuenta.min() if pide_menos else cuenta.max()
    frutas = [f for f, k in cuenta.items() if k == objetivo]
    total = len(R.frutos)
    if len(frutas) == 1:
        f = frutas[0]
        art = "la" if GENERO[f] == "f" else "el"
        return (f"La fruta que {'menos' if pide_menos else 'más'} hay es {art} {NOMBRE[f][0]}: "
                f"{_cuantos(None, f, int(objetivo))} de {total} frutos.")
    return (f"Empatan {_y([NOMBRE[f][0] for f in frutas])}, con {int(objetivo)} de cada una "
            f"(de {total} frutos)." if objetivo > 1 else
            f"Las que {'menos' if pide_menos else 'más'} hay son {_y([NOMBRE[f][0] for f in frutas])}: una de cada una (de {total} frutos).")


def _resp_prioridad(c: Consulta, R: Resultados) -> str:
    filas = _filtrar(c, R, usar_etapa=False)
    if not len(filas):
        return "No hay frutos para ordenar."
    t = c.normal
    sobre = filas[filas["etapa"] == "sobremaduro"]
    maduros = filas[filas["etapa"] == "maduro"]
    esperan = filas[filas["etapa"].isin(["verde", "pinton"])]
    guardar = _tiene(t, ["guardar", "guardarse", "almacenar", "durar", "duran", "aguantan", "aguanta",
                         "pueden esperar", "puede esperar", "mas tiempo", "despues"])
    if guardar:
        if not len(esperan):
            return ("Ninguno está verde ni pintón: todos están maduros o pasados, conviene consumirlos pronto"
                    + (f" (primero {_lista_frutos(c, sobre)})" if len(sobre) else "") + ".")
        return (f"Se pueden guardar más tiempo los que todavía no han madurado: "
                f"{_lista_frutos(c, esperan, con_etapa=True)}.")
    partes = []
    if len(sobre):
        partes.append(f"Consumir primero {_lista_frutos(c, sobre, agrupar=True)}: "
                      f"{'está sobremaduro' if len(sobre) == 1 else 'están sobremaduros'}")
    if len(maduros):
        partes.append(("Después, los maduros: " if len(sobre) else "Primero, los maduros: ")
                      + _lista_frutos(c, maduros, agrupar=True))
    if len(esperan):
        partes.append("Pueden esperar: " + _lista_frutos(c, esperan, con_etapa=True))
    return ". ".join(partes) + "."


def _resp_posicion(c: Consulta, R: Resultados) -> str:
    if c.superlativo and c.superlativo[0] in ("x", "y"):
        filas = _filtrar(c, R)
        if not len(filas):
            return "No hay frutos."
        criterio, sentido = c.superlativo
        valores = filas[criterio]
        objetivo = valores.max() if sentido == "max" else valores.min()
        r = filas.loc[valores.idxmax() if sentido == "max" else valores.idxmin()]
        donde = {("x", "max"): "más a la derecha", ("x", "min"): "más a la izquierda",
                 ("y", "min"): "más arriba", ("y", "max"): "más abajo"}[(criterio, sentido)]
        return f"El que está {donde} es {_ref(c, r)}, {_etapa_de(c, r)}."
    if c.posicion and not c.pide_ubicacion:
        base = _filtrar(c, R)
        filas = base[_mascara_posicion(base, c.posicion)]
        lugar = {"izquierda": "a la izquierda", "derecha": "a la derecha", "arriba": "arriba",
                 "abajo": "abajo", "centro": "en el centro"}[c.posicion]
        if not len(filas):
            return f"No hay frutos {lugar}."
        return f"{lugar[0].upper() + lugar[1:]} está{'n' if len(filas) > 1 else ''} " + \
            _lista_frutos(c, filas, con_etapa=True) + "."
    filas = _filtrar(c, R)
    if not len(filas):
        fr = c.frutas[0] if len(c.frutas) == 1 else None
        return _ninguno(c, fr).capitalize() + " en la foto."
    texto = "; ".join(f"{_ref(c, r)} está {_lugar(r)}" for r in filas.itertuples()) + "."
    return texto[0].upper() + texto[1:]


def _resp_confianza(c: Consulta, R: Resultados) -> str:
    if c.superlativo and c.superlativo[0] == "seguridad":
        return _resp_extremo(c, R)
    filas = _filtrar(c, R)
    if not len(filas):
        return "No hay frutos."
    if filas["seguridad"].isna().all():
        return "En esta foto la fruta se indicó a mano, así que no hay seguridad del reconocimiento."
    if len(filas) == 1:
        r = next(filas.itertuples())
        return (f"El reconocimiento del fruto {int(r.id)} como {_termino(c, r.fruta, False)} tiene una "
                f"seguridad del {_num(r.seguridad * 100, 0)} % (probabilidad que da el reconocedor).")
    lineas = [f"fruto {int(r.id)} ({_termino(c, r.fruta, False)}) {_num(r.seguridad * 100, 0)} %" for r in filas.itertuples()]
    peor = filas.loc[filas["seguridad"].idxmin()]
    return ("Seguridad del reconocimiento (probabilidad que da el reconocedor): " + "; ".join(lineas)
            + f". La más baja es la del fruto {int(peor.id)} ({_num(peor.seguridad * 100, 0)} %).")


def _resp_medicion(c: Consulta, R: Resultados) -> str:
    if R.metodo_medida == "cédula":
        alt = f"; el celular estaba a unos {_num(R.altura_camara_cm, 0)} cm de la mesa" if R.altura_camara_cm else ""
        return ("Se midió con la cédula como referencia: mide 8,56 × 5,40 cm (tarjeta ID-1), así que da la escala "
                f"exacta de la mesa y corrige la inclinación del celular{alt}. Además se corrige que el contorno del "
                "fruto está más cerca del lente que la cédula, y el largo del plátano se mide siguiendo su curva.")
    if R.metodo_medida == "altura fija":
        return ("No se vio la cédula, así que las medidas son aproximadas: se supuso el celular a "
                f"{_num(R.altura_camara_cm or 0, 0)} cm de la mesa. Para medir bien, ponga la cédula (o cualquier "
                "tarjeta de 8,56 × 5,40 cm) junto a los frutos.")
    return "Esta foto no tiene medidas en centímetros."


def _resp_incompletos(c: Consulta, R: Resultados) -> str:
    filas = _filtrar(c, R)
    cortados = filas[filas["incompleto"]]
    if not len(cortados):
        return "Ningún fruto está cortado por el borde de la foto: todos se ven completos."
    verbo = "está" if len(cortados) == 1 else "están"
    return (f"{_lista_frutos(c, cortados)[0].upper() + _lista_frutos(c, cortados)[1:]} {verbo} cortado"
            f"{'s' if len(cortados) > 1 else ''} por el borde de la foto: se ve solo una parte, así que su medida es parcial.")


def _resp_detalle(c: Consulta, R: Resultados) -> str:
    filas = _filtrar(c, R, usar_etapa=False)
    if not len(filas):
        ids = c.ids or ([c.ordinal] if c.ordinal else [])
        return (f"No hay un fruto {ids[0]} en esta foto: hay {len(R.frutos)} frutos (del 1 al {len(R.frutos)})."
                if ids else "No encontré ese fruto.")
    out = []
    for r in filas.itertuples():
        partes = [f"{_termino(c, r.fruta, False)} {_etapa_de(c, r)}"]
        if not pd.isna(r.largo_cm):
            partes.append(_medidas_texto(r) + _aviso_medida(R))
        if isinstance(r.tamano, str) and r.tamano:
            partes.append(f"tamaño {r.tamano.lower()} frente a los demás")
        if not pd.isna(r.seguridad):
            partes.append(f"seguridad {_num(r.seguridad * 100, 0)} %")
        partes.append(f"está {_lugar(r)}")
        out.append(f"Fruto {int(r.id)}: " + "; ".join(partes) + ".")
    return " ".join(out)


def _resp_resumen(c: Consulta, R: Resultados) -> str:
    f = R.frutos
    if not len(f):
        return f"En {R.foto} no se reconoció ningún fruto."
    partes = []
    for fruta, sub in f.groupby("fruta", sort=False):
        n = len(sub)
        g = GENERO[fruta]
        etapas = sub["etapa"].value_counts()
        if len(etapas) == 1:
            partes.append(_cuantos(None, fruta, n, _adj_etapa(etapas.index[0], g, n)))
        else:
            det = _y([f"{k if k > 1 else ('una' if g == 'f' else 'uno')} {_adj_etapa(e, g, k)}" for e, k in etapas.items()])
            partes.append(f"{_cuantos(None, fruta, n)} ({det})")
    texto = f"En la foto hay {len(f)} {'frutos' if len(f) != 1 else 'fruto'}: {_y(partes)}."
    if R.metodo_medida == "cédula":
        texto += " Las medidas se tomaron con la cédula de referencia"
        if R.altura_camara_cm:
            texto += f" (celular a unos {_num(R.altura_camara_cm, 0)} cm)"
        texto += "."
    elif R.metodo_medida == "altura fija":
        texto += " No se vio la cédula: las medidas son aproximadas."
    medibles = f[f["largo_cm"].notna()]
    if len(medibles):
        mayor = medibles.loc[medibles["area_cm2"].idxmax()] if medibles["area_cm2"].notna().any() \
            else medibles.loc[medibles["diametro_cm"].idxmax()]
        texto += f" El más grande es {_ref(None, mayor)}."
    cortados = f[f["incompleto"]]
    if len(cortados):
        texto += f" {_lista_frutos(None, cortados)[0].upper() + _lista_frutos(None, cortados)[1:]} " \
                 f"{'está cortado' if len(cortados) == 1 else 'están cortados'} por el borde."
    return texto


def _resp_fuera(c: Consulta) -> str:
    nombres = _y([FUERA_DE_ALCANCE.get(f, f + "s") for f in dict.fromkeys(c.fuera)])
    return ("El sistema reconoce tomate, banano (plátano), mango y manzana; no reconoce "
            f"{nombres}. Si en la foto hay otras frutas, el sistema las descarta o las puede confundir.")


AYUDA = ("Puede preguntar, por ejemplo: «¿cuántas manzanas hay?», «¿cuántos frutos están maduros?», "
         "«¿qué frutas hay?», «¿cuánto mide el plátano?», «¿cuál es el mango más grande?», "
         "«tamaño promedio de los tomates», «¿hay alguno sobremaduro?», «¿el tomate está maduro?», "
         "«¿qué porcentaje está maduro?», «¿hay más manzanas que tomates?», «¿cuál debo comer primero?», "
         "«¿dónde está la manzana verde?», «háblame del fruto 3», «¿qué tan seguro estás?», "
         "«¿cómo mediste?» o «resume la foto».")


def responder(pregunta: str | Consulta, R: Resultados) -> Respuesta:
    """Responde UNA pregunta (puede traer varias partes unidas por "y")."""
    c = pregunta if isinstance(pregunta, Consulta) else interpretar(pregunta)
    return Respuesta(_responder_consulta(c, R), c)


def _responder_consulta(c: Consulta, R: Resultados) -> str:
    i = c.intencion
    if i == "ayuda":
        return AYUDA
    if i == "saludo":
        t = c.normal
        if _tiene(t, ["gracias", "perfecto", "genial", "excelente"]):
            return "Con gusto. Si quiere, pregunte algo más sobre la foto."
        if _tiene(t, ["chao", "adios", "hasta luego"]):
            return "Hasta luego."
        return "¡Hola! Pregunte lo que quiera sobre los frutos de la foto (escriba «ayuda» para ver ejemplos)."
    if i == "fuera_alcance":
        return _resp_fuera(c)
    if i == "peso":
        return ("El sistema no pesa los frutos: mide su tamaño (largo, grosor y diámetro en cm) con la cédula "
                "de referencia, pero no su peso.")
    if i == "tiempo":
        return (f"El análisis de la foto tardó {_num(R.segundos, 1)} segundos." if R.segundos
                else "No se registró el tiempo de este análisis.")
    if i == "no_entendido":
        return ("No entendí la pregunta. Puedo responder sobre los frutos de esta foto: cuántos hay, qué "
                "frutas, su madurez, sus medidas, dónde están y qué tan seguro es el reconocimiento. "
                + AYUDA)
    respuesta = {"conteo": _resp_conteo, "presencia": _resp_presencia, "listado": _resp_listado,
                 "medida": _resp_medida, "extremo": _resp_extremo, "madurez": _resp_madurez,
                 "verificar": _resp_verificar, "porcentaje": _resp_porcentaje, "comparacion": _resp_comparacion,
                 "prioridad": _resp_prioridad, "posicion": _resp_posicion, "confianza": _resp_confianza,
                 "medicion": _resp_medicion, "incompletos": _resp_incompletos, "detalle": _resp_detalle,
                 "resumen": _resp_resumen}[i](c, R)
    if c.fuera and c.frutas:
        respuesta += " " + _resp_fuera(c)
    return respuesta


# ---------------------------------------------------------------------------
# Conversación (recuerda de qué se venía hablando)
# ---------------------------------------------------------------------------
_PARTES = re.compile(r"\s*(?:\?|;|\by\s+(?=(?:cuant\w*|cual\w*|que|como|donde|hay|esta|estan|mide\w*|"
                     r"tamano|madurez|el|la|los|las|sus|su)\b))\s*")


class Conversacion:
    """Preguntas seguidas sobre la misma foto. Recuerda las frutas o frutos de la pregunta
    anterior para entender "¿y cuánto miden?", "¿y las manzanas?", "¿dónde está?"."""

    def __init__(self, resultados: Resultados):
        self.R = resultados
        self.anterior: Consulta | None = None
        self.historial: list = []

    def preguntar(self, pregunta: str) -> str:
        partes = [p for p in _dividir(pregunta) if p.strip()]
        if not partes:
            partes = [pregunta]
        textos = []
        for k, parte in enumerate(partes):
            c = interpretar(parte)
            c = self._con_contexto(c, continuacion=k > 0)
            try:
                texto = _responder_consulta(c, self.R)
            except Exception:                       # red de seguridad: nunca un error en pantalla
                texto = ("No pude responder esa pregunta con los datos de la foto. Intente decirla de otra "
                         "forma o escriba «ayuda» para ver ejemplos.")
            textos.append(texto)
            if c.intencion not in ("ayuda", "saludo", "no_entendido", "fuera_alcance", "tiempo", "peso"):
                # Después de "¿cuál es el más grande?", "¿dónde está?" se refiere al ganador.
                if c.intencion == "extremo":
                    ganadores = _ganadores(c, self.R)
                    if ganadores is not None and len(ganadores):
                        c.ids = [int(i) for i in ganadores["id"]]
                self.anterior = c
        respuesta = " ".join(textos)
        self.historial.append((pregunta, respuesta))
        return respuesta

    def _con_contexto(self, c: Consulta, continuacion: bool = False) -> Consulta:
        a = self.anterior
        if a is None:
            return c
        if continuacion and not (c.frutas or c.ids or c.generico or c.ordinal):
            # "¿cuántos plátanos están maduros y cuántos verdes?": la 2.ª parte habla de plátanos.
            c.frutas, c.terminos, c.generico = list(a.frutas), dict(a.terminos), a.generico
            if not (c.etapas or c.color or c.tamanos or c.umbral):
                c.ids = list(a.ids)
                c.etapas, c.negar_etapa, c.color = list(a.etapas), a.negar_etapa, a.color
            return c
        sin_objeto = not (c.frutas or c.ids or c.etapas or c.generico or c.color or c.ordinal)
        # Heredan el tema: las preguntas que empiezan con "y..." y las que necesitan un
        # sujeto ("¿dónde está?", "¿cuánto miden?"); las generales ("¿cuál debo comer
        # primero?", "¿qué tan seguro estás?") hablan de toda la foto.
        necesita_sujeto = c.intencion in ("posicion", "medida", "madurez", "verificar", "detalle", "extremo",
                                          "no_entendido")
        seguimiento = c.normal.startswith(("y ", "e ", "tambien", "ahora", "entonces")) or \
            (necesita_sujeto and len(c.normal.split()) <= 5)
        if sin_objeto and c.intencion not in ("ayuda", "saludo", "fuera_alcance", "peso", "tiempo",
                                              "medicion", "resumen") and seguimiento:
            # "¿y cuánto miden?", "¿dónde está?": se habla de lo mismo que antes.
            c.frutas, c.terminos, c.ids = list(a.frutas), dict(a.terminos), list(a.ids)
            c.etapas, c.negar_etapa, c.color = list(a.etapas), a.negar_etapa, a.color
            c.generico = c.generico or a.generico
            if c.intencion == "no_entendido":
                c.intencion = a.intencion
        elif c.intencion in ("no_entendido", "listado") and c.normal.startswith(("y ", "e ")) \
                and (c.frutas or c.etapas or c.ids):
            # "¿y las manzanas?": la misma pregunta de antes con otra fruta.
            c.intencion = a.intencion
            c.superlativo = c.superlativo or a.superlativo
            c.medida = c.medida or a.medida
            c.agregado = c.agregado or a.agregado
            c.pide_tamano = c.pide_tamano or a.pide_tamano
            if not c.etapas and a.intencion in ("conteo", "presencia", "porcentaje", "verificar"):
                c.etapas, c.negar_etapa = list(a.etapas), a.negar_etapa
        return c


def _dividir(pregunta: str) -> list:
    """Parte "¿cuántos mangos hay y cuánto miden?" en dos preguntas."""
    t = _sin_tildes(pregunta.lower())
    t = re.sub(r"[¿¡!]", " ", t)
    piezas = [p for p in _PARTES.split(t) if p and p.strip()]
    # Solo se parte si cada pieza tiene su propia palabra de pregunta; si no, va entera.
    if len(piezas) > 1 and all(re.search(r"\b(cuant|cual|que|como|donde|hay|esta|estan|mide|miden|tamano|"
                                         r"madurez|resum|describ|dime|lista)", p) for p in piezas):
        return piezas
    return [pregunta]


def _ganadores(c: Consulta, R: Resultados) -> pd.DataFrame | None:
    """Los frutos que cumplen el superlativo de la consulta (el más grande, el más maduro...)."""
    if not c.superlativo:
        return None
    criterio, sentido = c.superlativo
    filas = _filtrar(c, R, usar_etapa=criterio != "madurez")
    if not len(filas):
        return filas
    if criterio == "madurez":
        valores = filas["etapa"].map(ORDEN_ETAPA).astype(float)
    elif criterio == "seguridad":
        valores = filas["seguridad"].astype(float)
    elif criterio in ("x", "y"):
        valores = filas[criterio].astype(float)
    elif criterio == "tamano":
        medida = c.medida or ("area" if filas["area_cm2"].notna().any() else "diametro")
        valores = pd.Series([_valor_medida(r, medida) for r in filas.itertuples()], index=filas.index, dtype=float)
    else:
        valores = filas[f"{criterio}_cm"].astype(float)
    if valores.isna().all():
        return filas.iloc[0:0]
    objetivo = valores.max() if sentido == "max" else valores.min()
    return filas[np.isclose(valores, objetivo)]


def preguntar(pregunta: str, resultados: Resultados) -> str:
    """Atajo: responde una pregunta suelta (sin memoria de preguntas anteriores)."""
    return Conversacion(resultados).preguntar(pregunta)


PALABRAS_SALIR = {"salir", "fin", "terminar", "termine", "exit", "quit", "chao", "adios", "hasta luego",
                  "listo", "ya", "nada mas", "eso es todo"}


def conversar_en_terminal(resultados: Resultados, entrada=input, salida=print) -> int:
    """Sesión de preguntas en la terminal hasta escribir «salir». Devuelve cuántas se respondieron."""
    salida("\nPregunte en español sobre los frutos de esta foto "
           "(«ayuda» = ejemplos, «salir» = terminar).")
    conv = Conversacion(resultados)
    n = 0
    while True:
        try:
            pregunta = entrada("\nPregunta: ")
        except (EOFError, KeyboardInterrupt):
            salida("")
            break
        if normalizar(pregunta) in PALABRAS_SALIR:
            salida("Hasta luego.")
            break
        if not pregunta.strip():
            continue
        salida("Respuesta: " + conv.preguntar(pregunta))
        n += 1
    return n
