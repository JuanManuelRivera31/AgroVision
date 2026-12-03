# AgroVisión — Trabajo realizado del 1 al 2 de diciembre de 2026 (insumo para el informe)

Este documento resume **qué se hizo, cómo se hizo, cómo se midió y qué falta** en la última etapa del proyecto, para
redactar el informe. Todas las cifras fueron medidas con las herramientas del repositorio (se indica cuál) y se
pueden reproducir. El detalle técnico completo está en `README.md` (sección 4, *Método*) y la bitácora en
`PROGRESO.md`.

**En una frase:** se atendieron las correcciones del profesor (el sistema tomaba muebles como frutas, no medía con
una referencia y fallaba con frutas mezcladas), se entrenó con fotos propias hasta reconocer **60 de 66 frutos
(91 %) en fotos reales de frutas mezcladas que el modelo nunca vio** (antes 45/66), y se agregó la parte de
**lenguaje natural: preguntas en español sobre los resultados de la foto, escritas o por voz**, sin internet.

---

## 1. Punto de partida: lo que pidió el profesor y cómo quedó

| Corrección pedida | Solución | Resultado |
|---|---|---|
| «Al tomar la foto en mesas o sillas toma objetos como frutas» | Reconocedor **por objeto**: cada región candidata pasa por una SVM que decide tomate / banano / mango / manzana / **no_fruta** (mesa, silla, caja, tela, cables) | 0 objetos de la mesa aceptados en las 13 fotos con cédula; 6 objetos de más en 66 frutos en la prueba exigente |
| «Medir tomando una cédula al lado como referencia» | La cédula (tarjeta ID-1, 85,60 × 53,98 mm) se detecta sola y una homografía lleva la mesa a milímetros | Cédula hallada en 43/43 fotos que la tienen y en 0/75 que no; los mismos 5 tomates en 7 fotos dan el mismo diámetro ±1,5 % |
| «Al mezclar las frutas no las toma todas y confunde algunas» | Antes se elegía UNA fruta para toda la foto; ahora cada objeto se reconoce por separado y su madurez se clasifica con las reglas de SU fruta | 60/66 frutos bien en 13 fotos mezcladas no vistas (antes 45/66) |
| Entrenar con fotos propias y llenar los vacíos de manzana y mango | Fotos propias de manzanas (verdes y rojas), mangos y frutas mezcladas, anotadas caja por caja; aumento de datos y escenas sintéticas | Manzana: F1 0,84 en la prueba exigente (era la fruta débil) |

Después se hizo la parte de **lenguaje natural** (consultas en español) y, a pedido del equipo, se volvió **por
voz**, como otros proyectos de la clase.

---

## 2. Visión computacional (OpenCV clásico + SVM)

La parte de visión sigue siendo **clásica** (OpenCV + scikit-learn, sin redes neuronales).

### 2.1 Reconocimiento por objeto (`agrovision/reconocimiento.py`)

1. **Candidatos:** la foto se segmenta con el perfil de color de cada fruta (HSV, `inRange`, morfología, contornos,
   watershed) y con un **detector genérico** que estima los colores del fondo con k-medias en el borde de la foto y
   toma lo que se aparta de ellos (espacio L\*a\*b\*).
2. **Descripción:** cada candidato se describe con ~40 características que no dependen de la fruta: histograma de
   tono, saturación, brillo, a\*, b\*, vetas de color, manchas oscuras, brillos, textura a dos escalas, densidad de
   bordes (Canny), alargamiento, circularidad, solidez, ajuste a elipse, hendidura, momentos de Hu y **qué parte del
   contorno toca el marco de la foto** (las mesas y sillas se salen de la foto; las frutas no).
3. **Clasificación:** SVM con kernel RBF, clases balanceadas y probabilidades calibradas. Clases: tomate, banano,
   mango, manzana y **no_fruta**.
4. **Tamaño real como característica:** cuando hay cédula, cada candidato lleva además su largo, ancho y diámetro en
   mm. Por eso el reconocedor son **dos SVM**: una sin tamaño (sirve para cualquier foto) y otra con tamaño (fotos
   con cédula); así se separa, por ejemplo, una manzana verde de 7-8 cm de un mango verde de 11-14 cm.
5. **Selección de objetos:**
   * Entre candidatos que se pisan gana el del perfil de su misma fruta.
   * Un fruto partido en trozos (manzana con rayas, brillos o etiqueta) se reemplaza por el candidato entero si en
     él cabe UN fruto (en mm con cédula; sin ella, por la forma).
   * Dos partes que se tocan se unen si juntas miden lo que un fruto (el plátano partido en su cara clara y oscura).
   * Con cédula se descarta lo que mide menos que un fruto entero (pedazos de tela roja).
   * La fruta de cada objeto es el promedio de los recortes casi iguales (voto de consenso).
6. **Entrenamiento:** con cajas anotadas a mano (`data/anotaciones_cajas.csv`: 188 imágenes, 705 cajas). Lo que cae
   en una caja es esa fruta; lo que no cae en ninguna es *no_fruta*; una región que abarca dos o más frutos se
   enseña como *no_fruta* (antes un tomate pegado a una manzana salía «mango»).

### 2.2 Frutas de distinto color que se tocan (`segmentacion.partir_por_color`)

Un plátano negro pegado a un mango daba una sola región de forma rara que se descartaba. Ahora esa región se parte
por color: k-medias con 2 y 3 grupos en L\*a\*b\*, cada píxel suelto se asigna al trozo principal más cercano y se
cierran las ranuras estrechas; cada trozo con forma de fruto pasa al reconocedor. Con esto, los 66 frutos de las
fotos mezcladas tienen un candidato correcto (antes faltaban 2 plátanos). La semilla del k-medias es fija para que
el resultado de una foto sea siempre el mismo.

### 2.3 Medida con la cédula (`agrovision/referencia.py`)

* **Detección:** región clara y poco saturada, rectangular, con proporción 1,586 (± 0,35, por si la foto sale
  inclinada), esquinas a 90° ± 25° y sin tocar el marco. Si un fruto la tapa en parte, se usa el rectángulo mínimo
  de su envolvente y se exige que sus 4 lados se apoyen en bordes rectos reales.
* **Esquinas precisas:** intersección de rectas ajustadas (`cv2.fitLine`) a la parte central de cada lado (las
  esquinas reales son redondeadas).
* **Paso a milímetros:** homografía (`cv2.getPerspectiveTransform`) de la tarjeta a mm, que además corrige la
  inclinación del celular. Largo siguiendo el eje del fruto (en el plátano curvo es mayor que la cuerda), grosor =
  mayor círculo inscrito, diámetro equivalente = √(4A/π), y corrección por la altura del fruto sobre la mesa.
* **Por qué la cédula:** antes se suponía el celular a 27,45 cm de la mesa; en las fotos nuevas estaba a ~34 cm y los
  tomates salían ~18 % más pequeños. Sin cédula, el sistema sigue midiendo con la altura fija y **avisa que la medida
  es aproximada**.

### 2.4 Madurez

Porcentaje de píxeles de cada clase de color del perfil (`perfiles/<fruta>.json`) dentro del fruto, sin reflejos ni
sombras, más reglas por etapa. Ajustes de esta etapa:
* **Tomate:** el pintón se reconoce por el amarillo.
* **Plátano:** el verde claro cuenta como verde.
* **Manzana verde:** por decisión del equipo, la etapa *Verde* en una manzana verde solo indica que es verde (es una
  variedad, no necesariamente inmadura).

### 2.5 Datos de entrenamiento

* **Fotos propias:** 43 fotos con cédula: tomates, plátanos, manzanas verdes y rojas, mangos, y **13 fotos reales
  con frutas mezcladas**, a veces tocándose. A estas se suman las fotos de DroidCam y de la mochila sin cédula.
* **44 fotos libres de Wikimedia Commons** de mango y manzana (créditos en `data/entrenamiento/creditos.csv`).
  Ayudaron poco: son montones de frutos y otras luces, distintas a las fotos del proyecto.
* **Aumento de datos:** 3 variantes por foto (recorte, espejo, giro, brillo, contraste, color, ruido, desenfoque,
  compresión JPEG).
* **72 escenas sintéticas con frutas mezcladas** (`herramientas/generar_mezclas.py`): frutos recortados con GrabCut
  y pegados a su tamaño real sobre fondos propios con cédula.

### 2.6 Datos personales (el repositorio es público)

Las cédulas muestran nombre, número, foto y QR:
* `ocultar_datos_tarjeta` rellena el interior de la tarjeta con su propio color y no pinta un fruto apoyado encima.
  La escala medida no cambia (≤ 0,013 % en 19 fotos); se revisaron a ojo las 43 cédulas tapadas.
* Las fotos que guarda el sistema ya salen tapadas.
* Las fotos con cédula, las fotos nuevas del celular y sus resultados **no se suben a GitHub** (`.gitignore`).

---

## 3. Preguntas en lenguaje natural (`agrovision/consultas.py`)

**Qué hace:** sobre el resultado de una foto se pueden hacer preguntas en español escritas como se hablan:
«¿cuántas manzanas maduras hay?», «¿cuánto mide el plátano?», «¿cuál debo comer primero?», «¿dónde está la manzana
verde?», «resume la foto».

**Decisión de diseño: reglas, no un modelo de lenguaje externo.** Funciona sin internet ni clave de API (sirve en la
sustentación), es reproducible y **no puede inventar números**: toda respuesta sale de la tabla de resultados del
análisis.

**Cómo funciona:**
1. **Normalización:** minúsculas, sin tildes, abreviaturas («q»), errores de escritura corregidos con `difflib`
   contra el vocabulario del tema («mansanas», «kuantos»), protegiendo palabras comunes.
2. **Extracción de lo que se pregunta:** fruta y sinónimos (plátano, guineo, banana; biche, pintón, pasado,
   «listo para comer»), etapa, negación, número de fruto, umbrales con unidades (cm, mm, %), superlativos, medida
   (largo, grosor, diámetro), promedio o total, posición.
3. **Intención:** reglas en orden de prioridad. 16 intenciones sobre los frutos: conteo, presencia, lista, medida,
   superlativos, madurez, verificación sí/no, porcentaje, comparación entre frutas, prioridad de consumo, posición,
   seguridad del reconocimiento, cómo se midió, frutos cortados por el borde, detalle de un fruto y resumen. Además:
   ayuda, saludos, peso (dice que no lo mide) y frutas que no reconoce.
4. **Respuesta:** con concordancia de género y número. La conversación **recuerda el contexto** («¿cuántos mangos
   hay?» → «¿y cuánto miden?») y parte dos preguntas en una frase.

**Cómo se midió** (`herramientas/evaluar_consultas.py`): 306 preguntas sobre 6 fotos reales, cada una con la
intención esperada y los datos que debe traer la respuesta. Lo importante es la **primera medición** de cada grupo,
hecha antes de ajustar las reglas con él (preguntas que el sistema no había visto):

| Grupo | Preguntas | Primera medición | Después de corregir |
|---|---|---|---|
| Desarrollo (con el que se escribieron las reglas) | 111 | — | 111/111 |
| Prueba | 68 | **95,6 %** (65/68) | 68/68 |
| Validación (escrito después) | 65 | **89,2 %** (58/65) | 65/65 |
| Final (escrito después) | 62 | **90,3 %** (56/62) | 62/62 |
| **Grupos nuevos en total** | 195 | **91,8 %** (179/195) | 195/195 |

**Robustez:** las 306 preguntas reescritas sin tildes ni signos, en mayúsculas y con un error de tipeo se responden
bien el **100 %** de las veces (`--robustez`).

---

## 4. Preguntas por voz (`agrovision/voz.py`)

**Qué hace:** se le pregunta al sistema hablando y responde en voz alta, todo **sin internet**.

**Cadena:**
1. **Micrófono** (`sounddevice`, 16 kHz). La frase se detecta por energía: umbral = 4 × el ruido del lugar, medido
   en los primeros 0,3 s. Termina tras ~1 s de silencio. Tiene ganancia automática, porque el micrófono del
   portátil entrega la voz muy baja.
2. **Voz a texto: Whisper** (`faster-whisper`, modelo `base`, int8, en la CPU), **~0,5 s por pregunta**. Se le da
   como contexto un conjunto de preguntas de ejemplo: fue mejor que darle una lista de palabras o nada. El modelo
   `small` fue más lento y no mejor.
3. **Corrección de confusiones del tema:** «mando» → mango, «más sanas» → manzanas, «miren» → miden. También se
   quitan frases repetidas y frases que Whisper inventa en el silencio («gracias por ver el video»).
4. **Respuesta:** el mismo módulo de lenguaje natural de la sección 3.
5. **Texto a voz: Piper**, voz neuronal en español (`es_MX-claude-high`). El texto se adapta para leerse: «20,8 cm» →
   «20 coma 8 centímetros».

**Nota para el informe:** la voz usa modelos neuronales **preentrenados** (Whisper y Piper). Reconocer voz con métodos
clásicos no es práctico. La visión y el lenguaje natural siguen siendo clásicos y basados en reglas.

**Cómo se midió** (`herramientas/evaluar_voz.py`): las 306 preguntas de evaluación se sintetizan con Piper, se
transcriben con Whisper y se responden. Se cuenta como acierto si la respuesta trae los datos correctos.

| Condición | Respuestas correctas |
|---|---|
| Sin ruido | **97,1 %** (297/306) |
| Con ruido de fondo (ruido rosa, señal/ruido 15 dB, como un salón con murmullo) | **97,7 %** (299/306) |

**Límite honesto:** una voz sintética es más clara que una persona. Falta medir con personas hablando en el salón.
La prueba «por el aire» (el parlante del portátil hablándole al micrófono) graba y transcribe, pero el supresor de
eco de Windows corta parte del sonido, así que no sirve para medir.

---

## 5. Flujo de uso para la demostración

Se toma la foto con el celular (app **DroidCam**, que transmite la cámara por Wi-Fi) y se pregunta por voz al
micrófono del PC: `EJECUTAR.bat` → opción **3**.

1. ESPACIO toma la foto; `g` la guarda.
2. El sistema reconoce, cuenta, clasifica la madurez y mide cada fruto, y muestra la imagen del resultado.
3. Dice «Listo. Pregúnteme…»: ENTER, se hace la pregunta en voz alta y responde hablando.

Mejoras de usabilidad hechas al revisar este flujo:
* Si el celular no responde, el programa lo dice en 3 s (antes OpenCV tardaba 91 s), pide la IP que muestra
  DroidCam y la recuerda.
* Las ventanas se cierran también con la X (antes el programa quedaba colgado).
* Con solo ENTER se elige la foto más reciente.

Probado de punta a punta con un «DroidCam» simulado (un servidor local que transmite una foto real como video):
foto → análisis → «¿cuántos frutos hay?» → «En la foto hay 5 frutos: 5 tomates», en 20 s.

---

## 6. Metodología de evaluación (para la sección de método del informe)

* **Un fruto está bien reconocido** si un objeto aceptado lo cubre con IoU ≥ 0,5 y la fruta coincide.
  Precisión, recall y F1 por fruta.
* **Prueba exigente (la más realista):** el modelo se entrena **sin ninguna** de las 13 fotos mezcladas ni las
  escenas sintéticas hechas con ellas (`evaluar_reconocedor.py --retener cedula_mezcla_,cedula_juntas_`).
* **Validación cruzada por foto** (5 grupos): cada foto se prueba con un modelo que no la vio, aunque sí vio otras
  fotos de los mismos frutos.
* **Lenguaje natural:** grupos de preguntas escritos después, medidos **antes** de ajustar las reglas con ellos.
* **Pruebas automáticas:** 67 (`tests/`), entre ellas con imágenes sintéticas de respuesta conocida, fotos reales,
  las 306 preguntas y la conversación por voz simulada.

---

## 7. Resultados

### 7.1 Frutas mezcladas en fotos reales, modelo que no las vio (prueba exigente)

| Fruta | Anotados | Bien | Precisión | Recall | F1 |
|---|---|---|---|---|---|
| Tomate | 13 | 13 | 0,93 | 1,00 | **0,96** |
| Mango | 16 | 16 | 0,80 | 1,00 | **0,89** |
| Banano/plátano | 8 | 7 | 0,88 | 0,88 | **0,88** |
| Manzana | 29 | 24 | 0,86 | 0,83 | **0,84** |
| **Total** | 66 | **60 (91 %)** | 0,86 | 0,91 | **0,88** |

* 6 objetos de más; madurez correcta en el 100 % de los frutos con etapa anotada (n = 20).
* Antes de este trabajo (reconocedor del 1 de diciembre): 45/66 y 9 objetos de más.

### 7.2 Todas las fotos reales (validación cruzada por foto)

| Origen | Fotos | Frutos | Bien | No detectados | Confundidos | Objetos de más |
|---|---|---|---|---|---|---|
| Mezcladas reales, con cédula | 13 | 66 | **63** | 2 | 1 | 3 |
| Propias con cédula, una fruta | 30 | 109 | **107** | 1 | 1 | 2 |
| Propias sin cédula (DroidCam, mochila) | 27 | 107 | 99 | 8 | 0 | 9 |
| Wikimedia Commons | 40 | 91 | 54 | 33 | 4 | 39 |
| Otras de internet (montones) | 4 | 33 | 14 | 15 | 4 | 13 |

* **Madurez** de los frutos bien reconocidos: **98 %** (82/84).
* **Escenas sintéticas mezcladas**, armadas con fotos no vistas: 207/232, F1 0,88.

### 7.3 Medida

* **Cédula:** hallada en 43/43 fotos que la tienen y en 0/75 que no.
* **Repetibilidad:** los mismos 5 tomates fotografiados 7 veces dan el mismo diámetro ±1,5 %.
* **Pruebas sintéticas:** disco de 60 mm medido ±3 %; escala de la tarjeta ±2 % con giros, tapada en parte y con la
  foto inclinada.

### 7.4 Lenguaje natural y voz

Ver las tablas de las secciones 3 y 4.
* **Preguntas nuevas:** 91,8 % en la primera medición.
* **Robustez:** 100 % sin tildes, en mayúsculas o con errores de tipeo.
* **Por voz** (voz sintética): 97,1 % sin ruido y 97,7 % con ruido.

---

## 8. Limitaciones y trabajo pendiente (para la discusión)

* **Medida sin verdad de campo:** los centímetros no se compararon con regla o calibrador; no hubo tiempo. Están
  validados por repetibilidad (±1,5 %) y pruebas sintéticas (±3 %), no contra medidas reales.
* **Manzanas verdes grandes:** 4 se tomaron por mango en la prueba exigente; en el entrenamiento solo había manzanas
  verdes más pequeñas.
* **Plátano casi negro:** el de una foto sale *Pintón* (34 % de su color es café claro, que la regla no cuenta).
  Ampliar el rango del café lo arreglaba, pero volvía *Sobremaduros* a 6 plátanos maduros, así que no se cambió.
* **Fotos de internet:** montones apretados, frutos que llenan la foto y otras luces siguen siendo difíciles (54/91
  en Wikimedia). El sistema está pensado para fotos propias sobre una superficie.
* **Lenguaje natural por reglas:** una forma de preguntar muy distinta a las previstas puede no entenderse. En ese
  caso lo dice y da ejemplos; nunca inventa datos.
* **Voz:** falta probarla con personas en el salón, con ruido real.
* **Dataset pequeño:** las fotos con cédula de un mismo lote muestran los mismos frutos movidos de lugar. Por eso la
  prueba exigente, sin esas fotos, es la referencia honesta.

---

## 9. Material de apoyo

| Qué | Dónde |
|---|---|
| Notebook ejecutado (8 etapas, con una foto real de las 4 frutas juntas) | `AgroVision.ipynb` y `AgroVision_resultados.html` (se abre en el navegador) |
| Imágenes de resultados (cada fruto numerado con fruta, madurez y medida) | `resultados/detecciones/<foto>_resultado.png` en el PC del proyecto. Buenas para el informe: `cedula_juntas_1`, `cedula_juntas_3`, `cedula_mezcla_2`, `cedula_mezcla_7` (la cédula sale tapada). No están en GitHub: hay que pedirlas por otro medio |
| Método detallado | `README.md`, sección 4 |
| Bitácora con cada decisión y cifra | `PROGRESO.md` |
| Uso paso a paso (instalación, menú, celular, voz) | `INSTALACION_Y_USO.md` |
| Código | `agrovision/` (reconocimiento, referencia, segmentación, consultas, voz) y `herramientas/` |

**Reproducir las cifras** (desde la carpeta del proyecto):

```powershell
.\.venv\Scripts\python herramientas\evaluar_reconocedor.py --retener cedula_mezcla_,cedula_juntas_   # 7.1
.\.venv\Scripts\python herramientas\evaluar_reconocedor.py                                          # 7.2
.\.venv\Scripts\python herramientas\evaluar_reconocedor.py --mezclas                                # escenas sintéticas
.\.venv\Scripts\python herramientas\evaluar_consultas.py --errores                                  # lenguaje natural
.\.venv\Scripts\python herramientas\evaluar_consultas.py --robustez
.\.venv\Scripts\python herramientas\evaluar_voz.py --ruido 15                                       # voz con ruido
.\.venv\Scripts\python -m pytest -q                                                                 # 67 pruebas
```

Las evaluaciones del reconocedor necesitan las fotos con cédula, que solo están en el PC del proyecto.

**Cronología (commits en GitHub, rama `main`):**
* Correcciones del profesor: cédula, frutas mezcladas y rechazo de muebles.
* Entrenamiento con fotos propias de manzana, mango y frutas mezcladas.
* Unir partes de un mismo fruto, voto de consenso y arreglos del evaluador.
* Notebook con una foto real de las 4 frutas.
* Manzana verde: la etapa *Verde* solo dice que es verde.
* Preguntas en lenguaje natural, y robustez a tildes, mayúsculas y errores de tipeo.
* Preguntas por voz y elección del micrófono.
* Opción 3 (foto con el celular + voz) sin tropiezos.
