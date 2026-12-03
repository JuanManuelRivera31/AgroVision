# AgroVisión

**Sistema inteligente de detección, conteo, estimación de tamaño y clasificación de madurez de frutos mediante visión computacional estereoscópica.**

Proyecto universitario en Python + OpenCV. Detecta frutos en fotografías, los cuenta, los clasifica por etapa de madurez y estima su **tamaño en centímetros** usando **la cédula como referencia** (y, con visión estéreo, su profundidad). **Una foto puede traer varias frutas mezcladas:** cada objeto se reconoce por separado (tomate, banano/plátano, mango, manzana o *no es fruta*: mesa, silla, caja, tela) con una SVM entrenada con cajas anotadas, y cada fruto se clasifica con las reglas de madurez de SU fruta. Sobre el resultado se pueden hacer **preguntas en español, escritas o por voz** («¿cuántas manzanas maduras hay?», «¿cuánto mide el plátano?», «¿cuál debo comer primero?»). Lo que depende de la fruta está en un **perfil** (`perfiles/<fruta>.json`); hoy hay cuatro: **tomate** (Verde / Pintón / Maduro), **banano** (Verde / Pintón / Maduro / Sobremaduro), **mango** (Verde / Pintón / Maduro) y **manzana** (Verde / Pintón / Madura; en una manzana verde, *Verde* solo dice que es verde).

---

> **Para revisar el proyecto rápido:** vea [INSTALACION_Y_USO.md](INSTALACION_Y_USO.md) (instalar con doble clic en `INSTALAR.bat`, ejecutar con `EJECUTAR.bat`, y cómo configurar DroidCam en `celular.txt`). Los resultados ya ejecutados están en `AgroVision_resultados.html`.

## 1. Instalación (Windows + VS Code)

```powershell
cd AgroVision
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m ipykernel install --user --name agrovision --display-name "Python (AgroVision)"
```

En VS Code: abra la carpeta `AgroVision`, abra `AgroVision.ipynb` y elija el kernel **Python (AgroVision)** (o el intérprete `.venv`). Instale las extensiones *Python* y *Jupyter* si VS Code lo pide.

Pruebas automáticas:

```powershell
.\.venv\Scripts\python -m pytest -q
```

## 2. Estructura

```
AgroVision/
├── AgroVision.ipynb          Notebook principal (8 etapas, en español)
├── requirements.txt
├── README.md
├── perfiles/                 Un .json por fruta: colores, forma y etapas de madurez
│   ├── tomate.json
│   ├── mango.json
│   ├── manzana.json
│   └── banano.json
├── herramientas/             tomar_foto.py y analizar_foto.py (uso diario),
│                             entrenar_con_fotos.py (seguir entrenando con fotos propias),
│                             evaluar_reconocedor.py (mide con fotos no vistas),
│                             generar_mezclas.py (escenas mezcladas sintéticas),
│                             ocultar_cedula.py (tapa los datos de la cédula en fotos),
│                             preguntar.py (preguntas en español sobre una foto, escritas o por voz),
│                             evaluar_voz.py (mide las preguntas habladas),
│                             evaluar_consultas.py (mide las respuestas en lenguaje natural),
│                             banco.py y buscar_parametros.py (ajustar un perfil),
│                             probar_camara.py y revisar_tablero.py
├── agrovision/               Código reutilizable
│   ├── config.py             Rutas (pathlib), parámetros y carga de perfiles
│   ├── procesamiento.py      Carga, espacios de color, filtros, CLAHE, textura
│   ├── segmentacion.py       inRange, Canny, morfología, contornos, watershed, validación;
│   │                         detector genérico por color de fondo (segmentar_fondo)
│   ├── reconocimiento.py     Reconocimiento POR OBJETO (varias frutas, no_fruta), entrenamiento
│   ├── referencia.py         Cédula de referencia: detección, homografía y medidas en mm
│   ├── resumen.py            Análisis completo de una foto (frutas, madurez, cm) y resumen
│   ├── consultas.py          Preguntas en lenguaje natural (español) sobre el resultado
│   ├── voz.py                Preguntas por VOZ: micrófono, Whisper (voz a texto) y Piper (texto a voz)
│   ├── caracteristicas.py    Descriptores geométricos y de color por tomate
│   ├── clasificacion.py      Reglas de madurez + SVM / k-NN / árbol
│   ├── estereo.py            Calibración, stereoCalibrate, rectificación, SGBM, 3D
│   ├── captura.py            Captura con dos cámaras (PC + celular)
│   ├── visualizacion.py      Gráficos y dibujos
│   └── evaluacion.py         Conteo, precisión/recall, matriz de confusión, errores, tiempos
├── tests/                    Pruebas con datos sintéticos de respuesta conocida
├── data/
│   ├── imagenes/             Fotos para el Modo 1 (cedula_*: fotos propias con la cédula)
│   ├── entrenamiento/        Fotos solo para entrenar: Wikimedia Commons (creditos.csv) y
│   │                         mezclas/ (escenas sintéticas con frutas mezcladas, fuentes.csv)
│   ├── anotaciones_cajas.csv Cajas anotadas: imagen, x, y, w, h, categoria (madurez), fruta
│   ├── estereo/izquierda/    Vistas izquierdas (Modo 2; Modo 3 con prefijo m3_)
│   ├── estereo/derecha/      Vistas derechas (mismo nombre/orden que la izquierda)
│   └── calibracion/
│       ├── celular/          Fotos del tablero con el celular (Modo 2)
│       └── par/izquierda|derecha/  Pares del tablero con PC + celular (Modo 3)
├── resultados/{detecciones,segmentaciones,disparidad,estadisticas}/
└── modelos/                  reconocedor_frutas.joblib, caché de objetos medidos (cache_objetos/),
                              calibraciones (.npz) y clasificadores de madurez
```

## 3. Cómo usarlo

### Modo 1 — Fotografía individual
1. **Cómo tomar la foto:** la **cédula** (o cualquier tarjeta de 8.56 x 5.40 cm) junto a los frutos, sobre la misma mesa y plana; celular mirando hacia abajo; frutos completos dentro de la foto. Se pueden mezclar frutas. Se tolera que un fruto tape una esquina de la cédula y que la foto salga algo inclinada, pero lo mejor es verla completa.
   **Datos personales:** las fotos que guarda el sistema (`tomar_foto.py`, `entrenar_con_fotos.py`) llevan el interior de la cédula tapado (nombre, número, foto, QR); para fotos copiadas a mano: `herramientas/ocultar_cedula.py`. Las fotos con cédula (`data/imagenes/cedula_*`) **no se suben al repositorio** (`.gitignore`); en una copia sin ellas el sistema usa el reconocedor ya entrenado de `modelos/`.
2. Copie la foto en `data/imagenes/` (o tómela con `tomar_foto.py`).
3. En la Etapa 1 **cada objeto se reconoce solo** (`agrovision/reconocimiento.py`): la sección 1.2 muestra cada fruto (fruta, madurez, medida) y los candidatos descartados (mesa, silla, caja...). Para forzar una sola fruta: `FRUTA = "mango"`.
4. Las Etapas 2 a 4 muestran paso a paso la segmentación de la fruta principal; la Etapa 7 mide con la cédula.

**Foto directa con el celular (DroidCam):** `.\.venv\Scripts\python herramientas/tomar_foto.py` abre la cámara; ESPACIO toma la foto y `g`/ENTER la guarda (`r` repite). Al guardar, el sistema reconoce cada fruto, cuenta, clasifica la madurez y mide, **imprime el resumen en la terminal** y escribe el análisis completo en `AgroVision.ipynb` sin tener que ejecutarlo (con `--sin-notebook` solo guarda la foto). Con la cédula en la foto los cm salen de ella; **sin cédula** el tamaño es aproximado (celular a la altura `ALTURA_CELULAR_CM` de `agrovision/config.py`) y el resumen lo advierte. La IP está en `celular.txt`. Una foto guardada se analiza con `herramientas/analizar_foto.py <foto>`.

### Preguntas en lenguaje natural

Sobre el resultado de una foto se pueden hacer **preguntas en español, escritas como se hablan**, sin internet:

```powershell
.\.venv\Scripts\python herramientas\preguntar.py cedula_juntas_1.jpeg            # conversación («salir» termina)
.\.venv\Scripts\python herramientas\preguntar.py cedula_juntas_1.jpeg -p "¿cuántas manzanas hay?" -p "¿y cuánto miden?"
.\.venv\Scripts\python herramientas\analizar_foto.py cedula_juntas_1.jpeg --preguntar   # resumen + preguntas
.\.venv\Scripts\python herramientas\tomar_foto.py --preguntar                           # foto nueva + preguntas
```

También en la sección 1.3 del notebook (lista `PREGUNTAS`) y en la opción 6 de `EJECUTAR.bat` (escribiendo; por voz, ver abajo). Ejemplo con `cedula_juntas_1.jpeg`:

```
Pregunta : ¿Cuántos frutos están maduros?
Respuesta: Hay 3 frutos maduros: el mango (fruto 1), el tomate (fruto 3) y la manzana (fruto 4). Además hay un fruto sobremaduro: el banano (fruto 2).
Pregunta : ¿Cuánto mide el plátano?
Respuesta: El plátano (fruto 2) mide 20,8 cm de largo (siguiendo su curva) y 6,3 cm de grosor.
Pregunta : ¿Cuál es la fruta más grande?
Respuesta: La fruta más grande es el mango (fruto 1): 13,7 cm de largo y 9,4 cm de grosor (diámetro equivalente 11,1 cm).
Pregunta : ¿Dónde está?
Respuesta: El mango (fruto 1) está arriba al centro.
Pregunta : ¿Cuál debo comer primero?
Respuesta: Consumir primero el banano (fruto 2): está sobremaduro. Después, los maduros: el mango (fruto 1), el tomate (fruto 3) y la manzana (fruto 4). Pueden esperar: la manzana (fruto 5, verde).
```

Entiende: cuántos hay (de una fruta, de una etapa, que no estén maduros, que midan más de X cm, con más del 90 % de seguridad), si hay alguno, cuáles son, cuánto miden (y en promedio), el más grande / largo / maduro / seguro / a la derecha, la madurez de una fruta, «¿el mango está maduro?», porcentajes, comparaciones («¿hay más manzanas que tomates?»), qué consumir primero o guardar, dónde está cada fruto, la seguridad del reconocimiento, cómo se midió (cédula o altura fija), frutos cortados por el borde, el detalle de un fruto («háblame del fruto 3», «el tercer plátano») y un resumen. Sinónimos y forma de hablar: plátano / guineo / banana, biche, pintón, pasado, «listo para comer», manzana roja; sin tildes, en mayúsculas y con errores de escritura («cuantas mansanas ay»). Recuerda el tema: «¿cuántos mangos hay?» → «¿y cuánto miden?» → «¿dónde está?». Lo que el sistema no mide (el peso) o no reconoce (peras, naranjas) lo dice; nunca inventa un número.

### Preguntas por voz

Las mismas preguntas se pueden hacer **hablando**, y el sistema **responde en voz alta** (y en pantalla), sin internet:

```powershell
.\.venv\Scripts\python herramientas\preguntar.py cedula_juntas_1.jpeg --voz            # ENTER y hablar
.\.venv\Scripts\python herramientas\preguntar.py cedula_juntas_1.jpeg --manos-libres   # solo hablar
.\.venv\Scripts\python herramientas\tomar_foto.py --voz                                # foto nueva + voz
```

En `EJECUTAR.bat`: opciones 2 y 3 (analizar o tomar una foto y luego preguntar por voz) y 5 (manos libres). La opción 3 usa la IP de `celular.txt`; si el celular no responde en 3 s, pide la IP que muestra DroidCam y la guarda. En las opciones 2, 5 y 6, **solo ENTER** elige la foto más reciente (o `ultima` en la terminal). Se habla después de ver `(escuchando...)`; la grabación termina sola tras una pausa de ~1 s. «salir» (dicho o escrito) termina. Con `--voz` también se puede escribir la pregunta en vez de hablar. Para usar otro micrófono (p. ej. unos audífonos): `preguntar.py --dispositivos` los lista y `--microfono <número o parte del nombre>` elige uno.

* **Escuchar:** micrófono a 16 kHz (`sounddevice`); se detecta cuándo empieza y termina la frase por la energía de la señal frente al ruido del lugar, y se ajusta el volumen (los micrófonos de portátil entregan la voz muy baja).
* **Voz a texto:** **Whisper** (`faster-whisper`, modelo `base`, en la CPU), en español, con preguntas de ejemplo como contexto para que escriba bien «pintón», «sobremaduro», «plátano»; se corrigen confusiones típicas («mando» → mango, «más sanas» → manzanas), frases repetidas y frases que Whisper inventa en el silencio.
* **Responder:** el mismo `consultas.Conversacion` que por texto (nunca inventa un número).
* **Texto a voz:** **Piper**, voz neuronal en español (`es_MX-claude-high`); el texto se adapta para leerse bien («20,8 cm» → «20 coma 8 centímetros», «%» → «por ciento»).

Los modelos (~200 MB) se descargan una vez con `INSTALAR.bat` (o `python -m agrovision.voz`) en `modelos/voz/` y no se suben a GitHub. **Qué tan bien funciona** (`herramientas/evaluar_voz.py`): con las 306 preguntas de evaluación dichas por una voz sintética, Whisper + las reglas responden con los datos correctos el **97,1 %** (297/306) sin ruido y el **97,7 %** (299/306) con ruido de fondo (señal/ruido 15 dB, como un salón con murmullo); transcribe en ~0,5 s. Es una voz sintética, más clara que una persona en un salón: con personas conviene probar en el lugar, hablar a 30-50 cm del micrófono y usar el modo ENTER si hay mucho ruido.

### Seguir entrenando con fotos propias
El reconocedor mejora con fotos de la misma cámara y del mismo lugar donde se usa. **Lo que más falta hoy: fotos reales de manzana y de mango** (las de manzana son de internet) y fotos reales con frutas mezcladas.

```powershell
# 5 a 10 fotos de UNA fruta, con la cédula al lado, en distintas posiciones y luces:
.\.venv\Scripts\python herramientas/entrenar_con_fotos.py --fruta manzana data/imagenes/foto_2026*.png
# fotos con frutas mezcladas (el sistema propone la fruta de cada objeto y usted corrige):
.\.venv\Scripts\python herramientas/entrenar_con_fotos.py --fruta mezcla foto_mezcla_1.png
# medir qué tan bien reconoce, con fotos que no vio al entrenar:
.\.venv\Scripts\python herramientas/evaluar_reconocedor.py              # validación cruzada por foto
.\.venv\Scripts\python herramientas/evaluar_reconocedor.py --retener cedula_mezcla_,cedula_juntas_   # sin esas fotos
.\.venv\Scripts\python herramientas/evaluar_reconocedor.py --mezclas     # escenas sintéticas con fotos no vistas
```

`entrenar_con_fotos.py` muestra las cajas propuestas numeradas; ENTER acepta todas, `1 3 4` solo esas (las demás quedan como *no es fruta*), `2=mango 5=x` corrige la fruta de una caja (x = no es fruta), `s` salta la foto. Agrega las cajas a `data/anotaciones_cajas.csv` y reentrena (solo mide las fotos nuevas; el resto viene de `modelos/cache_objetos/`). Las escenas sintéticas se regeneran con `herramientas/generar_mezclas.py --n 90` (recorta los frutos anotados con GrabCut y los pega a tamaño real sobre las fotos con cédula).

### Perfiles de fruta
Un perfil tiene dos secciones:

* `segmentacion`: las **clases de color** (`colores`: nombre → lista de intervalos HSV), cuáles de ellas se confunden con las hojas (`colores_follaje`, normalmente el verde: pasan por el filtro de textura y umbrales de forma más estrictos) y cualquier parámetro de `ParametrosSegmentacion` que cambie para esa fruta (forma, morfología, watershed).
* `madurez`: las clases de color con las que se cuentan los píxeles del fruto, las **etapas** (cada una con porcentajes `minimos`/`maximos` por clase; gana la primera que se cumple) y la etapa `por_defecto`.

**Agregar una fruta nueva:** copie el perfil de la fruta más parecida (redonda → `tomate.json`, alargada → `banano.json`), cambie colores y etapas, anote sus fotos con `entrenar_con_fotos.py --fruta <fruta>` (así el reconocedor la aprende) y ajuste la segmentación con:

```powershell
.\.venv\Scripts\python herramientas/buscar_parametros.py 400 --fruta <fruta> --imagen <foto>
.\.venv\Scripts\python herramientas/banco.py resultados/estadisticas/mejor_<fruta>.json --fruta <fruta> --imagen <foto> --vista vista.png
```

Cada fruta tiene su propio archivo de etiquetas (`data/etiquetas_madurez_<fruta>.csv`) y su propio clasificador (`modelos/clasificador_madurez_<fruta>.joblib`), porque sus columnas de color son distintas.

**Fotos de banano/plátano:** frutos sobre un fondo liso (tapete, mantel), sin que se toquen, con luz difusa. En el perfil del banano el verde NO se trata como follaje (se fotografía sobre una mesa, no en la mata): así no se pierden los plátanos verdes con manchas. Los racimos (bananos pegados a lo largo) todavía no se separan bien.

**El proyecto no usa tablero de calibración.** La focal sale de la ficha técnica (focal equivalente a 35 mm del celular, campo de visión de la webcam), la rotación entre vistas de la matriz esencial con puntos SIFT de la propia escena y la escala de la línea base medida con regla. Ver la Etapa 6.1 del notebook.

### Modo 2 — Estéreo con un celular (experimental)
1. Indique la focal equivalente del celular en `F35_CELULAR` (o use una foto original con EXIF).
2. Par de la escena: foto izquierda, deslizar el celular horizontalmente sobre una regla fija (6-10 cm), foto derecha. Enfoque y exposición bloqueados. Escena estática.
3. Indique la distancia desplazada en `LINEA_BASE_M2_MM`.

> No equivale a dos cámaras simultáneas: cualquier cambio de la escena entre fotos produce errores.

### Modo 3 — Cámara del PC + celular por DroidCam
1. Monte ambas cámaras rígidamente, paralelas, con campos de visión superpuestos; mida con regla la separación entre lentes (`LINEA_BASE_MEDIDA_M3_MM`).
2. Conecte el celular con **DroidCam por USB** (Android e iPhone; con el cliente de Windows se ve como otra webcam, `ORIGEN_DER = 1` o `2`; sin cliente, `ORIGEN_DER = "http://IP:4747/video"`, con más retraso). Bloquee el enfoque y no use zoom.
3. Compruebe la conexión y el desfase con `herramientas/probar_camara.py`:

   ```powershell
   .\.venv\Scripts\python herramientas/probar_camara.py --listar     # qué índices locales hay
   .\.venv\Scripts\python herramientas/probar_camara.py 1            # solo el celular
   .\.venv\Scripts\python herramientas/probar_camara.py 0 1          # PC + celular: desfase y veredicto
   ```

   Muestra la resolución, los FPS y el desfase, y al final dice si el par es apto (desfase ≤ 80 ms). Para medir el retraso real del celular, apúntelo a la ventana: la diferencia entre el reloj grande y el que se ve dentro de la imagen es el retraso.
4. Configure `ORIGEN_IZQ`, `ORIGEN_DER`, `INTERCAMBIAR` y `TAM_M3`; active `CAPTURAR_ESCENA_M3 = True` y capture pares de la escena (`c` captura, `s` intercambia, `q` sale). La escena debe tener textura para que SIFT encuentre correspondencias.
5. Indique `FOV_PC_GRADOS` (ficha de la webcam; ~70° horizontal si no aparece) y ejecute la Etapa 6.4 y la Etapa 7.

> Sin disparo sincronizado por hardware: se descartan capturas con desfase > 80 ms entre llegadas de fotogramas y se recomiendan escenas estáticas. Si se mueve una cámara, vuelva a medir la línea base; la pose se recalcula de cada par.

## 4. Método (resumen para la sustentación)

**Detección (no solo por color):** HSV + `cv2.inRange` (rojo en dos intervalos, naranja, verde) → la máscara verde se restringe a zonas lisas (`cv2.threshold` sobre la desviación estándar local) y se corta por bordes `cv2.Canny` → apertura/cierre (`cv2.morphologyEx`) → componentes con `cv2.findContours` (`RETR_CCOMP`) → watershed (`cv2.distanceTransform` + `cv2.watershed`) para frutos pegados → **oclusión**: un fruto convexo tapado por tallos o por otro fruto se valida y se mide con su envolvente convexa (`cv2.convexHull`); si la envolvente es redonda (área / círculo mínimo `cv2.minEnclosingCircle` ≥ 0.68) es un solo fruto tapado y no se divide; el color para la madurez se toma solo de los píxeles visibles → unión de la parte verde y roja de un pintón → validación con área (`cv2.contourArea`; además, un área mínima *relativa* a la mediana de los frutos de la misma foto, que no depende de la distancia), circularidad (con `cv2.arcLength`), solidez, relación de aspecto (`cv2.boundingRect`) y ajuste a elipse (`cv2.fitEllipse`), más estricta para candidatos solo verdes.

**Frutas mezcladas y objetos que no son fruto (`reconocimiento.py`):** la foto se segmenta con el perfil de cada fruta y con un **detector genérico** (`segmentar_fondo`: k-medias sobre una franja del marco estima los colores del fondo y se toma lo que se aparta de ellos en LAB). Cada candidato se describe con ~40 características independientes de la fruta: histograma de tono (18 franjas), saturación, brillo, a\*, b\*, dispersión del tono, vetas de color (desviación local de a\* y b\*), manchas oscuras, brillos, textura a dos escalas, densidad de bordes de Canny, alargamiento, circularidad, solidez, ajuste a elipse, hendidura (defecto de convexidad), momentos de Hu y **qué parte de su contorno toca el marco de la foto** (mesas y sillas salen de la foto). Una SVM (RBF, clases balanceadas, probabilidades calibradas) decide tomate / banano / mango / manzana / **no_fruta**. Se acepta un candidato si es fruta con probabilidad suficiente; entre candidatos que se pisan gana el del perfil de su misma fruta (recorta el fruto entero), luego el genérico y al final los de perfiles ajenos (suelen ser trozos); un trozo aceptado se cambia por el candidato completo de la misma fruta que lo contiene. Se entrena con cajas anotadas (`data/anotaciones_cajas.csv`): lo que cae en una caja de fruto es esa fruta, lo que no cae en ninguna es `no_fruta`, y las cajas `ignorar` (peras, limones, media manzana) no se usan. **Aumento de datos:** cada foto se usa además en 3 variantes (recorte, espejo, giro de 90°, brillo, contraste, saturación, tono, balance de blancos, ruido, desenfoque, JPEG) y se agregan escenas **sintéticas con frutas mezcladas** (`generar_mezclas.py`): frutos recortados con GrabCut de las fotos anotadas, pegados a su tamaño real sobre las fotos propias con cédula (con el tapete vaciado por un relleno de iluminación polinómica + textura real). **Dos frutos de distinto color que se tocan** (un plátano negro pegado a un mango) dan una región con forma rara que se descartaba; ahora, al buscar candidatos, esa región se parte por color (k-medias con 2 y 3 grupos en L\*a\*b\*, cada píxel suelto al trozo principal más cercano, ranuras estrechas cerradas) y cada trozo con forma de fruto pasa al reconocedor. **Tamaño real:** con la cédula en la foto, cada candidato lleva además su largo, ancho y diámetro en mm; el reconocedor son dos SVM: una sin tamaño (sirve para cualquier foto) y otra que también usa los mm, para las fotos con cédula (separa, p. ej., una manzana verde de 7-8 cm de un mango verde de 11-14 cm).

**Medida con la cédula (`referencia.py`):** la tarjeta ID-1 (85.60 x 53.98 mm, ISO/IEC 7810) se detecta como región clara y poco saturada con forma de rectángulo de proporción 1.586 (± 0.35 por si la foto sale inclinada), esquinas cerca de 90° y que no toca el marco (respaldo: contornos de Canny). Si un fruto la tapa en parte, se toma el rectángulo mínimo de su envolvente y se exige que sus cuatro lados se apoyen en bordes rectos reales; las esquinas salen de intersecar rectas ajustadas (`cv2.fitLine`) a la parte central de cada lado (las esquinas son redondeadas); la homografía `cv2.getPerspectiveTransform` lleva la mesa a mm y corrige la inclinación del celular; cada contorno se pasa a mm con `cv2.perspectiveTransform`. Largo siguiendo el eje (puntos medios de franjas perpendiculares al eje principal: en el plátano curvo es mayor que la cuerda), grosor = diámetro del mayor círculo inscrito (`cv2.distanceTransform`), diámetro equivalente = √(4A/π). Corrección por la altura del fruto: el contorno está a h = grosor/2 sobre la mesa, más cerca del lente; con la altura de la cámara Hc = f · (mm/px en la tarjeta) el factor es (Hc − h)/Hc. **Datos personales:** `ocultar_datos_tarjeta` rellena el interior de la tarjeta (dejando 1.5 mm de borde) con su propio color claro (un plano por canal ajustado a sus píxeles claros); un fruto apoyado encima (mancha de color grande, casi toda fuera de la tarjeta y con el mismo tono adentro) no se pinta. La escala medida no cambia (≤ 0.013 % en 19 fotos).

**Madurez:** porcentaje de píxeles de cada clase de color del perfil dentro de la máscara (excluyendo reflejos y sombras) + reglas por etapa configurables. Con etiquetas manuales, se comparan SVM, k-NN y árbol de decisión mediante validación cruzada estratificada.

**Estéreo (sin tablero):** K por focal equivalente / campo de visión → `cv2.findEssentialMat`+`cv2.recoverPose` (R, dirección de T; escala = línea base medida) → `cv2.stereoRectify` + `cv2.initUndistortRectifyMap` + `cv2.remap` → `cv2.StereoSGBM` → `cv2.reprojectImageTo3D` (Z = f·B/d). Tamaño físico = tamaño_px · Z / f usando la mediana de Z dentro de cada fruto.

**Preguntas en lenguaje natural (`consultas.py`):** sin internet ni modelos externos. (1) Se normaliza el texto (minúsculas, sin tildes, abreviaturas, errores de escritura corregidos con `difflib` contra el vocabulario, palabras comunes protegidas). (2) Se extrae lo que se pregunta (`Consulta`): frutas y sinónimos (con la palabra que usó el usuario para responder igual), etapas y colores, negación, número u ordinal de fruto, umbrales con unidades (cm, mm, %), superlativos, medida (largo / grosor / diámetro / área), promedio o total, posición y tamaño relativo. (3) La intención sale de reglas en orden de prioridad (16 intenciones sobre los frutos, más ayuda, saludo, peso, tiempo, frutas no reconocidas y «no entendí»). (4) La respuesta se arma solo con la tabla del análisis (`Resultados`: cm y posición 0-1 de cada fruto), con concordancia de género y número. `Conversacion` recuerda la fruta, los frutos o el ganador del superlativo anterior, y parte «¿cuántos mangos hay y cuánto miden?» en dos preguntas. Evaluación (`evaluar_consultas.py`): 306 preguntas con la intención y los datos esperados, sobre 6 fotos reales.

**Preguntas por voz (`voz.py`):** micrófono → detección de la frase por energía (umbral = 4 × ruido del lugar, medido en los primeros 0,3 s) → ganancia automática → Whisper `base` (int8, CPU; contexto con preguntas de ejemplo: frente a una lista de palabras y a nada, dio más aciertos en las 306 preguntas habladas) → correcciones del tema → `consultas` → Piper (es_MX). Evaluación: cada pregunta de evaluación se sintetiza con Piper, se le puede sumar ruido rosa a una relación señal/ruido dada y se transcribe.

## 5. Estado del proyecto

| Componente | Implementado | Verificado | Cómo se verificó / qué falta |
|---|---|---|---|
| Carga, preprocesamiento, espacios de color | ✅ | ✅ sintético | Notebook ejecutado de principio a fin |
| Segmentación, watershed, conteo | ✅ | ✅ sintético · ✅ 1 foto real por fruta | Sintético: 7/7 tomates. Foto real de tomates: F1 = 0.86 (6/8, 0 falsos; antes 0.77). Los 2 perdidos están tapados más de la mitad. **Ajustado con una sola foto: falta validar con fotos nuevas** |
| Características y reglas de madurez | ✅ | ✅ sintético · ✅ foto real | Sintético 7/7. Foto real de tomates: 6/6 frutos detectados con la etapa anotada (Verde 2, Pintón 1, Maduro 3) |
| Perfil banano | ✅ | ✅ sintético · ✅ 1 foto real | Foto real (`bananos_separados.jpeg`): 4/4, 0 falsos (F1 = 1.00). Bananos pegados: no se separan. **Falta probar bananos verdes y amarillos sin manchas** |
| SVM / k-NN / árbol | ✅ | ⏳ | Requiere etiquetas reales en `data/etiquetas_madurez_<fruta>.csv` |
| Calibración intrínseca | ✅ | ✅ sintético | Recupera f con error < 2 % (RMS ≈ 0.1 px) |
| `stereoCalibrate` (cámaras distintas) | ✅ | ✅ sintético | Línea base recuperada 100,0 mm (real 100) con f distintas |
| Pose por tablero / matriz esencial | ✅ | ✅ sintético · ❌ par real | Sintético: línea base ±3 %, error epipolar < 1 px. Primer par real (iPhone 15) inservible: el celular giró 21° entre fotos. **Repetir el par** |
| Calibración aproximada sin tablero (focal del EXIF/ficha) | ✅ | ✅ sintético | Sin tablero: profundidad ≈ +4 %, diámetro ~±10 % |
| PC + celular sin tablero (FOV + matriz esencial, K distinta por cámara) | ✅ | ✅ sintético · ⏳ DroidCam | Sintético con f = 900 y 1050 px: Z ±6 %, error epipolar < 1 px. Falta capturar con DroidCam |
| Rectificación + SGBM + profundidad | ✅ | ✅ sintético | Plano a distancia conocida: Z ±2 %; cadena completa: Z ±5 %, diámetro ±8 % |
| Captura PC + celular | ✅ | ✅ webcam · ⏳ celular | Webcam del PC probada con `probar_camara.py` (720p a 8 FPS, 480p a 30 FPS). Falta conectar el celular |
| Evaluación (conteo, P/R, confusión, errores) | ✅ | ✅ | `herramientas/evaluar_reconocedor.py` (validación cruzada por foto); falta comparar los cm con medidas de regla (`data/medidas_reales.csv`) |
| Medida con la cédula | ✅ | ✅ sintético · ✅ 43 fotos reales | Sintético: disco de 60 mm medido ±3 %, escala de la tarjeta ±2 % con giros de 0°, 8° y 85°, tapada en parte por un fruto y con la foto inclinada. Real: cédula hallada en las 43 fotos con cédula (también con un tomate encima o la foto inclinada) y en ninguna de las 75 sin cédula; los mismos 5 tomates fotografiados 7 veces dan el mismo diámetro ±1.5 %. Tapar los datos de la cédula no cambia la escala (≤ 0.013 %). **Falta comparar con regla** |
| Preguntas en lenguaje natural | ✅ | ✅ 306 preguntas | En tres grupos de preguntas nuevos, medidos antes de ajustar las reglas con ellos: 95.6 % (n = 68), 89.2 % (n = 65) y 90.3 % (n = 62) entendidas y respondidas con los datos correctos; corregidos esos errores, las 306 pasan (pruebas automáticas); escritas sin tildes, en mayúsculas o con un error de tipeo, también el 100 %. Es un sistema de reglas: una forma de preguntar muy distinta puede no entenderse (entonces lo dice y da ejemplos) |
| Preguntas por voz | ✅ | ✅ voz sintética · ⏳ personas | Con las 306 preguntas de evaluación dichas por una voz sintética, Whisper + las reglas responden con los datos correctos el **97,1 %** (297/306) sin ruido y el **97,7 %** (299/306) con ruido de fondo (señal/ruido 15 dB, como un salón con murmullo); transcribe en ~0,5 s. Probado también por el aire (parlante → micrófono del portátil): graba y transcribe, aunque el supresor de eco de Windows corta parte del sonido del propio parlante. **Falta probar con personas en el salón** |
| Reconocimiento por objeto (frutas mezcladas, no_fruta) | ✅ | ✅ fotos no vistas | 13 fotos reales con frutas mezcladas, con un modelo que no las vio: 60/66 frutos bien (91 %), 6 objetos de más. Ver la tabla "Reconocimiento" abajo |

"Sintético" = imágenes generadas por las pruebas en `tests/` con geometría y colores conocidos. Comprueban que el código calcula correctamente; **no son resultados del sistema sobre tomates reales**.

**Limitación conocida:** los parámetros morfológicos están en píxeles a `lado_max = 1280`. En las pruebas sintéticas, los tomates verdes de ~55 px de diámetro (frutos lejanos o pequeños en la imagen) no fueron detectados, mientras que los de ~70 px o más sí; los rojos se detectaron en todas las escalas probadas. Con fotos reales probablemente haya que ajustar `kernel_apertura_verde`, `textura_max_verde` y los umbrales de Canny.

### Reconocimiento (medido con fotos que el modelo NO vio al entrenar)

`herramientas/evaluar_reconocedor.py`. Un fruto está bien si un objeto aceptado lo cubre con IoU ≥ 0.5 y la fruta coincide; las escenas sintéticas solo entran al entrenamiento si ninguna de sus fotos de origen está en la prueba.

**1. Frutas mezcladas en fotos reales** (13 fotos sobre la mochila con cédula: tomates, manzanas rojas y verdes, mangos y plátanos sobremaduros, a veces tocándose). Prueba exigente (`--retener cedula_mezcla_,cedula_juntas_`): el modelo se entrena **sin ninguna** de esas 13 fotos ni las escenas sintéticas hechas con ellas.

| Fruta | Anotados | Bien reconocidos | Precisión | Recall | F1 |
|---|---|---|---|---|---|
| Tomate | 13 | 13 | 0.93 | 1.00 | **0.96** |
| Mango | 16 | 16 | 0.80 | 1.00 | **0.89** |
| Banano/plátano | 8 | 7 | 0.88 | 0.88 | **0.88** |
| Manzana | 29 | 24 | 0.86 | 0.83 | **0.84** |
| **Total** | 66 | **60** | 0.86 | 0.91 | **0.88** |

6 objetos de más; madurez 100 % (n = 20). El reconocedor anterior (1 de diciembre) daba 45/66 y 9 objetos de más en estas mismas fotos. El error que queda: 4 manzanas verdes grandes tomadas por mango (en el entrenamiento solo había manzanas verdes más pequeñas).

**2. Todas las fotos reales** (validación cruzada por foto, 5 grupos: cada foto se prueba con un modelo que no la vio, pero sí vio otras fotos de los mismos frutos; es el caso de tomar una foto nueva de las frutas del proyecto):

| Origen de las fotos | Fotos | Frutos | Bien reconocidos | No detectados | Confundidos | Objetos de más |
|---|---|---|---|---|---|---|
| Mezcladas reales, con cédula | 13 | 66 | **63** | 2 | 1 | 3 |
| Propias con cédula, una fruta | 30 | 109 | **107** | 1 | 1 | 2 |
| Propias sin cédula (DroidCam, mochila) | 27 | 107 | 99 | 8 | 0 | 9 |
| Wikimedia Commons | 40 | 91 | 54 | 33 | 4 | 39 |
| Otras de internet (montones) | 4 | 33 | 14 | 15 | 4 | 13 |

Por fruta (todas): tomate F1 0.93 · mango 0.83 · banano 0.82 · manzana 0.70. Madurez de los frutos bien reconocidos con etapa anotada: **98 %** (82 de 84).

**3. Escenas sintéticas con frutas mezcladas** (`--mezclas`: 64 escenas armadas solo con frutos y fondos de fotos que el modelo no vio): 207/232 frutos bien, F1 **0.88** (manzana 0.91, banano 0.90, tomate 0.90, mango 0.75); madurez 97 %.

**Lectura honesta:** en el escenario del proyecto (fotos propias, con o sin cédula) el sistema reconoce casi todos los frutos y casi no acepta objetos que no son fruto, también con frutas mezcladas y tocándose. Las fotos de un mismo lote muestran los MISMOS frutos movidos de lugar, así que la prueba exigente (1) es la más realista para frutos nuevos. Las fotos de internet (montones apretados, frutos que llenan la foto, otras luces) siguen siendo difíciles. Con frutos de otros tamaños o variedades conviene agregar fotos propias (`entrenar_con_fotos.py`). *Nota:* hasta el 2 de diciembre el evaluador tomaba mal la escala de las cajas anotadas en fotos de más de 1280 px (contaba como fallos frutos bien detectados); las cifras de internet publicadas antes estaban subestimadas.

## 6. Archivos de referencia para la evaluación (opcionales)

| Archivo | Columnas |
|---|---|
| `data/etiquetas_madurez_<fruta>.csv` | Lo genera el Notebook; llenar `categoria_real` con una etapa del perfil |
| `data/anotaciones_cajas.csv` | `imagen,x,y,w,h,categoria,fruta` (píxeles de la foto original). `fruta`: tomate, banano, mango, manzana, `no_fruta` (ejemplo negativo) o `ignorar` (objeto ambiguo); `categoria`: etapa de madurez (opcional) |
| `data/entrenamiento/creditos.csv` | Origen, autor y licencia de cada foto de Wikimedia Commons (CC0 / dominio público / CC BY / CC BY-SA) |
| `data/medidas_reales.csv` | `imagen,id,diametro_real_mm,profundidad_real_mm` |
