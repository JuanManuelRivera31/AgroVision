# AgroVisión — Guía de instalación y de prueba

Sistema en **Python + OpenCV clásico** que, a partir de una foto, **reconoce cada fruto por separado** (aunque haya varias frutas mezcladas), **cuenta** los frutos, clasifica su **madurez** y mide su **tamaño en centímetros usando la cédula** como referencia. Los objetos que no son fruto (mesa, silla, caja, tela) se descartan. Sobre el resultado se pueden hacer **preguntas en español** («¿cuántas manzanas maduras hay?», «¿cuánto mide el plátano?»), sin internet.

**Frutas con las que trabaja:** 🍅 **tomate** · 🍌 **banano / plátano** · 🥭 **mango** · 🍎 **manzana**
(cada una tiene su perfil en `perfiles/<fruta>.json`).

**Contenido de esta guía**

1. [Opción rápida: ver resultados sin instalar nada](#1-opción-rápida-ver-resultados-sin-instalar-nada)
2. [Requisitos del computador](#2-requisitos-del-computador)
3. [Instalación paso a paso](#3-instalación-paso-a-paso) (Python → proyecto → `INSTALAR.bat` → verificar)
4. [Probar el sistema SIN celular](#4-probar-el-sistema-sin-celular)
5. [Probar CON el celular (DroidCam)](#5-probar-con-el-celular-droidcam)
6. [Usar el notebook en VS Code (opcional)](#6-usar-el-notebook-en-vs-code-opcional)
7. [Problemas frecuentes](#7-problemas-frecuentes)
8. [Qué hay en la carpeta](#8-qué-hay-en-la-carpeta)

---

## 1. Opción rápida: ver resultados sin instalar nada

Abra el archivo **`AgroVision_resultados.html`** con cualquier navegador (Chrome, Edge…). Es el notebook ya ejecutado, con todas las gráficas y el análisis. No necesita Python ni internet.

Si además quiere **ejecutar** el sistema, siga desde la sección 2.

---

## 2. Requisitos del computador

| Requisito | Detalle |
|-----------|---------|
| Sistema operativo | **Windows 10 u 11** de 64 bits |
| Espacio libre | ~3 GB (el proyecto ~90 MB + las librerías ~1.5 GB) |
| Memoria RAM | 4 GB o más (recomendado 8 GB) |
| Internet | Solo **durante la instalación** (descarga ~500 MB). Después funciona sin internet. |
| Permisos | No hace falta ser administrador |
| Para tomar fotos en vivo (opcional) | Un celular con la app **DroidCam** y una red Wi-Fi compartida con el PC |

**Qué se instala en total**

| # | Qué | Para qué | ¿Obligatorio? |
|---|-----|----------|---------------|
| 1 | **Python 3.12** | Ejecuta todo el sistema | **Sí** |
| 2 | Librerías de `requirements.txt` (OpenCV, NumPy, scikit-learn, pandas, matplotlib, Jupyter, pytest…) | El análisis de imágenes, el notebook y las pruebas | **Sí** — las instala `INSTALAR.bat` solo |
| 3 | App **DroidCam** (en el celular) | Usar el celular como cámara | Solo para fotos en vivo |
| 4 | VS Code + extensiones *Python* y *Jupyter* | Abrir el notebook en VS Code | No (hay alternativa en el navegador) |

---

## 3. Instalación paso a paso

### Paso 1 — Instalar Python 3.12

1. Entre a <https://www.python.org/downloads/> y descargue **Python 3.12** (botón “Download Python 3.12.x”; sirve cualquier 3.12; también funcionan 3.10, 3.11 y 3.13).
2. Ejecute el instalador. En la **primera pantalla**:
   * ✅ Marque la casilla de abajo **“Add python.exe to PATH”** (¡importante!).
   * Pulse **“Install Now”**.
3. Al final pulse, si aparece, **“Disable path length limit”** (evita errores con rutas largas) y luego **Close**.
4. **Verifique:** abra el menú Inicio, escriba `cmd`, abra “Símbolo del sistema” y escriba:

   ```
   python --version
   ```

   Debe responder algo como `Python 3.12.10`.

   > Si dice *“Python was not found; run without arguments to install from the Microsoft Store”*: abra *Configuración → Aplicaciones → Configuración avanzada de aplicaciones → Alias de ejecución de aplicaciones* y **desactive** los alias “python.exe” y “python3.exe”. Luego cierre y abra de nuevo el símbolo del sistema. (`INSTALAR.bat` usa además el lanzador `py`, que no tiene este problema.)

### Paso 2 — Descomprimir el proyecto

1. Copie `AgroVision_entrega.zip` al **Escritorio** (o a `C:\`).
2. Clic derecho → **Extraer todo…** → **Extraer**. (No lo ejecute desde dentro del zip: tiene que estar extraído.)
3. Debe quedar una carpeta `AgroVision` que contiene `INSTALAR.bat`, `EJECUTAR.bat`, `celular.txt`, etc.

> ⚠️ Use una **ruta corta** (`C:\Users\...\Desktop\AgroVision` o `C:\AgroVision`). Con carpetas dentro de carpetas muy largas, Windows puede fallar al instalar las librerías.
>
> Si descargó el zip de internet/Drive y Windows bloquea los archivos: clic derecho en el zip → *Propiedades* → marque **Desbloquear** → *Aceptar*, y extraiga de nuevo.

### Paso 3 — Ejecutar `INSTALAR.bat` (una sola vez)

1. Entre a la carpeta `AgroVision` y haga **doble clic en `INSTALAR.bat`**.
2. Si Windows muestra *“Windows protegió su PC”* (SmartScreen): pulse **“Más información” → “Ejecutar de todas formas”**. El archivo es solo un script de texto; puede abrirlo con el Bloc de notas para comprobarlo.
3. Se abre una ventana negra y hace esto, **sin que usted escriba nada**:

   | Lo que ve | Qué está haciendo | Tarda |
   |-----------|-------------------|-------|
   | `Python encontrado: Python 3.12.x` | Busca Python (prefiere 3.12) | segundos |
   | `Creando entorno virtual .venv ...` | Crea una carpeta `.venv` con un Python aislado solo para este proyecto | ~30 s |
   | `Instalando librerias ...` (muchas líneas “Downloading / Using cached”) | Descarga e instala las librerías de `requirements.txt` | 3–8 min |
   | `Registrando el kernel de Jupyter ...` | Deja listo el notebook | segundos |
   | `Verificando con las pruebas automaticas ...` | Corre las 67 pruebas | ~3 min |
   | **`Todas las pruebas pasaron.`** | Todo funciona | — |
   | `Instalacion terminada.` | Fin. Pulse una tecla para cerrar la ventana | — |

   **No cierre la ventana** hasta ver “Instalacion terminada”.

### Paso 4 — Comprobar que quedó bien

Debe haber cumplido las tres cosas:

* ✅ La ventana dijo **“Todas las pruebas pasaron.”**
* ✅ Existe la carpeta **`.venv`** dentro de `AgroVision`.
* ✅ Al hacer doble clic en `EJECUTAR.bat` aparece el menú con 5 opciones (sección 4).

Si algo falló, vaya a la [sección 7](#7-problemas-frecuentes).

<details>
<summary><b>Instalación manual</b> (equivalente, por si prefiere la terminal)</summary>

Abra PowerShell **dentro de la carpeta del proyecto** (en el Explorador, entre a `AgroVision`, haga clic en la barra de direcciones, escriba `powershell` y ENTER) y ejecute:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m pytest -q
```

No hace falta “activar” el entorno: todos los comandos de esta guía llaman directamente a `.\.venv\Scripts\python`.
</details>

---

## 4. Probar el sistema SIN celular

Esto es lo mínimo para evaluar el trabajo. Haga **doble clic en `EJECUTAR.bat`**:

```
 1  Ver el sistema SIN camara (abre el notebook en el navegador)
 2  Analizar una foto guardada y preguntarle POR VOZ
 3  Tomar una foto con el celular (DroidCam) y preguntarle POR VOZ
 4  Correr las pruebas automaticas
 5  Preguntar POR VOZ sobre una foto (manos libres: solo hablar)
 6  Preguntar ESCRIBIENDO sobre una foto (chat)
 7  Salir
```

### Opción 2 — Analizar una foto (la más directa)

Escriba **2**, ENTER, y luego el nombre de una foto (o **solo ENTER** = la foto más reciente, p. ej. la que acaba de tomar con el celular). Recomendadas:

| Foto | Escriba este nombre | Resultado esperado |
|-------|---------------------|--------------------|
| 🍅🍎🥭🍌 Las 4 frutas juntas, con cédula (foto real) | `cedula_juntas_3.jpeg` | 1 tomate, 2 manzanas (verde y roja), 1 mango y 1 plátano sobremaduro, cada uno con su madurez y medida |
| 🥭🍌 Mangos y plátanos negros tocándose (foto real) | `cedula_mezcla_7.jpeg` | 2 mangos y 2 plátanos sobremaduros |
| 🍅🍎 Tomates y manzanas rojas (foto real) | `cedula_mezcla_2.jpeg` | 3 tomates y 3 manzanas |
| 🍌 Plátanos sobre la mesa, con cédula | `cedula_banano_mesa_2.jpeg` | 5 plátanos (2 maduros, 1 sobremaduro, 2 verdes), **nada de la madera de la mesa**, largos de 15 a 23 cm |
| 🍅 Tomates en la caja, con cédula | `cedula_tomate_caja_1.jpeg` | 5 tomates (4 maduros, 1 pintón), 5.4 a 6.6 cm |
| 🍅 Tomates sobre tela, con cédula | `cedula_tomate_tela_1.jpeg` | 5 tomates (4 maduros, 1 pintón) |
| 🥭 Mangos sobre la mochila (sin cédula: cm aproximados) | `mango_mochila_1.jpeg` | 3 mangos |
| 🥭 Mangos (sin cédula: cm aproximados) | `mango.jpeg` | 3 mangos (pintón) |
| 🍎 Manzanas (foto de internet) | `manzanas.jpg` | 18 frutos, casi todos manzana |

Las fotos `cedula_*` y las escenas sintéticas `mezcla_*` solo están en el computador donde se tomaron: llevan la cédula y **no se suben a GitHub**. En una copia descargada de GitHub use las demás (`mango_mochila_1.jpeg`, `mango.jpeg`, `manzanas.jpg`, `foto_2026*.png`) o tome una foto nueva con la cédula.

Se imprime en la terminal:

```
Frutas          : 5 BANANO  (reconocidas solas)          <- no hay que elegir la fruta
Frutos contados : 5
Medida          : con la cédula de referencia (8.56 x 5.40 cm); celular a ~34 cm de la mesa
  BANANO   : Verde 2   Pintón 0   Maduro 2   Sobremaduro 1   | largo medio 19.1 cm
 #  Fruta    Madurez      Largo x grosor (cm)  Diám. (cm) Tamaño   Seguridad   <- una fila por fruto
```

y se abre una ventana con cada fruto (número, fruta, madurez y medida) y la cédula marcada (ciérrela con cualquier tecla o con la X). La imagen también queda guardada en `resultados/detecciones/`. Si en la foto no está la cédula, el resumen avisa que la medida es **aproximada**.

Lo mismo, directo por terminal (sin el menú):

```powershell
.\.venv\Scripts\python herramientas\analizar_foto.py cedula_banano_mesa_2.jpeg
```

### Opción 1 — El notebook completo

Escriba **1**, ENTER. Se abre el navegador con `AgroVision.ipynb` (sin usar cámara). Dentro del notebook: menú **Cell → Run All** (o *Kernel → Restart & Run All*). Tarda ~25 s y muestra el análisis completo con gráficas: frutos reconocidos y candidatos descartados (sección 1.2), segmentación, madurez, medida con la cédula, evaluación y tiempos. Analiza la última foto guardada en `data/imagenes/`.

Para analizar otra foto en el notebook, cambie en la primera celda de código `NOMBRE_IMAGEN = None` por, por ejemplo, `NOMBRE_IMAGEN = "cedula_banano_mesa_2.jpeg"`.

### Opción 5 — Preguntas POR VOZ sobre una foto

Escriba **5**, ENTER, y el nombre de una foto (p. ej. `cedula_juntas_1.jpeg`; **solo ENTER** = la más reciente). Se analiza la foto, el sistema dice «Listo...» y queda **escuchando**: haga la pregunta en voz alta y espere la respuesta, que se oye por los parlantes y se ve en pantalla. Diga **salir** para terminar (o Ctrl+C). Las opciones **2** y **3** hacen lo mismo después de analizar una foto guardada o una foto nueva del celular, pero hay que presionar **ENTER** antes de hablar (o escribir la pregunta): es lo más seguro en un salón con ruido.

* Requisitos: micrófono y parlantes (los del portátil sirven) y haber ejecutado `INSTALAR.bat` **con internet** una vez (descarga ~200 MB de modelos de voz; después funciona sin internet).
* Consejos: hable a 30-50 cm del micrófono, con frases cortas, cuando vea `(escuchando...)`. Si aparece «se oye muy bajo», suba el volumen del micrófono en Windows (Configuración > Sistema > Sonido > Entrada).
* Otro micrófono (p. ej. unos audífonos con micrófono): `.\.venv\Scripts\python herramientas\preguntar.py --dispositivos` los lista; luego agregue `--microfono <número o parte del nombre>`.
* La **opción 6** es la misma conversación escribiendo (chat).

Directo por terminal:

```powershell
.\.venv\Scripts\python herramientas\preguntar.py cedula_juntas_1.jpeg --manos-libres   # solo hablar
.\.venv\Scripts\python herramientas\preguntar.py cedula_juntas_1.jpeg --voz            # ENTER y hablar
.\.venv\Scripts\python herramientas\preguntar.py cedula_juntas_1.jpeg                  # escribiendo
.\.venv\Scripts\python herramientas\preguntar.py mango_mochila_1.jpeg -p "¿cuántos mangos hay?" -p "¿cuál es el más grande?"
```

Preguntas de ejemplo (funcionan sin tildes, en mayúsculas o con errores de escritura):

| Para saber... | Escriba, por ejemplo |
|---|---|
| Cuántos hay | ¿cuántas frutas hay? · ¿cuántas manzanas maduras hay? · ¿cuántos plátanos no están maduros? · ¿cuántos miden más de 10 cm? |
| Qué hay | ¿qué frutas hay? · ¿cuáles están verdes? · ¿hay algún mango pintón? · lista los frutos con su madurez |
| Medidas | ¿cuánto mide el plátano? · diámetro promedio de los tomates · ¿qué tan grande es la manzana verde? |
| El mayor / menor | ¿cuál es la fruta más grande? · ¿el plátano más largo? · ¿cuál es el más maduro? · ¿cuál está más a la derecha? |
| Madurez | ¿en qué estado está el mango? · ¿el tomate está maduro? · ¿qué porcentaje está maduro? |
| Decidir | ¿cuál debo comer primero? · ¿cuáles se pueden guardar? · ¿hay más manzanas que tomates? |
| Un fruto | ¿dónde está la manzana verde? · háblame del fruto 3 · ¿qué tan seguro estás del mango? |
| La foto | resume la foto · ¿cómo mediste? · ¿hay frutos cortados por el borde? |

Por voz, con las 306 preguntas de evaluación dichas por una voz sintética, Whisper + las reglas responden con los datos correctos el **97,1 %** (297/306) sin ruido y el **97,7 %** (299/306) con ruido de fondo (señal/ruido 15 dB, como un salón con murmullo); transcribe en ~0,5 s. Recuerda de qué se hablaba: «¿cuántos mangos hay?» y luego «¿y cuánto miden?» o «¿dónde está?». Lo que el sistema no mide (el peso) o no reconoce (otras frutas) lo dice; nunca inventa un número. Con «ayuda» muestra ejemplos.

### Opción 4 — Las pruebas automáticas

Corre las 67 pruebas (`tests/`, ~3 min). Deben pasar todas (en una copia de GitHub, las que usan las fotos con cédula se saltan).

---

## 5. Probar CON el celular (DroidCam)

La cámara del celular se transmite por Wi-Fi al PC. **No se necesita ningún tablero de calibración.** Es opcional: todo lo anterior funciona sin celular. El celular **solo es la cámara**: las preguntas se hacen hablándole al **micrófono del PC** y el PC responde por sus parlantes.

### Paso a paso: foto con el celular y preguntas por voz (opción 3)

1. **Celular:** abra la app **DroidCam**, con el celular en la **misma red Wi-Fi que el PC**. Deje la app abierta y con la pantalla encendida. Fíjese en la **WiFi IP** que muestra (p. ej. `192.168.1.5`).
2. **Mesa:** ponga los frutos y la **cédula** al lado (para medir en cm). Sostenga o apoye el celular mirando hacia abajo, con todo dentro de la imagen.
3. **PC:** doble clic en **`EJECUTAR.bat`** → escriba **3** → ENTER.
4. Si el celular no responde en 3 segundos (por ejemplo, porque cambió de red y la IP es otra), el programa lo dice y pide la IP: escriba la **WiFi IP** de la app y ENTER. Queda guardada para la próxima vez.
5. Se abre la **ventana de la cámara** con el video del celular. Haga **clic en ella** y presione **ESPACIO** para tomar la foto. Luego **g** = guardarla (o **r** = repetirla).
6. En unos segundos aparece el **resumen** en la ventana negra y se abre la **ventana del resultado** (cada fruto numerado, con su madurez y medida). Mírela y ciérrela con **cualquier tecla o la X**.
7. El PC dice **«Listo. Pregúnteme lo que quiera...»**. Haga clic en la **ventana negra**, presione **ENTER**, haga la pregunta en voz alta (p. ej. «¿cuántas manzanas hay?») y quédese callado un segundo. Aparece «Usted dijo: ...» y el PC responde en voz alta.
8. Repita el paso 7 con cada pregunta. Para terminar: **ENTER** y diga **«salir»** (o escriba `salir`). Espere el mensaje «Listo: el análisis completo...» y presione una tecla para volver al menú.

Para volver a preguntar después sobre la misma foto: opción **5** (solo hablar) o **2**, y en el nombre de la foto **solo ENTER** (= la más reciente). La foto queda en `data/imagenes/foto_AAAAMMDD_HHMMSS.png` con la cédula tapada, y la imagen del resultado en `resultados/detecciones/`. Estas fotos nuevas **no se suben a GitHub** (`.gitignore`).

**Plan B, sin DroidCam:** tome la foto con la cámara normal del celular, pásela al PC (WhatsApp Web, correo o cable) y guárdela en `data\imagenes` con un nombre que empiece por `cedula_` (p. ej. `cedula_prueba_1.jpg`: así no se sube a GitHub). Luego `EJECUTAR.bat` → opción **2** → solo ENTER.

### 5.1 Preparar el celular

1. Instale la app **DroidCam** (App Store en iPhone, Play Store en Android; es gratis).
2. Conecte el celular a la **misma red Wi-Fi que el PC**.
3. Abra la app. En pantalla muestra algo así:

   ```
   WiFi IP:          172.27.29.21
   DroidCam Port:    4747
   ```

   Deje la app **abierta y con la pantalla encendida** mientras trabaja.

### 5.2 Decirle la IP al sistema

La **IP cambia cada vez que cambia de red** (casa, universidad, zona Wi-Fi del celular). Hay que mirar la que muestra la app **en ese momento**.

**No hace falta editar nada:** `EJECUTAR.bat` → opción **3** usa la IP guardada en `celular.txt`. Si el celular no responde (en 3 segundos), **pide la IP** que muestra la app y, si funciona, la guarda en `celular.txt` para la próxima vez. También se puede escribir a mano en `celular.txt` (Bloc de notas), **solo la IP** en una línea, sin `http://`:

```
172.27.29.21
```

### 5.3 El comando de la terminal explicado

El comando completo, con la IP incluida, es:

```powershell
.\.venv\Scripts\python herramientas/tomar_foto.py http://172.27.29.21:4747/video
```

| Parte | Significado |
|-------|-------------|
| `.\.venv\Scripts\python` | El Python del proyecto (el del entorno `.venv` que creó `INSTALAR.bat`) |
| `herramientas/tomar_foto.py` | El programa que abre la cámara, toma la foto y la analiza |
| `http://172.27.29.21:4747/video` | La **dirección del video del celular**: `172.27.29.21` es la **IP** de la app, `4747` el puerto de DroidCam y `/video` la ruta de la imagen |

Con `celular.txt` configurado basta con:

```powershell
.\.venv\Scripts\python herramientas\tomar_foto.py
```

Y estas dos formas son equivalentes (útiles para una IP puntual sin editar el archivo):

```powershell
.\.venv\Scripts\python herramientas\tomar_foto.py 172.27.29.21
.\.venv\Scripts\python herramientas\tomar_foto.py http://172.27.29.21:4747/video
```

**Dónde escribirlo:** en PowerShell **abierto en la carpeta del proyecto** (en el Explorador, dentro de `AgroVision`, clic en la barra de direcciones, escriba `powershell`, ENTER; o en VS Code: *Terminal → Nueva terminal*).

**Prueba rápida de la IP:** escriba `http://172.27.29.21:4747/video` (con su IP) en el navegador del PC. Si se ve el video del celular, la IP está bien. (Ciérrelo después: DroidCam solo admite **un** cliente a la vez.)

### 5.4 Tomar la foto

| Tecla | Acción |
|-------|--------|
| **ESPACIO** | Toma la foto (queda congelada) |
| **g** o **ENTER** | Guardarla |
| **r** | Repetirla |
| **q** | Cancelar |

Antes de presionar las teclas, haga **clic en la ventana de la cámara** (si no, las teclas van a otra ventana). Al guardar, el sistema **analiza solo**: imprime el resumen en la terminal, muestra la ventana con los frutos medidos (ciérrela con cualquier tecla o con la X) y escribe el análisis completo con gráficas en `AgroVision.ipynb`. La foto queda en `data/imagenes/foto_*.png`.

**Para que los centímetros salgan bien: ponga la cédula junto a los frutos** (o cualquier tarjeta de 8.56 x 5.40 cm), sobre la misma mesa y plana, de preferencia **completa** (se tolera que un fruto le tape una esquina o que la foto salga algo inclinada). La foto se guarda con los datos de la cédula **tapados** (nombre, número, foto y QR); la medida no cambia. Celular mirando hacia abajo (no hace falta una altura fija: la cédula da la escala), frutos completos dentro de la foto, buena luz, fondo liso, frutos separados o apenas tocándose. Se pueden **mezclar frutas** en la misma foto. Sin la cédula, los cm son aproximados (supone el celular a 27 cm de la mesa) y el resumen lo advierte.

### 5.5 Seguir entrenando con sus fotos

El reconocimiento mejora con fotos tomadas con la misma cámara y en el mismo lugar. Ya hay fotos propias de las 4 frutas y de frutas mezcladas; **lo que más ayuda ahora: fotos con frutas DISTINTAS a las ya fotografiadas** (otras manzanas, tomates de otros tamaños, plátanos amarillos y verdes junto a otras frutas) y en otros fondos (mesa, silla, tela). Tome 5 a 10 fotos con la cédula y luego:

```powershell
.\.venv\Scripts\python herramientas\entrenar_con_fotos.py --fruta manzana data\imagenes\foto_20261201_*.png
.\.venv\Scripts\python herramientas\entrenar_con_fotos.py --fruta mezcla data\imagenes\foto_mezcla.png
```

Para cada foto se ve una ventana con las cajas propuestas y en la terminal se responde: ENTER = todas bien; `1 3 4` = solo esas son fruta; `2=mango 5=x` = corregir la fruta de una caja (x = no es fruta); `s` = saltar la foto. Al final reentrena solo (1-2 min).

### 5.6 Alternativa sin IP: DroidCam Client (USB o Wi-Fi)

1. Instale *DroidCam Client* en el PC (<https://www.dev47apps.com/>) y pulse **Start**.
2. Use el índice de cámara en vez de la IP:

```powershell
.\.venv\Scripts\python herramientas\probar_camara.py --listar     # ver qué índices hay
.\.venv\Scripts\python herramientas\tomar_foto.py 1               # normalmente el celular es 1
```

---

## 6. Usar el notebook en VS Code (opcional)

1. Instale VS Code y las extensiones **Python** y **Jupyter**.
2. *Archivo → Abrir carpeta* → `AgroVision`; abra `AgroVision.ipynb`.
3. Arriba a la derecha, **Seleccionar kernel → Python Environments →** el que dice **`.venv`** (o “Python (AgroVision)”).
4. **Si no tiene celular**, en la primera celda de código cambie `TOMAR_FOTO = True` por `TOMAR_FOTO = False` (si no, intenta abrir la cámara y espera ~15 s antes de seguir con la última foto; no se rompe, solo se demora).
5. *Ejecutar todo*.

---

## 7. Problemas frecuentes

| Síntoma | Causa y solución |
|---------|------------------|
| `INSTALAR.bat`: **“No se encontró Python”** | Instale Python 3.12 marcando **Add python.exe to PATH** (paso 1) y repita. |
| `python --version` dice *“Python was not found… Microsoft Store”* | Desactive los alias de ejecución de `python.exe` (ver paso 1). |
| Falla `pip install` por internet | Revise la conexión (proxy/firewall de la universidad) y repita `INSTALAR.bat`: continúa donde quedó. |
| `pip` dice **“No such file or directory … Long Path”** | La carpeta está en una ruta muy larga: muévala al Escritorio o a `C:\AgroVision`, borre `.venv` y repita. |
| Su Python es muy nuevo/viejo y falla | Instale Python 3.12, borre la carpeta `.venv` y repita `INSTALAR.bat`. |
| Windows no deja abrir los `.bat` | Clic derecho en el zip → Propiedades → **Desbloquear**; o “Más información → Ejecutar de todas formas”. |
| “No llega imagen del celular: ... no responde” | 1) La app DroidCam debe estar **abierta y en primer plano**. 2) PC y celular en la **misma Wi-Fi**. 3) Escriba la IP que muestra la app **ahora** cuando el programa la pida. 4) Pruebe la URL en el navegador del PC. |
| “... rechazó la conexión” | El celular sí está en la red, pero la app DroidCam está cerrada (o muestra otro puerto): ábrala. |
| Las teclas (ESPACIO, g) no hacen nada | Haga **clic en la ventana de la cámara** primero. Para hablar, en cambio, haga clic en la **ventana negra** y presione ENTER. |
| En la Wi-Fi de la universidad no conecta | Esas redes suelen aislar los dispositivos entre sí. Active la **zona Wi-Fi (hotspot) del celular**, conecte el PC a ella y use la IP que muestre DroidCam. |
| Funciona una vez y luego no | DroidCam acepta **un solo cliente**: cierre `tomar_foto.py`, el navegador con el video y DroidCam Client antes de abrir otra cosa. |
| El firewall de Windows pregunta algo | Permita Python en **redes privadas**. |
| No veo la ventana de la cámara | Búsquela en la barra de tareas; a veces Windows la deja detrás. |
| El notebook no encuentra el kernel (VS Code) | Seleccione el intérprete `.venv`. Con `EJECUTAR.bat` opción 1 no hace falta. |
| VS Code no recarga el notebook tras `tomar_foto.py` | Ciérrelo y ábralo de nuevo. |
| Una prueba falla con otras versiones de librerías | Use exactamente `requirements.txt` en un `.venv` nuevo (versiones fijadas). |

---

## 8. Qué hay en la carpeta

| Ruta | Contenido |
|------|-----------|
| `INSTALAR.bat`, `EJECUTAR.bat` | Instalación y menú con doble clic |
| `celular.txt` | **IP del celular (DroidCam)**: la opción 3 la pide y la guarda sola cuando cambia de red |
| `AgroVision.ipynb` | Notebook principal (análisis completo con gráficas) |
| `AgroVision_resultados.html` | El mismo notebook ya ejecutado, para verlo sin instalar |
| `INSTALACION_Y_USO.md` | Esta guía |
| `requirements.txt` | Librerías con versiones exactas |
| `agrovision/` | Código del sistema (segmentación, reconocimiento por objeto, cédula y medidas, madurez, estéreo) |
| `perfiles/` | Un `.json` por fruta: tomate, banano, mango, manzana |
| `herramientas/` | `tomar_foto.py` (cámara), `analizar_foto.py` (foto guardada), `entrenar_con_fotos.py` (seguir entrenando), `evaluar_reconocedor.py` (medir), `preguntar.py` (preguntas en español, escritas o por voz), `evaluar_consultas.py` y `evaluar_voz.py` (medir las respuestas), `ocultar_cedula.py` (tapar los datos de la cédula en fotos copiadas a mano), `probar_camara.py` |
| `data/imagenes/` | Fotos de prueba y de referencia (`cedula_*`: fotos propias con la cédula) |
| `data/entrenamiento/` | Fotos solo para entrenar: Wikimedia Commons (créditos en `creditos.csv`) y escenas mezcladas sintéticas (`mezclas/`) |
| `data/anotaciones_cajas.csv` | Cajas de cada fruto anotado (y de objetos que no son fruto) con su fruta y madurez |
| `modelos/` | Reconocedor de frutas entrenado y caché de objetos medidos |
| `resultados/` | Imágenes y CSV generados por el análisis |
| `tests/` | 67 pruebas automáticas (14 de las preguntas en lenguaje natural, 9 de la voz y 4 del flujo con el celular) |
| `README.md`, `PROGRESO.md` | Documentación técnica completa y bitácora del proyecto |
