@echo off
rem ============================================================
rem  AgroVision - menu de ejecucion (doble clic)
rem ============================================================
chcp 65001 >nul
cd /d "%~dp0"
title AgroVision
if not exist ".venv\Scripts\python.exe" (
    echo Primero haga doble clic en INSTALAR.bat
    pause
    exit /b 1
)
set "PYTHONIOENCODING=utf-8"
rem Fuerza a Jupyter a usar el Python de ESTE proyecto (y no otro entorno activo en el PC)
set "VIRTUAL_ENV=%~dp0.venv"

:menu
echo.
echo ============================================================
echo   AgroVision - que desea hacer?
echo ============================================================
echo   1  Ver el sistema SIN camara (abre el notebook en el navegador)
echo   2  Analizar una foto guardada y preguntarle POR VOZ
echo   3  Tomar una foto con el celular (DroidCam) y preguntarle POR VOZ
echo   4  Correr las pruebas automaticas
echo   5  Preguntar POR VOZ sobre una foto (manos libres: solo hablar)
echo   6  Preguntar ESCRIBIENDO sobre una foto (chat)
echo   7  Salir
echo.
set "op="
set /p op="Escriba el numero y ENTER: "

if "%op%"=="1" goto notebook
if "%op%"=="2" goto foto
if "%op%"=="3" goto camara
if "%op%"=="4" goto pruebas
if "%op%"=="5" goto voz
if "%op%"=="6" goto preguntas
if "%op%"=="7" exit /b 0
goto menu

:notebook
rem Sin camara: el notebook analiza la ultima foto guardada en data\imagenes
set "AGROVISION_SIN_CAMARA=1"
echo Abriendo el notebook... (cierre esta ventana negra para terminar)
".venv\Scripts\python.exe" -m notebook AgroVision.ipynb
goto menu

:foto
call :elegir_foto
echo.
echo Se abrira una ventana con el resultado: mirela y cierrela (cualquier tecla o la X).
echo Luego, en ESTA ventana negra: ENTER, haga la pregunta en voz alta y quedese callado
echo un segundo. Para terminar: ENTER y diga "salir" (o escribalo).
echo.
".venv\Scripts\python.exe" herramientas\analizar_foto.py "%nombre%" --voz
pause
goto menu

:camara
echo.
echo ------------------------------------------------------------
echo  ANTES: abra la app DroidCam en el celular (misma red WiFi que
echo  este PC) y ponga los frutos y la cedula sobre la mesa.
echo ------------------------------------------------------------
echo Se usara la IP guardada en celular.txt:
".venv\Scripts\python.exe" -c "from agrovision import config as c; print('   ', c.ORIGEN_CELULAR)"
echo Si el celular no responde, se le pedira la IP que muestra DroidCam (WiFi IP).
echo.
echo 1) Ventana de la camara: haga clic en ella y presione ESPACIO para tomar la foto.
echo    Luego g = guardarla, r = repetirla (q = cancelar).
echo 2) Espere el analisis. Se abre el resultado: mirelo y cierrelo (cualquier tecla o la X).
echo 3) En ESTA ventana negra: ENTER, haga la pregunta en voz alta y quedese callado un
echo    segundo; el sistema responde en voz alta. Para terminar: ENTER y diga "salir".
echo.
".venv\Scripts\python.exe" herramientas\tomar_foto.py --voz
pause
goto menu

:voz
call :elegir_foto
echo.
echo Hable cuando vea (escuchando...). Ejemplos: cuantas manzanas hay, cuanto mide el platano,
echo cual es el mango mas grande, resume la foto. Diga "salir" para terminar.
echo.
".venv\Scripts\python.exe" herramientas\preguntar.py "%nombre%" --manos-libres
pause
goto menu

:preguntas
call :elegir_foto
echo.
echo Ejemplos: cuantas manzanas hay?  cuanto mide el platano?  cual es el mango mas grande?  resume la foto
".venv\Scripts\python.exe" herramientas\preguntar.py "%nombre%"
pause
goto menu

:pruebas
".venv\Scripts\python.exe" -m pytest -q
pause
goto menu

rem ------------------------------------------------------------
rem  Pide el nombre de una foto de data\imagenes. Solo ENTER = la
rem  mas reciente (por ejemplo, la que se acaba de tomar).
rem ------------------------------------------------------------
:elegir_foto
echo.
echo Fotos en data\imagenes (la mas reciente queda al final):
dir /b /o:d "data\imagenes"
set "ultima="
for /f "delims=" %%f in ('.venv\Scripts\python.exe -c "from agrovision import config as c; print(c.ultima_imagen().name)" 2^>nul') do set "ultima=%%f"
echo.
set "nombre="
set /p nombre="Nombre de la foto (solo ENTER = la mas reciente: %ultima%): "
if not defined nombre set "nombre=ultima"
set "nombre=%nombre:"=%"
exit /b 0
