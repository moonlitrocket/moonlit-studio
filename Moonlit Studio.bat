@echo off
setlocal
title Moonlit Studio
cd /d "%~dp0"

if not exist "studio.py" (
  echo.
  echo   Unpack the ZIP first: right-click it and choose Extract All.
  echo   Then open the new folder and double-click this file again.
  echo.
  pause
  exit /b 1
)

rem Finds Blender: the tested version first, then any other, then Steam, then a Blender folder put next to this file.
set "FOUND="
if defined BLENDER_EXE call :look "%BLENDER_EXE%"
call :look "%ProgramFiles%\Blender Foundation\Blender 5.0\blender.exe"
for /d %%D in ("%~dp0blender-*") do call :look "%%D\blender.exe"
for /f "delims=" %%D in ('dir /b /ad /o-n "%ProgramFiles%\Blender Foundation\Blender *" 2^>nul') do call :look "%ProgramFiles%\Blender Foundation\%%D\blender.exe"
call :look "%ProgramFiles(x86)%\Steam\steamapps\common\Blender\blender.exe"

if not defined FOUND (
  echo.
  echo   Blender was not found on this computer.
  echo.
  echo   1. Install Blender 5.0 from the page that opens now:
  echo      choose blender-5.0.1-windows-x64.msi
  echo   2. Double-click this file again.
  echo.
  start "" "https://download.blender.org/release/Blender5.0/"
  pause
  exit /b 1
)

set "BLENDER_EXE=%FOUND%"
echo.
echo   Moonlit Studio opens in your browser.
echo   Keep this window open while you work. Close it to stop the studio.
echo.
"%PY%" studio.py --open %*
if errorlevel 1 pause
exit /b

:look
rem Blender brings its own Python, so nothing else has to be installed
if defined FOUND exit /b
if not exist "%~1" exit /b
for /d %%P in ("%~dp1*") do if exist "%%P\python\bin\python.exe" (
  set "FOUND=%~1"
  set "PY=%%P\python\bin\python.exe"
)
exit /b
