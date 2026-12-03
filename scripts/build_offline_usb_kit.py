#!/usr/bin/env python3
"""Build a self-contained offline USB installer kit for Graphite Implicit Studio.

Packages BOTH variants from a clean git archive onto a single USB-ready folder:
  - Graphite_Implicit_Studio/          (Standard, launches with --no-ai)
  - Graphite_Implicit_Studio_With_AI/  (With offline Qwen2.5-3B Assistant)
  - installers/                        (python-<ver>-amd64.exe + vc_redist.x64.exe)
  - wheels/                            (full offline Python wheelhouse)
  - edge_llm/                          (llama-server.exe + DLLs + Qwen2.5-3B GGUF)
  - install_offline.bat                (interactive air-gapped lab PC installer)
  - README_OFFLINE_INSTALL.txt

Usage:
    .venv\\Scripts\\python.exe scripts\\build_offline_usb_kit.py
    .venv\\Scripts\\python.exe scripts\\build_offline_usb_kit.py --output-dir outputs\\dist\\Graphite_Offline_USB_Kit
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.setup_edge_llm import _stream_download, install_edge_llm  # noqa: E402

VC_REDIST_URL = "https://aka.ms/vs/17/release/vc_redist.x64.exe"


def _export_git_archive(ref: str, dest_dir: Path) -> None:
    if dest_dir.exists():
        shutil.rmtree(dest_dir, ignore_errors=True)
    dest_dir.mkdir(parents=True, exist_ok=True)
    archive_zip = dest_dir.parent / f"_{dest_dir.name}_src.zip"
    subprocess.check_call(
        [
            "git",
            "-C",
            str(REPO_ROOT),
            "archive",
            "--format=zip",
            "--output",
            str(archive_zip),
            ref,
            "--",
            "graphite",
            "launch_implicit_studio.bat",
            "requirements-implicit-studio.txt",
            "README.md",
            "docs/IMPLICIT_STUDIO_GUIDE.md",
            "scripts/launch_implicit_gui.py",
            "scripts/setup_implicit_studio_env.py",
            "scripts/setup_edge_llm.py",
        ]
    )
    with zipfile.ZipFile(archive_zip, "r") as zf:
        zf.extractall(dest_dir)
    archive_zip.unlink(missing_ok=True)


def _patch_no_ai_launcher(app_dir: Path) -> None:
    bat = app_dir / "launch_implicit_studio.bat"
    txt = bat.read_text(encoding="utf-8")
    target = '"%PY_EXE%" scripts\\launch_implicit_gui.py %*'
    replacement = '"%PY_EXE%" scripts\\launch_implicit_gui.py --no-ai %*'
    if target not in txt:
        raise RuntimeError(f"Expected launcher line not found in {bat}")
    bat.write_text(txt.replace(target, replacement), encoding="utf-8")


def _write_install_bat(kit_dir: Path, py_ver: str, py_mm: str, py_installer_name: str) -> None:
    py_maj, py_min = py_mm.split(".")
    py_tag = f"Python{py_maj}{py_min}"
    bat_content = f"""@echo off
setlocal EnableDelayedExpansion
set "KIT_DIR=%~dp0"
if "%KIT_DIR:~-1%"=="\\" set "KIT_DIR=%KIT_DIR:~0,-1%"

echo ============================================================
echo   Graphite Implicit Studio - Offline Lab PC Installer
echo ============================================================
echo.
echo Select which version(s) to install on this PC:
echo   [1] Standard Implicit Studio (No AI)
echo   [2] Implicit Studio With AI (Qwen2.5-3B Offline)
echo   [3] Both versions (side by side)
echo.
set /p "CHOICE=Enter 1, 2, or 3 [default 3]: "
if "%CHOICE%"=="" set "CHOICE=3"

set "INSTALL_STD=0"
set "INSTALL_AI=0"
if "%CHOICE%"=="1" set "INSTALL_STD=1"
if "%CHOICE%"=="2" set "INSTALL_AI=1"
if "%CHOICE%"=="3" (
    set "INSTALL_STD=1"
    set "INSTALL_AI=1"
)
if "%INSTALL_STD%"=="0" if "%INSTALL_AI%"=="0" (
    echo Invalid selection "%CHOICE%". Aborting.
    pause
    exit /b 1
)

echo.
set /p "DEST_ROOT=Install destination folder [default C:\\Graphite_Studio]: "
if "%DEST_ROOT%"=="" set "DEST_ROOT=C:\\Graphite_Studio"
if not exist "%DEST_ROOT%" mkdir "%DEST_ROOT%"

echo.
echo [Step 1/4] Checking Microsoft VC++ 2015-2022 Redistributable (x64)...
if exist "%KIT_DIR%\\installers\\vc_redist.x64.exe" (
    start /wait "" "%KIT_DIR%\\installers\\vc_redist.x64.exe" /install /passive /norestart
)

echo.
echo [Step 2/4] Locating Python {py_mm} (required for bundled offline wheels)...
call :find_python
if not defined SYS_PY (
    echo Python {py_mm} not detected. Installing Python {py_ver} x64 offline...
    if not exist "%KIT_DIR%\\installers\\{py_installer_name}" (
        echo ERROR: Missing "%KIT_DIR%\\installers\\{py_installer_name}".
        pause
        exit /b 1
    )
    start /wait "" "%KIT_DIR%\\installers\\{py_installer_name}" /passive PrependPath=1 Include_launcher=1
    call :find_python
)
if not defined SYS_PY (
    echo ERROR: Python {py_mm} could not be found after installation.
    pause
    exit /b 1
)
echo Using Python: %SYS_PY%

if "%INSTALL_STD%"=="1" (
    call :install_app "Graphite_Implicit_Studio" "0"
    if errorlevel 1 goto :fail
)
if "%INSTALL_AI%"=="1" (
    call :install_app "Graphite_Implicit_Studio_With_AI" "1"
    if errorlevel 1 goto :fail
)

echo.
echo ============================================================
echo   Installation Complete!
echo   Installed under: %DEST_ROOT%
echo   Double-click launch_implicit_studio.bat inside the folder(s)
echo   (or create a Desktop shortcut to it).
echo ============================================================
pause
exit /b 0

:find_python
set "SYS_PY="
if exist "C:\\Windows\\py.exe" (
    "C:\\Windows\\py.exe" -{py_mm} -c "import sys; assert sys.version_info.major=={py_maj} and sys.version_info.minor=={py_min}" >nul 2>&1
    if !errorlevel!==0 (
        set "SYS_PY="C:\\Windows\\py.exe" -{py_mm}"
        exit /b 0
    )
)
where py >nul 2>&1
if !errorlevel!==0 (
    py -{py_mm} -c "import sys; assert sys.version_info.major=={py_maj} and sys.version_info.minor=={py_min}" >nul 2>&1
    if !errorlevel!==0 (
        set "SYS_PY=py -{py_mm}"
        exit /b 0
    )
)
if exist "%LocalAppData%\\Programs\\Python\\{py_tag}\\python.exe" (
    "%LocalAppData%\\Programs\\Python\\{py_tag}\\python.exe" -c "import sys; assert sys.version_info.major=={py_maj} and sys.version_info.minor=={py_min}" >nul 2>&1
    if !errorlevel!==0 (
        set "SYS_PY="%LocalAppData%\\Programs\\Python\\{py_tag}\\python.exe""
        exit /b 0
    )
)
if exist "C:\\Program Files\\{py_tag}\\python.exe" (
    "C:\\Program Files\\{py_tag}\\python.exe" -c "import sys; assert sys.version_info.major=={py_maj} and sys.version_info.minor=={py_min}" >nul 2>&1
    if !errorlevel!==0 (
        set "SYS_PY="C:\\Program Files\\{py_tag}\\python.exe""
        exit /b 0
    )
)
where python >nul 2>&1
if !errorlevel!==0 (
    python -c "import sys; assert sys.version_info.major=={py_maj} and sys.version_info.minor=={py_min}" >nul 2>&1
    if !errorlevel!==0 (
        set "SYS_PY=python"
        exit /b 0
    )
)
exit /b 0

:install_app
set "APP_NAME=%~1"
set "WITH_AI=%~2"
set "TARGET_DIR=%DEST_ROOT%\\%APP_NAME%"

echo.
echo [Step 3/4] Copying %APP_NAME% to "%TARGET_DIR%"...
robocopy "%KIT_DIR%\\%APP_NAME%" "%TARGET_DIR%" /E /NFL /NDL /NJH /NJS /NC /NS >nul
if errorlevel 8 (
    echo ERROR: robocopy failed copying %APP_NAME%.
    exit /b 1
)

echo Creating .venv_studio and installing offline wheels...
%SYS_PY% -m venv "%TARGET_DIR%\\.venv_studio"
if errorlevel 1 exit /b 1

"%TARGET_DIR%\\.venv_studio\\Scripts\\python.exe" -m pip install --no-index --find-links "%KIT_DIR%\\wheels" --upgrade pip setuptools wheel
if errorlevel 1 exit /b 1

"%TARGET_DIR%\\.venv_studio\\Scripts\\python.exe" -m pip install --no-index --find-links "%KIT_DIR%\\wheels" -r "%TARGET_DIR%\\requirements-implicit-studio.txt"
if errorlevel 1 exit /b 1

if "%WITH_AI%"=="1" (
    echo [Step 4/4] Copying offline Edge AI model and llama-server into .edge_llm...
    robocopy "%KIT_DIR%\\edge_llm" "%TARGET_DIR%\\.edge_llm" /E /NFL /NDL /NJH /NJS /NC /NS >nul
    if errorlevel 8 (
        echo ERROR: robocopy failed copying edge_llm.
        exit /b 1
    )
    "%TARGET_DIR%\\.venv_studio\\Scripts\\python.exe" "%TARGET_DIR%\\scripts\\setup_edge_llm.py" --check
)

echo Verifying %APP_NAME% environment...
"%TARGET_DIR%\\.venv_studio\\Scripts\\python.exe" "%TARGET_DIR%\\scripts\\setup_implicit_studio_env.py" --check
if errorlevel 1 exit /b 1
exit /b 0

:fail
echo.
echo Installation failed. Check messages above.
pause
exit /b 1
"""
    (kit_dir / "install_offline.bat").write_text(bat_content, encoding="utf-8")


def _write_readme(kit_dir: Path, py_ver: str) -> None:
    txt = f"""Graphite Implicit Studio - Offline Air-Gapped USB Installer Kit
====================================================================

What is inside this folder:
  1. Graphite_Implicit_Studio/          Standard workbench (no AI drawer)
  2. Graphite_Implicit_Studio_With_AI/  Workbench + offline Qwen2.5-3B AI Assistant
  3. installers/                        Python {py_ver} (x64) + VC++ 2015-2022 Redistributable
  4. wheels/                            Offline Python {py_ver} packages
  5. edge_llm/                          llama-server.exe (AVX2 CPU) + Qwen2.5-3B GGUF
  6. install_offline.bat                One-click installer for Windows 10/11 x64

How to install on the air-gapped lab computer:
  1. Copy this entire "Graphite_Offline_USB_Kit" folder to your USB drive.
  2. On the lab PC, copy the folder to a local drive (or run straight from the USB).
  3. Double-click "install_offline.bat" (approve UAC if VC++ or Python {py_ver} installs).
  4. Choose [1] Standard, [2] With AI, or [3] Both, and pick a destination (default C:\\Graphite_Studio).
  5. After setup finishes, launch either app using "launch_implicit_studio.bat" inside its folder
     (right-click -> Send to -> Desktop (create shortcut) for convenience).

Notes for Windows 10 Enterprise LTSC lab PCs:
  - Older system Python versions are left untouched; Python {py_ver} is used cleanly for .venv_studio.
  - The AI Assistant runs 100% locally on 2 CPU threads and automatically unloads during
    production lattice generation or Aristo FEA so it will not compete for RAM/CPU.
"""
    (kit_dir / "README_OFFLINE_INSTALL.txt").write_text(txt, encoding="utf-8")


def build_offline_usb_kit(
    *,
    output_dir: Path,
    ref: str = "implicit-studio-with-ai",
    skip_downloads: bool = False,
    force_wheels: bool = False,
) -> Path:
    kit_dir = output_dir.resolve()
    kit_dir.mkdir(parents=True, exist_ok=True)
    installers_dir = kit_dir / "installers"
    wheels_dir = kit_dir / "wheels"
    edge_dir = kit_dir / "edge_llm"
    installers_dir.mkdir(parents=True, exist_ok=True)
    wheels_dir.mkdir(parents=True, exist_ok=True)

    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    py_mm = f"{sys.version_info.major}.{sys.version_info.minor}"
    py_installer_name = f"python-{py_ver}-amd64.exe"
    py_installer_url = f"https://www.python.org/ftp/python/{py_ver}/{py_installer_name}"

    if not skip_downloads:
        vc_dest = installers_dir / "vc_redist.x64.exe"
        if not vc_dest.is_file():
            _stream_download(VC_REDIST_URL, vc_dest, "VC++ 2015-2022 x64 Redistributable")
        else:
            print(f"VC++ redistributable already present: {vc_dest}")

        py_dest = installers_dir / py_installer_name
        if not py_dest.is_file():
            _stream_download(py_installer_url, py_dest, py_installer_name)
        else:
            print(f"Python installer already present: {py_dest}")

        existing_whls = list(wheels_dir.glob("*.whl"))
        if force_wheels or not existing_whls:
            req_file = REPO_ROOT / "requirements-implicit-studio.txt"
            print(f"Downloading offline wheels for Python {py_ver}...")
            subprocess.check_call(
                [sys.executable, "-m", "pip", "download", "-r", str(req_file), "-d", str(wheels_dir)]
            )
            subprocess.check_call(
                [sys.executable, "-m", "pip", "download", "pip", "setuptools", "wheel", "-d", str(wheels_dir)]
            )
        else:
            print(f"Offline wheels already present ({len(existing_whls)} .whl files)")

        install_edge_llm(lite=False, edge_dir=edge_dir)

    std_dir = kit_dir / "Graphite_Implicit_Studio"
    ai_dir = kit_dir / "Graphite_Implicit_Studio_With_AI"
    print(f"Exporting clean git archive '{ref}' -> Standard & With-AI folders...")
    _export_git_archive(ref, std_dir)
    _patch_no_ai_launcher(std_dir)
    _export_git_archive(ref, ai_dir)

    _write_install_bat(kit_dir, py_ver, py_mm, py_installer_name)
    _write_readme(kit_dir, py_ver)
    print(f"\nOffline USB Kit ready at: {kit_dir}")
    return kit_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Graphite Implicit Studio Offline USB Kit")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "dist" / "Graphite_Offline_USB_Kit",
        help="Destination folder for the offline USB kit",
    )
    parser.add_argument(
        "--ref",
        default="implicit-studio-with-ai",
        help="Git branch/tag to archive into both app folders",
    )
    parser.add_argument("--skip-downloads", action="store_true", help="Skip downloading installers/wheels/LLM")
    parser.add_argument("--force-wheels", action="store_true", help="Re-download wheels even if wheels/ is populated")
    args = parser.parse_args(argv)

    build_offline_usb_kit(
        output_dir=args.output_dir,
        ref=args.ref,
        skip_downloads=args.skip_downloads,
        force_wheels=args.force_wheels,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
