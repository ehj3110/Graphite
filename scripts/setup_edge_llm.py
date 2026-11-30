#!/usr/bin/env python3
"""One-command offline Edge LLM installer & checker for Graphite Implicit Studio.

Installs prebuilt ``llama-server.exe`` (Windows x64 CPU AVX2) + ``Qwen2.5-3B-Instruct``
Q4_K_M into ``.edge_llm/`` using Python standard library only.

Usage:
    python scripts/setup_edge_llm.py --check
    python scripts/setup_edge_llm.py --install
    python scripts/setup_edge_llm.py --install --lite
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
from pathlib import Path
import shutil
import sys
import urllib.request
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from graphite.ui.studio_assistant import (  # noqa: E402
    DEFAULT_MODEL_FILENAME,
    DEFAULT_MODEL_URL,
    EDGE_LLM_DIR,
    LITE_MODEL_FILENAME,
    LITE_MODEL_URL,
    LocalLlamaServer,
)

LLAMA_RELEASES_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"


def _get_ram_info_gb() -> tuple[float, float] | None:
    if sys.platform != "win32":
        return None
    try:
        class _MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = _MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            gib = float(1024 ** 3)
            return stat.ullAvailPhys / gib, stat.ullTotalPhys / gib
    except Exception:
        pass
    return None


def _stream_download(url: str, dest_path: Path, label: str) -> Path:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "Graphite-Implicit-Studio/1.0"})
    print(f"Downloading {label} -> {dest_path.name}")
    downloaded = 0
    last_print_mb = -50.0
    with urllib.request.urlopen(req, timeout=60) as resp, part_path.open("wb") as fh:
        total_hdr = resp.headers.get("Content-Length")
        total_mb = (int(total_hdr) / (1024 * 1024)) if total_hdr and total_hdr.isdigit() else None
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)
            downloaded += len(chunk)
            mb = downloaded / (1024 * 1024)
            if mb - last_print_mb >= 50.0:
                last_print_mb = mb
                if total_mb:
                    print(f"  {mb:7.1f} / {total_mb:.1f} MB ({100.0 * mb / total_mb:.0f}%)")
                else:
                    print(f"  {mb:7.1f} MB")
    if dest_path.exists():
        dest_path.unlink()
    part_path.replace(dest_path)
    print(f"Saved {dest_path} ({downloaded / (1024 * 1024):.1f} MB)")
    return dest_path


def _find_windows_avx2_asset(releases_payload: list[dict] | dict) -> str:
    releases = releases_payload if isinstance(releases_payload, list) else [releases_payload]
    candidates: list[str] = []
    for rel in releases:
        for asset in rel.get("assets") or []:
            name = str(asset.get("name") or "")
            low = name.lower()
            if not low.endswith(".zip"):
                continue
            if "win" in low and ("x64" in low or "avx2" in low):
                if "cuda" not in low and "vulkan" not in low and "sycl" not in low and "opencl" not in low:
                    url = str(asset.get("browser_download_url") or "")
                    if "cpu-x64" in low or "avx2" in low:
                        return url
                    candidates.append(url)
    if candidates:
        return candidates[0]
    raise RuntimeError("Could not find a Windows x64 CPU zip asset in recent llama.cpp releases.")


def install_edge_llm(*, lite: bool = False, edge_dir: Path | None = None) -> int:
    root = edge_dir or EDGE_LLM_DIR
    bin_dir = root / "bin"
    models_dir = root / "models"
    bin_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    srv = LocalLlamaServer(edge_dir=root)
    if srv.find_binary() is None:
        req = urllib.request.Request(
            LLAMA_RELEASES_API,
            headers={"User-Agent": "Graphite-Implicit-Studio/1.0", "Accept": "application/vnd.github+json"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            rel = json.loads(resp.read().decode("utf-8"))
        zip_url = _find_windows_avx2_asset(rel)
        zip_path = bin_dir / "llama_win_cpu.zip"
        _stream_download(zip_url, zip_path, "llama.cpp Windows x64 CPU")
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                base = Path(member.filename).name
                if base.lower() == "llama-server.exe" or base.lower().endswith(".dll"):
                    out_file = bin_dir / base
                    with zf.open(member) as src, out_file.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
        zip_path.unlink(missing_ok=True)
        print(f"Extracted llama-server.exe to {bin_dir}")
    else:
        print(f"llama-server binary already present: {srv.find_binary()}")

    model_name = LITE_MODEL_FILENAME if lite else DEFAULT_MODEL_FILENAME
    model_url = LITE_MODEL_URL if lite else DEFAULT_MODEL_URL
    model_path = models_dir / model_name
    if not model_path.is_file():
        _stream_download(model_url, model_path, model_name)
    else:
        print(f"GGUF model already present: {model_path}")

    print("\nEdge LLM setup complete. Verify with:")
    print(r"  python scripts\setup_edge_llm.py --check")
    return 0


def check_edge_llm(*, edge_dir: Path | None = None) -> tuple[bool, list[str]]:
    root = edge_dir or EDGE_LLM_DIR
    srv = LocalLlamaServer(edge_dir=root)
    exe = srv.find_binary()
    models_dir = root / "models"
    ggufs = sorted(models_dir.glob("*.gguf")) if models_dir.is_dir() else []

    lines: list[str] = [f"CPU Logical Cores: {os.cpu_count() or 'unknown'}"]
    ram = _get_ram_info_gb()
    if ram is not None:
        lines.append(f"RAM: {ram[0]:.2f} GB free / {ram[1]:.2f} GB total")

    lines.append(f"llama-server: {exe if exe else 'NOT INSTALLED'}")
    if ggufs:
        for g in ggufs:
            size_gb = g.stat().st_size / (1024 ** 3)
            lines.append(f"Model GGUF:   {g.name} ({size_gb:.2f} GB)")
    else:
        lines.append("Model GGUF:   NONE INSTALLED (Help Search fallback active)")

    ok = exe is not None and len(ggufs) > 0
    return ok, lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Graphite Implicit Studio Edge LLM Setup")
    parser.add_argument("--check", action="store_true", help="Check installed Edge LLM binary and GGUF weights")
    parser.add_argument("--install", action="store_true", help="Download llama-server.exe and Qwen2.5 GGUF weights")
    parser.add_argument("--lite", action="store_true", help="Use smaller Qwen2.5-1.5B-Instruct Q4_K_M (~1.0 GB)")
    args = parser.parse_args(argv)

    if args.install:
        return install_edge_llm(lite=args.lite)

    ok, lines = check_edge_llm()
    print("\n".join(lines))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
