import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx

from planner.config import settings


class OllamaUnavailable(Exception):
    pass


def find_ollama_bin(configured: str | None) -> str | None:
    if configured:
        return configured
    found = shutil.which("ollama")
    if found:
        return found
    local = os.environ.get("LOCALAPPDATA")
    if local:
        candidate = Path(local) / "Programs" / "Ollama" / "ollama.exe"
        if candidate.exists():
            return str(candidate)
    return None


def port_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=1):
            return True
    except OSError:
        return False


def wait_ready(host: str, port: int, timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            if httpx.get(f"http://{host}:{port}/api/tags", timeout=2).status_code == 200:
                return True
        except httpx.HTTPError:
            pass
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.5)


def ensure_ollama(base_url: str, timeout_s: float) -> bool:
    parsed = urlparse(base_url)
    host = parsed.hostname or "localhost"
    port = parsed.port or 11434
    started = False
    if not port_open(host, port):
        binary = find_ollama_bin(settings.ollama.ollama_bin)
        if binary is None:
            raise OllamaUnavailable(
                "Ollama bulunamadı. https://ollama.com adresinden kur ya da config.toml içinde [ollama] ollama_bin yolunu ver."
            )
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        subprocess.Popen(
            [binary, "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=flags,
        )
        started = True
    if not wait_ready(host, port, timeout_s):
        raise OllamaUnavailable(
            f"Ollama {timeout_s:g} sn içinde hazır olmadı. Terminalde `ollama serve` çalıştırıp tekrar dene."
        )
    return started


def unload_all(base_url: str) -> list[str]:
    parsed = urlparse(base_url)
    root = f"http://{parsed.hostname or 'localhost'}:{parsed.port or 11434}"
    loaded = [m["name"] for m in httpx.get(f"{root}/api/ps", timeout=5).json().get("models", [])]
    for name in loaded:
        httpx.post(f"{root}/api/generate", json={"model": name, "keep_alive": 0}, timeout=30)
    return loaded
