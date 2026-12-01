"""Supported command-line entry point for the Streamlit application."""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys

from config.settings import APP_HOST, APP_PORT, OLLAMA_BASE_URL, PROJECT_ROOT


def _start_local_ollama() -> subprocess.Popen | None:
    """Start the installed Windows daemon for the default local endpoint."""
    if OLLAMA_BASE_URL.rstrip("/") not in {"http://127.0.0.1:11434", "http://localhost:11434"}:
        return None
    try:
        with socket.create_connection(("127.0.0.1", 11434), timeout=0.25):
            return None
    except OSError:
        pass
    executable = shutil.which("ollama.exe")
    if executable is None:
        print("Chưa tìm thấy Ollama. Các câu cần mô hình sẽ yêu cầu mở Ollama.", flush=True)
        return None
    try:
        return subprocess.Popen(
            [executable, "serve"], env={**os.environ, "OLLAMA_HOST": "127.0.0.1:11434"},
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    except OSError:
        print("Chưa khởi động được Ollama. Hãy mở Ollama để chạy mô hình cục bộ.", flush=True)
        return None


def main() -> int:
    """Launches Streamlit with safe local-only defaults."""
    app_path = PROJECT_ROOT / "ui" / "streamlit_app.py"
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.address",
        APP_HOST,
        "--server.port",
        str(APP_PORT),
        "--server.fileWatcherType",
        "none",
    ]
    if sys.platform != "win32":
        os.chdir(PROJECT_ROOT)
        os.execvp(sys.executable, command)
    daemon = _start_local_ollama()
    try:
        return subprocess.call(command, cwd=PROJECT_ROOT)
    except KeyboardInterrupt:
        # Streamlit receives the same interrupt; keep normal shutdown quiet.
        return 0
    finally:
        if daemon is not None and daemon.poll() is None:
            # The Windows daemon's model runner is a separate process. Stopping
            # only its parent leaves that runner holding RAM and GPU memory.
            subprocess.run(
                ["taskkill.exe", "/PID", str(daemon.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if daemon.poll() is None:
                daemon.terminate()
            daemon.wait()


if __name__ == "__main__":
    raise SystemExit(main())
