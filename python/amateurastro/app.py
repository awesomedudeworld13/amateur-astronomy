"""Open the desktop app: 3D star map, HR diagram, supernova risk and live transients.

    import amateurastro as amast
    amast.app()

It starts the local server the app talks to (inside this Python session), downloads the app the first
time (~10 MB), and opens the window. Closing the window gives you your Python prompt back.
Needs Java 25 or newer, free from https://adoptium.net."""
import platform
import re
import shutil
import subprocess
import threading
import time
import urllib.request

from amateurastro import db

JAVA_NEEDED = 25


def _platform() -> str:
    """Which build of the app: JavaFX's graphics code differs per system."""
    system, machine = platform.system(), platform.machine().lower()
    if system == "Windows":
        return "win"
    if system == "Darwin":
        return "mac-aarch64" if machine in ("arm64", "aarch64") else "mac"
    return "linux"


def _java() -> str:
    java = shutil.which("java")
    get = (f"The desktop app needs Java {JAVA_NEEDED} or newer (free): https://adoptium.net . "
           "Install it, open a new terminal, and try again.")
    if not java:
        raise RuntimeError(get)
    version = re.search(r'version "(\d+)', subprocess.run([java, "-version"], capture_output=True, text=True).stderr)
    if version and int(version.group(1)) < JAVA_NEEDED:
        raise RuntimeError(f"Found Java {version.group(1)}. {get}")
    return java


def _up(port: int) -> bool:
    """Is amateurastro's server answering on this port? (Not just any program: /health must say so.)"""
    import json
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
            return json.load(r).get("ok") is True
    except (OSError, ValueError):
        return False


def app(port: int = 8000) -> None:
    """Open the desktop app and wait until its window is closed."""
    java = _java()
    jar = db.asset(db.ROOT / "app" / f"amateurastro-app-{_platform()}.jar")
    server = None
    if not _up(port):  # already running (e.g. started by hand)? then just use it
        import uvicorn
        from amateurastro.api import app as api
        server = uvicorn.Server(uvicorn.Config(api, host="127.0.0.1", port=port, log_level="warning"))
        threading.Thread(target=server.run, daemon=True).start()
        for _ in range(60):
            if _up(port):
                break
            time.sleep(0.5)
        else:
            raise RuntimeError(f"The local server didn't start on port {port}; is something else using it? "
                               "Try amast.app(port=8001).")
    print("Opening the app; close its window to get back here.", flush=True)
    try:
        subprocess.run([java, "--enable-native-access=ALL-UNNAMED", f"-Dapi=http://127.0.0.1:{port}", "-jar", str(jar)])
    finally:
        if server:
            server.should_exit = True
