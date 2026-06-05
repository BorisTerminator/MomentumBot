"""Простой запуск визуализатора реплея.

Запуск:  python viz/serve.py
Биндится на 127.0.0.1, отдаёт корень проекта (чтобы были видны и viz/, и runs/),
при необходимости собирает runs/demo.json и сам открывает браузер.
"""
import os
import sys
import threading
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HOST = "127.0.0.1"
PORT = 8000


def _ensure_demo():
    demo = ROOT / "runs" / "demo.json"
    if demo.exists():
        return "runs/demo.json"
    # собрать демо, если его ещё нет
    sys.path.insert(0, str(ROOT))
    from examples.viz_demo import build_demo
    cwd = Path.cwd()
    try:
        os.chdir(ROOT)
        build_demo()
    finally:
        os.chdir(cwd)
    return "runs/demo.json"


def main():
    rel = _ensure_demo()
    url = f"http://{HOST}:{PORT}/viz/?file=../{rel}"
    handler = partial(SimpleHTTPRequestHandler, directory=str(ROOT))
    server = ThreadingHTTPServer((HOST, PORT), handler)
    threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    print(f"Визуализатор: {url}")
    print("Останова: Ctrl+C")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nОстановлен.")
        server.shutdown()


if __name__ == "__main__":
    main()
