"""Windowless background launcher for Hakimi Live2D Studio (run via pythonw.exe)."""

import functools
import http.server
import os
import socket
import sys
import threading
import webbrowser


PORT = 8765
ROOT = os.path.dirname(os.path.abspath(__file__))


def _silence_stdio_if_windowless() -> None:
    """Under pythonw.exe, sys.stdout/sys.stderr are None and crash http.server logging."""
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")


class SilentStudioHandler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".js": "application/javascript; charset=utf-8",
        ".mjs": "application/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".html": "text/html; charset=utf-8",
        ".json": "application/json; charset=utf-8",
        ".wasm": "application/wasm",
        ".task": "application/octet-stream",
    }

    def log_message(self, format, *args):  # noqa: A002
        return


class IPv4LoopbackServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class IPv6LoopbackServer(http.server.ThreadingHTTPServer):
    address_family = socket.AF_INET6
    allow_reuse_address = True
    daemon_threads = True


def _is_port_open(port: int) -> bool:
    for family, addr in ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")):
        try:
            with socket.socket(family, socket.SOCK_STREAM) as sock:
                sock.settimeout(0.15)
                if sock.connect_ex((addr, port)) == 0:
                    return True
        except OSError:
            continue
    return False


def main() -> int:
    _silence_stdio_if_windowless()

    args = sys.argv[1:]
    port = PORT
    no_browser = False
    i = 0
    while i < len(args):
        arg = args[i].lower()
        if arg in ("--no-browser", "-nobrowser"):
            no_browser = True
        elif arg in ("--port", "-port") and i + 1 < len(args):
            port = int(args[i + 1])
            i += 1
        i += 1

    url = f"http://localhost:{port}/studio/"

    if _is_port_open(port):
        if not no_browser:
            webbrowser.open(url)
        return 0

    handler_cls = functools.partial(SilentStudioHandler, directory=ROOT)

    servers = []
    try:
        ipv4_server = IPv4LoopbackServer(("127.0.0.1", port), handler_cls)
        servers.append(ipv4_server)
    except OSError:
        ipv4_server = None

    try:
        ipv6_server = IPv6LoopbackServer(("::1", port), handler_cls)
        servers.append(ipv6_server)
    except OSError:
        ipv6_server = None

    if not servers:
        return 1

    # Start extra loopback listener (IPv6 ::1) on a daemon thread so both
    # localhost -> ::1 and localhost -> 127.0.0.1 connect with 0ms fallback.
    for extra in servers[1:]:
        t = threading.Thread(target=extra.serve_forever, daemon=True)
        t.start()

    if not no_browser:
        webbrowser.open(url)

    try:
        servers[0].serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for srv in servers:
            try:
                srv.server_close()
            except OSError:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
