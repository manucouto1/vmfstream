"""The memory explorer as a local service: the same page, with its data served on request, and readings of the stream
with other settings made by the library when the page asks for them."""

import hashlib
import json
import math
import socket
import threading
import webbrowser
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from vmfstream.history import History
from vmfstream.memory import Memory
from vmfstream.viz.explorer import GRID, _bytes, _check, _page, _payload, _presets, _reading


class Explorer:
    """A running explorer (returned by :func:`serve`).

    Attributes:
        url: Address of the page.
        readings: The histories the page can show, the given ones first and then those read on demand.
    """

    def __init__(self, history: History, points: np.ndarray | None, variants: Sequence[History], page_args: dict,
                 host: str, port: int, cache: str | Path | None):
        self.readings: list[History] = [history, *variants]
        self._points = points
        self._cache = None if cache is None else Path(cache)
        self._blobs: dict[str, bytes] = {}
        self._lock = threading.Lock()
        self._pending: dict[str, Future] = {}
        self._worker = ThreadPoolExecutor(1)  # one reading at a time: each takes a CPU thread for its whole length
        server = None if points is None else {"grid": GRID, "presets": _presets(history.config["dim"],
                                                                               history.config.get("parts", 0))}
        self._html = _page(_payload(history, variants, pack=self._register, server=server, **page_args)).encode("utf-8")
        try:
            self._server = ThreadingHTTPServer((host, port), self._handler())
        except OSError:  # the port is taken: any free one
            self._server = ThreadingHTTPServer((host, 0), self._handler())
        self._server.daemon_threads = True
        name = {"127.0.0.1": "localhost", "::1": "localhost", "0.0.0.0": socket.gethostname()}.get(host, host)
        self.url = f"http://{name}:{self._server.server_address[1]}/"
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------------ data

    def _register(self, value: object, dtype: str) -> dict:
        """Keep the bytes of one array (or of the texts) and point the page to them."""
        with self._lock:
            name = f"b{len(self._blobs)}"
            self._blobs[name] = _bytes(value, dtype)
        return {"dtype": dtype, "url": f"blob/{name}"}

    def _config(self, request: dict) -> dict:
        """The configuration asked for: the first reading's, with the settings given changed."""
        config = dict(self.readings[0].config)
        for key, value in request.items():
            if key not in config or (key in ("dim", "parts") and value != config[key]):
                raise ValueError(f"cannot change {key!r}")
            if key in ("dim", "parts"):
                continue
            if key == "hard_write":
                if not isinstance(value, bool):
                    raise ValueError("hard_write must be true or false")
            elif key == "max_nodes":
                if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                    raise ValueError("max_nodes must be a positive integer")
            elif not isinstance(value, int | float) or isinstance(value, bool) or not math.isfinite(value) or value < 0 \
                    or (value == 0 and key != "expiry"):
                raise ValueError(f"{key} must be a positive number")
            config[key] = type(config[key])(value)
        return config

    def _read(self, config: dict) -> History:
        """A reading of the stream with this configuration, by the library (or from the cache)."""
        key = json.dumps(config, sort_keys=True)
        path = None if self._cache is None else self._cache / f"{hashlib.sha1(key.encode()).hexdigest()[:16]}.npz"
        first = self.readings[0]
        if path is not None and path.exists():
            history = History.load(path)
            if history.config == config and np.array_equal(history.times, first.times):
                return history
        history = Memory(**config).read(self._points, first.times, projected=True, candidates=first.traced)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            history.save(path)
        return history

    def read(self, **settings) -> History:
        """Read the stream with some settings changed (as the page does), and offer the reading to the page.

        Args:
            settings: Constructor arguments of :class:`Memory` to change from the first reading's
                configuration, for example ``half_life=12.0``.

        Returns:
            The history of that reading.
        """
        if self._points is None:
            raise RuntimeError("serve() was given no points, so it cannot read the stream again")
        config = self._config(settings)
        key = json.dumps(config, sort_keys=True)
        with self._lock:
            known = next((h for h in self.readings if h.config == config), None)
            if known is not None:
                return known
            future = self._pending.get(key)
            if future is None:
                future = self._pending[key] = self._worker.submit(self._read, config)
        try:
            history = future.result()
        except Exception:
            with self._lock:
                self._pending.pop(key, None)  # so that the page can ask again
            raise
        with self._lock:
            if self._pending.pop(key, None) is not None:
                self.readings.append(history)
        return history

    # ------------------------------------------------------------------ http

    def _handler(self):
        explorer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # quiet: the page asks for many files
                pass

            def _send(self, status: int, body: bytes, kind: str) -> None:
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                path = self.path.split("?", 1)[0]
                if path in ("/", "/index.html"):
                    self._send(200, explorer._html, "text/html; charset=utf-8")
                elif path.startswith("/blob/") and path[6:] in explorer._blobs:
                    self._send(200, explorer._blobs[path[6:]], "application/octet-stream")
                elif path == "/favicon.ico":
                    self._send(204, b"", "image/x-icon")
                else:
                    self._send(404, b"not found", "text/plain; charset=utf-8")

            def do_POST(self):
                if self.path != "/read":
                    self._send(404, b"not found", "text/plain; charset=utf-8")
                    return
                try:
                    request = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                    if not isinstance(request, dict):
                        raise ValueError("expected an object of settings")
                    history = explorer.read(**request)
                except (ValueError, RuntimeError, TypeError) as err:
                    self._send(400, str(err).encode("utf-8"), "text/plain; charset=utf-8")
                    return
                reading = _reading(history, explorer._register)
                self._send(200, json.dumps(reading).encode("utf-8"), "application/json")

        return Handler

    # --------------------------------------------------------------- control

    def start(self) -> "Explorer":
        """Serve in a background thread (for notebooks); :meth:`stop` ends it."""
        if self._thread is None:
            self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
            self._thread.start()
        return self

    def wait(self) -> None:
        """Serve until interrupted (Ctrl-C), then stop."""
        try:
            if self._thread is None:
                self._server.serve_forever()
            else:
                self._thread.join()
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def stop(self) -> None:
        """Stop serving and free the port."""
        if self._thread is not None:
            self._server.shutdown()
        self._server.server_close()
        self._worker.shutdown(wait=False, cancel_futures=True)
        self._thread = None

    def __repr__(self) -> str:
        return f"Explorer({self.url!r}, {len(self.readings)} readings)"


def serve(history: History, points: np.ndarray | None = None, titles: list[str] | None = None,
          start: datetime | None = None, layout: np.ndarray | None = None, variants: Sequence[History] = (), *,
          host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True, block: bool = True,
          cache: str | Path | None = None, initial_day: int = 0, top: int = 12,
          title: str = "vmfstream memory explorer") -> Explorer:
    """Open the memory explorer on a read stream, served from this machine.

    The page is the one :func:`explorer_html` writes, with its data sent on request instead of
    inside the file. Given ``points``, the stream as the memory read it, the page also offers every
    setting of the bar (``GRID``: half-life, concentration cap, ``alpha``, expiry, write) and the
    two presets; a value not read yet is read here, by :meth:`Memory.read`, when it is chosen, and
    kept for the rest of the session (and in ``cache``, across sessions). One reading at a time:
    on 50,000 items each takes some twenty seconds.

    The service listens on ``host`` only: by default this machine. Nothing is sent elsewhere,
    except that the page loads three.js from a CDN.

    Args:
        history: The reading shown first.
        points: The points the stream was read with: ``memory.project(embeddings)``, or the
            embeddings themselves if the history was read with ``projected=True``. Without them,
            the page shows only the readings given.
        titles: The text of each item, shown in the inspector and searchable.
        start: Date of time 0, to show dates instead of day numbers.
        layout: Positions ``[n, 3]`` from :func:`sphere_layout`; computed if ``None``.
        variants: Other readings of the same items at the same times.
        host: Address to listen on; ``"0.0.0.0"`` shares the explorer with the local network.
        port: Port to listen on; any free one if it is taken.
        open_browser: Open the page in the default browser.
        block: Serve until interrupted (Ctrl-C). With ``False``, serve in the background and
            return at once (for notebooks); call :meth:`Explorer.stop` to end.
        cache: Directory where readings made on demand are kept, to reuse them later.
        initial_day: Day shown first, counted from the day of the first item.
        top: How many of the largest nodes get their own colour.
        title: Title of the page.

    Returns:
        The running explorer.
    """
    _check(history, variants)
    if points is not None:
        points = np.asarray(points, dtype=np.float64)
        if points.shape != history.points.shape or not np.allclose(points, history.points, atol=1e-6):
            raise ValueError("points are not those the history was read with")
    page_args = dict(layout=layout, titles=titles, start=start, initial_day=initial_day, top=top, title=title, home=None)
    explorer = Explorer(history, points, variants, page_args, host, port, cache)
    print(f"memory explorer at {explorer.url}" + (" (Ctrl-C to stop)" if block else ""))
    if not block:
        explorer.start()
    if open_browser:  # the socket already listens: the browser's requests wait for the loop
        webbrowser.open(explorer.url)
    if block:
        explorer.wait()
    return explorer
