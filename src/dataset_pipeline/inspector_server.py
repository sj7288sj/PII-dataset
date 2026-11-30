"""Localhost HTTP server for inspecting Step 1-6 dataset evolution and JSON fields."""

import argparse
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from dataset_pipeline.config import DATA_DIR
from dataset_pipeline.inspector_data import PipelineCatalog
from dataset_pipeline.logging_utils import get_pipeline_logger

LOGGER = get_pipeline_logger(__name__)
STATIC_HTML_PATH: Path = Path(__file__).resolve().parent / "static" / "inspector.html"


def _parse_int(params: dict[str, list[str]], key: str, default: int) -> int:
    """Safely parse an integer query parameter with fallback."""
    raw = params.get(key, [str(default)])[0]
    try:
        return int(raw)
    except ValueError:
        return default


def _parse_bool(params: dict[str, list[str]], key: str) -> bool:
    """Parse truthy query parameter flags."""
    return params.get(key, ["false"])[0].lower() in ("1", "true", "yes")


class InspectorRequestHandler(BaseHTTPRequestHandler):
    """HTTP handler serving the single-page UI and JSON inspection APIs."""

    catalog: PipelineCatalog

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Route HTTP access logs through the PII-safe logger (path only)."""
        LOGGER.debug("HTTP %s", self.path.split("?", 1)[0])

    def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
        """Serialize a dict as UTF-8 JSON and transmit with safe headers."""
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, html_path: Path) -> None:
        """Serve the static HTML dashboard file."""
        if not html_path.exists():
            self._send_json({"error": "UI file missing"}, HTTPStatus.NOT_FOUND)
            return
        body = html_path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        """Dispatch GET routes for UI and read-only JSON inspection APIs."""
        parsed = urlparse(self.path)
        path = parsed.path
        params = parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            self._send_html(STATIC_HTML_PATH)
            return
        if path == "/api/overview":
            self._send_json(self.catalog.get_overview())
            return
        if path == "/api/documents":
            self._handle_list_documents(params)
            return
        if path.startswith("/api/document/"):
            doc_id = unquote(path.removeprefix("/api/document/"))
            self._send_json(self.catalog.get_document_evolution(doc_id))
            return
        if path.startswith("/api/fields/"):
            step_key = unquote(path.removeprefix("/api/fields/"))
            page = _parse_int(params, "page", 1)
            size = _parse_int(params, "page_size", 10)
            self._send_json(self.catalog.get_field_explorer(step_key, page=page, page_size=size))
            return
        self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        """Handle POST /api/reload to refresh indexes when new steps finish."""
        parsed = urlparse(self.path)
        if parsed.path == "/api/reload":
            overview = self.catalog.reload()
            self._send_json(overview)
            return
        self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    def _handle_list_documents(self, params: dict[str, list[str]]) -> None:
        """Parse filter query params and return paginated step records."""
        payload = self.catalog.list_records(
            step_key=params.get("step", ["step3"])[0],
            page=_parse_int(params, "page", 1),
            page_size=_parse_int(params, "page_size", 25),
            domain=params.get("domain", [""])[0],
            split=params.get("split", [""])[0],
            pii_type=params.get("pii_type", [""])[0],
            task_type=params.get("task_type", [""])[0],
            action=params.get("action", [""])[0],
            query=params.get("q", [""])[0],
            only_with_pii=_parse_bool(params, "only_with_pii"),
            only_augmented=_parse_bool(params, "only_augmented"),
            status=params.get("status", [""])[0],
        )
        self._send_json(payload)


def create_inspector_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    base_data_dir: Path = DATA_DIR,
) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer bound to host:port.

    Args:
        host: Bind address (defaults to localhost 127.0.0.1).
        port: TCP port (0 selects an ephemeral port for tests).
        base_data_dir: Root data directory to index.

    Returns:
        Ready-to-serve ThreadingHTTPServer instance.
    """
    catalog = PipelineCatalog(base_data_dir=base_data_dir)
    handler_cls = type(
        "BoundInspectorHandler",
        (InspectorRequestHandler,),
        {"catalog": catalog},
    )
    return ThreadingHTTPServer((host, port), handler_cls)


def main() -> None:
    """CLI entrypoint for launching the localhost dataset inspector."""
    parser = argparse.ArgumentParser(description="Task-Aware PII Dataset Localhost Inspector")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    args = parser.parse_args()

    server = create_inspector_server(host=args.host, port=args.port)
    LOGGER.info("Dataset Inspector running at http://%s:%d", args.host, args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        LOGGER.info("Dataset Inspector stopped by user.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
