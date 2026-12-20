from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from api.index import handler as APIHandler

ROOT = Path(__file__).resolve().parent
PORT = 8000

class LocalHandler(APIHandler):
    def translate_path(self, path):
        if path.startswith("/api/"):
            return super().translate_path(path)
        clean = path.split("?", 1)[0].lstrip("/")
        if not clean:
            clean = "index.html"
        return str(ROOT / "frontend" / clean)

    def do_GET(self):
        if self.path.startswith("/api/"):
            return super().do_GET()
        file_path = Path(self.translate_path(self.path))
        if not file_path.exists() or file_path.is_dir():
            file_path = ROOT / "frontend" / "index.html"
        content_type = {
            ".html": "text/html; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".js": "application/javascript; charset=utf-8",
            ".svg": "image/svg+xml",
            ".png": "image/png",
            ".json": "application/json",
        }.get(file_path.suffix, "application/octet-stream")
        data = file_path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", PORT), LocalHandler)
    print(f"Predictive Maintenance dashboard: http://127.0.0.1:{PORT}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
