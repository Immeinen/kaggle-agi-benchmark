"""Tiny CORS-enabled HTTP server to serve the thumbnail to the browser so
JavaScript in the Kaggle page can fetch it and construct a File object.
"""
from http.server import HTTPServer, SimpleHTTPRequestHandler
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))


class CORSRequestHandler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")
        super().end_headers()

    def log_message(self, fmt, *args):
        # Quiet — we don't want noise in the parent terminal.
        pass


srv = HTTPServer(("127.0.0.1", 8765), CORSRequestHandler)
print("Serving on http://127.0.0.1:8765/thumbnail.png", flush=True)
srv.serve_forever()
