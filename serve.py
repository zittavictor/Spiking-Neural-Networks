"""Show the web app on this computer, at http://127.0.0.1:8000."""

import argparse
import functools
import http.server
import threading
import webbrowser
from pathlib import Path


class Handler(http.server.SimpleHTTPRequestHandler):
    # Windows can report the wrong type for .js, which browsers then refuse.
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map,
                      ".js": "text/javascript", ".json": "application/json", ".woff2": "font/woff2"}

    def log_message(self, *_):
        pass


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--port", type=int, default=8000)
    a.add_argument("--no-browser", action="store_true")
    args = a.parse_args()
    handler = functools.partial(Handler, directory=str(Path(__file__).parent / "docs"))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    address = f"http://127.0.0.1:{args.port}"
    print(f"The app is ready at {address}\nPress Ctrl+C to stop it.")
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, [address]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
