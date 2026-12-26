"""The website of the archive, with an optional model that uses it while people watch.

    arxives-web --paths mock_archive/paths.yaml --device cpu
    arxives-web --paths configs/paths.yaml --use-server --model-config configs/web.yaml

There is no login.  The site listens on this machine only, unless you insist with ``--host``;
do not open a private archive to a network this way.

=======  ===================  ==================================================================
GET      /                    the page
GET      /photo/ID            a photo: of the archive's view, of the demo, or one just sent
GET      /api/info            counts, demo questions, whether the settings can be changed
GET      /api/events/RUN      events of a run (server-sent events)
POST     /api/step            one action by hand
POST     /api/photo           a photo to ask about -> its number
POST     /api/ask             a request for the model -> number of the run
POST     /api/stop            stops a run
POST     /api/test            tries the connection to the model
POST     /api/settings        changes it (only when listening on this machine)
=======  ===================  ==================================================================
"""

from __future__ import annotations

import argparse
import collections
import functools
import io
import json
import re
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image

from arxives.config import Paths
from arxives.data.collection import Collection
from arxives.data.photos import PhotoReader
from arxives.play.actions import ARGUMENTS, describe
from arxives.web.endpoint import Endpoint, EndpointError, test
from arxives.web.run import Run

STATIC = Path(__file__).parent / "static"
FILES = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
         "/style.css": ("style.css", "text/css")}
LOCAL = ("127.0.0.1", "localhost", "::1")
FORMATS = ("JPEG", "PNG", "WEBP")
MAX_PHOTO, MAX_JSON = 10_000_000, 20_000  # bytes
MAX_PIXELS, MAX_SIDE = 40_000_000, 1024
MAX_TEXT, MOST_ACTIONS, MOST_RUNS = 600, 20, 4
BY_HAND = ("search", "similar", "open", "find", "compare", "read_text")
POLICY = ("default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; "
          "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")


class Refused(ValueError):
    """A request that is not carried out; the message goes to the page."""


class Site:
    """What the website can do, without HTTP.

    archive       list of requests -> results
    add_visitor   image array or ``None`` -> photo id
    demo          [{photo, question}], photos held out of the archive to try it with
    """

    def __init__(self, collection: Collection, read_photo, archive, add_visitor,
                 endpoint: Endpoint, demo: list[dict] = (), local: bool = True,
                 title: str = "The Archive"):
        self.collection, self.archive, self.add_visitor = collection, archive, add_visitor
        self.read_archive_photo, self.endpoint, self.local = read_photo, endpoint, local
        self.demo, self.title = list(demo), title
        self.demo_photos = {d["photo"] for d in self.demo}
        self.visitors: collections.OrderedDict[int, Image.Image] = collections.OrderedDict()
        self.runs: collections.OrderedDict[str, Run] = collections.OrderedDict()
        self.lock = threading.Lock()
        self.count = sum(p.split == "train" for p in collection.photos.values())
        self.jpeg = functools.lru_cache(512)(self._jpeg)

    # ---- photos --------------------------------------------------------------------------------
    def may_see(self, photo_id: int) -> bool:
        """Validation and test photos stay out of sight, except those chosen for the demo."""
        photo = self.collection.photos.get(photo_id)
        return (self.visitors.get(photo_id) is not None or photo_id in self.demo_photos
                or (photo is not None and photo.split == "train"))

    def read_photo(self, photo_id: int):
        """For the model: the photo as it is, or ``None`` when the request has none."""
        if photo_id in self.visitors or photo_id < 0:
            return self.visitors.get(photo_id)
        return self.read_archive_photo(photo_id)

    def _jpeg(self, photo_id: int) -> bytes:
        """Written anew, so that nothing hidden in the file (names, places) gets out."""
        image = self.read_photo(photo_id).copy()
        image.thumbnail((MAX_SIDE, MAX_SIDE))
        image.info.clear()
        out = io.BytesIO()
        image.save(out, "JPEG", quality=88)
        return out.getvalue()

    def add_photo(self, data: bytes) -> dict:
        try:
            image = Image.open(io.BytesIO(data), formats=FORMATS)
            if image.width * image.height > MAX_PIXELS:
                raise Refused("the photo has too many pixels")
            image = image.convert("RGB")
        except Refused:
            raise
        except Exception:  # noqa: BLE001 - broken files raise all sorts of errors
            raise Refused("this is not a readable JPEG, PNG or WebP photo") from None
        if min(image.size) < 32:
            raise Refused("the photo is too small")
        image.thumbnail((MAX_SIDE, MAX_SIDE))
        image.info.clear()
        photo_id = self.add_visitor(np.array(image))
        with self.lock:
            self.visitors[photo_id] = image
            while len(self.visitors) > 100:
                self.visitors.popitem(last=False)
        return dict(photo=photo_id)

    def _photo(self, value) -> int:
        """The photo that a request is about; without one, a blank visitor."""
        if value is None:
            return self.add_visitor(None)
        if type(value) is not int or not self.may_see(value):
            raise Refused("this photo is not here (any more)")
        return value

    # ---- by hand -------------------------------------------------------------------------------
    def step(self, body: dict) -> dict:
        """One tool, used by a person."""
        action = body.get("action")
        if action not in BY_HAND:
            raise Refused("unknown action")
        request = dict(photo=self._photo(body.get("photo")), action=action)
        allowed = {*ARGUMENTS[action], *(("part", "query") if action == "similar" else ())}
        for name in allowed & set(body):
            value = body[name]
            if isinstance(value, list):
                request[name] = [str(v)[:200] for v in value[:6]]
            elif value not in (None, ""):
                request[name] = str(value)[:300]
        result = self.archive([request])[0]
        return dict(result=result, text=describe(result))

    # ---- the model -----------------------------------------------------------------------------
    def ask(self, body: dict) -> dict:
        text = str(body.get("text") or "").strip()
        if not text or len(text) > MAX_TEXT:
            raise Refused(f"a request has 1 to {MAX_TEXT} characters")
        try:
            most = int(body.get("max_actions") or self.endpoint.max_actions)
        except (TypeError, ValueError):
            raise Refused("the limit of actions must be a number") from None
        photo = self._photo(body.get("photo"))
        with self.lock:
            if sum(not run.finished for run in self.runs.values()) >= MOST_RUNS:
                raise Refused("the model is busy with other requests")
            run = Run(secrets.token_urlsafe(12), self.archive, self.read_photo, self.endpoint,
                      self.collection.entries, dict(photo=photo, text="Question: " + text),
                      min(max(most, 1), MOST_ACTIONS))
            self.runs[run.number] = run
            while len(self.runs) > 50:
                self.runs.popitem(last=False)
        run.start()
        return dict(run=run.number)

    def stop(self, body: dict) -> dict:
        run = self.runs.get(str(body.get("run")))
        if run is None:
            raise Refused("there is no such run")
        run.stop()
        return {}

    def test(self, body: dict) -> dict:
        try:
            return dict(message=test(self.endpoint))
        except EndpointError as error:
            raise Refused(str(error)) from None

    def settings(self, body: dict) -> dict:
        if not self.local:
            raise Refused("the settings can only be changed when the site is on this machine only")
        try:
            self.endpoint = self.endpoint.changed(
                str(body.get("base_url") or "")[:300], str(body.get("model") or ""),
                str(body.get("api_key") or "")[:500])
        except ValueError as error:
            raise Refused(str(error)) from None
        return self.endpoint.public()

    def info(self) -> dict:
        return dict(title=self.title, photos=self.count, entries=len(self.collection.entries),
                    demo=self.demo, can_change=self.local, endpoint=self.endpoint.public())


def make_site_server(site: Site, port: int, host: str = "127.0.0.1") -> ThreadingHTTPServer:
    posts = {"/api/step": site.step, "/api/ask": site.ask, "/api/stop": site.stop,
             "/api/test": site.test, "/api/settings": site.settings}

    class Handler(BaseHTTPRequestHandler):
        timeout = 60

        def _send(self, status: int, body: bytes, kind: str, cache: str = "no-store") -> None:
            self.send_response(status)
            self._headers(kind, cache)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _headers(self, kind: str, cache: str = "no-store") -> None:
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", cache)
            self.send_header("Content-Security-Policy", POLICY)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")

        def _json(self, value, status: int = 200) -> None:
            self._send(status, json.dumps(value).encode(), "application/json")

        def _known_host(self) -> bool:
            """On this machine only: a strange name points to a trick (DNS rebinding)."""
            name = re.sub(r":\d+$", "", self.headers.get("Host", "")).strip("[]")
            return not site.local or name in LOCAL

        def do_GET(self):  # noqa: N802 - the name http.server asks for
            path = self.path.split("?")[0]
            if not self._known_host():
                return self._json(dict(error="unknown host"), 403)
            if path in FILES:
                name, kind = FILES[path]
                return self._send(200, (STATIC / name).read_bytes(), kind + "; charset=utf-8")
            if path == "/api/info":
                return self._json(site.info())
            if match := re.fullmatch(r"/photo/(-?\d{1,12})", path):
                photo_id = int(match[1])
                if site.may_see(photo_id):
                    return self._send(200, site.jpeg(photo_id), "image/jpeg", "max-age=600")
            if match := re.fullmatch(r"/api/events/([\w-]{1,40})", path):
                if match[1] in site.runs:
                    return self._stream(site.runs[match[1]])
            return self._json(dict(error="not found"), 404)

        def do_POST(self):  # noqa: N802
            # a form or a script of another site cannot send this header without permission
            if self.headers.get("X-Arxives") != "1" or not self._known_host():
                return self._json(dict(error="refused"), 403)
            photo = self.path == "/api/photo"
            length = self.headers.get("Content-Length", "")
            if not length.isdigit() or int(length) > (MAX_PHOTO if photo else MAX_JSON):
                self.close_connection = True
                return self._json(dict(error="too large"), 413)
            data = self.rfile.read(int(length))
            try:
                if photo:
                    return self._json(site.add_photo(data))
                body = json.loads(data or b"{}")
                if self.path not in posts or not isinstance(body, dict):
                    return self._json(dict(error="not found"), 404)
                return self._json(posts[self.path](body))
            except Refused as error:
                return self._json(dict(error=str(error)), 400)
            except (ValueError, RecursionError):
                return self._json(dict(error="not understood"), 400)

        def _stream(self, run: Run) -> None:
            last = self.headers.get("Last-Event-ID", "")
            sent = int(last) + 1 if last.isdigit() else 0
            self.send_response(200)
            self._headers("text/event-stream")
            self.end_headers()
            try:
                while True:
                    events = run.read(sent)
                    for event in events:
                        line = f"id: {sent}\ndata: {json.dumps(event)}\n\n"
                        self.wfile.write(line.encode())
                        sent += 1
                    if not events:
                        self.wfile.write(b": still here\n\n")
                    self.wfile.flush()
                    if run.finished and sent >= len(run.events):
                        return
            except OSError:
                return  # the page was closed

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer((host, port), Handler)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--paths", required=True, help="YAML file with the locations")
    parser.add_argument("--model-config", help="YAML file with the model endpoint")
    parser.add_argument("--demo", help="JSON file with [{photo, question}]")
    parser.add_argument("--port", type=int, default=8790)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--device", default="cuda", help="for the archive in this process")
    parser.add_argument("--no-parts", action="store_true", help="without the part detector")
    parser.add_argument("--use-server", action="store_true",
                        help="use the archive server of the paths file, not one in this process")
    args = parser.parse_args()
    paths = Paths.load(args.paths)
    if args.use_server:
        from arxives.archive.client import ArchiveClient

        client = ArchiveClient(paths.archive_urls[:1], tries=3, wait=1.0)
        archive, add_visitor = client, client.add_visitor
        collection = Collection.load(paths.collection)
    else:
        from arxives.archive.server import open_archive

        opened = open_archive(paths, args.device, not args.no_parts)
        archive, add_visitor, collection = opened.step, opened.add_visitor, opened.collection
    demo = json.loads(Path(args.demo).read_text(encoding="utf-8")) if args.demo else []
    local = args.host in LOCAL
    if not local:
        print("WARNING: this site has no login. Everybody who can reach this address can read "
              "the archive and use the model.", flush=True)
    site = Site(collection, PhotoReader(collection, paths.images), archive, add_visitor,
                Endpoint.load(args.model_config), demo, local)
    server = make_site_server(site, args.port, args.host)
    print(f"the archive is open at http://{args.host}:{server.server_port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
