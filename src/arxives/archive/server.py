"""Serves the archive over HTTP on this machine only.

    arxives-serve --paths configs/paths.yaml --port 8781

POST a JSON list of requests (see ``arxives.archive.archive``), get a JSON list of results.
POST an image to /visitor, or nothing at all, to ask about a photo that is not in the collection;
the answer has the number to use as ``photo``.
There is no login: the server listens on 127.0.0.1 and must not be opened to a network.
"""

from __future__ import annotations

import argparse
import io
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image

from arxives.archive.archive import Archive
from arxives.archive.vectors import Vectors
from arxives.archive.words import WordIndex, build_word_index
from arxives.config import Paths
from arxives.data.collection import Collection
from arxives.data.photos import PhotoReader


def open_archive(paths: Paths, device: str = "cuda", parts: bool = True) -> Archive:
    """Loads everything the archive needs.  The word index is made at the first start.

    ``parts=False`` leaves the part detector (OWLv2) out.
    """
    from arxives.archive.detector import PartDetector
    from arxives.clip.model import ClipEncoder

    collection = Collection.load(paths.collection)
    index = Path(paths.word_index)
    if not index.exists():
        draft = index.with_suffix(f".draft{os.getpid()}")
        build_word_index(collection, draft)
        os.replace(draft, index)
    reader = PhotoReader(collection, paths.images)
    encoder = ClipEncoder(device, paths.clip_weights, paths.clip_model, paths.clip_pretrained)
    return Archive(collection, Vectors.load(paths.vectors), WordIndex(index),
                   encoder,
                   PartDetector(device) if parts else None, reader.square, device)


def make_server(archive: Archive, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802 - the name http.server asks for
            data = self.rfile.read(int(self.headers["Content-Length"]))
            if self.path == "/visitor":
                image = np.array(Image.open(io.BytesIO(data)).convert("RGB")) if data else None
                answer = dict(photo=archive.add_visitor(image))
            else:
                answer = archive.step(json.loads(data))
            body = json.dumps(answer).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", required=True, help="YAML file with the locations")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-parts", action="store_true", help="without the part detector")
    args = parser.parse_args()
    archive = open_archive(Paths.load(args.paths), args.device, not args.no_parts)
    print(f"archive ready: {len(archive.in_view)} photos in view of {len(archive.photos)}, "
          f"{len(archive.entries)} entries", flush=True)
    make_server(archive, args.port).serve_forever()


if __name__ == "__main__":
    main()
