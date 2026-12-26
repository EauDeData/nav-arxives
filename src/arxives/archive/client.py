"""Asking the archive: over HTTP (one or several copies of the server) or in the same process."""

from __future__ import annotations

import io
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor


class ArchiveClient:
    """Shares the requests between several copies of the archive.  Call it with a list."""

    def __init__(self, urls: list[str], tries: int = 30, wait: float = 10.0,
                 timeout: float = 600.0):
        if not urls:
            raise ValueError("no archive address given")
        self.urls, self.tries, self.wait, self.timeout = list(urls), tries, wait, timeout

    def _post(self, url: str, requests: list[dict]) -> list[dict]:
        if not requests:
            return []
        body = json.dumps(requests).encode()
        for attempt in range(self.tries):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, body),
                                            timeout=self.timeout) as answer:
                    return json.loads(answer.read())
            except OSError as error:
                print("archive not answering, try", attempt, repr(error)[:100], flush=True)
                time.sleep(self.wait)
        raise RuntimeError("the archive is down")

    def __call__(self, requests: list[dict]) -> list[dict]:
        if len(self.urls) == 1 or len(requests) < 8:
            return self._post(self.urls[0], requests)
        size = -(-len(requests) // len(self.urls))
        shares = [requests[i * size:(i + 1) * size] for i in range(len(self.urls))]
        with ThreadPoolExecutor(len(self.urls)) as pool:
            return [r for part in pool.map(self._post, self.urls, shares) for r in part]

    def add_visitor(self, image=None) -> int:
        """See :meth:`arxives.archive.archive.Archive.add_visitor`."""
        body = b""
        if image is not None:
            from PIL import Image

            data = io.BytesIO()
            Image.fromarray(image).save(data, "PNG")
            body = data.getvalue()
        request = urllib.request.Request(self.urls[0].rstrip("/") + "/visitor", body,
                                         method="POST")
        with urllib.request.urlopen(request, timeout=self.timeout) as answer:
            return json.loads(answer.read())["photo"]
