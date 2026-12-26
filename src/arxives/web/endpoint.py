"""A model behind an OpenAI-compatible endpoint, as the ``generate`` function of the play loop.

The key stays in this process, and only the configured address is ever called: redirects are not
followed.
"""

from __future__ import annotations

import base64
import dataclasses
import http.client
import io
import json
import os
import socket
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import yaml

MAX_REPLY = 2_000_000  # bytes


class EndpointError(RuntimeError):
    """The model could not be asked.  The message is fit for the page: it never has the key."""


class Stopped(RuntimeError):
    """Somebody pressed Stop, or the time of the run was over."""


@dataclass
class Endpoint:
    """``web.yaml``.  Environment variables (ARXIVES_MODEL_URL, _NAME, _KEY) go first."""

    base_url: str = "http://127.0.0.1:8000/v1"
    model: str = "navigator"
    api_key: str = dataclasses.field(default="", repr=False)
    timeout: float = 60.0  # seconds for one turn
    max_tokens: int = 220
    max_actions: int = 8
    max_seconds: float = 300.0  # for a whole request

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Endpoint":
        values = yaml.safe_load(Path(path).read_text()) if path else {}
        unknown = set(values or {}) - {f.name for f in dataclasses.fields(cls)}
        if unknown:
            raise ValueError(f"{path}: unknown settings {sorted(unknown)}")
        endpoint = cls(**(values or {}))
        for name, variable in (("base_url", "URL"), ("model", "NAME"), ("api_key", "KEY")):
            value = os.environ.get("ARXIVES_MODEL_" + variable)
            if value:
                setattr(endpoint, name, value)
        endpoint.check()
        return endpoint

    def check(self) -> None:
        parts = urlsplit(self.base_url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError("the address must look like http://127.0.0.1:8000/v1")
        if parts.username or parts.password or parts.query or parts.fragment:
            raise ValueError("the address must not hold a password or a query")
        parts.port  # noqa: B018 - raises ValueError when it is not a number
        if not self.model or len(self.model) > 200:
            raise ValueError("the name of the model is missing or too long")
        if any(c in self.api_key for c in "\r\n"):
            raise ValueError("the key must be one line")

    def public(self) -> dict:
        """What the browser may know."""
        return dict(base_url=self.base_url, model=self.model, has_key=bool(self.api_key),
                    max_actions=self.max_actions)

    def changed(self, base_url: str, model: str, api_key: str = "") -> "Endpoint":
        """New settings.  A stored key is never sent to another address."""
        if not api_key and base_url == self.base_url:
            api_key = self.api_key
        endpoint = dataclasses.replace(self, base_url=base_url, model=model, api_key=api_key)
        endpoint.check()
        return endpoint


class Call:
    """One request that another thread can break off (a server like vLLM then stops writing)."""

    def __init__(self, endpoint: Endpoint):
        self.endpoint, self.connection = endpoint, None
        self.stopped, self.lock = threading.Event(), threading.Lock()

    def stop(self) -> None:
        self.stopped.set()
        with self.lock:
            sock = getattr(self.connection, "sock", None)
        if sock:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def __call__(self, method: str, path: str, body: dict | None = None,
                 timeout: float | None = None) -> dict:
        if self.stopped.is_set():
            raise Stopped
        e, parts = self.endpoint, urlsplit(self.endpoint.base_url)
        kind = (http.client.HTTPSConnection if parts.scheme == "https"
                else http.client.HTTPConnection)
        timeout = timeout or e.timeout
        connection = kind(parts.hostname, parts.port, timeout=timeout)
        with self.lock:
            self.connection = connection
        headers = {"Content-Type": "application/json"}
        if e.api_key:
            headers["Authorization"] = "Bearer " + e.api_key
        # the timeout of a socket is for one read; this one is for the whole answer
        alarm = threading.Timer(timeout, self._abandon, (connection,))
        alarm.daemon = True
        started = time.time()
        alarm.start()
        try:
            connection.request(method, parts.path.rstrip("/") + path,
                               json.dumps(body) if body is not None else None, headers)
            answer = connection.getresponse()
            data = answer.read(MAX_REPLY)
        except (OSError, http.client.HTTPException) as error:
            if self.stopped.is_set():
                raise Stopped from None
            if isinstance(error, TimeoutError) or time.time() - started > 0.95 * timeout:
                raise EndpointError(f"the model did not answer within {timeout:.0f} s") from None
            raise EndpointError(f"the model cannot be reached ({type(error).__name__})") from None
        finally:
            alarm.cancel()
            connection.close()
        if self.stopped.is_set():
            raise Stopped
        if answer.status != 200:
            raise EndpointError(f"the model server answered with status {answer.status}")
        try:
            return json.loads(data)
        except ValueError:
            raise EndpointError("the model server sent something that is not JSON") from None

    @staticmethod
    def _abandon(connection) -> None:
        sock = getattr(connection, "sock", None)
        if sock:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


def test(endpoint: Endpoint) -> str:
    """Asks for the list of models; says in words what is wrong, or that all is well."""
    found = Call(endpoint)("GET", "/models", timeout=min(10.0, endpoint.timeout))
    rows = found.get("data") if isinstance(found, dict) else None
    names = [str(m.get("id")) for m in rows or () if isinstance(m, dict)]
    if endpoint.model not in names:
        listed = ", ".join(names[:8])[:300] or "none"
        raise EndpointError(f"connected, but there is no model '{endpoint.model}'. "
                            f"There are: {listed}")
    return f"connected: '{endpoint.model}' is ready"


def to_chat(messages: list[dict], image) -> list[dict]:
    """The conversation of an episode in the chat format, with its photo if it has one.

    The chat template of Qwen3-VL makes the same tokens from it as the trainer does.
    """
    out = []
    for message in messages:
        content = message["content"]
        if isinstance(content, list):
            text = _plain(content[1]["text"])
            content = [dict(type="text", text=text)]
            if image is not None:
                content.insert(0, dict(type="image_url", image_url=dict(url=data_url(image))))
        elif message["role"] == "user":
            content = _plain(content)
        out.append(dict(role=message["role"], content=content))
    return out


def _plain(text: str) -> str:
    """Nothing that comes from outside may pass for a control token."""
    return text.replace("<|", "< |")


def data_url(image) -> str:
    """Without loss, so that the model sees the pixels it would see in the benchmark."""
    data = io.BytesIO()
    image.save(data, "PNG")
    return "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()


class ChatModel:
    """``generate`` for :class:`arxives.play.loop.Player`, one episode at a time, greedy."""

    def __init__(self, call: Call):
        self.call = call

    def __call__(self, episodes, images) -> list[str]:
        return [self._turn(e, image) for e, image in zip(episodes, images)]

    def _turn(self, episode, image) -> str:
        e = self.call.endpoint
        answer = self.call("POST", "/chat/completions", dict(
            model=e.model, messages=to_chat(episode.messages, image), temperature=0.0,
            max_tokens=e.max_tokens))
        try:
            return str(answer["choices"][0]["message"]["content"] or "")
        except (KeyError, IndexError, TypeError):
            raise EndpointError("the model server sent an answer without a message") from None
