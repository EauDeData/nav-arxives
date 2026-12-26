"""One request to the model, played by the loop of the benchmark and told event by event."""

from __future__ import annotations

import random
import threading
import time

from arxives.play.actions import describe, parse_action
from arxives.play.loop import Player
from arxives.play.prompts import SOLVE
from arxives.web.endpoint import Call, ChatModel, Endpoint, EndpointError, Stopped

NEEDS_PHOTO = ("similar", "compare", "read_text")


class Run:
    """Plays in its own thread.  ``events`` only grows; readers wait on ``changed``.

    Events (dicts with ``type``):

    start     most, photo          the limit of actions
    thinking  n                    the model is asked for action ``n``
    action    n, raw, action       what it wrote; ``action`` is ``None`` when it is not usable
    result    n, request, result   what the archive returned, with ``text`` as the model reads it
    told      n, text              an answer of the loop itself: not usable, or done before
    answer    text, entry, pages   the end; ``pages`` are the entries it opened
    stopped / failed (message)     other ends
    end                            nothing more will come
    """

    def __init__(self, number: str, archive, read_photo, endpoint: Endpoint, entries: list[str],
                 task: dict, max_actions: int):
        self.number, self.entries, self.task = number, entries, task
        self.events: list[dict] = []
        self.changed = threading.Condition()
        self.archive, self.read_photo = archive, read_photo
        self.call, self.model = Call(endpoint), None
        self.max_actions = max_actions
        self.turn, self.replied, self.pages = 0, True, []
        self.finished = False
        self.model = ChatModel(self.call)
        self.started = time.time()
        self.thread = threading.Thread(target=self._play, daemon=True)

    def start(self) -> None:
        self.thread.start()
        clock = threading.Timer(self.call.endpoint.max_seconds, self.stop, ("time",))
        clock.daemon = True
        clock.start()

    def stop(self, reason: str = "asked") -> None:
        self.reason = reason
        self.call.stop()

    # ---- the three places where the loop meets the world ---------------------------------------
    def _generate(self, episodes, images) -> list[str]:
        self._tell_reply(episodes[0])
        self.turn += 1
        self._add("thinking", n=self.turn)
        texts = self.model(episodes, images)
        self._add("action", n=self.turn, raw=texts[0], action=parse_action(texts[0]))
        self.replied = False
        return texts

    def _step(self, requests: list[dict]) -> list[dict]:
        if self.call.stopped.is_set():
            raise Stopped
        results = self.archive(requests)
        for request, result in zip(requests, results):
            if request["action"] == "answer":
                continue
            if "facts" in result and result["entry"] not in self.pages:
                self.pages.append(result["entry"])
            shown = {k: v for k, v in request.items() if k != "photo"}
            self._add("result", n=self.turn, request=shown, result=result,
                      text=describe(result))
            self.replied = True
        return results

    def _tell_reply(self, episode) -> None:
        """A turn that never reached the archive still got an answer from the loop."""
        if not self.replied:
            self._add("told", n=self.turn, text=episode.messages[-1]["content"])
            self.replied = True

    # ---- the run -------------------------------------------------------------------------------
    def _play(self) -> None:
        try:
            self._add("start", most=self.max_actions, photo=self.task["photo"])
            player = Player(self._step, self.read_photo, self.max_actions)
            episode = player.play(self._generate, [self.task], SOLVE, random.Random())[0]
            if self.call.stopped.is_set():
                raise Stopped
            if episode.outcome is None:
                self._tell_reply(episode)
                self._add("failed", message=f"no answer within {self.max_actions} actions",
                          pages=self.pages)
            else:
                entry = None if episode.entry is None else self.entries[episode.entry]
                self._add("answer", text=episode.outcome, entry=entry, pages=self.pages)
        except Stopped:
            why = "the time was over" if getattr(self, "reason", "") == "time" else "stopped"
            self._add("stopped", message=why, pages=self.pages)
        except EndpointError as error:
            self._add("failed", message=str(error), pages=self.pages)
        except Exception as error:  # noqa: BLE001 - the page must hear of any end
            print("run failed:", repr(error)[:300], flush=True)
            self._add("failed", message="something went wrong in the archive", pages=self.pages)
        finally:
            self._add("end")

    def _add(self, kind: str, **values) -> None:
        with self.changed:
            self.events.append(dict(values, type=kind))
            self.finished = kind == "end"
            self.changed.notify_all()

    def read(self, start: int, wait: float = 15.0) -> list[dict]:
        """The events from number ``start`` on; waits a while for the next one."""
        with self.changed:
            if len(self.events) <= start and not self.finished:
                self.changed.wait(wait)
            return self.events[start:]
