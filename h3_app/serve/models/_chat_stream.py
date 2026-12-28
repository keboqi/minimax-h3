"""Bridge scheduler token callbacks to OpenAI-compatible chat chunks."""

from __future__ import annotations

import json
from queue import SimpleQueue
import threading
import time
from typing import Callable, Iterator


class ChatTokenStream:
    """Never block the shared decode thread on a slow consumer."""

    def __init__(self, cancel_event: threading.Event | None) -> None:
        self.cancel = cancel_event or threading.Event()
        self._tokens: SimpleQueue[int | BaseException | None] = SimpleQueue()

    def push(self, token: int) -> None:
        self._tokens.put(token)

    def finish(self, error: BaseException | None) -> None:
        self._tokens.put(error)

    def chunks(self, model_id: str, request_id: str, decode: Callable[[list[int]], str]) -> Iterator[str]:
        created = int(time.time())

        def chunk(delta: dict[str, str], reason: str | None = None) -> str:
            return json.dumps({
                "id": f"chatcmpl-{request_id}",
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_id,
                "choices": [{"index": 0, "delta": delta, "finish_reason": reason}],
            })

        seen: list[int] = []
        emitted = 0
        try:
            while True:
                token = self._tokens.get()
                if token is None:
                    break
                if isinstance(token, BaseException):
                    raise token
                seen.append(token)
                text = decode(seen)
                if len(text) > emitted:
                    yield chunk({"content": text[emitted:]})
                    emitted = len(text)
        except BaseException:
            self.cancel.set()
            raise
        yield chunk({}, "stop")
