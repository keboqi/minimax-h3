"""Bounded browser microphone input for interactive live sessions."""

from collections import deque
import threading

import numpy as np

from .schema import FRAME_SAMPLES

_FRAME_BYTES = 2 * FRAME_SAMPLES
_MAX_BYTES = 6 * _FRAME_BYTES  # 0.8 seconds of mono PCM16 at 24 kHz


class LiveMicBuffer:
    """Keep push-to-talk boundaries in order with the audio they terminate."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pcm = bytearray()
        self._offset = 0  # Absolute byte position of the next unread sample.
        self._ends: deque[int] = deque()

    def push(self, raw: bytes) -> None:
        size = len(raw) - len(raw) % 2
        if not size:
            return
        with self._lock:
            # Trim before copying even when a single packet exceeds capacity.
            skip = max(0, size - _MAX_BYTES)
            self._pcm.extend(raw[skip:size])
            overflow = max(0, len(self._pcm) - _MAX_BYTES)
            del self._pcm[:overflow]
            self._offset += skip + overflow
            # Coalesce expired boundaries into one flush before retained audio.
            while len(self._ends) > 1 and self._ends[1] <= self._offset:
                self._ends.popleft()

    def end_turn(self) -> None:
        with self._lock:
            end = self._offset + len(self._pcm)
            if not self._ends or self._ends[-1] != end:
                self._ends.append(end)

    def pop_frame(self) -> tuple[np.ndarray, bool]:
        with self._lock:
            size = min(_FRAME_BYTES, len(self._pcm))
            if self._ends:
                size = min(size, max(0, self._ends[0] - self._offset))
            raw = self._pcm[:size]
            del self._pcm[:size]
            self._offset += size
            ended = bool(self._ends and self._ends[0] <= self._offset)
            if ended:
                self._ends.popleft()

        frame = np.zeros(FRAME_SAMPLES, dtype=np.float32)
        frame[:size // 2] = np.frombuffer(raw, dtype="<i2")
        frame *= 1 / 32768.0
        return frame, ended
