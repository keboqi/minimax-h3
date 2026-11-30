"""PCM audio shared by the dubbing timeline and clone references (backed by `h3_app.audio.pcm`)."""

from pathlib import Path
import numpy as np

from h3_app.audio.pcm import FITTED_AUDIO_RATE, read_wav_slice, write_wav


def read_slice(path: Path, start: float, end: float) -> np.ndarray:
    """Read and resample a mono slice of a 16-bit PCM WAV."""
    return read_wav_slice(path, start, end, target_rate=FITTED_AUDIO_RATE)


__all__ = ["FITTED_AUDIO_RATE", "read_slice", "write_wav"]
