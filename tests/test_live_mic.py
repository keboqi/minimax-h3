import numpy as np

from h3_app.podcast.live_mic import LiveMicBuffer
from h3_app.podcast.schema import FRAME_SAMPLES


def test_turn_end_follows_last_sample_and_keeps_next_turn_separate():
    mic = LiveMicBuffer()
    mic.push(np.full(FRAME_SAMPLES - 1, 16384, dtype="<i2").tobytes())
    mic.push(np.array([16384, -32768], dtype="<i2").tobytes())
    mic.end_turn()
    mic.end_turn()
    mic.push(np.array([8192], dtype="<i2").tobytes() + b"x")
    mic.end_turn()

    frame, ended = mic.pop_frame()
    assert not ended
    assert frame.dtype == np.float32
    assert frame.shape == (FRAME_SAMPLES,)
    assert np.all(frame == 0.5)
    for expected in (-1.0, 0.25):
        frame, ended = mic.pop_frame()
        assert ended
        assert frame[0] == expected
        assert not frame[1:].any()
    frame, ended = mic.pop_frame()
    assert not ended and not frame.any()


def test_oversized_packet_preserves_only_latest_six_frames():
    mic = LiveMicBuffer()
    mic.push(b"\x01\x00")
    mic.end_turn()
    samples = np.arange(7 * FRAME_SAMPLES, dtype="<i2")
    mic.push(samples.tobytes())
    mic.end_turn()

    # Flush the expired turn before starting the retained one.
    frame, ended = mic.pop_frame()
    assert ended and not frame.any()
    for index, expected in enumerate(samples.reshape(7, -1)[1:]):
        frame, ended = mic.pop_frame()
        assert ended == (index == 5)
        np.testing.assert_array_equal(frame, expected / 32768.0)
