"""A gate between two things that share the CUDA context and must not happen at once: the
recording of a CUDA graph and a call into the GPU's video encoder.

The engines' launches are recorded as CUDA graphs during the first frames of a run
(`trt_runtime.Engine`), while the threads of the video writers are already handing frames to
the encoder. With FFmpeg 9.1 (PyAV 19.1) an encoder call that falls into a recording fails
("EncodePicture failed: generic error") and invalidates the recording: one run in ten of the
video tool died in its first frames, and with the encoder's `delay` at 0 every second one.
With FFmpeg 9.0 (PyAV 19.0) the two overlapped in every run without harm, which is how it
went unnoticed. CUDA forbids a number of calls while a stream of the context is recording, and
what the encoder does inside the driver is not ours to see, so the two are simply kept apart.

Any number of encoder calls may be in flight at once (the two output videos have an encoder
each, and neither waits for the other). A recording waits for those to return and holds new
ones back until it is done: a few milliseconds, and only in the first frames of a run, since
nothing is recorded after that.
"""
import threading
from contextlib import contextmanager


class Gate:
    def __init__(self):
        self._state = threading.Condition()
        self._calls = 0  # encoder calls in flight
        self._recordings = 0  # recordings in progress or waiting to start

    @contextmanager
    def encoder_call(self):
        """Around a call into the video encoder: waits while a graph is being recorded."""
        with self._state:
            while self._recordings:
                self._state.wait()
            self._calls += 1
        try:
            yield
        finally:
            with self._state:
                self._calls -= 1
                if not self._calls:
                    self._state.notify_all()

    @contextmanager
    def recording(self):
        """Around the recording of a CUDA graph: waits for the encoder calls in flight, and no
        new one starts before it is over."""
        with self._state:
            self._recordings += 1
            while self._calls:
                self._state.wait()
        try:
            yield
        finally:
            with self._state:
                self._recordings -= 1
                if not self._recordings:
                    self._state.notify_all()


GATE = Gate()
