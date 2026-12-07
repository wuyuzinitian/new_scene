"""Non-blocking diagnostic video output for the simulation thread."""

from __future__ import annotations

import queue
import threading

import cv2
import numpy as np


class AsyncVideoWriter:
    def __init__(self, path, fps, frame_size, queue_size=64):
        self._writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), frame_size
        )
        if not self._writer.isOpened():
            raise RuntimeError(f"failed to open video writer: {path}")
        self._queue = queue.Queue(maxsize=int(queue_size))
        self._sentinel = object()
        self._closed = False
        self.submitted_frames = 0
        self.written_frames = 0
        self.dropped_frames = 0
        self.error = None
        self._thread = threading.Thread(
            target=self._run, name="isaaclab-video-writer", daemon=True
        )
        self._thread.start()

    def write(self, frame):
        if self._closed:
            return
        self.submitted_frames += 1
        try:
            self._queue.put_nowait(np.ascontiguousarray(frame).copy())
        except queue.Full:
            self.dropped_frames += 1

    def _run(self):
        try:
            while True:
                frame = self._queue.get()
                if frame is self._sentinel:
                    break
                self._writer.write(frame)
                self.written_frames += 1
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
        finally:
            self._writer.release()

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self._thread.is_alive():
            self._queue.put(self._sentinel)
            self._thread.join()

    def stats(self):
        return {
            "mode": "background_bounded_queue",
            "submitted_frames": self.submitted_frames,
            "written_frames": self.written_frames,
            "dropped_frames": self.dropped_frames,
            "error": self.error,
        }
