"""Passes webcam frames from the simulator to another program through shared memory.

The viewer publishes the frames when it is started with --stream.
Another program reads them with:

    cap = LiveCamera("autohoops_cam")
    ok, frame = cap.read()
    gt = cap.ground_truth      # labels, without the mask images

Memory layout (little endian):
    0   magic "AHSM"           4   u32 version
    8   u64 sequence (odd while writing)
    16  u32 width, height, channels
    28  u32 label JSON length  32  f64 timestamp
    40  u64 frame index        48  u64 frame area capacity
    56  u64 set to 1 when the publisher closes
    64  frame bytes, then the label JSON

The publisher makes the sequence number odd while it is writing. The reader
checks the number before and after copying, so it never returns a frame that
was only half written.
"""
from __future__ import annotations

import json
import struct
import time
from multiprocessing import shared_memory

import numpy as np

MAGIC = b"AHSM"
HDR = 64
CLOSED_OFFSET = 56
GT_CAP = 1 << 20
DEFAULT_NAME = "autohoops_cam"


def _untrack(shm):
    """Before Python 3.13, a reader that exits would delete the memory the publisher is still using. Prevent that."""
    try:
        from multiprocessing import resource_tracker
        resource_tracker.unregister(shm._name, "shared_memory")
    except Exception:
        pass


class FramePublisher:
    def __init__(self, name: str = DEFAULT_NAME, max_width: int = 1920, max_height: int = 1080):
        self.name = name
        self.capacity = int(max_width * max_height * 3)
        size = HDR + self.capacity + GT_CAP
        try:
            old = shared_memory.SharedMemory(name=name)
            old.close()
            old.unlink()
        except FileNotFoundError:
            pass
        self.shm = shared_memory.SharedMemory(name=name, create=True, size=size)
        self.buf = self.shm.buf
        self.buf[0:4] = MAGIC
        struct.pack_into("<IQ", self.buf, 4, 1, 0)
        struct.pack_into("<Q", self.buf, 48, self.capacity)
        self.seq = 0

    def publish(self, frame_bgr: np.ndarray, timestamp: float, frame_index: int, gt: dict | None = None):
        h, w = frame_bgr.shape[:2]
        c = 1 if frame_bgr.ndim == 2 else frame_bgr.shape[2]
        nbytes = h * w * c
        if nbytes > self.capacity:
            raise ValueError(f"frame {w}x{h} exceeds shared-memory capacity; restart publisher with larger max size")
        gtb = json.dumps(gt).encode() if gt is not None else b""
        if len(gtb) > GT_CAP:
            gtb = b""
        self.seq += 1  # odd while writing
        struct.pack_into("<Q", self.buf, 8, self.seq)
        struct.pack_into("<IIII", self.buf, 16, w, h, c, len(gtb))
        struct.pack_into("<dQ", self.buf, 32, float(timestamp), int(frame_index))
        dst = np.ndarray((nbytes,), np.uint8, self.buf, HDR)
        dst[:] = np.ascontiguousarray(frame_bgr).reshape(-1)
        if gtb:
            self.buf[HDR + self.capacity: HDR + self.capacity + len(gtb)] = gtb
        self.seq += 1  # even again: the frame is complete
        struct.pack_into("<Q", self.buf, 8, self.seq)

    def close(self):
        try:
            struct.pack_into("<Q", self.buf, CLOSED_OFFSET, 1)
            self.buf.release() if hasattr(self.buf, "release") else None
        except Exception:
            pass
        self.shm.close()
        try:
            self.shm.unlink()
        except FileNotFoundError:
            pass


class LiveCamera:
    """Reads the published frames. Used like cv2.VideoCapture."""

    def __init__(self, name: str = DEFAULT_NAME, timeout_s: float = 10.0):
        t0 = time.time()
        while True:
            try:
                self.shm = shared_memory.SharedMemory(name=name)
                break
            except FileNotFoundError:
                if time.time() - t0 > timeout_s:
                    raise RuntimeError(f"no webcam stream '{name}'; start ./launch.sh viewer --stream first")
                time.sleep(0.1)
        _untrack(self.shm)
        if bytes(self.shm.buf[0:4]) != MAGIC:
            raise RuntimeError("shared memory segment is not an AutoHoops frame stream")
        self.capacity = struct.unpack_from("<Q", self.shm.buf, 48)[0]
        self.last_seq = 0
        self.ground_truth = None
        self.timestamp = None
        self.frame_index = None
        self._open = True

    def isOpened(self):
        return self._open and struct.unpack_from("<Q", self.shm.buf, CLOSED_OFFSET)[0] == 0

    def read(self, timeout_s: float = 2.0, wait_new: bool = True):
        if not self._open:
            return False, None
        t0 = time.time()
        buf = self.shm.buf
        while True:
            s1 = struct.unpack_from("<Q", buf, 8)[0]
            if s1 % 2 == 0 and s1 > 0 and (s1 != self.last_seq or not wait_new):
                w, h, c, gl = struct.unpack_from("<IIII", buf, 16)
                ts, fi = struct.unpack_from("<dQ", buf, 32)
                frame = np.ndarray((h * w * c,), np.uint8, buf, HDR).copy().reshape(h, w, c) if c > 1 else \
                    np.ndarray((h * w,), np.uint8, buf, HDR).copy().reshape(h, w)
                gtb = bytes(buf[HDR + self.capacity: HDR + self.capacity + gl]) if gl else b""
                s2 = struct.unpack_from("<Q", buf, 8)[0]
                if s1 == s2:
                    self.last_seq = s1
                    self.timestamp, self.frame_index = ts, fi
                    self.ground_truth = json.loads(gtb) if gtb else None
                    return True, frame
            if not self.isOpened() or time.time() - t0 > timeout_s:
                return False, None
            time.sleep(0.001)

    def release(self):
        if self._open:
            self.shm.close()
            self._open = False
