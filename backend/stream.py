"""Keep camera and ordered vision processing independent of UI and USB waits."""
from dataclasses import dataclass
from threading import Condition, Event, Thread
from time import monotonic


@dataclass
class Observation:
    index: int
    t_s: float          # source time, or host read-completion time for USB cameras
    read_s: float       # host monotonic
    image: object
    state: dict = None
    ready_s: float = 0.

    @property
    def latency_ms(self):
        return 1000 * (self.ready_s - self.read_s)


class Latest:
    """A one-item mailbox. Finishing the producer still delivers its last item."""

    def __init__(self):
        self.cv = Condition()
        self.value = None
        self.closed = False
        self.drops = 0

    def put(self, value):
        with self.cv:
            if self.value is not None:
                self.drops += 1
            self.value = value
            self.cv.notify()

    def take(self, timeout=None):
        with self.cv:
            self.cv.wait_for(lambda: self.closed or self.value is not None, timeout)
            item, self.value = self.value, None
            return item

    def close(self):
        with self.cv:
            self.closed = True
            self.cv.notify_all()


class LiveVision:
    """Single reader, one ordered tracker and a separate latest-state consumer."""

    @classmethod
    def from_camera(cls, source, profile, *, retry_reads=False):
        from .config import vision_module

        vision = vision_module()
        pipeline = vision.VisionPipeline(profile, masks=False)
        camera, _ = vision.open_source(str(source), profile)
        return cls(camera, pipeline, retry_reads=retry_reads)

    def __init__(self, camera, pipeline, shared=False, on_frame=None, *, retry_reads=False):
        self.retry_reads = retry_reads
        self.camera, self.pipeline = camera, pipeline
        self.shared, self.on_frame = shared, on_frame
        self.raw, self.observations = Latest(), Latest()
        self.stop = Event()
        self.error = self.latest = None
        self.captured = self.processed = 0
        self.first_read = self.last_read = None
        self.reader = Thread(target=self._capture, name="capture", daemon=True)
        self.worker = Thread(target=self._process, name="vision", daemon=True)

    def __enter__(self):
        self.worker.start()
        self.reader.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.raw.close()
        self.worker.join(timeout=2)
        # only the reader releases the camera, even when a device read hangs.
        self.reader.join(timeout=1)

    def _capture(self):
        try:
            last = None
            while not self.stop.is_set():
                ok, image = self.camera.read(timeout_s=.05) if self.shared else self.camera.read()
                read = monotonic()
                if not ok:
                    if self.retry_reads and self.camera.isOpened():
                        self.stop.wait(.02)
                        continue
                    if self.shared and self.camera.isOpened():
                        continue
                    break
                t = self.camera.timestamp if self.shared else read
                if t == last:
                    continue
                if last is not None and t < last:
                    raise ValueError("Camera clock rewound. Restart tracking.")
                last = t
                self.first_read = self.first_read or read
                self.last_read = read
                self.captured += 1
                index = self.camera.frame_index if self.shared else self.captured
                self.raw.put(Observation(index, t, read, image))
        except Exception as error:
            self.error = error
        finally:
            self.raw.close()
            self.camera.release()

    def _process(self):
        try:
            while not self.stop.is_set():
                item = self.raw.take()
                if item is None:
                    break
                item.state, _ = self.pipeline.process(item.image, item.t_s)
                item.ready_s = monotonic()
                self.processed += 1
                self.latest = item
                if self.on_frame:
                    self.on_frame(item)
                self.observations.put(item)
        except Exception as error:
            self.error = error
            self.stop.set()
        finally:
            self.observations.close()

    def stats(self):
        elapsed = (self.last_read - self.first_read) if self.captured > 1 else 0
        return dict(captured=self.captured, processed=self.processed,
                    capture_fps=round((self.captured - 1) / elapsed, 2) if elapsed else 0.,
                    vision_fps=round(max(0, self.processed - 1) / elapsed, 2) if elapsed else 0.,
                    capture_drops=self.raw.drops, control_drops=self.observations.drops)
