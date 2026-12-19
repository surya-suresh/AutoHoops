"""Deterministic producer/consumer tests. Throughput gates live in backend.benchmark."""
from threading import Event
import unittest
from unittest.mock import Mock, patch

from backend.benchmark import PacedCamera, report
from backend.stream import LiveVision


class StreamTests(unittest.TestCase):
    @patch("backend.config.vision_module")
    def test_physical_camera_uses_host_clock_and_skips_masks(self, module):
        vision = module.return_value
        camera = Mock()
        vision.open_source.return_value = camera, True
        stream = LiveVision.from_camera(0, {}, retry_reads=True)
        vision.open_source.assert_called_once_with("0", {})
        vision.VisionPipeline.assert_called_once_with({}, masks=False)
        self.assertFalse(stream.shared)
        self.assertTrue(stream.retry_reads)
        self.assertIs(stream.camera, camera)

    def test_station_retries_transient_read_failure(self):
        camera = Mock()
        camera.read.side_effect = [(False, None), (True, 1), (False, None)]
        camera.isOpened.side_effect = [True, False]
        with LiveVision(camera, Mock(process=Mock(return_value=({}, None))), retry_reads=True) as stream:
            self.assertEqual(stream.observations.take(2).image, 1)
            self.assertIsNone(stream.observations.take(2))
            self.assertIsNone(stream.error)

    def test_slow_vision_and_control_each_keep_only_newest_item(self):
        # hold the first inference until every other frame is captured, then
        # hold the consumer until vision closes. This avoids sleep-based races.
        started = Event()
        released = Event()
        camera = Mock()
        seen = []

        def frames():
            yield True, 1
            self.assertTrue(started.wait(2))
            for i in (2, 3, 4):
                yield True, i
            yield False, None

        def process(frame, t):
            started.set()
            self.assertTrue(released.wait(2))
            return {"frame": frame, "t_s": t}, None

        camera.read.side_effect = frames()
        camera.release.side_effect = released.set
        with LiveVision(camera, Mock(process=process), on_frame=seen.append) as stream:
            stream.worker.join(3)
            self.assertFalse(stream.worker.is_alive())
            self.assertIsNone(stream.error)
            self.assertEqual([item.index for item in seen], [1, 4])
            self.assertTrue(all(item.latency_ms >= 0 and item.read_s == item.t_s for item in seen))
            self.assertEqual(stream.observations.take().state["frame"], 4)
            self.assertIsNone(stream.observations.take())
            self.assertEqual(stream.stats()["capture_drops"], 2)
            self.assertEqual(stream.stats()["control_drops"], 1)
        camera.release.assert_called_once_with()

    def test_shared_source_skips_duplicate_and_rejects_rewind(self):
        camera = Mock()

        def frames():
            for i, t in enumerate((4., 4., 2.)):
                camera.frame_index, camera.timestamp = 100 + i, t
                yield True, i

        camera.read.side_effect = frames()
        pipeline = Mock(process=Mock(return_value=({}, None)))
        with LiveVision(camera, pipeline, shared=True) as stream:
            item = stream.observations.take(2)
            self.assertEqual((item.index, item.t_s), (100, 4.))
            self.assertIsNone(stream.observations.take(2))
            self.assertIsInstance(stream.error, ValueError)
            pipeline.process.assert_called_once_with(0, 4.)
        camera.release.assert_called_once_with()

    def test_processing_error_is_visible_and_releases_camera(self):
        camera = Mock()
        camera.read.side_effect = [(True, 0), (False, None)]
        pipeline = Mock(process=Mock(side_effect=ValueError("bad calibration")))
        with LiveVision(camera, pipeline) as stream:
            self.assertIsNone(stream.observations.take(2))
            self.assertEqual(str(stream.error), "bad calibration")
            self.assertTrue(stream.observations.closed)
            self.assertEqual(stream.processed, 0)
        camera.release.assert_called_once_with()


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.camera = PacedCamera([object()], fps=30, warmup=1, duration=10)
        self.camera.deliveries = [(i, i / 30) for i in range(330)]
        self.observed = [(i + 1, 100 if i < 30 else 10, True) for i in range(330)]

    def test_counts_use_measured_ids_and_ignore_warmup(self):
        scores = report(self.camera, self.observed[:-3], range(1, 328, 2))
        self.assertEqual(scores["processed_percent"], 99.)
        self.assertEqual(scores["read_to_vision_ms"]["p95"], 10.)
        self.assertEqual(scores["raw_drops"], 3)
        self.assertEqual(scores["control_drops"], 148)
        self.assertTrue(scores["passed"])

    def test_slow_source_cannot_pass_throughput(self):
        self.camera.deliveries = [(i, i / 25) for i in range(330)]
        scores = report(self.camera, self.observed, [])
        self.assertFalse(scores["source_ok"])
        self.assertFalse(scores["passed"])

    def test_reject_slow_overwritten_duplicate_or_untracked_results(self):
        slow = [(i, 34, True) for i, _, _ in self.observed]
        missing = [(i, 5, False) for i, _, _ in self.observed]
        for rows in (self.observed[:-4], slow, missing):
            self.assertFalse(report(self.camera, rows, [])["passed"])
        with self.assertRaisesRegex(RuntimeError, "duplicate"):
            report(self.camera, self.observed + self.observed[-1:], [])
