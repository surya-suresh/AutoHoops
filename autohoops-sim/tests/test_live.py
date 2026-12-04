import numpy as np

from simulation.live import FramePublisher, LiveCamera


def test_shared_memory_roundtrip():
    pub = FramePublisher("autohoops_test", 320, 240)
    try:
        f = (np.arange(240 * 320 * 3) % 251).astype(np.uint8).reshape(240, 320, 3)
        pub.publish(f, 1.25, 7, {"hoop": {"rim_center_image": [1.0, 2.0]}})
        cap = LiveCamera("autohoops_test", timeout_s=1)
        ok, g = cap.read(timeout_s=1)
        assert ok and np.array_equal(f, g)
        assert cap.timestamp == 1.25 and cap.frame_index == 7
        assert cap.ground_truth["hoop"]["rim_center_image"] == [1.0, 2.0]
        ok, _ = cap.read(timeout_s=0.05)        # no new frame -> times out
        assert not ok
        cap.release()
    finally:
        pub.close()
