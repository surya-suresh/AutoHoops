"""AH1 tests with the production firmware and a controllable USB cable."""
import unittest
from unittest.mock import patch

from backend.pico.controller import MAX_AGE_MS, SETTLE_MS, WATCHDOG_MS
from backend.transport import DryRun, SerialLink


class Cable:
    timeout = write_timeout = None

    def __init__(self, device):
        self.device = device
        self.lines = []
        self.after_write = None

    def reset_input_buffer(self):
        self.response = b""

    def write(self, data):
        line = data.decode("ascii").rstrip("\n")
        self.lines.append(line)
        reply = self.device.wire.accept(line, self.device.now)
        self.response = (reply + "\r\n").encode("ascii")
        if self.after_write:
            self.after_write(line)
        return len(data)

    def read_until(self, delimiter, size):
        return self.response[:size]


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.device = DryRun()
        self.device.advance(0)
        self.cable = Cable(self.device)
        self.link = SerialLink(self.cable)

    def arm(self, link):
        self.assertEqual(link.send("ARM", 0, 0), "tracking")
        self.device.advance(SETTLE_MS / 1000)

    def test_status_does_not_keep_a_dead_stream_alive(self):
        self.arm(self.link)
        self.device.advance((WATCHDOG_MS - 1) / 1000)
        self.assertEqual(self.link.status(), "tracking")
        self.device.advance(WATCHDOG_MS / 1000)
        self.assertEqual(self.link.status(), "idle")
        self.assertFalse(self.device.driver.enabled)

    def test_stop_ack_precedes_physical_return(self):
        self.arm(self.link)
        self.assertEqual(self.link.send("PRESS", 0, 0), "pressing")
        self.device.advance(.18)
        self.link.stop()
        self.assertEqual(self.link.status(), "returning")
        self.assertGreater(self.device.game.depth, 0)
        self.device.advance(.25)
        self.assertEqual(self.link.status(), "parking")
        self.device.advance(.35)
        self.assertEqual(self.link.status(), "idle")
        self.assertFalse(self.device.driver.enabled)

    def test_cancel_during_ticket_exchange(self):
        self.arm(self.link)
        cancelled = []
        self.link.press_guard = lambda: not cancelled
        self.cable.after_write = lambda line: cancelled.append(line)
        self.assertEqual(self.link.send("PRESS", 0, 0), "rejected")
        self.assertEqual(cancelled, ["Q", "STOP"])
        self.assertEqual(self.link.status(), "idle")
        self.assertIsNone(self.device.wire.ticket)

    def test_dry_run_veto_also_consumes_ticket(self):
        self.arm(self.device)
        ticket = self.device.wire.counter
        self.device.press_guard = lambda: False
        self.assertEqual(self.device.send("PRESS", 0, 0), "rejected")
        self.assertEqual(self.device.wire.counter, ticket + 1)
        self.assertIsNone(self.device.wire.ticket)
        self.assertEqual(self.device.status(), "idle")

    def test_lost_press_ack_stops_and_forbids_retry(self):
        self.arm(self.link)

        def lose_ack(line):
            if " PRESS " in line:
                self.assertEqual(self.device.game.phase, "pressing")
                self.cable.response = b"ACK"

        self.cable.after_write = lose_ack
        with self.assertRaises(TimeoutError):
            self.link.send("PRESS", 0, 0)
        self.assertEqual(self.device.status(), "returning")
        with self.assertRaises(ConnectionError):
            self.link.send("PRESS", 0, 0)
        self.assertEqual(sum(" PRESS " in s for s in self.cable.lines), 1)
        self.assertEqual(self.cable.lines[-1], "STOP")

    def test_wrong_ticket_and_phase_cannot_acknowledge_press(self):
        self.arm(self.link)

        def old_ack(line):
            if " PRESS " in line:
                self.cable.response = b"ACK 1 pressing\n"

        self.cable.after_write = old_ack
        with self.assertRaises(OSError):
            self.link.send("PRESS", 0, 0)
        self.assertTrue(self.link.faulted)
        self.assertEqual(self.cable.lines[-1], "STOP")

    def test_device_charges_ticket_age_at_boundary(self):
        wire = self.device.wire
        token = wire.accept("Q", 0).split()[1]
        cmd = f"AH1 {token} ARM 0 1"
        self.assertTrue(wire.accept(cmd, MAX_AGE_MS - 1).endswith("tracking"))
        token = wire.accept("Q", MAX_AGE_MS).split()[1]
        cmd = f"AH1 {token} TRACK 100 1"
        self.assertTrue(wire.accept(cmd, 2 * MAX_AGE_MS).endswith("rejected"))
        self.assertFalse(self.device.driver.enabled)

    def test_stale_after_query_never_sends_press(self):
        self.arm(self.link)
        with patch("backend.transport.time.monotonic", side_effect=[0., .04]):
            self.assertEqual(self.link.send("PRESS", 0, MAX_AGE_MS - 30), "rejected")
        self.assertEqual(self.cable.lines[-2:], ["Q", "STOP"])
        self.assertEqual(self.device.status(), "idle")

    def test_dry_run_rates_and_travel_times(self):
        device = DryRun(yaw_rate=50, down_ms=100, up_ms=100)
        device.advance(0)
        device.send("ARM", 500, 0)
        device.advance(.05)
        self.assertAlmostEqual(device.game.yaw, 2.5)
        device.advance(.2)
        self.assertEqual(device.send("PRESS", 500, 0), "pressing")
        device.advance(.25)
        self.assertAlmostEqual(device.game.depth, .5)
        device.advance(.35)
        self.assertAlmostEqual(device.game.depth, .5)
        device.advance(.5)
        self.assertEqual(device.status(), "idle")
        self.assertFalse(device.driver.enabled)
        with self.assertRaises(ValueError):
            DryRun(down_ms=0)
