"""Copy this file and its three sibling modules to the Pico filesystem root."""

import machine
import os
import select
import sys
import time

import settings
from controller import Controller, Protocol, MAX_LINE, MAX_YAW_DEG
from hardware import PWMServos


def run():
    driver = PWMServos(machine, settings.YAW_PIN, settings.PRESS_PIN,
                       settings.YAW_US, settings.PRESS_US, MAX_YAW_DEG, settings.PWM_HZ)
    try:
        game = Controller(driver, settings.YAW_RATE_DEG_S, settings.DOWN_MS, settings.UP_MS)
        wire = Protocol(game, int.from_bytes(os.urandom(4), "little"))
        poll = select.poll()
        poll.register(sys.stdin, select.POLLIN)
        line, discard = "", False
        now, last = 0, time.ticks_ms()
        while True:
            tick = time.ticks_ms()
            now += time.ticks_diff(tick, last)
            last = tick
            game.tick(now)
            events = poll.poll(1)
            if not events:
                continue
            if events[0][1] & (select.POLLERR | select.POLLHUP):
                wire.accept("STOP", now)
                line, discard = "", False
                time.sleep_ms(2)
                continue
            # Never block on a partial command. A malformed line is discarded
            # through the next newline so its suffix cannot become a command.
            ch = sys.stdin.read(1)
            if ch == "\n":
                if not discard:
                    print(wire.accept(line, now))
                line, discard = "", False
            elif not discard:
                if not ch or not (" " <= ch <= "~") or len(line) >= MAX_LINE:
                    wire.accept("STOP", now)
                    discard = True
                else:
                    line += ch
    finally:
        driver.off()


run()
