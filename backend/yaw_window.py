"""Local key-down/up events for single-servo calibration."""

import curses

from .press_marks import MARKS


class HeldKeys:
    def __init__(self, axis="yaw"):
        self.arrows = ({"down": curses.KEY_DOWN, "up": curses.KEY_UP} if axis == "press"
                       else {"left": curses.KEY_LEFT, "right": curses.KEY_RIGHT})
        self.down = set()
        self.mark_keys = {chr(code) for code in MARKS} if axis == "press" else set()
        self.mark = None
        self.arm = self.stop = False
        self.blocked = False

    def press(self, key):
        if key in ("q", "space", "escape"):
            self.stop = True
        if key in self.down:
            return
        if key == "a" and not self.down:
            self.arm = True
        if key in self.mark_keys and not self.down and not self.arm:
            self.mark = ord(key)
        if key in self.arrows or key == "a" or key in self.mark_keys:
            self.down.add(key)
        if self.arrows.keys() <= self.down or self.down & self.mark_keys:
            self.blocked = True

    def release(self, key):
        self.down.discard(key)
        if not self.down:
            self.blocked = False

    def blur(self):
        self.down.clear()
        self.mark = None
        self.arm = self.blocked = False

    def read(self):
        if self.stop:
            return ord("q")
        if self.mark is not None:
            code, self.mark = self.mark, None
            return code
        if self.arm:
            self.arm = False
            self.blocked = bool(self.down)
            return ord("a")
        if not self.blocked:
            for key, code in self.arrows.items():
                if key in self.down:
                    return code
        return -1


class JogWindow:
    def __init__(self, demo, speed, axis):
        import tkinter as tk

        self.keys = HeldKeys(axis)
        self.press = axis == "press"
        self.pin = "GP1" if self.press else "GP0"
        self.root = root = tk.Tk()
        root.title(f"AutoHoops  /  {axis.title()} calibration")
        root.resizable(False, False)
        root.configure(bg="#12212e", padx=24, pady=20)

        def label(text="", size=14, color="#c0d3dc", bold=False, **extra):
            widget = tk.Label(root, text=text, bg="#12212e", fg=color,
                              font=("Helvetica", size, "bold" if bold else "normal"),
                              anchor="w", **extra)
            widget.pack(fill="x", pady=3)
            return widget

        heading = "DEMO   /   No hardware" if demo else self.pin + "   /   Camera feedback"
        label(axis.upper() + "      " + heading, 14, "#75e2c3", True)
        self.status = label("Waiting for camera", 17, bold=True)
        self.measured = label("—", 30, "#ffffff", True)
        self.command = label()
        self.bar = tk.Canvas(root, width=520, height=28, bg="#12212e", highlightthickness=0)
        self.bar.pack(fill="x", pady=6)
        self.range = label()
        arrows = "↓   Press      ↑   Return" if self.press else "←   Hold left      →   Hold right"
        label(f"A   Arm      {arrows}      Space   Stop", 15, "#ffffff", True)
        label(f"Release to hold position    ·    {speed:g}°/s nominal    ·    Q to exit")
        if self.press:
            label("Record only     1   Unloaded     2   Loaded     3   Fire position", 14, "#75e2c3", True)
        warning = ("Keep the cup empty and GP0 disconnected. Return to rest before quitting."
                   if self.press else "Manual yaw. Keep clear of the linkage and stop before mechanical limits.")
        self.note = label(warning,
                          13, "#f4cb86", wraplength=520, height=2, justify="left")
        root.bind("<KeyPress>", lambda e: self.keys.press(e.keysym.lower()))
        root.bind("<KeyRelease>", lambda e: self.keys.release(e.keysym.lower()))
        root.bind("<FocusOut>", lambda e: self.keys.blur())
        root.protocol("WM_DELETE_WINDOW", lambda: self.keys.press("q"))
        root.update()
        root.focus_set()

    def read(self):
        self.root.update()
        return self.keys.read()

    def draw(self, status, measured, original, pulse, nominal, limit, note):
        self.status.config(text=status)
        name = "lever" if self.press else "yaw"
        self.measured.config(text="Waiting for feedback" if measured is None else
                             f"{measured:+.2f}°   measured {name}")
        if pulse is None:
            self.command.config(text="Servo signal off")
        else:
            self.command.config(text=f"{self.pin}   {pulse} µs      ·      Command   {nominal:+.2f}°")
        self.bar.delete("all")
        self.bar.create_line(8, 14, 512, 14, width=6, fill="#334959")
        rest = 8 if self.press else 260
        self.bar.create_line(rest, 3, rest, 25, fill="#b4cfd8", width=2)
        x = rest + (504 if self.press else -252) * nominal / limit
        self.bar.create_oval(x-7, 7, x+7, 21, fill="#75e2c3", outline="")
        if self.press:
            self.range.config(text="Shaft 0–10°    ·    Lever 4° return only    ·    6° cutoff")
        else:
            reference = "" if original is None else f"     ·     {original:+.2f}° from original center"
            self.range.config(text="Manual travel   ·   No angle limits" + reference)
        if note:
            self.note.config(text=note)

    def close(self):
        self.root.destroy()
