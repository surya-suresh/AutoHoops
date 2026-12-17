"""Per-session data for the station. Images never block the USB loop."""
from collections import deque
from bisect import bisect_left
import csv
import math
from queue import Queue, Full
from threading import Thread

LABELS = {"m": "make", "x": "miss", "n": "no_release", "i": "unknown"}


class Collection:
    def __init__(self, folder):
        self.folder = folder
        self.pending = None
        self.results = {}
        self.history = deque(maxlen=10)
        self.until = float("-inf")
        self.last = None
        self.queue = Queue(maxsize=24)
        self.dropped = 0
        self.failed = 0

    def __enter__(self):
        self.folder.mkdir(parents=True)
        (self.folder/"images").mkdir()
        self.files = []
        def writer(name, header):
            f = (self.folder/name).open("x", newline="", buffering=1)
            self.files.append(f)
            w = csv.writer(f)
            w.writerow(header.split())
            return w
        self.frames = writer("frames.csv", "frame time_s hoop_source hoop_deg rim_x_px rim_y_px "
                             "rail_mm arrival_deg forecast_mm horizon_s mode yaw_deg yaw_us "
                             "press_us phase action fire_id send_s")
        self.events = writer("events.csv", "shot_id time_s event")
        self.worker = Thread(target=self._write_images, daemon=True)
        self.worker.start()
        return self

    def __exit__(self, *exc):
        for f in self.files:
            f.close()
        self.queue.put(None)
        self.worker.join()
        print(f"Collection {self.folder}   skipped images {self.dropped}   failed {self.failed}")
        summarize(self.folder)

    def _write_images(self):
        import cv2
        while True:
            record = self.queue.get()
            if record is None:
                return
            frame, image = record
            try:
                if not cv2.imwrite(str(self.folder/"images"/f"{frame:08d}.jpg"),image,
                                   [cv2.IMWRITE_JPEG_QUALITY, 88]):
                    self.failed += 1
            except (OSError, cv2.error):
                self.failed += 1

    def _enqueue(self, item):
        try:
            self.queue.put_nowait((item.index,item.image))
        except Full:
            self.dropped += 1

    def label(self, shot, key, now):
        if not shot or shot != len(self.results):
            return
        if key == "u" and self.pending is None:
            self.pending = shot
            self.results[shot] = None
            self.events.writerow([shot,now,"undo"])
        elif self.pending == shot and key in LABELS:
            self.results[shot] = LABELS[key]
            self.pending = None
            self.events.writerow([shot,now,LABELS[key]])

    def record(self, s, item, start):
        # Heartbeat-only rows reuse a frame and have no new observation.
        if item.index == self.last or s.camera_wait:
            return
        self.last = item.index
        t = item.read_s-start
        y = s.yaw
        f = y.follow
        fire = s.action == "F"
        send = (s.sent_at-start if s.sent_at is not None else t) if fire else None
        if fire:
            self.pending = s.shots
            self.results[s.shots] = None
            self.events.writerow([s.shots,send,"fire"])
            self.until = send+1.6
            for past in self.history:
                if item.read_s-past.read_s <= .25:
                    self._enqueue(past)
            self.history.clear()
        rim = (item.state.get("hoop") or {}).get("measurement") or {}
        rail = (item.state.get("rig") or {}).get("hoop_offset_m")
        observed = f.source == "tag" and y.hoop is not None and rail is not None
        self.frames.writerow([item.index,t,f.source,y.hoop,rim.get("x_px"),rim.get("y_px"),
                              rail*1000 if observed else None,f.arrival,
                              -1000*f.forward*math.tan(math.radians(f.arrival)) if f.arrival is not None else None,
                              f.horizon,s.mode,y.measured,y.pulse,s.press_us,s.phase,s.action,
                              s.shots if fire else None,send])
        if item.image is not None:
            if t <= self.until:
                self._enqueue(item)
            else:
                self.history.append(item)

    def status(self):
        counts = list(self.results.values())
        score = f"{counts.count('make')} made / {counts.count('miss')} missed"
        if self.pending:
            return f"Shot {self.pending}    M make    X miss    N no release    I unknown    |    {score}"
        last = f"Last {counts[-1]}   U undo" if counts else "Waiting for first fire"
        warning = "   Image loss" if self.dropped or self.failed else ""
        return f"Recording   {len(counts)} commands    |    {score}    |    {last}{warning}"


def summarize(folder):
    """Match command-time outcomes to fixed-horizon predictions, never extrapolating."""
    labels = {}
    with (folder/"events.csv").open() as f:
        for row in csv.DictReader(f):
            labels[row["shot_id"]] = row["event"]
    times, rail, shots = [], [], []
    with (folder/"frames.csv").open() as f:
        for row in csv.DictReader(f):
            if row["rail_mm"]:
                times.append(float(row["time_s"]))
                rail.append(float(row["rail_mm"]))
            if row["fire_id"]:
                shots.append(row)
    with (folder/"shots.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow("shot_id frame outcome origin_s send_s horizon_s target_s forecast_mm measured_mm "
                   "absolute_error_mm yaw_deg yaw_us press_us mode".split())
        for row in shots:
            shot = row["fire_id"]
            label = labels.get(shot)
            target = float(row["time_s"])+float(row["horizon_s"])
            i = bisect_left(times,target)
            measured = error = None
            if i<len(times) and times[i]==target:
                measured = rail[i]
            elif 0<i<len(times) and times[i]-times[i-1]<=.075:
                frac = (target-times[i-1])/(times[i]-times[i-1])
                measured = rail[i-1]+frac*(rail[i]-rail[i-1])
            if measured is not None and row["forecast_mm"]:
                error = abs(float(row["forecast_mm"])-measured)
            w.writerow([shot,row["frame"],label if label in LABELS.values() else "unlabeled",
                        row["time_s"],row["send_s"],row["horizon_s"],target,row["forecast_mm"],
                        measured,error,row["yaw_deg"],row["yaw_us"],row["press_us"],row["mode"]])
