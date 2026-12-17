"""Verify court and backboard tags on photos, a camera or a recording. No servo I/O."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path

import cv2
import numpy as np

from markers import MarkerDetector, RigLayout, transform
from vision import open_source, read_config, rig_config


ROLES = ('court', 'backboard')
COLORS = ((225, 207, 43), (147, 231, 92))
AMBER = (72, 180, 255)
WHITE = (247, 244, 238)
DARK = (30, 24, 19)


def tag_pose(square, corners, K, dist, max_error):
    """Independent pose check without assuming the distance between mounts."""
    ok, r, t = cv2.solvePnP(square, corners, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        return None
    r, t = cv2.solvePnPRefineLM(square, corners, K, dist, r, t)
    R = cv2.Rodrigues(r)[0]
    pixels = cv2.projectPoints(square, r, t, K, dist)[0].reshape(4, 2)
    error = float(np.linalg.norm(pixels - corners) / 2)
    if (not np.isfinite(error) or error > max_error or np.min(square @ R[2] + t[2, 0]) <= 0
            or R[:, 2] @ t.ravel() >= 0):
        return None
    return transform(R, t.ravel())


class RigCheck:
    def __init__(self, cfg, *, photos=False):
        self.detector = MarkerDetector(cfg['launcher'])
        self.layout = RigLayout(cfg)
        self.refs = cfg['references']
        self.camera = cfg['camera']
        self.photos = photos

    def inspect(self, frame):
        """Filter to the two references before any pose fit, even if ID 7 is visible."""
        detected, rejected = self.detector.observations(frame)
        h, w = frame.shape[:2]
        row = dict(width=w, height=h, tags={}, pair=False, fit='waiting',
                   rms_px=None, rail_mm=None, separation_mm=None, T_court_backboard=None)
        tags = {}
        for role in ROLES:
            ref = self.refs[role]
            key = ref['id']
            tag = dict(id=key, size_mm=1000 * ref['size_m'], status=rejected.get(key, 'missing'))
            if key in detected:
                q = tags[key] = detected[key]
                # Intersect diagonals to find the projected center under perspective.
                a, b, c, d = np.column_stack((q, np.ones(4)))
                p = np.cross(np.cross(a, c), np.cross(b, d))
                tag.update(status='seen', corners_px=q.tolist(), center_px=(p[:2] / p[2]).tolist(),
                           min_side_px=float(np.min(np.linalg.norm(q - np.roll(q, 1, axis=0), axis=1))))
            row['tags'][role] = tag
        row['pair'] = len(tags) == 2
        if self.photos:
            row['fit'] = 'photo / pixels only'
        elif (w, h) != (self.camera['width'], self.camera['height']):
            row['fit'] = 'resolution mismatch / pixels only'
        elif 'matrix' not in self.camera or 'distortion' not in self.camera:
            row['fit'] = 'uncalibrated / pixels only'
        elif row['pair']:
            result = self.layout.estimate(tags)
            # A two-tag fit is partial for control, even when the rail estimate is good.
            row['rms_px'] = result['error_px']
            row['fit'] = result['status']
            if result['T_base_rim'] is not None:
                row.update(fit='accepted', rail_mm=1000 * result['hoop_offset_m'],
                           T_camera_base=result['T_camera_base'], T_base_rim=result['T_base_rim'])
            if row['fit'] != 'uncalibrated':
                self._measure_pair(tags, row)
        return row

    def _measure_pair(self, tags, row):
        K = np.asarray(self.camera['matrix'], float)
        dist = np.asarray(self.camera['distortion'], float)
        try:
            floor, board = [tag_pose(self.layout.squares[key], tags[key], K, dist, self.refs['max_error_px'])
                            for key in (self.refs[role]['id'] for role in ROLES)]
        except cv2.error:
            return
        if floor is not None and board is not None:
            # Metric cross-check in the printed court tag's frame. This is
            # deliberately independent of the nominal CAD mount centers.
            relative = np.linalg.inv(floor) @ board
            row.update(T_court_backboard=relative.tolist(),
                       separation_mm=float(1000 * np.linalg.norm(relative[:3, 3])))


class Statistics:
    """Cumulative checks for a fixed camera, with bounded memory for long runs."""
    def __init__(self):
        self.frames = self.pairs = self.fits = self.gap = self.longest_gap = 0
        self.seen = dict.fromkeys(ROLES, 0)
        self.mean = np.zeros(2)
        self.scatter = 0.
        self.low = self.high = None

    def update(self, row):
        self.frames += 1
        self.pairs += int(row['pair'])
        self.gap = 0 if row['pair'] else self.gap + 1
        self.longest_gap = max(self.longest_gap, self.gap)
        for role, tag in row['tags'].items():
            if tag['status'] != 'seen':
                continue
            self.seen[role] += 1
            if role == 'court':
                delta = tag['center_px'] - self.mean
                self.mean += delta / self.seen[role]
                self.scatter += delta @ (tag['center_px'] - self.mean)
        rail = row['rail_mm']
        if rail is not None:
            self.fits += 1
            self.low = rail if self.low is None else min(self.low, rail)
            self.high = rail if self.high is None else max(self.high, rail)

    def report(self, photos=False):
        out = dict(frames=self.frames, detections=self.seen.copy(), both_visible=self.pairs,
                   both_pct=round(100 * self.pairs / max(1, self.frames), 2))
        if not photos:
            n = self.seen['court']
            out.update(accepted_fits=self.fits, longest_pair_loss_frames=self.longest_gap,
                       court_jitter_px=round(float(np.sqrt(max(0., self.scatter) / n)), 3) if n > 1 else None,
                       rail_range_mm=[self.low, self.high] if self.fits else None)
        return out


def overlay(frame, row, stats):
    """The arrow marks each decoded top edge. All measurements use the original frame."""
    h, w = frame.shape[:2]
    scale = min(1280 / w, 800 / h, 1.)
    w, h = round(w * scale), round(h * scale)
    panel = 330
    out = np.full((max(h, 455), w + panel, 3), DARK, np.uint8)
    out[:h, :w] = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)

    def text(label, y, color=WHITE, size=.53, weight=1):
        cv2.putText(out, label, (w + 18, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, weight, cv2.LINE_AA)

    text('AUTOHOOPS    /    TAG CHECK', 30, (191, 179, 161), .51)
    text('BOTH VISIBLE' if row['pair'] else 'CHECK VISIBILITY', 69,
         COLORS[1] if row['pair'] else AMBER, .8, 2)
    for j, role in enumerate(ROLES):
        tag = row['tags'][role]
        y, color = 116 + j * 71, COLORS[j]
        text(f"{role.upper()}    /    ID {tag['id']}    /    {tag['size_mm']:g} mm", y, color)
        if tag['status'] != 'seen':
            text(tag['status'].upper(), y + 25, AMBER)
            continue
        q = np.array(tag['corners_px']) * scale
        p = np.rint(np.array(tag['center_px']) * scale).astype(int)
        end = np.rint(q[:2].mean(axis=0)).astype(int)
        for ink, width in ((DARK, 5), (color, 2)):
            cv2.polylines(out, [np.rint(q).astype(np.int32)], True, ink, width, cv2.LINE_AA)
            cv2.arrowedLine(out, tuple(p), tuple(end), ink, width, cv2.LINE_AA, tipLength=.34)
        cv2.circle(out, tuple(p), 4, color, -1, cv2.LINE_AA)
        x, v = tag['center_px']
        text(f"({x:.0f}, {v:.0f})   shortest side {tag['min_side_px']:.0f} px", y+25, WHITE, .48)
    text('GEOMETRY', 257, (191, 179, 161), .48)
    fit = row['fit']
    if row['rms_px'] is not None:
        fit += f"    RMS {row['rms_px']:.2f} px"
    text(fit, 283, AMBER if row['fit'] == 'rejected' else WHITE, .49)
    if row['rail_mm'] is not None:
        text(f"Rail  {row['rail_mm']:+.1f} mm", 310)
    if row['separation_mm'] is not None:
        text(f"Tag spacing  {row['separation_mm']:.1f} mm", 336)
    if stats:
        text(f"Both  {stats['both_pct']:.1f}%    Lost up to {stats['longest_pair_loss_frames']} frames", 374, WHITE, .46)
        if stats['court_jitter_px'] is not None:
            text(f"Floor jitter  {stats['court_jitter_px']:.2f} px", 397, WHITE, .47)
    text('Arrow points to printed top', out.shape[0]-23, (191, 179, 161), .47)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group()
    src.add_argument('--images', nargs='+', type=Path, help='Photos from any camera, pixels only')
    src.add_argument('--source', default='0', help='Camera index, video or sim:stream')
    profile = parser.add_mutually_exclusive_group()
    profile.add_argument('--config', type=Path, help='Saved calibration for this camera and resolution')
    profile.add_argument('--sim-rig', action='store_true', help='Simulator calibration for a rendered video')
    parser.add_argument('--output', type=Path, help='Save detections, summary and annotated previews')
    parser.add_argument('--headless', action='store_true', help='Run a stream without the preview window')
    parser.add_argument('--frames', type=int, help='Stop after this many camera or video frames')
    args = parser.parse_args(argv)
    photos = bool(args.images)
    if args.frames is not None and (args.frames < 1 or photos):
        parser.error('--frames requires a positive stream frame count')
    if args.sim_rig and (photos or args.source.isdecimal()):
        parser.error('--sim-rig requires a simulated video or stream')
    if args.source.startswith('sim:') and args.config:
        parser.error('Use the simulator lens for a simulation stream')
    cfg = read_config(args.config) if args.config else rig_config(
        simulated=args.sim_rig or args.source.startswith('sim:'))
    if 'references' not in cfg:
        parser.error('Use a rig configuration with court and backboard references')
    check, stats = RigCheck(cfg, photos=photos), Statistics()
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
    cap = None
    show = not photos and not args.headless
    try:
        if not photos:
            cap, live = open_source(args.source, cfg)
        log = (args.output / 'detections.jsonl').open('w') if args.output else nullcontext()
        with log as stream:
            while True:
                if photos:
                    if stats.frames == len(args.images):
                        break
                    path = args.images[stats.frames]
                    frame = cv2.imread(str(path))
                    if frame is None:
                        parser.error(f'Cannot read {path}')
                else:
                    ok, frame = cap.read()
                    if not ok:
                        break
                row = check.inspect(frame)
                stats.update(row)
                row['frame'] = stats.frames
                if photos:
                    row['image'] = path.name
                    print(path.name, *(f"{name} ID {t['id']} {t['status']}" for name, t in row['tags'].items()))
                if stream:
                    print(json.dumps(row, allow_nan=False), file=stream)
                save = args.output and (photos or stats.frames == 1 or (row['pair'] and stats.pairs == 1))
                if show or save:
                    view = overlay(frame, row, None if photos else stats.report())
                    if save:
                        name = path.stem if photos else f'frame-{stats.frames:06d}'
                        if not cv2.imwrite(str(args.output / (name + '-tags.jpg')), view):
                            raise OSError('Cannot write tag preview')
                    if show:
                        cv2.imshow('AutoHoops - two-tag check', view)
                        if cv2.waitKey(1 if live else 30) & 255 in (27, ord('q')):
                            break
                if stats.frames == args.frames:
                    break
    finally:
        if cap is not None:
            cap.release()
        if show:
            cv2.destroyAllWindows()
    if not stats.frames:
        parser.error('No readable frames from this source')
    report = stats.report(photos)
    summary = json.dumps(report, indent=2, allow_nan=False)
    print(summary)
    if args.output:
        (args.output / 'summary.json').write_text(summary + '\n')
    return report


if __name__ == '__main__':
    main()
