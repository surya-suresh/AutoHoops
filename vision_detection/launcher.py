"""Rev3.3 launcher observations from a fixed camera. All CAD distances in metres."""
import cv2
import numpy as np

from detection import Detection, hsv_mask
from markers import MarkerDetector, RigLayout, measure_tag, mount, rotation_axes, square, tag_pose
from tracking import MeasuredRate


def rotation(axis, degrees):
    return cv2.Rodrigues(np.radians(degrees) * np.asarray(axis, float))[0]


def marker_corners(frame, cfg):
    return MarkerDetector(cfg).detect(frame).get(cfg['id'])


def marker_heading(axes, reference):
    """Closest pure base-Z rotation to the observed change in paper orientation."""
    delta = axes @ reference.T
    s = delta[1, 0] - delta[0, 1]
    c = delta[0, 0] + delta[1, 1]
    tilt = float(np.degrees(np.arccos(np.clip(delta[2, 2], -1., 1.))))
    if np.hypot(s, c) < 1e-6:
        return None, tilt
    return float(np.degrees(np.arctan2(s, c))), tilt


def fit_marker_yaw(paper, corners, K, dist, camera_rotation, reference, heading, center):
    """Fit yaw about base Z to four image corners, allowing free XYZ translation.

    Translation is a nuisance parameter. No distance from the shaft to the
    tag is needed, and the tag may move in the image while it rotates.
    """
    params = np.r_[np.radians(heading), center]
    for iteration in range(7):
        turn = cv2.Rodrigues(np.array([0., 0., params[0]]))[0]
        local = paper @ reference.T @ turn.T
        xyz = local @ camera_rotation.T
        if np.min(xyz[:, 2] + params[3]) <= 0:
            return None, None
        image, jac = cv2.projectPoints(xyz, np.zeros(3), params[1:], K, dist)
        residual = (corners - image.reshape(4, 2)).ravel()
        if iteration == 6:
            break
        # dRz/dtheta applied to each corner is Z cross the rotated corner.
        tangent = np.cross([0., 0., 1.], local) @ camera_rotation.T
        translation = jac[:, 3:6]
        angle = (translation.reshape(4, 2, 3) @ tangent[:, :, None]).ravel()
        step, _, rank, _ = np.linalg.lstsq(np.column_stack([angle, translation]), residual, rcond=None)
        if rank < 4:
            return None, None
        if np.linalg.norm(step) < 1e-8:
            break
        params += step
    error = float(np.linalg.norm(residual) / 2)
    if not np.isfinite(error) or not np.isfinite(params).all():
        return None, None
    return float(np.degrees(params[0])), error


class RigPose:
    """The marker's centre is offset from the turntable axis. Learn the fixed
    camera-to-base transform once, then fit the single moving joint to all corners.
    """
    def __init__(self, cfg, camera_base=None):
        camera, marker = cfg['camera'], cfg['launcher']
        self.K = np.asarray(camera.get('matrix', []), float)
        self.dist = np.asarray(camera.get('distortion', []), float)
        self.center = np.asarray(marker['center_m'], float)
        self.lever_offset = np.asarray(marker.get('lever_offset_m', [0, 0, 0]), float)
        if self.lever_offset.shape != (3,) or not np.isfinite(self.lever_offset).all():
            raise ValueError('Invalid lever_offset_m')
        axes = mount(marker)[:3, :3]
        paper = square(marker['size_m'])
        self.corners = self.center + paper @ axes.T
        if camera_base is not None:
            T = np.asarray(camera_base, float)
            self.R, self.pivot = T[:3, :3], T[:3, 3]
            return
        q = np.asarray(marker['zero_corners_px'], float)
        if (self.K.shape != (3, 3) or self.dist.size not in (4, 5, 8, 12, 14)
                or q.shape != (4, 2) or min(self.K[0, 0], self.K[1, 1]) <= 0
                or not all(np.isfinite(a).all() for a in [self.K, self.dist, q])):
            raise ValueError('Invalid rig camera calibration or zero reference')
        ok, rv, tv = cv2.solvePnP(paper, q, self.K, self.dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok or tv[2, 0] <= 0:
            raise ValueError('Cannot resolve zero reference pose')
        rv, tv = cv2.solvePnPRefineLM(paper, q, self.K, self.dist, rv, tv)
        self.R = cv2.Rodrigues(rv)[0] @ axes.T
        self.pivot = tv.ravel() - self.R @ self.center
        error = self.project(self.corners, 0) - q
        if not np.isfinite(error).all() or np.linalg.norm(error) / 2 > marker['max_error_px']:
            raise ValueError('Poor zero reference. Check calibration and recapture at centre.')

    def project(self, points, yaw):
        R = self.R @ rotation([0, 0, 1], yaw)
        uv, _ = cv2.projectPoints(np.asarray(points, float), R, self.pivot, self.K, self.dist)
        return uv.reshape(-1, 2)

    def fit(self, q):
        # use Gauss-Newton in one dimension, starting at home for every observation.
        yaw = 0.
        for _ in range(6):
            uv = self.project(self.corners, yaw)
            slope = (self.project(self.corners, yaw + 0.01) - uv) / 0.01
            step = np.sum((q - uv) * slope) / max(np.sum(slope**2), 1e-9)
            yaw += float(step)
            if abs(step) < 0.001:
                break
        rms = np.linalg.norm(q - self.project(self.corners, yaw)) / 2
        return yaw, float(rms)


# rev3.3 product.yaml dimensions in the turntable frame at rest. The cup is
# independent of the tag. Project a family of possible lever angles each frame.
HINGE = np.array([-0.0369, 0, 0.0209 + 0.0174])
CUP_X = 0.0258
BALL_R = 0.0125
ANGLES = np.arange(8, dtype=float)
CIRCLE = np.linspace(-np.pi, np.pi, 72, endpoint=False)
UNIT_CIRCLE = np.column_stack((np.cos(CIRCLE), np.sin(CIRCLE)))
SEARCH_GRID = np.mgrid[-8:9, -8:9].reshape(2, -1).T


def top_z(x):
    return 0.0209 + 0.0274 + (x + 0.0333) * (0.0385 - 0.0274) / (0.0454 + 0.0333)


def lever_sweep(points):
    return np.array([(np.asarray(points) - HINGE) @ rotation([0, 1, 0], a).T + HINGE
                     for a in ANGLES])


# omit the centre of the rounded lip where the tab meets the cam.
lip = UNIT_CIRCLE[(abs(CIRCLE) > 0.55) & (abs(CIRCLE) < np.pi / 2)] * 0.0183
lip[:, 0] += 0.0454 - 0.0183
LIP = lever_sweep(np.column_stack((lip, top_z(lip[:, 0]))))
# the empty cup shows both edges of the 4.5 mm plate. Fitting just its
# top can mistake the lower silhouette for a few degrees of depression.
LIP_EDGES = np.concatenate((LIP, lever_sweep(LIP[0] - [0, 0, .0045])), axis=1)
BALL = lever_sweep([CUP_X, 0, top_z(CUP_X) + np.sqrt(BALL_R**2 - 0.0116**2)])
CUP = lever_sweep([CUP_X, 0, top_z(CUP_X)])


def read_lever(frame, hsv, pose, yaw, ball_cfg, launcher_cfg=None):
    """Match the loaded ball outline or empty lever lip to local image gradients."""
    launcher_cfg = launcher_cfg or {}
    cup = launcher_cfg.get('cup', {})
    lever = launcher_cfg.get('lever', {})
    ball = BALL + pose.lever_offset
    uv = pose.project(ball, yaw)
    depth = ball @ (pose.R @ rotation([0, 0, 1], yaw))[2] + pose.pivot[2]
    if np.min(depth) <= 0:
        return None, None, None
    radius = BALL_R * np.diag(pose.K)[:2] / depth[:, None]
    circles = radius[:, None, :] * UNIT_CIRCLE
    edge = pose.project(LIP_EDGES.reshape(-1, 3) + pose.lever_offset, yaw).reshape(len(ANGLES), -1, 2)
    # near the frame boundary the underside of the fully depressed lever
    # can leave the image even though the cup and ball are completely visible.
    # compare the same lip samples at every angle, never padded pixels.
    visible = ((edge >= 4) & (edge < np.array(frame.shape[1::-1]) - 4)).all(axis=(0, 2))
    points = np.vstack([(uv[:, None] + circles).reshape(-1, 2), edge[:, visible].reshape(-1, 2)])
    x, y, w, h = cv2.boundingRect(points.astype(np.float32))
    x, y, w, h = x - 4, y - 4, w + 8, h + 8
    if x < 0 or y < 0 or x + w > frame.shape[1] or y + h > frame.shape[0]:
        return None, None, None

    def sample(image, coords):
        return cv2.remap(image, (coords - [x, y]).astype(np.float32), None, cv2.INTER_LINEAR)

    # only score saturation in the projected cup. A ball on the court and the
    # orange rails must not count as a loaded ball.
    patch = hsv[y:y+h, x:x+w]
    orange = hsv_mask(patch, cup.get('orange', ball_cfg))
    red = hsv_mask(patch, {'hsv_low': cup.get('red_hsv_low', [165, 65, 45]),
                           'hsv_high': cup.get('red_hsv_high', [7, 255, 255])})
    preview = launcher_cfg.get('calibration_mode') == 'single_view'
    inside = uv[:, None] + cup.get('sample_radius_fraction', .65) * circles
    orange_fraction = sample(orange, inside).mean(axis=1) / 255
    red_fraction = sample(red, inside).mean(axis=1) / 255
    if preview:
        # a dark seam can cross an entire sample ring on the real ball.
        inner = uv[:, None] + .4 * circles
        orange_fraction = (orange_fraction + sample(orange, inner).mean(axis=1) / 255) / 2
        red_fraction = (red_fraction + sample(red, inner).mean(axis=1) / 255) / 2
    if (orange_fraction.max() >= cup.get('loaded_min_orange', .45)
            and red_fraction[orange_fraction.argmax()] < cup.get('loaded_max_red', .45)):
        loaded = True
        edge = uv[:, None] + circles
    elif (orange_fraction.max() < cup.get('loaded_min_orange', .45)
          and red_fraction.max() >= cup.get('empty_min_red', .55)):
        # on departure the ball can still cover part of the cup while the
        # red lip is clearly visible. Fit the lip independently of occupancy.
        loaded = False if orange_fraction.max() < cup.get('empty_max_orange', .23) else None
    else:
        return None, None, None

    crop = cv2.GaussianBlur(frame[y:y+h, x:x+w].astype(np.float32), (5, 5), 1)
    dx, dy = cv2.Sobel(crop, -1, 1, 0), cv2.Sobel(crop, -1, 0, 1)
    magnitude = np.sqrt(np.sum(dx**2 + dy**2, axis=2))
    if loaded:
        gradients = sample(magnitude, edge)
        scores = gradients.mean(axis=1)
        if preview:
            # the sharp red lip also fits part of the circle. Weight the
            # outline by the amount of orange it encloses.
            scores = np.minimum(gradients, 300.).mean(axis=1) * orange_fraction
    else:
        # the lower edge can be hidden by the housing at low camera angles.
        top_mask, bottom_mask = np.split(visible, 2)
        if min(top_mask.mean(), bottom_mask.mean()) < 2 / 3:
            return None, None, None
        top, bottom = np.split(edge, 2, axis=1)
        top = sample(magnitude, top[:, top_mask])
        bottom = sample(magnitude, bottom[:, bottom_mask])
        scores = (2 * top.mean(axis=1) + bottom.mean(axis=1)) / 3
    best = int(scores.argmax())
    if scores[best] < lever.get('min_edge_score', 75) or np.ptp(scores) < lever.get('min_score_span', 20):
        return None, None, None
    return loaded, float(ANGLES[best]), pose.project(CUP + pose.lever_offset, yaw)[best].tolist()


def rest_cup_evidence(hsv, pose, yaw, cup, orange_cfg, outline):
    """Independent evidence for a parked cup. Never infer lever travel."""
    ball = BALL[0] + pose.lever_offset
    depth = (pose.R @ rotation([0, 0, 1], yaw) @ ball + pose.pivot)[2]
    if depth <= 0:
        return None
    radius = BALL_R * pose.K[0, 0] / depth
    if not 6 <= radius <= min(hsv.shape[:2]) / 4:
        return None
    center, lip = pose.project(np.array([ball, CUP[0] + pose.lever_offset]), yaw)
    if outline is not None:
        # only the raw, current circular match from near_cup_ball qualifies.
        # a general tracker detection (or a coasted prediction) is insufficient.
        if np.linalg.norm(center - [outline.x, outline.y]) <= .75 * radius:
            return True
        return None
    # require visible red plastic and little orange across the whole seat.
    # a missing outline by itself says nothing about whether the cup is empty.
    x, y = np.rint(lip).astype(int)
    r = int(np.ceil(radius * 1.2))
    if x < r or y < r or x+r >= hsv.shape[1] or y+r >= hsv.shape[0]:
        return None
    patch = hsv[y-r:y+r+1, x-r:x+r+1]
    if hsv_mask(patch, orange_cfg).mean() > .08 * 255:
        return None
    inner = round(.4 * radius)
    red = hsv_mask(patch[r-inner:r+inner+1, r-inner:r+inner+1],
                   {'hsv_low': cup.get('red_hsv_low', [165, 65, 45]),
                    'hsv_high': cup.get('red_hsv_high', [7, 255, 255])})
    return False if red.mean() >= .8 * 255 else None


def near_cup_ball(frame, hsv, pose, yaw, orange_cfg):
    """Search only near the projected cup. A ball outline does not imply lever travel."""
    ball = BALL + pose.lever_offset
    center = pose.project(ball, yaw).mean(axis=0)
    z = (pose.R @ rotation([0, 0, 1], yaw) @ ball.mean(axis=0) + pose.pivot)[2]
    if z <= 0:
        return None
    radius = BALL_R * pose.K[0, 0] / z
    if not 6 <= radius <= min(frame.shape[:2]) / 4:
        return None
    margin = int(np.ceil(2 * radius)) + 3
    # the search box can cross the image edge even with a fully visible
    # ball. Keep only candidates with all contrast and edge samples in view.
    size = np.array(frame.shape[1::-1])
    origin = np.rint(center).astype(int)
    centers = origin + SEARCH_GRID * (radius / 14)
    border = max(1.2 * radius + 1, radius + 4)
    centers = centers[((centers >= border) & (centers < size - border)).all(axis=1)]
    if not len(centers):
        return None
    x, y = np.maximum(origin - margin, 0)
    crop = np.s_[y:origin[1]+margin, x:origin[0]+margin]
    patch = cv2.GaussianBlur(frame[crop].astype(np.float32), (5, 5), 1)
    dx, dy = cv2.Sobel(patch, -1, 1, 0), cv2.Sobel(patch, -1, 0, 1)
    mag = np.sqrt(np.sum(dx**2 + dy**2, axis=2))
    orange = hsv_mask(hsv[crop], orange_cfg)
    centers -= [x, y]
    ring = radius * UNIT_CIRCLE

    def sample(image, scale):
        q = centers[:, None] + ring * scale
        return cv2.remap(image, q.astype(np.float32), None, cv2.INTER_LINEAR).mean(axis=1)

    # seams split the orange contour. Check two rings inside the expected
    # ball, contrast against its surroundings and a circular outer edge.
    inside = (sample(orange, .4) + sample(orange, .7)) / 510
    contrast = inside - sample(orange, 1.2) / 255
    strength = sample(np.minimum(mag, 300.), 1.)
    scores = np.where((inside >= .45) & (contrast >= .25), strength * (1 + contrast), 0.)
    best = scores.argmax()
    if scores[best] == 0 or strength[best] < 90:
        return None
    cx, cy = centers[best] + [x, y]
    return Detection(float(cx), float(cy), float(radius), float(np.pi * radius**2), 1.)


def _validate_thresholds(marker):
    tilt = marker.get('max_heading_tilt_deg', 10.)
    if type(tilt) not in (int, float) or not 0 <= tilt < 90:
        raise ValueError('Invalid launcher.max_heading_tilt_deg')
    cup = marker.get('cup', {})
    if not (0 < cup.get('sample_radius_fraction', .65) <= 1
            and 0 <= cup.get('empty_max_orange', .23) < cup.get('loaded_min_orange', .45) <= 1
            and 0 < cup.get('loaded_max_red', .45) <= 1
            and 0 < cup.get('empty_min_red', .55) <= 1):
        raise ValueError('Invalid launcher.cup fractions or overlapping orange thresholds')
    colors = {key: cup[key] for key in ('red_hsv_low', 'red_hsv_high') if key in cup}
    if 'orange' in cup:
        if not isinstance(cup['orange'], dict):
            raise ValueError('Invalid launcher.cup.orange')
        for key in ('hsv_low', 'hsv_high'):
            colors['orange.' + key] = cup['orange'].get(key)
    for key, hsv in colors.items():
        if (not isinstance(hsv, (list, tuple)) or len(hsv) != 3
                or any(type(v) is not int or not 0 <= v <= limit
                       for v, limit in zip(hsv, (179, 255, 255)))):
            raise ValueError(f'Invalid launcher.cup.{key}')
    lever = marker.get('lever', {})
    if not 0 <= lever.get('release_deg', 1) < lever.get('press_deg', 3) <= ANGLES[-1]:
        raise ValueError('Lever thresholds must satisfy 0 <= release_deg < press_deg <= 7')
    lo, hi = lever.get('preload_min_deg', 3), lever.get('preload_max_deg', 5)
    if (type(lo) is not int or type(hi) is not int or
            not lever.get('release_deg', 1) < lo <= hi <= ANGLES[-1] or
            hi < lever.get('press_deg', 3)):
        raise ValueError('Preload needs an observable integer lever range above release and including a press')
    if not (0 < lever.get('min_edge_score', 75) < np.inf
            and 0 <= lever.get('min_score_span', 20) < np.inf):
        raise ValueError('Invalid launcher.lever edge thresholds')


class LauncherTracker:
    def __init__(self, cfg):
        self.cfg = cfg
        marker = cfg['launcher']
        _validate_thresholds(marker)
        self.detector = MarkerDetector(marker, cfg.get('references', {}).get('court', {}).get('id'))
        self.paper = square(marker['size_m'])
        self.K = np.asarray(cfg['camera'].get('matrix', []), float)
        self.dist = np.asarray(cfg['camera'].get('distortion', []), float).ravel()
        self.layout = RigLayout(cfg) if 'references' in cfg else None
        self.zero_pose = RigPose(cfg) if marker.get('zero_corners_px') is not None else None
        self.pose = self.zero_pose
        self.rig = None
        self.pressed = False
        self.last_t = None
        self.last_release_t_s = None
        lever = marker.get('lever', {})
        self.press_deg = lever.get('press_deg', 3)
        self.release_deg = lever.get('release_deg', 1)
        self.preload_min_deg = lever.get('preload_min_deg', 3)
        self.preload_max_deg = lever.get('preload_max_deg', 5)
        self.yaw_rate = MeasuredRate(marker.get('rate_window_s', .1), marker['max_gap_s'])
        self.marker_rate = MeasuredRate(marker.get('rate_window_s', .1), marker['max_gap_s'])
        self.yaw_reference = rotation_axes(marker.get('yaw_reference_axes', mount(marker)[:3, :3]))
        if self.layout:
            self.hoop_rate = MeasuredRate(cfg['references'].get('rate_window_s', .1),
                                          cfg['hoop']['max_gap_s'])

    def seated_ball(self, state):
        """Use the matched ball outline even when it touches another orange object."""
        yaw = state['yaw_deg']
        point = BALL[int(state['lever_deg'])] + self.pose.lever_offset
        x, y = self.pose.project(point[None], yaw)[0]
        depth = (self.pose.R @ rotation([0, 0, 1], yaw) @ point + self.pose.pivot)[2]
        radius = BALL_R * self.pose.K[0, 0] / depth
        return Detection(float(x), float(y), float(radius), float(np.pi * radius**2), 1.)

    def phase(self, angle, t):
        # release is one observed transition. Never infer it across a dropout.
        if self.last_t is None or not 0 < t - self.last_t <= self.cfg['launcher']['max_gap_s']:
            self.pressed = False
        if angle is None:
            self.pressed = False
            self.last_t = None
            return 'unknown'
        self.last_t = t
        if angle >= self.press_deg:
            self.pressed = True
        elif angle <= self.release_deg and self.pressed:
            self.pressed = False
            # consumers may not read the single frame labeled 'release'.
            self.last_release_t_s = t
            return 'release'
        return 'press' if self.pressed else 'rest'

    def _observe_marker(self, state, tags):
        """Measure launcher orientation relative to the floor, allowing free translation."""
        cfg = self.cfg['launcher']
        q = tags[cfg['id']]
        state.update(status='uncalibrated', corners_px=q.tolist())
        try:
            marker, error = measure_tag(self.paper, q, self.K, self.dist, cfg['max_error_px'])
            if marker is None:
                return
            state.update(T_camera_marker=marker.tolist(), marker_camera_m=marker[:3, 3].tolist(),
                         marker_error_px=error)
            if self.layout and self.layout.ids[0] in tags:
                key = self.layout.ids[0]
                court = tag_pose(self.layout.squares[key], tags[key], self.K, self.dist,
                                 self.layout.refs['max_error_px'])
                if court is not None:
                    relative = np.linalg.solve(court, marker)
                    state['T_court_marker'] = relative.tolist()
                    # undo the court paper's rotation and slope. This needs
                    # neither the pivot location nor any hoop or lever cues.
                    axes = self.layout.floor[:3, :3] @ relative[:3, :3]
                    heading, tilt = marker_heading(axes, self.yaw_reference)
                    state.update(marker_heading_deg=heading, marker_tilt_error_deg=tilt)
                    if heading is None:
                        return
                    camera_rotation = court[:3, :3] @ self.layout.floor[:3, :3].T
                    yaw, rms = fit_marker_yaw(self.paper, q, self.K, self.dist, camera_rotation,
                                              self.yaw_reference, heading, marker[:3, 3])
                    state['marker_yaw_error_px'] = rms
                    # prefer the low-noise one-axis estimate. Small changes
                    # in paper tilt can spoil its corner residual while both
                    # individual tag orientations are still well measured.
                    if rms is not None and rms <= cfg['max_error_px']:
                        source = 'refined'
                    elif tilt <= cfg.get('max_heading_tilt_deg', 10.):
                        yaw, source = heading, 'heading'
                    else:
                        return
                    if abs(yaw) <= cfg['max_yaw_deg']:
                        state.update(marker_yaw_deg=yaw, yaw_source=source)
                        return court @ np.linalg.inv(self.layout.floor)
        except (cv2.error, np.linalg.LinAlgError):
            # a direct pose can fail at grazing angles. Keep the measured corners.
            return

    def update(self, frame, hsv, t):
        cfg = self.cfg['launcher']
        state = dict(status='missing', marker_id=cfg['id'], corners_px=None,
                     marker_yaw_deg=None, marker_yaw_error_px=None, yaw_source=None,
                     marker_heading_deg=None, marker_tilt_error_deg=None,
                     T_camera_marker=None, T_court_marker=None, marker_error_px=None,
                     marker_camera_m=None, pivot_camera_m=None, yaw_deg=None,
                     error_px=None, cup_px=None, ball_in_cup=None, lever_deg=None)
        tags = self.detector.detect(frame)
        self.rig = self.layout.estimate(tags) if self.layout else None
        self.pose = self.zero_pose
        q = tags.get(cfg['id'])
        court_pose = self._observe_marker(state, tags) if q is not None else None
        if court_pose is not None:
            # a calibrated pair can refine the cup projection. A bad mount
            # fit must not veto the tag heading or couple the cup to the hoop.
            pair = self.rig['T_camera_base_launcher']
            if pair is not None and cfg.get('calibration_mode') != 'single_view':
                court_pose = pair
            self.pose = RigPose(self.cfg, court_pose)
        elif q is not None and self.layout and self.layout.ids[0] in tags:
            # never substitute a stored zero for a failed current measurement.
            self.pose = None
            state['status'] = 'rejected'
        if q is not None and self.pose is not None:
            if court_pose is not None:
                yaw = state['marker_yaw_deg']
                error = state['marker_yaw_error_px'] if state['yaw_source'] == 'refined' else state['marker_error_px']
            else:
                yaw, error = self.pose.fit(q)
            state.update(status='rejected', error_px=error)
            if error <= cfg['max_error_px'] and abs(yaw) <= cfg['max_yaw_deg']:
                loaded, angle, cup = read_lever(frame, hsv, self.pose, yaw, self.cfg['ball'], cfg)
                state.update(status='tracked', pivot_camera_m=self.pose.pivot.tolist(), yaw_deg=yaw,
                             ball_in_cup=loaded, lever_deg=angle, cup_px=cup)
        state['lever'] = self.phase(state['lever_deg'], t)
        # only the current image can confirm the hold. A servo command or the
        # hysteresis of phase() alone is insufficient evidence of lever travel.
        state['preload_observed'] = (state['ball_in_cup'] is True and state['lever'] == 'press'
                                     and self.preload_min_deg <= state['lever_deg'] <= self.preload_max_deg)
        state['preload_exceeded'] = (state['lever_deg'] is not None
                                    and state['lever_deg'] > self.preload_max_deg)
        state['last_release_t_s'] = self.last_release_t_s
        state['yaw_rate_deg_s'] = self.yaw_rate.update(t, state['yaw_deg'])
        state['marker_yaw_rate_deg_s'] = self.marker_rate.update(t, state['marker_yaw_deg'])
        if self.rig is not None:
            self.rig['hoop_velocity_m_s'] = self.hoop_rate.update(t, self.rig['hoop_offset_m'])
        return state
