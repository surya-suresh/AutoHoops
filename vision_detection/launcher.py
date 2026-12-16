"""Rev3.3 launcher observations from a fixed camera. All CAD distances in metres."""
import cv2
import numpy as np

from detection import Detection, hsv_mask
from markers import MarkerDetector, RigLayout, mount, square


def rotation(axis, degrees):
    return cv2.Rodrigues(np.radians(degrees) * np.asarray(axis, float))[0]


def marker_corners(frame, cfg):
    return MarkerDetector(cfg).detect(frame).get(cfg['id'])


class RigPose:
    """The marker's centre is offset from the turntable axis. Learn the fixed
    camera-to-base transform once, then fit the single moving joint to all corners.
    """
    def __init__(self, cfg, camera_base=None):
        camera, marker = cfg['camera'], cfg['launcher']
        self.K = np.asarray(camera.get('matrix', []), float)
        self.dist = np.asarray(camera.get('distortion', []), float)
        self.center = np.asarray(marker['center_m'], float)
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
        # Gauss-Newton in one dimension, starting at home for every observation.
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


# Rev3.3 product.yaml dimensions in the turntable frame at rest. The cup is
# independent of the tag. Project a family of possible lever angles each frame.
HINGE = np.array([-0.0369, 0, 0.0209 + 0.0174])
CUP_X = 0.0258
BALL_R = 0.0125
ANGLES = np.arange(8, dtype=float)
CIRCLE = np.linspace(-np.pi, np.pi, 72, endpoint=False)
UNIT_CIRCLE = np.column_stack((np.cos(CIRCLE), np.sin(CIRCLE)))


def top_z(x):
    return 0.0209 + 0.0274 + (x + 0.0333) * (0.0385 - 0.0274) / (0.0454 + 0.0333)


def lever_sweep(points):
    return np.array([(np.asarray(points) - HINGE) @ rotation([0, 1, 0], a).T + HINGE
                     for a in ANGLES])


# Omit the centre of the rounded lip where the tab meets the cam.
lip = UNIT_CIRCLE[(abs(CIRCLE) > 0.55) & (abs(CIRCLE) < np.pi / 2)] * 0.0183
lip[:, 0] += 0.0454 - 0.0183
LIP = lever_sweep(np.column_stack((lip, top_z(lip[:, 0]))))
# The empty cup shows both edges of the 4.5 mm plate. Fitting just its
# top can mistake the lower silhouette for a few degrees of depression.
LIP_EDGES = np.concatenate((LIP, lever_sweep(LIP[0] - [0, 0, .0045])), axis=1)
BALL = lever_sweep([CUP_X, 0, top_z(CUP_X) + np.sqrt(BALL_R**2 - 0.0116**2)])
CUP = lever_sweep([CUP_X, 0, top_z(CUP_X)])


def read_lever(frame, hsv, pose, yaw, ball_cfg):
    """Match the loaded ball outline or empty lever lip to local image gradients."""
    uv = pose.project(BALL, yaw)
    depth = BALL @ (pose.R @ rotation([0, 0, 1], yaw))[2] + pose.pivot[2]
    if np.min(depth) <= 0:
        return None, None, None
    radius = BALL_R * np.diag(pose.K)[:2] / depth[:, None]
    circles = radius[:, None, :] * UNIT_CIRCLE
    edge = pose.project(LIP_EDGES.reshape(-1, 3), yaw).reshape(len(ANGLES), -1, 2)
    points = np.vstack([(uv[:, None] + circles).reshape(-1, 2), edge.reshape(-1, 2)])
    x, y, w, h = cv2.boundingRect(points.astype(np.float32))
    x, y, w, h = x - 4, y - 4, w + 8, h + 8
    if x < 0 or y < 0 or x + w > frame.shape[1] or y + h > frame.shape[0]:
        return None, None, None

    def sample(image, coords):
        return cv2.remap(image, (coords - [x, y]).astype(np.float32), None, cv2.INTER_LINEAR)

    # Only score saturation in the projected cup. A ball on the court and the
    # orange rails must not count as a loaded ball.
    patch = hsv[y:y+h, x:x+w]
    orange = hsv_mask(patch, ball_cfg)
    red = cv2.inRange(patch, (0, 65, 45), (7, 255, 255)) | cv2.inRange(patch, (165, 65, 45), (179, 255, 255))
    inside = uv[:, None] + 0.65 * circles
    orange_fraction = sample(orange, inside).mean(axis=1) / 255
    red_fraction = sample(red, inside).mean(axis=1) / 255
    if orange_fraction.max() >= 0.45 and red_fraction[orange_fraction.argmax()] < 0.45:
        loaded = True
        edge = uv[:, None] + circles
    elif orange_fraction.max() < 0.23 and red_fraction.max() >= 0.55:
        loaded = False
    else:
        return None, None, None

    crop = cv2.GaussianBlur(frame[y:y+h, x:x+w].astype(np.float32), (5, 5), 1)
    dx, dy = cv2.Sobel(crop, -1, 1, 0), cv2.Sobel(crop, -1, 0, 1)
    magnitude = np.sqrt(np.sum(dx**2 + dy**2, axis=2))
    gradients = sample(magnitude, edge)
    if loaded:
        scores = gradients.mean(axis=1)
    else:
        # The lower edge can be hidden by the housing at low camera angles.
        top, bottom = np.split(gradients, 2, axis=1)
        scores = (2 * top.mean(axis=1) + bottom.mean(axis=1)) / 3
    best = int(scores.argmax())
    if scores[best] < 75 or np.ptp(scores) < 20:
        return None, None, None
    return loaded, float(ANGLES[best]), pose.project(CUP, yaw)[best].tolist()


class LauncherTracker:
    def __init__(self, cfg):
        self.cfg = cfg
        marker = cfg['launcher']
        self.detector = MarkerDetector(marker)
        self.layout = RigLayout(cfg) if 'references' in cfg else None
        self.zero_pose = RigPose(cfg) if marker.get('zero_corners_px') is not None else None
        self.pose = self.zero_pose
        self.rig = None
        self.pressed = False
        self.last_t = None

    def seated_ball(self, state):
        """Use the matched ball outline even when it touches another orange object."""
        yaw = state['yaw_deg']
        point = BALL[int(state['lever_deg'])]
        x, y = self.pose.project(point[None], yaw)[0]
        depth = (self.pose.R @ rotation([0, 0, 1], yaw) @ point + self.pose.pivot)[2]
        radius = BALL_R * self.pose.K[0, 0] / depth
        return Detection(float(x), float(y), float(radius), float(np.pi * radius**2), 1.)

    def phase(self, angle, t):
        # Release is one observed transition. Never infer it across a dropout.
        if self.last_t is None or t - self.last_t > self.cfg['launcher']['max_gap_s']:
            self.pressed = False
        if angle is None:
            self.pressed = False
            self.last_t = None
            return 'unknown'
        self.last_t = t
        if angle >= 3:
            self.pressed = True
        elif angle <= 1 and self.pressed:
            self.pressed = False
            return 'release'
        return 'press' if self.pressed else 'rest'

    def update(self, frame, hsv, t):
        cfg = self.cfg['launcher']
        state = dict(status='missing', marker_id=cfg['id'], corners_px=None,
                     marker_camera_m=None, pivot_camera_m=None, yaw_deg=None,
                     error_px=None, cup_px=None, ball_in_cup=None, lever_deg=None)
        tags = self.detector.detect(frame)
        self.rig = self.layout.estimate(tags) if self.layout else None
        self.pose = self.zero_pose
        if self.rig and self.rig['T_base_launcher'] is not None:
            self.pose = RigPose(self.cfg, self.rig['T_camera_base'])
        q = tags.get(cfg['id'])
        if q is not None:
            state.update(status='uncalibrated', corners_px=q.tolist())
            if self.pose is not None:
                if self.rig and self.rig['yaw_deg'] is not None:
                    yaw = self.rig['yaw_deg']
                    error = float(np.linalg.norm(q - self.pose.project(self.pose.corners, yaw)) / 2)
                else:
                    yaw, error = self.pose.fit(q)
                state.update(status='rejected', error_px=error)
                if error <= cfg['max_error_px'] and abs(yaw) <= cfg['max_yaw_deg']:
                    marker = self.pose.pivot + self.pose.R @ rotation([0, 0, 1], yaw) @ self.pose.center
                    loaded, angle, cup = read_lever(frame, hsv, self.pose, yaw, self.cfg['ball'])
                    state.update(status='tracked', marker_camera_m=marker.tolist(),
                                 pivot_camera_m=self.pose.pivot.tolist(), yaw_deg=yaw,
                                 ball_in_cup=loaded, lever_deg=angle, cup_px=cup)
        state['lever'] = self.phase(state['lever_deg'], t)
        return state
