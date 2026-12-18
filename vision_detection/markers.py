"""ArUco observations and constrained pose fit for the red tabletop game.

The base frame is fixed at the yaw pivot, with +X toward the player, +Y
toward their right and +Z up. T_A_B maps B coordinates into A, in metres.
"""
import cv2
import numpy as np


def transform(R, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def square(size):
    if not np.isfinite(size) or size <= 0:
        raise ValueError('Marker size_m must be a positive finite black edge length')
    return size / 2 * np.array([[-1., 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]])


def measure_tag(square, corners, K, dist, max_error):
    """Independent pose check without assuming the distance between mounts."""
    if (K.shape != (3, 3) or dist.size not in (4, 5, 8, 12, 14)
            or min(K[0, 0], K[1, 1]) <= 0 or not np.isfinite(K).all() or not np.isfinite(dist).all()):
        return None, None
    ok, r, t = cv2.solvePnP(square, corners, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        return None, None
    r, t = cv2.solvePnPRefineLM(square, corners, K, dist, r, t)
    R = cv2.Rodrigues(r)[0]
    pixels = cv2.projectPoints(square, r, t, K, dist)[0].reshape(4, 2)
    error = float(np.linalg.norm(pixels - corners) / 2)
    if (not np.isfinite(error) or error > max_error or np.min(square @ R[2] + t[2, 0]) <= 0
            or R[:, 2] @ t.ravel() >= 0):
        return None, None
    return transform(R, t.ravel()), error


def tag_pose(square, corners, K, dist, max_error):
    return measure_tag(square, corners, K, dist, max_error)[0]


def rotation_axes(values):
    axes = np.asarray(values, float)
    if (axes.shape != (3, 3) or not np.allclose(axes.T @ axes, np.eye(3), atol=1e-6)
            or np.linalg.det(axes) < 0):
        raise ValueError('Marker axes must be a proper rotation')
    return axes


def mount(marker):
    """Local paper coordinates are right, up the page, out of the page."""
    if 'axes' in marker:
        return transform(rotation_axes(marker['axes']), marker['center_m'])
    tilt = np.radians(marker['tilt_deg'])
    c, s = np.cos(tilt), np.sin(tilt)
    axes = np.array([[0, -c, s], [1, 0, 0], [0, s, c]])
    # positive clockwise as seen from the printed face. Rotate about the
    # tilted paper normal, without changing the mount center or corner order.
    angle = np.radians(marker.get('rotation_cw_deg', 0))
    if not np.isfinite(angle):
        raise ValueError('Invalid marker rotation_cw_deg')
    return transform(axes @ cv2.Rodrigues(np.array([0., 0., -angle]))[0], marker['center_m'])


class MarkerDetector:
    def __init__(self, cfg, court_id=None):
        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, cfg['dictionary']))
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(dictionary, params)
        self.court_id = court_id
        if court_id is not None:
            # at large yaw the dark linkage can touch the court paper's edge.
            # try intermediate threshold windows on this same frame.
            params.adaptiveThreshWinSizeMin = 17
            params.adaptiveThreshWinSizeMax = 21
            params.adaptiveThreshWinSizeStep = 2
            self.court_retry = cv2.aruco.ArucoDetector(dictionary, params)
        self.min_side = cfg['min_side_px']

    def observations(self, frame):
        """Keep duplicate and undersized diagnostics separate from usable tags."""
        tags, rejected = self._decode(self.detector, frame)
        key = self.court_id
        if key is not None and key not in tags and key not in rejected:
            extra, invalid = self._decode(self.court_retry, frame)
            if key in extra:
                tags[key] = extra[key]
            elif key in invalid:
                rejected[key] = invalid[key]
        return tags, rejected

    def _decode(self, detector, frame):
        corners, ids, _ = detector.detectMarkers(frame)
        tags, rejected = {}, {}
        if ids is not None:
            for i, marker_id in enumerate(ids.ravel().tolist()):
                if np.count_nonzero(ids == marker_id) != 1:
                    rejected[marker_id] = 'duplicate'
                    continue
                q = corners[i].reshape(4, 2).astype(float)
                if np.min(np.linalg.norm(q - np.roll(q, 1, axis=0), axis=1)) >= self.min_side:
                    tags[marker_id] = q
                else:
                    rejected[marker_id] = 'too small'
        return tags, rejected

    def detect(self, frame):
        return self.observations(frame)[0]


class RigLayout:
    """Solve camera extrinsics, one yaw and one carriage offset from pixels."""
    def __init__(self, cfg):
        self.refs = cfg['references']
        self.joint_limit = self.refs.get('max_joint_error_px', self.refs['max_error_px'])
        for limit in (self.refs['max_error_px'], self.joint_limit):
            if type(limit) not in (int, float) or not np.isfinite(limit) or limit <= 0:
                raise ValueError('Rig reprojection limits must be positive finite pixel values')
        launcher = cfg['launcher']
        self.max_yaw = launcher['max_yaw_deg']
        self.camera = cfg['camera']
        mounts = (self.refs['court'], launcher, self.refs['backboard'])
        self.ids = [m['id'] for m in mounts]
        if len(set(self.ids)) != 3:
            raise ValueError('Each rig marker needs its own ArUco ID')
        self.floor = mount(mounts[0])
        self.squares = {m['id']: square(m.get('size_m', launcher['size_m'])) for m in mounts}
        self.corners = np.array([self.squares[m['id']] @ mount(m)[:3, :3].T + m['center_m']
                                 for m in mounts])
        self.rim = np.asarray(self.refs['rim_center_m'], float)

    def estimate(self, tags):
        result = dict(status='missing', corners_px={str(i): tags[i].tolist() for i in self.ids if i in tags},
                      T_camera_base=None, T_base_launcher=None, T_base_rim=None,
                      rim_px=None, T_camera_base_launcher=None, launcher_yaw_deg=None,
                      max_error_px=self.refs['max_error_px'], max_joint_error_px=self.joint_limit,
                      hoop_status='missing', launcher_status='missing', fit_rejection=None,
                      hoop_error_px=None, launcher_error_px=None, joint_error_px=None,
                      T_launcher_rim=None, hoop_offset_m=None, yaw_deg=None, error_px=None)
        if self.ids[0] not in tags:
            return result
        K = np.asarray(self.camera.get('matrix', []), float)
        dist = np.asarray(self.camera.get('distortion', []), float).ravel()
        if (K.shape != (3, 3) or dist.size not in (4, 5, 8, 12, 14) or
                min(K[0, 0], K[1, 1]) <= 0 or not np.isfinite(K).all() or not np.isfinite(dist).all()):
            result['status'] = 'uncalibrated'
            return result
        # share only this frame's court pose. each fit updates its own copy.
        try:
            seed = self._court_seed(tags[self.ids[0]], K, dist)
        except (cv2.error, np.linalg.LinAlgError, ValueError):
            seed = None

        def fit(indices, role):
            if seed is None:
                return None
            pixels = np.vstack([tags[self.ids[i]] for i in indices])
            try:
                T, yaw, offset, error = self._fit(indices, pixels, K, dist, seed.copy())
            except (cv2.error, np.linalg.LinAlgError, ValueError):
                return None
            if not np.all(np.isfinite([yaw, offset, error])) or not np.isfinite(T).all():
                return None
            result['error_px'] = error
            if role:
                result[role + '_error_px'] = error
            limit = self.joint_limit if role == 'joint' else self.refs['max_error_px']
            for reason, value, bound in (('error_px', error, limit), ('yaw_deg', yaw, self.max_yaw),
                                         ('offset_m', offset, self.refs['max_offset_m'])):
                if abs(value) > bound:
                    result['fit_rejection'] = dict(fit=role or 'court', reason=reason,
                                                   value=value, limit=bound)
                    return None
            return T, yaw, offset

        _, arm, board = self.ids
        if board not in tags and arm not in tags:
            base = fit([0], None)
            result['status'] = 'partial' if base else 'rejected'
            if base:
                result['T_camera_base'] = base[0].tolist()
            return result
        hoop = fit([0, 2], 'hoop') if board in tags else None
        launcher = fit([0, 1], 'launcher') if arm in tags else None
        if board in tags:
            result['hoop_status'] = 'tracked' if hoop else 'rejected'
        if arm in tags:
            result['launcher_status'] = 'tracked' if launcher else 'rejected'
        if launcher:
            # keep the court/launcher solution for cup and lever tracking.
            # refining the shared pose below must never move the cup with the hoop.
            result.update(T_camera_base_launcher=launcher[0].tolist(), launcher_yaw_deg=launcher[1])
        if hoop and launcher:
            # only publish the modeled relative transform when both mounts
            # agree. This check is independent of the two aiming signals.
            launcher = fit([0, 1, 2], 'joint')
            if launcher is None:
                result['launcher_status'] = 'inconsistent'
        result['status'] = 'partial' if hoop or launcher else 'rejected'
        if hoop:
            T, _, offset = hoop
            H = transform(np.eye(3), self.rim + [0, offset, 0])
            uv = cv2.projectPoints(H[:3, 3].copy(), T[:3, :3], T[:3, 3], K, dist)[0]
            result.update(T_camera_base=T.tolist(), T_base_rim=H.tolist(),
                          hoop_offset_m=offset, rim_px=uv.ravel().tolist())
        if launcher:
            T, yaw, _ = launcher
            L = transform(cv2.Rodrigues(np.array([0., 0., np.radians(yaw)]))[0], np.zeros(3))
            result.update(T_base_launcher=L.tolist(), yaw_deg=yaw)
            if hoop:
                result.update(status='tracked', T_launcher_rim=(np.linalg.inv(L) @ H).tolist())
            else:
                result['T_camera_base'] = T.tolist()
        return result

    def _court_seed(self, corners, K, dist):
        ok, rv, tv = cv2.solvePnP(self.squares[self.ids[0]], np.ascontiguousarray(corners), K, dist,
                                 flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            return None
        R = cv2.Rodrigues(rv)[0] @ self.floor[:3, :3].T
        return np.r_[cv2.Rodrigues(R)[0].ravel(), tv.ravel() - R @ self.floor[:3, 3], 0., 0.]

    def _fit(self, present, pixels, K, dist, params):
        # the two joint columns are zero when their tag is absent. Least
        # squares leaves those parameters at zero and they are never emitted.
        for iteration in range(11):
            R = cv2.Rodrigues(params[:3])[0]
            xyz = self.corners.copy()
            xyz[1] = xyz[1] @ cv2.Rodrigues(np.array([0., 0., params[6]]))[0].T
            xyz[2, :, 1] += params[7]
            points = xyz[present].reshape(-1, 3)
            image, jac = cv2.projectPoints(points, params[:3], params[3:6], K, dist)
            residual = (pixels - image.reshape(-1, 2)).ravel()
            if iteration == 10 or np.max(np.abs(residual)) < 1e-5:
                break
            # chain the projection's translation derivatives with dXYZ/djoint.
            d = np.zeros((3, 4, 3, 2))
            d[1, :, 0, 0], d[1, :, 1, 0] = -xyz[1, :, 1], xyz[1, :, 0]
            d[2, :, 1, 1] = 1
            joints = jac[:, 3:6].reshape(-1, 2, 3) @ R @ d[present].reshape(-1, 3, 2)
            J = np.column_stack((jac[:, :6], joints.reshape(-1, 2)))
            delta = np.linalg.lstsq(J, residual, rcond=None)[0]
            if np.linalg.norm(delta) < 1e-8:
                break
            params += delta
        if np.min(points @ R[2] + params[5]) <= 0:
            raise ValueError('Behind camera')
        rms = np.sqrt(np.mean(np.sum(residual.reshape(-1, 2) ** 2, axis=1)))
        return transform(R, params[3:6]), float(np.degrees(params[6])), float(params[7]), float(rms)
