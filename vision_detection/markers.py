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


def mount(marker):
    """Local paper coordinates are right, up the page, out of the page."""
    tilt = np.radians(marker['tilt_deg'])
    c, s = np.cos(tilt), np.sin(tilt)
    axes = np.array([[0, -c, s], [1, 0, 0], [0, s, c]])
    # Positive clockwise as seen from the printed face. Rotate about the
    # tilted paper normal, without changing the mount center or corner order.
    angle = np.radians(marker.get('rotation_cw_deg', 0))
    if not np.isfinite(angle):
        raise ValueError('Invalid marker rotation_cw_deg')
    return transform(axes @ cv2.Rodrigues(np.array([0., 0., -angle]))[0], marker['center_m'])


class MarkerDetector:
    def __init__(self, cfg):
        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, cfg['dictionary']))
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(dictionary, params)
        self.min_side = cfg['min_side_px']

    def observations(self, frame):
        """Keep duplicate and undersized diagnostics separate from usable tags."""
        corners, ids, _ = self.detector.detectMarkers(frame)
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
                      T_launcher_rim=None, hoop_offset_m=None, yaw_deg=None, error_px=None)
        if self.ids[0] not in tags:
            return result
        K = np.asarray(self.camera.get('matrix', []), float)
        dist = np.asarray(self.camera.get('distortion', []), float).ravel()
        if (K.shape != (3, 3) or dist.size not in (4, 5, 8, 12, 14) or
                min(K[0, 0], K[1, 1]) <= 0 or not np.isfinite(K).all() or not np.isfinite(dist).all()):
            result['status'] = 'uncalibrated'
            return result
        present = [i for i, key in enumerate(self.ids) if key in tags]
        pixels = np.vstack([tags[self.ids[i]] for i in present])
        result['status'] = 'rejected'
        try:
            T, yaw, offset, error = self._fit(present, pixels, K, dist)
        except (cv2.error, np.linalg.LinAlgError, ValueError):
            return result
        if not np.all(np.isfinite([yaw, offset, error])) or not np.isfinite(T).all():
            return result
        result['error_px'] = error
        if (error > self.refs['max_error_px'] or abs(yaw) > self.max_yaw
                or abs(offset) > self.refs['max_offset_m']):
            return result
        result.update(status='tracked' if len(present) == 3 else 'partial', T_camera_base=T.tolist())
        if 1 in present:
            L = transform(cv2.Rodrigues(np.array([0., 0., np.radians(yaw)]))[0], np.zeros(3))
            result.update(T_base_launcher=L.tolist(), yaw_deg=yaw)
        if 2 in present:
            H = transform(np.eye(3), self.rim + [0, offset, 0])
            result.update(T_base_rim=H.tolist(), hoop_offset_m=offset)
            if 1 in present:
                result['T_launcher_rim'] = (np.linalg.inv(L) @ H).tolist()
        return result

    def _fit(self, present, pixels, K, dist):
        # Seed from the fixed court tag. The other tags rotate or slide, so
        # treating all twelve points as one rigid board would bias the pose.
        ok, rv, tv = cv2.solvePnP(self.squares[self.ids[0]], pixels[:4], K, dist,
                                 flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            raise ValueError('No court pose')
        R = cv2.Rodrigues(rv)[0] @ self.floor[:3, :3].T
        params = np.r_[cv2.Rodrigues(R)[0].ravel(), tv.ravel() - R @ self.floor[:3, 3], 0., 0.]
        # The two joint columns are zero when their tag is absent. Least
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
            # Chain the projection's translation derivatives with dXYZ/djoint.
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
