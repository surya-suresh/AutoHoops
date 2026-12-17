"""Estimate a preview-only launcher mount from a known centered, resting frame."""
import argparse
import copy
import json
from pathlib import Path

import cv2
import numpy as np

from launcher import BALL, BALL_R, UNIT_CIRCLE, LauncherTracker
from markers import MarkerDetector, RigLayout, tag_pose
from vision import read_config


def ball_reference(frame, camera_base, K, dist, ball_px):
    """Refine a click against the seated ball outline at the nominal CAD depth."""
    R, t = camera_base[:3, :3], camera_base[:3, 3]
    expected = R @ BALL[0] + t
    center = np.asarray(ball_px, float)
    if expected[2] <= 0 or center.shape != (2,) or not np.isfinite(center).all():
        raise ValueError('Invalid ball reference')
    radius = BALL_R * np.diag(K)[:2] / expected[2]
    margin = int(np.ceil(radius.max())) + 9
    if (center < margin).any() or (center + margin >= frame.shape[1::-1]).any():
        raise ValueError('The entire ball must be visible')
    x, y = np.rint(center).astype(int) - margin
    patch = frame[y:y+2*margin, x:x+2*margin]
    crop = cv2.GaussianBlur(patch.astype(np.float32), (5, 5), 1)
    dx, dy = cv2.Sobel(crop, -1, 1, 0), cv2.Sobel(crop, -1, 0, 1)
    gradient = np.sqrt(np.sum(dx**2 + dy**2, axis=2))
    grid = np.mgrid[-5:5.1:.25, -5:5.1:.25].reshape(2, -1).T
    candidates = center + grid
    circles = candidates[:, None] + radius * UNIT_CIRCLE
    edges = cv2.remap(gradient, (circles - [x, y]).astype(np.float32), None, cv2.INTER_LINEAR)
    best = int(edges.mean(axis=1).argmax())
    if np.max(abs(grid[best])) >= 5:
        raise ValueError('Recheck the center of the seated ball')
    ray = cv2.undistortPoints(candidates[best].reshape(1, 1, 2), K, dist)
    offset = R.T @ (np.r_[ray.ravel(), 1.] * expected[2] - expected)
    if np.linalg.norm(offset) > 2 * BALL_R:
        raise ValueError('Ball is over one diameter from the expected cup')
    return offset.tolist()


def centered_config(cfg, frame, ball_px, *, orange=None):
    """Fit only the marker and visual lever offset. One view cannot identify the pivot."""
    cfg = copy.deepcopy(cfg)
    camera, marker = cfg['camera'], cfg['launcher']
    if frame is None or frame.shape[:2] != (camera['height'], camera['width']):
        raise ValueError('Use an image at the calibrated resolution')
    layout = RigLayout(cfg)
    tags = MarkerDetector(marker).detect(frame)
    court, arm, board = layout.ids
    if not all(key in tags for key in layout.ids):
        raise ValueError('Need one clear court, launcher and backboard tag')
    reference = layout.estimate({i: tags[i] for i in (court, board)})
    if reference['T_base_rim'] is None:
        raise ValueError('Check the camera calibration and court/backboard fit')
    T = np.asarray(reference['T_camera_base'])
    K, dist = np.asarray(camera['matrix'], float), np.asarray(camera['distortion'], float)
    pose = tag_pose(layout.squares[arm], tags[arm], K, dist, marker['max_error_px'])
    if pose is None:
        raise ValueError('Unreliable launcher marker')
    floor = tag_pose(layout.squares[court], tags[court], K, dist, layout.refs['max_error_px'])
    if floor is None:
        raise ValueError('Unreliable court orientation')
    zero = layout.floor[:3, :3] @ floor[:3, :3].T @ pose[:3, :3]
    mount = np.linalg.solve(T, pose)
    marker.update(center_m=mount[:3, 3].tolist(), axes=mount[:3, :3].tolist(),
                  yaw_reference_axes=zero.tolist(),
                  zero_corners_px=None, calibration_mode='single_view',
                  lever_offset_m=ball_reference(frame, T, K, dist, ball_px))
    if orange is not None:
        marker.setdefault('cup', {})['orange'] = orange
    tracker = LauncherTracker(cfg)
    observation = tracker.update(frame, cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), 0.)
    if (tracker.rig['status'] != 'tracked' or observation['ball_in_cup'] is not True
            or observation['lever'] != 'rest' or observation['marker_yaw_deg'] is None
            or abs(observation['marker_yaw_deg']) > 1 or abs(observation['yaw_deg']) > 1):
        raise ValueError('Cannot confirm centered yaw, seated ball and resting lever in this frame')
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--centered-rest-frame', required=True, type=Path)
    parser.add_argument('--ball-px', type=float, nargs=2, required=True, metavar=('X', 'Y'))
    parser.add_argument('--cup-orange', type=int, nargs=6, metavar=('H0', 'S0', 'V0', 'H1', 'S1', 'V1'),
                        help='Optional cup-only HSV range. Leave the flight detector unchanged.')
    parser.add_argument('--output', required=True, type=Path, help='New local JSON file for preview')
    args = parser.parse_args()
    orange = args.cup_orange
    if orange:
        orange = dict(hsv_low=orange[:3], hsv_high=orange[3:])
    try:
        result = centered_config(read_config(args.config), cv2.imread(str(args.centered_rest_frame)),
                                 args.ball_px, orange=orange)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as out:
            json.dump(result, out, indent=2, allow_nan=False)
            out.write('\n')
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f'Saved {args.output} for preview only. Multi-angle pivot calibration is pending.')


if __name__ == '__main__':
    main()
