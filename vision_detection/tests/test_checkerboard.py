"""Exercise calibration on generated targets without a camera or display."""
from contextlib import redirect_stdout
import io
import sys
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

import calibrate
from checkerboard import detect_board, draw_board
from vision import rig_config


def board_image(cols, rows):
    """Center a grid of squares with a white border in a 720p frame."""
    pattern = (np.indices((rows, cols)).sum(axis=0) % 2).astype(np.uint8) * 255
    grid = cv2.resize(pattern, None, fx=48, fy=48, interpolation=cv2.INTER_NEAREST)
    frame = np.full((720, 1280, 3), 255, np.uint8)
    x, y = 640 - cols*24, 360 - rows*24
    frame[y:y + rows*48, x:x + cols*48] = grid[:, :, None]
    return frame


class CheckerboardTests(unittest.TestCase):
    def test_both_targets_and_orientations_at_native_resolution(self):
        for cols, rows in [(6, 9), (9, 6), (7, 10), (10, 7)]:
            with self.subTest(squares=(cols, rows)):
                frame = board_image(cols, rows)
                original = frame.copy()
                size, corners = detect_board(frame)
                self.assertEqual(size, (max(cols, rows)-1, min(cols, rows)-1))
                self.assertEqual(len(corners), (cols-1)*(rows-1))
                # Rescaled corners must still be on the raw camera pixel grid.
                points = corners.reshape(-1, 2)
                np.testing.assert_allclose(points.min(axis=0), [687.5-cols*24, 407.5-rows*24], atol=.2)
                painted = draw_board(frame.copy(), size, corners, captured=0)
                self.assertGreater(painted.shape[0], frame.shape[0])
                self.assertFalse(np.array_equal(painted[:720], frame))
                np.testing.assert_array_equal(frame, original)

    def test_calibration_captures_only_displayed_matching_frames_and_clears(self):
        ipad, paper = board_image(6, 9), board_image(10, 7)
        blank = np.full_like(ipad, 90)
        camera = Mock()
        camera.read.side_effect = [(True, f) for f in (ipad, blank, paper, paper, paper, paper, paper, blank)]
        with (patch.object(sys, 'argv', ['calibrate.py', '--rig']),
              patch.object(calibrate, 'open_source', return_value=(camera, True)),
              patch.object(cv2, 'imshow'), patch.object(cv2, 'destroyAllWindows'),
              patch.object(cv2, 'waitKey', side_effect=map(ord, 'cccixciq')),
              patch.object(calibrate, 'calibrate_lens', return_value=.2) as fit,
              redirect_stdout(io.StringIO())):
            calibrate.main()
        self.assertEqual([(args[1], [len(v) for v in args[2]]) for args, _ in fit.call_args_list],
                         [((8, 5), [40]), ((9, 6), [54])])
        camera.release.assert_called_once()

    def test_ipad_lens_fit_and_mixed_view_guard(self):
        cfg = rig_config()
        camera = np.array([[920., 0, 640], [0, 920., 360], [0, 0, 1]])
        grid = np.zeros((40, 3), np.float32)
        grid[:, :2] = np.mgrid[:8, :5].T.reshape(-1, 2)
        views = [cv2.projectPoints(grid, np.array([.05*i, .3-.04*i, .08*i]),
                                   np.array([-3., -2., 12.+i/2]), camera, None)[0] for i in range(12)]
        self.assertLess(calibrate.calibrate_lens(cfg, (8, 5), views), .01)
        np.testing.assert_allclose(cfg['camera']['matrix'], camera, atol=.1)
        with self.assertRaisesRegex(ValueError, 'same complete'):
            calibrate.calibrate_lens(cfg, (8, 5), views + [np.zeros((54, 2), np.float32)])
