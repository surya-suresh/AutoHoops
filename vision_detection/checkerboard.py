"""Live lens target detection. Sizes are inner corners, long edge first."""
import cv2
import numpy as np


BOARDS = ((9, 6), (8, 5))  # printed PDF, iPad
MIN_VIEWS = 10


def detect_board(frame, requested=None):
    """Return the detected grid and subpixel corners in native image coordinates."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # bound the cost of a live search, then refine against the original pixels.
    scale = min(1., 800 / max(gray.shape))
    small = gray
    if scale < 1:
        small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    # the SB detector can match a subset of a larger pattern. Always check the PDF first,
    # even when the session is locked to the iPad.
    sizes = BOARDS if requested is None or requested in BOARDS else (requested,)
    for size in sizes:
        found, corners = cv2.findChessboardCornersSB(small, size)
        if found and len(corners) == size[0] * size[1] and np.isfinite(corners).all():
            if scale < 1:
                corners = (corners + .5) / scale - .5
                cv2.cornerSubPix(gray, corners, (4, 4), (-1, -1),
                                 (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .01))
            return size, corners
    return None, None


def _dims(size):
    return f'{size[0]}x{size[1]}'


def draw_board(preview, size, corners, *, expected=None, captured=None, rms=None):
    """Draw on the preview copy, keeping the status panel outside the camera image."""
    ready = size is not None and (expected is None or size == expected)
    accent = (164, 231, 91) if ready else (79, 182, 255)
    if rms is not None and not size:
        title = 'LENS FIT COMPLETE'
        detail = 'Remove the board and check the rig tags'
        accent = (164, 231, 91)
    elif size:
        cols, rows = size
        grid = np.rint(corners).astype(np.int32).reshape(rows, cols, 2)
        lines = list(grid) + [np.ascontiguousarray(line) for line in grid.transpose(1, 0, 2)]
        for color, width in [((32, 26, 20), 3), (accent, 1)]:
            cv2.polylines(preview, lines, False, color, width, cv2.LINE_AA)
        for point in grid.reshape(-1, 2):
            cv2.circle(preview, tuple(point), 5, (32, 26, 20), -1, cv2.LINE_AA)
            cv2.circle(preview, tuple(point), 3, accent, -1, cv2.LINE_AA)
        title = 'READY' if ready else 'SIZE MISMATCH'
        title += f'    {len(corners)}/{cols * rows} corners'
        detail = f'{cols+1}x{rows+1} squares    /    {_dims(size)} inner corners'
        if not ready:
            detail = f'Found {_dims(size)}    /    Need {_dims(expected)} inner corners'
    else:
        title = 'SEARCHING'
        targets = _dims(expected) if expected else '8x5 or 9x6'
        detail = f'Show all {targets} inner corners'

    labels = [('CHECKERBOARD    /    ' + title, accent), (detail, (244, 242, 238))]
    if captured is not None:
        if rms is not None:
            hint = f'Fit RMS {rms:.3f} px     [S] Save'
        elif captured >= MIN_VIEWS:
            hint = '[C] Add view     [I] Fit lens'
        else:
            hint = '[C] Capture' if ready else 'Keep the full board in view'
        count = f'{captured}/{MIN_VIEWS}' if captured < MIN_VIEWS else str(captured)
        labels.append((f'Views {count}     {hint}     [X] Clear', (199, 189, 178)))
    h, w = preview.shape[:2]
    out = cv2.copyMakeBorder(preview, 0, 12 + len(labels) * 24, 0, 0,
                             cv2.BORDER_CONSTANT, value=(29, 24, 20))
    for i, (label, color) in enumerate(labels):
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = min(.56, (w - 28) / cv2.getTextSize(label, font, 1, 1)[0][0])
        cv2.putText(out, label, (14, h + 24 + 24*i), font, scale, color, 1, cv2.LINE_AA)
    return out


def board_preview(frame, preview):
    """Preview only. Calibration captures are handled in calibrate.py."""
    return draw_board(preview, *detect_board(frame))
