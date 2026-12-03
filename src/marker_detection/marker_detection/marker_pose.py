import cv2
import numpy as np

MARKER_LENGTH = 0.06  # printed black square side [m]; measure the real print and set marker_length
AMBIGUITY_RATIO = 1.2  # tuned at 0.2-0.6 m in simulation; 2.0 let history override correct close-range picks
HISTORY_TIME = 0.5
BORDER_PX = 3.0
MAX_REPROJECTION_PX = 3.0
MIN_SIDE_PX = 20.0


REFINE_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.01)
REFINE_SIDE_FRACTION = 0.05
REFINE_WINDOW_MIN = 3
REFINE_WINDOW_MAX = 9


def detector_parameters():
    p = cv2.aruco.DetectorParameters_create()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_NONE
    return p


def refine_window(side):
    return int(min(REFINE_WINDOW_MAX, max(REFINE_WINDOW_MIN, round(side * REFINE_SIDE_FRACTION))))


def refine_corners(gray, corner):
    c = np.ascontiguousarray(np.asarray(corner, dtype=np.float32).reshape(4, 1, 2))
    w = refine_window(side_px(c))
    refined = cv2.cornerSubPix(gray, c.copy(), (w, w), (-1, -1), REFINE_CRITERIA)
    if not np.all(np.isfinite(refined)) or np.abs(refined - c).max() > 2 * w:
        return c.reshape(4, 2)
    return refined.reshape(4, 2)


def object_points(length):
    h = length / 2
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=np.float32)


def side_px(corner):
    c = np.asarray(corner, dtype=float).reshape(4, 2)
    return float(np.mean([np.linalg.norm(c[i] - c[(i + 1) % 4]) for i in range(4)]))


def touches_border(corner, width, height, margin=BORDER_PX):
    c = np.asarray(corner, dtype=float).reshape(4, 2)
    return bool(np.any(c[:, 0] < margin) or np.any(c[:, 1] < margin)
                or np.any(c[:, 0] > width - 1 - margin) or np.any(c[:, 1] > height - 1 - margin))


def pick_marker(corners, ids, marker_id):
    if ids is None or len(ids) == 0:
        return None, 0
    keep = [i for i in range(len(ids)) if marker_id < 0 or int(ids[i][0]) == marker_id]
    if len(keep) != 1:
        return None, len(keep)
    return keep[0], 1


class PoseSolver:
    def __init__(self, length, ambiguity_ratio=AMBIGUITY_RATIO, history_time=HISTORY_TIME,
                 max_reprojection=MAX_REPROJECTION_PX):
        self.obj = object_points(length)
        self.ambiguity_ratio = ambiguity_ratio
        self.history_time = history_time
        self.max_reprojection = max_reprojection
        self.normal = None
        self.stamp = None
        self.flips_avoided = 0

    def reset(self):
        self.normal = None
        self.stamp = None

    def solve(self, corner, k, d, stamp=None):
        img = np.asarray(corner, dtype=np.float64).reshape(4, 1, 2)
        try:
            n, rvecs, tvecs, errs = cv2.solvePnPGeneric(self.obj, img, k, d, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        except cv2.error:
            return None
        cands = []
        for i in range(n):
            r, t = np.asarray(rvecs[i], dtype=float).reshape(3), np.asarray(tvecs[i], dtype=float).reshape(3)
            e = float(np.asarray(errs).reshape(-1)[i])
            if (np.all(np.isfinite(r)) and np.all(np.isfinite(t)) and np.isfinite(e) and t[2] > 0
                    and e <= self.max_reprojection):
                cands.append((e, r, t))
        if not cands:
            return None
        cands.sort(key=lambda c: c[0])
        best = cands[0]
        fresh = (self.normal is not None
                 and (stamp is None or self.stamp is None or 0.0 <= stamp - self.stamp <= self.history_time))
        ambiguous = len(cands) > 1 and cands[1][0] < self.ambiguity_ratio * max(cands[0][0], 1e-3)
        if ambiguous and fresh:
            other = cands[1]
            if float(self.normal @ normal_of(other[1])) > float(self.normal @ normal_of(best[1])):
                best = other
                self.flips_avoided += 1
        self.normal = normal_of(best[1])
        self.stamp = stamp
        return best[1], best[2], best[0], ambiguous


def normal_of(rvec):
    rot, _ = cv2.Rodrigues(np.asarray(rvec, dtype=float).reshape(3, 1))
    return rot[:, 2]


def rvec_to_quat(rvec):
    r = np.asarray(rvec, dtype=float).reshape(3)
    angle = float(np.linalg.norm(r))
    if angle < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0])
    axis = r / angle
    return np.append(axis * np.sin(angle / 2), np.cos(angle / 2))
