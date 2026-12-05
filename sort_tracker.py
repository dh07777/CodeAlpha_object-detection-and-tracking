"""SORT (Simple Online and Realtime Tracking) implemented from scratch.
Kalman filter (constant velocity) + Hungarian assignment on IoU."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_batch(a, b):
    """IoU between every box in a (N,4) and every box in b (M,4)."""
    a = np.expand_dims(a, 1)
    b = np.expand_dims(b, 0)
    xx1 = np.maximum(a[..., 0], b[..., 0])
    yy1 = np.maximum(a[..., 1], b[..., 1])
    xx2 = np.minimum(a[..., 2], b[..., 2])
    yy2 = np.minimum(a[..., 3], b[..., 3])
    w = np.maximum(0.0, xx2 - xx1)
    h = np.maximum(0.0, yy2 - yy1)
    inter = w * h
    area_a = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
    area_b = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / (area_a + area_b - inter + 1e-9)


def bbox_to_z(bbox):
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    x = bbox[0] + w / 2.0
    y = bbox[1] + h / 2.0
    s = w * h
    r = w / float(h + 1e-9)
    return np.array([x, y, s, r]).reshape((4, 1))


def x_to_bbox(x):
    w = np.sqrt(max(x[2, 0] * x[3, 0], 1e-6))
    h = x[2, 0] / (w + 1e-9)
    return np.array([x[0, 0] - w / 2.0, x[1, 0] - h / 2.0,
                     x[0, 0] + w / 2.0, x[1, 0] + h / 2.0])


class KalmanBoxTracker:
    """Tracks a single object. State: [x, y, s, r, vx, vy, vs]."""
    count = 0

    def __init__(self, bbox, cls_id=0, score=0.0):
        self.F = np.eye(7)
        self.F[0, 4] = self.F[1, 5] = self.F[2, 6] = 1.0
        self.H = np.zeros((4, 7))
        self.H[:4, :4] = np.eye(4)
        self.R = np.eye(4)
        self.R[2:, 2:] *= 10.0
        self.P = np.eye(7)
        self.P[4:, 4:] *= 1000.0
        self.P *= 10.0
        self.Q = np.eye(7)
        self.Q[-1, -1] *= 0.01
        self.Q[4:, 4:] *= 0.01
        self.x = np.zeros((7, 1))
        self.x[:4] = bbox_to_z(bbox)

        KalmanBoxTracker.count += 1
        self.id = KalmanBoxTracker.count
        self.cls_id = int(cls_id)
        self.score = float(score)
        self.time_since_update = 0
        self.hits = 1
        self.hit_streak = 1
        self.age = 0
        self.trail = []  # centre points for drawing trajectories

    def predict(self):
        if self.x[6, 0] + self.x[2, 0] <= 0:
            self.x[6, 0] = 0.0
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        return x_to_bbox(self.x)

    def update(self, bbox, cls_id, score):
        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1
        self.cls_id = int(cls_id)
        self.score = float(score)
        z = bbox_to_z(bbox)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(7) - K @ self.H) @ self.P

    def get_state(self):
        return x_to_bbox(self.x)


class Sort:
    def __init__(self, max_age=30, min_hits=3, iou_threshold=0.3):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers = []
        self.frame_count = 0
        KalmanBoxTracker.count = 0

    def update(self, dets):
        """dets: (N,6) [x1,y1,x2,y2,score,cls].
        Returns (K,7) [x1,y1,x2,y2,track_id,cls,score]."""
        self.frame_count += 1
        dets = np.empty((0, 6)) if dets is None or len(dets) == 0 else np.asarray(dets, dtype=float)

        # 1. predict existing tracks
        preds = np.zeros((len(self.trackers), 4))
        dead = []
        for i, trk in enumerate(self.trackers):
            p = trk.predict()
            preds[i] = p
            if np.any(np.isnan(p)):
                dead.append(i)
        for i in reversed(dead):
            self.trackers.pop(i)
            preds = np.delete(preds, i, axis=0)

        # 2. associate detections to tracks (Hungarian on IoU)
        matches, unmatched_dets, unmatched_trks = self._associate(dets, preds)

        # 3. update matched trackers
        for d, t in matches:
            self.trackers[t].update(dets[d, :4], dets[d, 5], dets[d, 4])

        # 4. create new trackers for unmatched detections
        for d in unmatched_dets:
            self.trackers.append(KalmanBoxTracker(dets[d, :4], dets[d, 5], dets[d, 4]))

        # 5. collect output & drop dead tracks
        out = []
        for trk in reversed(self.trackers):
            box = trk.get_state()
            if trk.time_since_update < 1 and (trk.hit_streak >= self.min_hits or self.frame_count <= self.min_hits):
                out.append(np.concatenate((box, [trk.id, trk.cls_id, trk.score])))
                cx, cy = int((box[0] + box[2]) / 2), int(box[3])
                trk.trail.append((cx, cy))
                trk.trail = trk.trail[-40:]
        self.trackers = [t for t in self.trackers if t.time_since_update <= self.max_age]
        return np.array(out) if out else np.empty((0, 7))

    def get_trail(self, track_id):
        for t in self.trackers:
            if t.id == int(track_id):
                return t.trail
        return []

    def _associate(self, dets, preds):
        if len(preds) == 0:
            return [], list(range(len(dets))), []
        if len(dets) == 0:
            return [], [], list(range(len(preds)))
        iou = iou_batch(dets[:, :4], preds)
        # only allow same-class matches
        for d in range(len(dets)):
            for t, trk in enumerate(self.trackers):
                if int(dets[d, 5]) != trk.cls_id:
                    iou[d, t] = 0.0
        rows, cols = linear_sum_assignment(-iou)
        matches, matched_d, matched_t = [], set(), set()
        for r, c in zip(rows, cols):
            if iou[r, c] >= self.iou_threshold:
                matches.append((r, c))
                matched_d.add(r)
                matched_t.add(c)
        un_d = [d for d in range(len(dets)) if d not in matched_d]
        un_t = [t for t in range(len(preds)) if t not in matched_t]
        return matches, un_d, un_t
