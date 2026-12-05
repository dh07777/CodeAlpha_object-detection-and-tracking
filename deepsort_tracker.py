"""Deep SORT wrapper (appearance embeddings + Kalman) via deep-sort-realtime."""
import numpy as np
from deep_sort_realtime.deepsort_tracker import DeepSort


class DeepSortTracker:
    def __init__(self, max_age=30, n_init=3):
        self.tracker = DeepSort(max_age=max_age, n_init=n_init, embedder="mobilenet",
                                half=False, bgr=True)
        self.class_map = {}
        self.trails = {}

    def update(self, dets, frame):
        """dets: (N,6) [x1,y1,x2,y2,score,cls]. Returns (K,7) like Sort.update."""
        raw = []
        for x1, y1, x2, y2, s, c in (dets if len(dets) else []):
            raw.append(([x1, y1, x2 - x1, y2 - y1], float(s), int(c)))
        tracks = self.tracker.update_tracks(raw, frame=frame)
        out = []
        for t in tracks:
            if not t.is_confirmed() or t.time_since_update > 0:
                continue
            l, tp, r, b = t.to_ltrb()
            cls = t.det_class if t.det_class is not None else self.class_map.get(t.track_id, 0)
            self.class_map[t.track_id] = int(cls)
            conf = t.det_conf if t.det_conf is not None else 0.0
            out.append([l, tp, r, b, int(t.track_id), int(cls), conf])
            tr = self.trails.setdefault(int(t.track_id), [])
            tr.append((int((l + r) / 2), int(b)))
            del tr[:-40]
        return np.array(out) if out else np.empty((0, 7))

    def get_trail(self, track_id):
        return self.trails.get(int(track_id), [])
