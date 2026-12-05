import cv2
import numpy as np


def color_for_id(track_id):
    rng = np.random.RandomState(int(track_id) * 7919 % (2**31))
    return tuple(int(v) for v in rng.randint(60, 255, 3))


def draw_tracks(frame, tracks, names, tracker, show_trails=True):
    for x1, y1, x2, y2, tid, cls, score in tracks:
        x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
        tid, cls = int(tid), int(cls)
        color = color_for_id(tid)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"ID {tid} | {names.get(cls, cls)} {score:.2f}"
        (tw, th), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        top = max(y1 - th - bl - 4, 0)
        cv2.rectangle(frame, (x1, top), (x1 + tw + 6, top + th + bl + 4), color, -1)
        cv2.putText(frame, label, (x1 + 3, top + th + 1), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 0, 0), 1, cv2.LINE_AA)
        if show_trails:
            pts = tracker.get_trail(tid)
            for i in range(1, len(pts)):
                cv2.line(frame, pts[i - 1], pts[i], color, 2)
    return frame


def draw_hud(frame, fps, n_tracks, counts, paused=False):
    lines = [f"FPS: {fps:.1f}", f"Tracked objects: {n_tracks}"]
    if counts:
        lines.append(", ".join(f"{k}: {v}" for k, v in counts.items()))
    if paused:
        lines.append("PAUSED")
    y = 22
    for ln in lines:
        cv2.putText(frame, ln, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, ln, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1, cv2.LINE_AA)
        y += 22
    cv2.putText(frame, "q: quit | p: pause | t: trails | s: screenshot", (10, frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return frame
