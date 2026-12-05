"""Real-time Object Detection & Tracking (YOLO / Faster R-CNN + SORT / Deep SORT)."""
import argparse
import os
import time
from collections import Counter

import cv2
import numpy as np

from detector import YoloDetector, FasterRCNNDetector
from sort_tracker import Sort
from utils import draw_tracks, draw_hud


def parse_args():
    p = argparse.ArgumentParser(description="Object detection and tracking")
    p.add_argument("--source", default="0", help="0 = webcam (or 1,2..), or path to a video file")
    p.add_argument("--detector", choices=["yolo", "frcnn"], default="yolo")
    p.add_argument("--weights", default="yolov8n.pt", help="YOLO weights (yolov8n/s/m.pt ...)")
    p.add_argument("--tracker", choices=["sort", "deepsort"], default="sort")
    p.add_argument("--conf", type=float, default=0.4, help="confidence threshold")
    p.add_argument("--iou", type=float, default=0.5, help="NMS IoU threshold (YOLO)")
    p.add_argument("--classes", nargs="*", default=None,
                   help="filter by class names, e.g. --classes person car")
    p.add_argument("--device", default=None, help="cpu, 0 (GPU) ...")
    p.add_argument("--width", type=int, default=960, help="resize frame width (0 = keep)")
    p.add_argument("--max-age", type=int, default=30, help="frames to keep lost tracks")
    p.add_argument("--min-hits", type=int, default=3)
    p.add_argument("--save", action="store_true", help="save annotated video to outputs/")
    p.add_argument("--no-trails", action="store_true")
    p.add_argument("--no-display", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()

    # ---- 1. video input (webcam or file) ----
    src = int(args.source) if args.source.isdigit() else args.source
    if isinstance(src, str) and not os.path.exists(src):
        raise SystemExit(f"Video file not found: {src}")
    cap = cv2.VideoCapture(src, cv2.CAP_DSHOW) if isinstance(src, int) and os.name == "nt" else cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit("Could not open video source. Try --source 1 or a video file path.")

    # ---- 2. pre-trained detector ----
    print("Loading detector (first run downloads weights)...")
    if args.detector == "yolo":
        detector = YoloDetector(args.weights, args.conf, args.iou, args.device)
    else:
        detector = FasterRCNNDetector(args.conf, args.device)
    names = detector.names

    class_ids = None
    if args.classes:
        inv = {v.lower(): k for k, v in names.items()}
        missing = [c for c in args.classes if c.lower() not in inv]
        if missing:
            raise SystemExit(f"Unknown classes {missing}. Available: {sorted(inv)}")
        class_ids = [inv[c.lower()] for c in args.classes]

    # ---- 3. tracker ----
    if args.tracker == "sort":
        tracker = Sort(max_age=args.max_age, min_hits=args.min_hits)
    else:
        from deepsort_tracker import DeepSortTracker
        tracker = DeepSortTracker(max_age=args.max_age, n_init=args.min_hits)

    writer = None
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 30
    show_trails, paused, fps, frame_idx = not args.no_trails, False, 0.0, 0
    last = None
    os.makedirs("outputs", exist_ok=True)

    print("Running. Press q to quit, p to pause, t to toggle trails, s for screenshot.")
    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok:
                print("End of video / camera stream.")
                break
            if args.width and frame.shape[1] != args.width:
                scale = args.width / frame.shape[1]
                frame = cv2.resize(frame, (args.width, int(frame.shape[0] * scale)))
            t0 = time.time()

            # ---- 4. detect objects in each frame ----
            dets = detector.detect(frame, class_ids)

            # ---- 5. track ----
            if args.tracker == "sort":
                tracks = tracker.update(dets)
            else:
                tracks = tracker.update(dets, frame)

            # ---- 6. draw boxes, labels and IDs ----
            counts = Counter(names.get(int(t[5]), int(t[5])) for t in tracks)
            draw_tracks(frame, tracks, names, tracker, show_trails)
            dt = time.time() - t0
            fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else 1.0 / dt
            draw_hud(frame, fps, len(tracks), dict(counts))
            last = frame.copy()
            frame_idx += 1

            if args.save:
                if writer is None:
                    h, w = frame.shape[:2]
                    path = os.path.join("outputs", f"result_{int(time.time())}.mp4")
                    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps_src, (w, h))
                    print("Saving to", path)
                writer.write(frame)

        if not args.no_display:
            show = last if last is not None else frame
            if paused:
                show = show.copy()
                cv2.putText(show, "PAUSED", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.imshow("Object Detection & Tracking", show)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break
            elif key == ord("p"):
                paused = not paused
            elif key == ord("t"):
                show_trails = not show_trails
            elif key == ord("s") and last is not None:
                p = os.path.join("outputs", f"shot_{int(time.time())}.jpg")
                cv2.imwrite(p, last)
                print("Saved", p)

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print(f"Done. Processed {frame_idx} frames.")


if __name__ == "__main__":
    main()
