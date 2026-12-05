"""Pre-trained object detectors: YOLO (Ultralytics) or Faster R-CNN (torchvision)."""
import numpy as np


class YoloDetector:
    def __init__(self, weights="yolov8n.pt", conf=0.4, iou=0.5, device=None, imgsz=640):
        from ultralytics import YOLO
        self.model = YOLO(weights)  # auto-downloads on first run
        self.conf, self.iou, self.device, self.imgsz = conf, iou, device, imgsz
        self.names = self.model.names  # {id: name}

    def detect(self, frame, classes=None):
        res = self.model(frame, conf=self.conf, iou=self.iou, classes=classes,
                         device=self.device, imgsz=self.imgsz, verbose=False)[0]
        if res.boxes is None or len(res.boxes) == 0:
            return np.empty((0, 6))
        xyxy = res.boxes.xyxy.cpu().numpy()
        conf = res.boxes.conf.cpu().numpy().reshape(-1, 1)
        cls = res.boxes.cls.cpu().numpy().reshape(-1, 1)
        return np.hstack([xyxy, conf, cls])


class FasterRCNNDetector:
    def __init__(self, conf=0.5, device=None):
        import torch
        import torchvision
        from torchvision.models.detection import (
            fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights)
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        self.model = fasterrcnn_resnet50_fpn_v2(weights=weights, box_score_thresh=conf)
        self.model.to(self.device).eval()
        cats = weights.meta["categories"]
        self.names = {i: n for i, n in enumerate(cats)}
        self.conf = conf

    def detect(self, frame, classes=None):
        torch = self.torch
        rgb = frame[:, :, ::-1].copy()
        t = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).to(self.device)
        with torch.no_grad():
            out = self.model([t])[0]
        boxes = out["boxes"].cpu().numpy()
        scores = out["scores"].cpu().numpy().reshape(-1, 1)
        labels = out["labels"].cpu().numpy().reshape(-1, 1)
        dets = np.hstack([boxes, scores, labels]) if len(boxes) else np.empty((0, 6))
        if classes is not None and len(dets):
            dets = dets[np.isin(dets[:, 5].astype(int), classes)]
        return dets
