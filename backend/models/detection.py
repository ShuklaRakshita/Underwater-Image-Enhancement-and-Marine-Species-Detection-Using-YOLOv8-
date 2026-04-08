from typing import Optional, Tuple
import os

import cv2
import numpy as np

try:
    from ultralytics import YOLO
except Exception:  # ultralytics may not be installed yet
    YOLO = None


class YoloDetector:
    def __init__(self, weights_path: Optional[str] = None, device: Optional[str] = None):
        # Default to CPU to be safe on machines without CUDA
        self.device = device or "cpu"
        self.weights_path = weights_path
        self.model = None
        if YOLO is not None:
            try:
                if weights_path and os.path.exists(weights_path):
                    self.model = YOLO(weights_path)
                else:
                    # Falls back to a small pretrained model; users can replace with custom weights
                    self.model = YOLO("yolov8n.pt")
            except Exception:
                self.model = None

    def available(self) -> bool:
        return self.model is not None

    def infer(self, img_bgr: np.ndarray, conf: float = 0.25, iou: float = 0.45) -> Tuple[np.ndarray, list]:
        if self.model is None:
            # If model missing, just return original image and no detections
            return img_bgr, []

        results = self.model.predict(img_bgr[:, :, ::-1], conf=conf, iou=iou, device=self.device, verbose=False)
        # Ultralytics returns a list, use first item for single image
        res = results[0]
        detections = []
        names = getattr(self.model, "names", None)
        if res.boxes is not None and len(res.boxes) > 0:
            for b in res.boxes:
                cls_id = int(b.cls)
                conf_score = float(b.conf)
                xyxy = b.xyxy.cpu().numpy().astype(int).tolist()[0]
                label = str(cls_id)
                if names is not None:
                    if isinstance(names, dict):
                        label = names.get(cls_id, str(cls_id))
                    elif isinstance(names, list) and 0 <= cls_id < len(names):
                        label = names[cls_id]
                detections.append({
                    "class_id": cls_id,
                    "label": label,
                    "confidence": conf_score,
                    "box": {"x1": xyxy[0], "y1": xyxy[1], "x2": xyxy[2], "y2": xyxy[3]},
                })

        # Draw our own annotations to ensure labels are visible
        out = img_bgr.copy()
        for det in detections:
            x1, y1, x2, y2 = det["box"]["x1"], det["box"]["y1"], det["box"]["x2"], det["box"]["y2"]
            color = (0, 255, 0)
            cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness=2)
            text = f"{det['label']} {det['confidence']*100:.1f}%"
            (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            ty1 = max(0, y1 - th - baseline - 3)
            cv2.rectangle(out, (x1, ty1), (x1 + tw + 4, ty1 + th + baseline + 4), color, thickness=-1)
            cv2.putText(out, text, (x1 + 2, ty1 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), thickness=2, lineType=cv2.LINE_AA)

        return out, detections
