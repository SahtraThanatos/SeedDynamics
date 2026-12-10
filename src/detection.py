
from collections import Counter

import numpy as np
import torch

from src.rcnn import FasterRCNN


def get_device():
    if torch.backends.mps.is_available():
        return "mps"

    return "cpu"


def detect_seeds(model, image, confidence=0.25):
    """
    Виконує детекцію насіння за допомогою
    YOLO26n, YOLO26n-CBAM або Faster R-CNN.
    """

    # Faster R-CNN
    if isinstance(model, FasterRCNN):
        detections = model.detect(
            image=image,
            confidence=confidence,
        )

    # YOLO26n та YOLO26n-CBAM
    else:
        image_rgb = image.convert("RGB")

        results = model.predict(
            source=image_rgb,
            conf=confidence,
            imgsz=640,
            device=get_device(),
            verbose=False,
        )

        result = results[0]

        detections = []

        for box in result.boxes:
            class_id = int(box.cls[0].item())
            score = float(box.conf[0].item())

            coords = box.xyxy[0].cpu().tolist()

            detections.append({
                "class_id": class_id,
                "class_name": result.names[class_id],
                "confidence": score,
                "x1": coords[0],
                "y1": coords[1],
                "x2": coords[2],
                "y2": coords[3],
            })

    # Спільний блок статистичного аналізу
    counts = Counter(
        d["class_name"] for d in detections
    )

    germinated = counts.get("germinated", 0)

    not_germinated = counts.get(
        "not_germinated", 0
    )

    total = germinated + not_germinated

    germination_rate = (
        germinated / total * 100
        if total > 0
        else 0.0
    )

    return {
        "detections": detections,
        "germinated": germinated,
        "not_germinated": not_germinated,
        "total": total,
        "germination_rate": germination_rate,
    }
