import cv2
import os
import numpy as np
from typing import Tuple, List, Dict, Any, Optional

from inference import get_model


class PizzaDetector:
    ROBOFLOW_MODEL_ID = os.getenv("ROBOFLOW_MODEL_ID")
    ROBOFLOW_API_KEY = os.getenv("ROBOFLOW_API_KEY")

    if not ROBOFLOW_MODEL_ID:
        raise ValueError("ROBOFLOW_MODEL_ID is not setted")
    if not ROBOFLOW_API_KEY:
        raise ValueError("ROBOFLOW_API_KEY is not setted")

    def __init__(self,
                 model_id: Optional[str] = None,
                 confidence_threshold: float = 0.5):
        self.confidence_threshold = confidence_threshold
        self.model_id = model_id or self.ROBOFLOW_MODEL_ID

        os.environ["ROBOFLOW_API_KEY"] = self.ROBOFLOW_API_KEY

        print(f"Pizza Detector initializing...")
        print(f"   Model: {self.model_id}")
        print(f"   Confidence: {confidence_threshold}")

        self.model = get_model(model_id=self.model_id)
        self.model_name = self.model_id.replace("/", "_")

        print(f"   Model loaded!")

    def detect_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        results = self.model.infer(frame, confidence=self.confidence_threshold)

        detections = []
        annotated_frame = frame.copy()

        if isinstance(results, list):
            result = results[0] if results else None
        else:
            result = results

        if result is None:
            return annotated_frame, detections

        predictions = []
        if hasattr(result, 'predictions'):
            predictions = result.predictions
        elif isinstance(result, dict) and 'predictions' in result:
            predictions = result['predictions']

        for pred in predictions:
            if hasattr(pred, 'confidence'):
                confidence = pred.confidence
            elif isinstance(pred, dict):
                confidence = pred.get('confidence', 0)
            else:
                continue

            if confidence < self.confidence_threshold:
                continue

            if hasattr(pred, 'x'):
                cx, cy = pred.x, pred.y
                w, h = pred.width, pred.height
                class_name = getattr(pred, 'class_name', 'pizza') or getattr(pred, 'class', 'pizza')
            elif isinstance(pred, dict):
                cx = pred.get('x', 0)
                cy = pred.get('y', 0)
                w = pred.get('width', 0)
                h = pred.get('height', 0)
                class_name = pred.get('class_name', pred.get('class', 'pizza'))
            else:
                continue

            x1 = int(cx - w / 2)
            y1 = int(cy - h / 2)
            x2 = int(cx + w / 2)
            y2 = int(cy + h / 2)

            detections.append({
                "bbox": [x1, y1, x2, y2],
                "confidence": float(confidence),
                "class": str(class_name)
            })

            color = (0, 255, 0)
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)

            label = f"{class_name}: {confidence:.2f}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(annotated_frame, (x1, y1 - label_size[1] - 10),
                        (x1 + label_size[0], y1), color, -1)
            cv2.putText(annotated_frame, label, (x1, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        return annotated_frame, detections

    def detect_image(self, image_path: str) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        frame = cv2.imread(image_path)
        if frame is None:
            raise ValueError(f"Cannot read image: {image_path}")
        return self.detect_frame(frame)

    def process_images(self, image_paths: List[str]):
        total = len(image_paths)

        for idx, image_path in enumerate(image_paths):
            try:
                annotated_frame, detections = self.detect_image(image_path)
                yield image_path, annotated_frame, detections, idx + 1, total

            except Exception as e:
                print(f"Error processing {image_path}: {e}")
                continue

    def get_model_info(self) -> Dict[str, Any]:
        return {
            "model_id": self.model_id,
            "model_name": self.model_name,
            "confidence_threshold": self.confidence_threshold,
            "classes": ["pizza"],
            "num_classes": 1
        }
