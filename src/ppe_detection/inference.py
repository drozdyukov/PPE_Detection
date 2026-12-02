"""Shared inference for the browser and the command line."""

import argparse
import json
import logging
import math
import sys
from contextlib import redirect_stdout
from pathlib import Path
from threading import Lock

from PIL import Image

from ppe_detection.config import CLASSES
from ppe_detection.images import MAX_BYTES, decode_image
from ppe_detection.runtime import checked_device, default_device


class DetectorBusy(RuntimeError):
    """The model is already handling a request."""


def validate_confidence(confidence: float) -> None:
    if not math.isfinite(confidence) or not 0.05 <= confidence <= 0.95:
        raise ValueError("Порог уверенности должен быть от 5 до 95 %.")


class Detector:
    def __init__(self, weights: Path, device: str, imgsz: int) -> None:
        if not weights.is_file() or weights.suffix.lower() != ".pt":
            raise ValueError("Укажите локальный файл весов .pt.")
        if imgsz < 32 or imgsz % 32:
            raise ValueError("Размер входа должен быть положительным и кратным 32.")
        self.device = checked_device(device)
        self.imgsz = imgsz
        self.lock = Lock()
        from ultralytics import YOLO

        self.model = YOLO(weights, task="detect")
        if tuple(self.model.names.values()) != CLASSES:
            raise ValueError("Веса должны содержать шесть классов PPE в ожидаемом порядке.")

    def predict(self, image: Image.Image, confidence: float) -> dict:
        validate_confidence(confidence)
        if not self.lock.acquire(blocking=False):
            raise DetectorBusy("Модель обрабатывает другой кадр. Повторите попытку.")
        try:
            result = self.model.predict(
                image, device=self.device, imgsz=self.imgsz, conf=confidence, verbose=False
            )[0]
            boxes = result.boxes.cpu()
            detections = [
                {
                    "class_id": int(class_id),
                    "class_name": CLASSES[int(class_id)],
                    "confidence": score,
                    "box": coords,
                }
                for class_id, score, coords in zip(
                    boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist(), strict=True
                )
            ]
        finally:
            self.lock.release()
        return {"width": image.width, "height": image.height, "detections": detections}


def model_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--imgsz", type=int, default=320)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    model_arguments(parser)
    parser.add_argument("image", type=Path)
    parser.add_argument("--confidence", type=float, default=0.25)
    args = parser.parse_args()
    if args.weights is None:
        parser.error("--weights is required")
    try:
        with args.image.open("rb") as file:
            image = decode_image(file.read(MAX_BYTES + 1))
        validate_confidence(args.confidence)
        with redirect_stdout(sys.stderr):
            detector = Detector(args.weights, args.device, args.imgsz)
            result = detector.predict(image, args.confidence)
        print(json.dumps(result, ensure_ascii=False))
    except (OSError, RuntimeError, ValueError) as error:
        logging.error("%s", error)
        return 1
    return 0
