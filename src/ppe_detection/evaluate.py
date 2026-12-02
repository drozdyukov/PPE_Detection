"""Evaluate a local PPE checkpoint and benchmark image inference."""

import argparse
import json
import logging
import math
import random
from pathlib import Path
from statistics import median
from time import perf_counter

import yaml
from PIL import Image, ImageOps
from ultralytics import YOLO

from ppe_detection.config import CLASSES
from ppe_detection.runtime import checked_device, default_device, runtime_info, sha256, synchronize


def benchmark(model: YOLO, images: list[Path], args: argparse.Namespace, device: str) -> dict:
    images = random.Random(42).sample(images, min(len(images), args.latency_images))
    params = {"device": device, "imgsz": args.imgsz, "verbose": False, "conf": 0.25}
    times = []
    for index, path in enumerate([images[0]] * 3 + images):
        with Image.open(path) as image:
            frame = ImageOps.exif_transpose(image).convert("RGB")
        synchronize(args.device)
        started = perf_counter()
        model.predict(frame, **params)
        synchronize(args.device)
        if index >= 3:
            times.append((perf_counter() - started) * 1000)
    return {
        "sample_images": [str(path) for path in images],
        "batch": 1,
        "warmup_count": 3,
        "confidence": params["conf"],
        "median_ms": median(times),
        "p95_ms": sorted(times)[math.ceil(len(times) * 0.95) - 1],
        "scope": "In-memory RGB image, includes preprocessing, model and postprocessing",
    }


def evaluate(args: argparse.Namespace) -> None:
    device = checked_device(args.device)
    data = args.data.resolve()
    weights = args.weights.resolve()
    output = args.output.resolve()
    manifest = data.with_name("manifest.jsonl")
    if min(args.batch, args.imgsz, args.latency_images) < 1:
        raise ValueError("Batch, image size and latency sample count must be positive")
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    if not weights.is_file() or not data.is_file() or not manifest.is_file():
        raise ValueError("Evaluation requires a local checkpoint, prepared data.yaml and manifest")
    config = yaml.safe_load(data.read_text(encoding="utf-8"))
    images = sorted((data.parent / config[args.split]).iterdir())
    if not images:
        raise ValueError(f"No images in split {args.split}")
    model = YOLO(weights, task="detect")
    if tuple(model.names.values()) != CLASSES:
        raise ValueError("Checkpoint does not contain the expected PPE classes in order")
    output.parent.mkdir(parents=True, exist_ok=True)
    stats = model.val(
        data=str(data),
        split=args.split,
        device=device,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=0,
        plots=False,
        project=str(output.parent),
        name=output.stem + "-ultralytics",
    )
    box = stats.box
    per_class = {}
    for index, class_id in enumerate(box.ap_class_index):
        precision, recall, map50, map5095 = box.class_result(index)
        per_class[CLASSES[int(class_id)]] = {
            "precision": float(precision),
            "recall": float(recall),
            "ap50": float(map50),
            "ap50_95": float(map5095),
        }
    if set(per_class) != set(CLASSES):
        raise ValueError("Evaluation did not produce metrics for all six classes")
    report = {
        "runtime": runtime_info(args.device),
        "data": str(data),
        "data_yaml_sha256": sha256(data),
        "manifest_sha256": sha256(manifest),
        "checkpoint": str(weights),
        "checkpoint_sha256": sha256(weights),
        "split": args.split,
        "images": len(images),
        "image_size": args.imgsz,
        "batch": args.batch,
        "overall": {
            "precision": float(box.mp),
            "recall": float(box.mr),
            "map50": float(box.map50),
            "map50_95": float(box.map),
        },
        "classes": per_class,
        "latency": benchmark(model, images, args, device),
    }
    with output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    logging.info("Evaluation report: %s", output)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("artifacts/datasets/ppe-v1/data.yaml"))
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--latency-images", type=int, default=50)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        evaluate(parser.parse_args())
    except (OSError, RuntimeError, ValueError, yaml.YAMLError) as error:
        logging.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
