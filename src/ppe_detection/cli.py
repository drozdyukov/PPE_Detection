"""Command line entry point for dataset preparation."""

import argparse
import logging
from pathlib import Path

import yaml

from ppe_detection.dataset import prepare


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate and prepare the PPE dataset for YOLO")
    parser.add_argument("--source", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("artifacts/datasets/ppe-v1"))
    parser.add_argument("--near-distance", type=int, choices=range(5), default=4, metavar="0..4")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    output = args.output.resolve()
    try:
        logging.info("Checking the source images and annotations")
        report = prepare(args.source.resolve(), output, args.near_distance)
    except (OSError, ValueError, yaml.YAMLError) as error:
        logging.error("%s", error)
        return 1
    logging.info("Dataset saved to %s", output)
    for split, counts in report["splits"].items():
        logging.info("%s: %d images", split, counts["images"])
    logging.info("Full validation report: %s", output / "report.json")
    return 0
