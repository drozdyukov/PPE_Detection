"""Dataset classes and preparation settings."""

from pathlib import Path

import yaml

CLASSES = ("Gloves", "Vest", "goggles", "helmet", "mask", "safety_shoe")
SOURCE_SPLITS = {"train": "train", "val": "valid", "test": "test"}


def validate_source(source: Path) -> None:
    config = yaml.safe_load((source / "data.yaml").read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("nc") != len(CLASSES):
        raise ValueError("Source data.yaml must declare six classes")
    if config.get("names") != list(CLASSES):
        raise ValueError("Source data.yaml class order must match the PPE class order")
    for folder in SOURCE_SPLITS.values():
        for kind in ("images", "labels"):
            if not (source / folder / kind).is_dir():
                raise ValueError(f"Missing source directory: {source / folder / kind}")
