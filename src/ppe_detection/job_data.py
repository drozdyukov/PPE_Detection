"""Freeze editor annotations and add unique examples to the training split."""

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import yaml
from PIL import Image, ImageOps

from ppe_detection.annotations import AnnotationStore, export_confirmed, image_identity


def eligible_annotations(
    data: Path, extra: list[dict], check_cancelled: Callable[[], None] | None = None
) -> tuple[list[dict], list[str]]:
    if not extra:
        return [], []
    original = [
        json.loads(line)
        for line in data.with_name("manifest.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    original_hashes = {row["sha256"] for row in original}
    pending = {row["sample_id"] for row in extra if row["source_sha256"] not in original_hashes}
    for row in original:
        if not pending:
            break
        if check_cancelled:
            check_cancelled()
        with Image.open(data.parent / row["image"]) as image:
            identity = image_identity(ImageOps.exif_transpose(image).convert("RGB"))
        pending.discard(identity)
    used = [row for row in extra if row["sample_id"] in pending]
    skipped = [row["sample_id"] for row in extra if row["sample_id"] not in pending]
    return used, skipped


def prepare_job_data(
    data: Path, store: Path, folder: Path, check_cancelled: Callable[[], None]
) -> Path:
    config = yaml.safe_load(data.read_text(encoding="utf-8"))
    original = [
        json.loads(line)
        for line in data.with_name("manifest.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    snapshot = folder / "annotations"
    export_confirmed(AnnotationStore(store), snapshot)
    extra = [
        json.loads(line)
        for line in (snapshot / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    used, skipped = eligible_annotations(data, extra, check_cancelled)
    (folder / "data-selection.json").write_text(
        json.dumps({"confirmed": len(extra), "added": len(used), "duplicates": skipped}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    if not used:
        return data

    base_bytes = data.with_name("manifest.jsonl").read_bytes()
    with (folder / "manifest.jsonl").open("w", encoding="utf-8") as file:
        file.write(
            json.dumps({"base_manifest_sha256": hashlib.sha256(base_bytes).hexdigest()}) + "\n"
        )
        for record in used:
            file.write(json.dumps(record, sort_keys=True) + "\n")
    for split in ("val", "test"):
        config[split] = str((data.parent / config[split]).resolve())
    listing = folder / "train.txt"
    paths = [(data.parent / row["image"]).resolve() for row in original if row["split"] == "train"]
    paths.extend(snapshot / row["image"] for row in used)
    listing.write_text("".join(f"{path}\n" for path in paths), encoding="utf-8")
    config["train"] = str(listing)
    result = folder / "data.yaml"
    result.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return result
