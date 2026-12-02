"""Validate the source export and build a reproducible YOLO dataset."""

import hashlib
import json
import math
import re
import shutil
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import yaml
from PIL import Image, ImageOps

from ppe_detection.config import CLASSES, SOURCE_SPLITS, validate_source

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
SPLIT_PRIORITY = {split: priority for priority, split in enumerate(SOURCE_SPLITS)}
# YOLO exports round centers and sizes to six decimal places.
EDGE_TOLERANCE = 1e-6
VIDEO_FRAME = re.compile(r"^(?P<video>.+_(?:mp4|mov|avi))-\d+_(?:jpe?g|png)\.rf\.", re.I)
Label = tuple[int, float, float, float, float]


@dataclass(frozen=True)
class Sample:
    image: Path
    label: Path
    split: str
    sha256: str
    perceptual_hash: int
    labels: tuple[Label, ...]


def read_labels(path: Path) -> tuple[Label, ...]:
    labels = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            fields = line.split()
            if len(fields) != 5:
                raise ValueError(f"expected 5 YOLO detection fields, found {len(fields)}")
            class_id, x, y, width, height = fields
            class_id = int(class_id)
            x, y, width, height = map(float, (x, y, width, height))
            if class_id not in range(len(CLASSES)):
                raise ValueError("unknown class ID")
            if not all(math.isfinite(value) and 0 <= value <= 1 for value in (x, y, width, height)):
                raise ValueError("coordinates must be finite and normalized")
            if min(width, height) <= 0:
                raise ValueError("box area must be positive")
            if any(
                center - size / 2 < -EDGE_TOLERANCE or center + size / 2 > 1 + EDGE_TOLERANCE
                for center, size in ((x, width), (y, height))
            ):
                raise ValueError("box crosses image boundary")
        except ValueError as error:
            raise ValueError(f"line {line_number}: {error}") from error
        labels.append((class_id, x, y, width, height))
    return tuple(sorted(labels))


def image_hash(path: Path) -> int:
    with Image.open(path) as image:
        pixels = (
            ImageOps.exif_transpose(image).convert("L").resize((9, 9), Image.Resampling.LANCZOS)
        )
    grid = list(pixels.get_flattened_data())
    result = 0
    for row in range(8):
        for col in range(8):
            pos = row * 9 + col
            result = (result << 1) | (grid[pos] > grid[pos + 1])
            result = (result << 1) | (grid[pos] > grid[pos + 9])
    return result


def scan(source: Path) -> tuple[list[Sample], list[dict]]:
    samples, issues = [], []
    for split, folder in SOURCE_SPLITS.items():
        images = sorted(
            path
            for path in (source / folder / "images").iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        labels = {path.stem: path for path in (source / folder / "labels").glob("*.txt")}
        stems = Counter(path.stem for path in images)
        for stem in sorted(labels.keys() - stems.keys()):
            issues.append(
                {"path": labels[stem].relative_to(source).as_posix(), "reason": "missing image"}
            )
        for image in images:
            try:
                if stems[image.stem] != 1:
                    raise ValueError("multiple images share one label stem")
                label = labels.get(image.stem)
                if label is None:
                    raise ValueError("missing label")
                annotations = read_labels(label)
                with image.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                samples.append(Sample(image, label, split, digest, image_hash(image), annotations))
            except (OSError, ValueError, Image.DecompressionBombError) as error:
                issues.append({"path": image.relative_to(source).as_posix(), "reason": str(error)})
    return samples, issues


def group_related_samples(samples: list[Sample], distance: int) -> list[list[Sample]]:
    parents = list(range(len(samples)))

    def root(index: int) -> int:
        while index != parents[index]:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    # A match within d bits shares at least one of d+1 disjoint bands.
    bands = defaultdict(list)
    videos = {}
    for index, sample in enumerate(samples):
        video = video_source(sample.image)
        if video:
            first = videos.setdefault(video, index)
            parents[root(index)] = root(first)
        value = sample.perceptual_hash
        candidates = set()
        for band in range(distance + 1):
            start = band * 128 // (distance + 1)
            end = (band + 1) * 128 // (distance + 1)
            key = band, (value >> start) & ((1 << (end - start)) - 1)
            candidates.update(bands[key])
            bands[key].append(index)
        for other in candidates:
            if (value ^ samples[other].perceptual_hash).bit_count() <= distance:
                parents[root(index)] = root(other)
    groups = defaultdict(list)
    for index, sample in enumerate(samples):
        groups[root(index)].append(sample)
    return list(groups.values())


def video_source(path: Path) -> str | None:
    match = VIDEO_FRAME.match(path.name)
    return match["video"].casefold() if match else None


def prepare(source: Path, output: Path, distance: int) -> dict:
    validate_source(source)
    if output.exists():
        raise ValueError(f"Output already exists: {output}. Choose a new directory.")
    samples, issues = scan(source)
    exact = defaultdict(list)
    for sample in samples:
        exact[sample.sha256].append(sample)

    groups = group_related_samples(samples, distance)
    records, conflicts = [], []
    duplicates = 0
    for group in groups:
        split = max((sample.split for sample in group), key=SPLIT_PRIORITY.__getitem__)
        group_id = min(sample.sha256 for sample in group)
        for digest in sorted({sample.sha256 for sample in group}):
            copies = exact[digest]
            if len({sample.labels for sample in copies}) > 1:
                conflicts.append(
                    {
                        "sha256": digest,
                        "paths": [sample.image.relative_to(source).as_posix() for sample in copies],
                    }
                )
                continue
            sample = max(copies, key=lambda item: SPLIT_PRIORITY[item.split])
            records.append((sample, split, group_id))
            duplicates += len(copies) - 1
        # Identical bytes always have the same perceptual hash and therefore share a group.

    counts = {}
    for split in SOURCE_SPLITS:
        selected = [sample for sample, target, _ in records if target == split]
        objects = Counter(item[0] for sample in selected for item in sample.labels)
        if not selected or len(objects) != len(CLASSES):
            raise ValueError(f"Clean split {split} does not contain all six classes")
        counts[split] = {
            "images": len(selected),
            "objects_by_class": {name: objects[index] for index, name in enumerate(CLASSES)},
            "empty_labels": sum(not sample.labels for sample in selected),
        }
    report = {
        "source_valid_images": len(samples),
        "invalid_source_files": issues,
        "exact_duplicates_removed": duplicates,
        "conflicting_exact_groups": conflicts,
        "near_duplicate_max_hamming_distance": distance,
        "related_groups_with_distinct_images": sum(
            len({s.sha256 for s in group}) > 1 for group in groups
        ),
        "identified_video_sources": len(
            {video for s in samples if (video := video_source(s.image))}
        ),
        "cross_split_groups": sum(len({s.split for s in group}) > 1 for group in groups),
        "images_reassigned": sum(sample.split != split for sample, split, _ in records),
        "splits": counts,
    }
    write_dataset(source, output, records, report)
    return report


def write_dataset(source: Path, output: Path, records: list, report: dict) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=output.parent) as temp:
        staging = Path(temp) / "dataset"
        for split in SOURCE_SPLITS:
            (staging / "images" / split).mkdir(parents=True)
            (staging / "labels" / split).mkdir(parents=True)
        with (staging / "manifest.jsonl").open("w", encoding="utf-8") as manifest:
            for sample, split, group_id in sorted(records, key=lambda row: (row[1], row[0].sha256)):
                image = Path("images", split, sample.sha256 + sample.image.suffix.lower())
                label = Path("labels", split, sample.sha256 + ".txt")
                shutil.copyfile(sample.image, staging / image)
                shutil.copyfile(sample.label, staging / label)
                record = {
                    "source_image": sample.image.relative_to(source).as_posix(),
                    "source_label": sample.label.relative_to(source).as_posix(),
                    "source_split": sample.split,
                    "image": image.as_posix(),
                    "label": label.as_posix(),
                    "split": split,
                    "sha256": sample.sha256,
                    "label_sha256": hashlib.sha256(sample.label.read_bytes()).hexdigest(),
                    "related_group": group_id,
                    "video_source": video_source(sample.image),
                }
                manifest.write(json.dumps(record, sort_keys=True) + "\n")
        config = {split: f"images/{split}" for split in SOURCE_SPLITS}
        config.update({"nc": len(CLASSES), "names": list(CLASSES)})
        (staging / "data.yaml").write_text(
            yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
        )
        (staging / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        staging.rename(output)
