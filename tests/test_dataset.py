import hashlib
import json
import random

import pytest
import yaml
from PIL import Image

from ppe_detection.config import CLASSES, SOURCE_SPLITS
from ppe_detection.dataset import prepare, read_labels

LABELS = "".join(f"{class_id} 0.5 0.5 0.25 0.25\n" for class_id in range(len(CLASSES)))


@pytest.mark.parametrize(
    ("annotation", "reason"),
    [
        ("6 0.5 0.5 0.25 0.25", "unknown class"),
        ("0 nan 0.5 0.25 0.25", "finite and normalized"),
        ("0 0.5 0.5 0 0.25", "positive"),
        ("0 0.1 0.5 0.5 0.25", "image boundary"),
        ("0 0.1 0.5 0.5 0.25 0.9", "expected 5"),
    ],
)
def test_invalid_annotations_report_line(tmp_path, annotation, reason):
    path = tmp_path / "labels.txt"
    path.write_text(f"\n{annotation}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=f"line 2: .*{reason}"):
        read_labels(path)


def test_prepare_prevents_duplicates_and_video_leakage(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "data.yaml").write_text(
        yaml.safe_dump({"nc": len(CLASSES), "names": list(CLASSES)}), encoding="utf-8"
    )
    for folder in SOURCE_SPLITS.values():
        for kind in ("images", "labels"):
            (source / folder / kind).mkdir(parents=True)

    def sample(split, name, seed, labels=LABELS):
        folder = source / SOURCE_SPLITS[split]
        image = Image.frombytes("L", (32, 32), random.Random(seed).randbytes(1024))
        image.save(folder / "images" / f"{name}.png")
        (folder / "labels" / f"{name}.txt").write_text(labels, encoding="utf-8")

    for index, split in enumerate(SOURCE_SPLITS):
        sample(split, "base", index)
    sample("train", "copy", 10)
    sample("test", "copy", 10)
    sample("train", "clip_mp4-0001_png.rf.first", 20)
    sample("val", "clip_mp4-0002_png.rf.second", 21)
    sample("train", "conflict", 30)
    sample("test", "conflict", 30, "")
    sample("val", "bad", 40, "9 0.5 0.5 0.5 0.5\n")

    output = tmp_path / "prepared"
    report = prepare(source, output, distance=0)
    rows = [
        json.loads(line)
        for line in (output / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert report["exact_duplicates_removed"] == 1
    assert len(report["conflicting_exact_groups"]) == 1
    assert len(report["invalid_source_files"]) == 1
    assert len({row["sha256"] for row in rows}) == len(rows) == 6
    assert [row["split"] for row in rows if "/copy.png" in row["source_image"]] == ["test"]
    assert [row["split"] for row in rows if row["video_source"]] == ["val", "val"]
    assert all(
        "conflict.png" not in row["source_image"] and "bad.png" not in row["source_image"]
        for row in rows
    )
    for row in rows:
        digest = hashlib.sha256((output / row["image"]).read_bytes()).hexdigest()
        assert digest == row["sha256"]
