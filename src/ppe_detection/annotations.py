"""Local annotation storage and reproducible export of confirmed revisions."""

import argparse
import hashlib
import io
import json
import logging
import sqlite3
import tempfile
from contextlib import closing, contextmanager
from pathlib import Path

from PIL import Image
from pydantic import BaseModel, Field, model_validator

from ppe_detection.config import CLASSES
from ppe_detection.images import decode_image

DEFAULT_STORE = Path("artifacts/annotations.sqlite3")

SCHEMA = """
CREATE TABLE IF NOT EXISTS samples (
    id TEXT PRIMARY KEY,
    source_sha256 TEXT NOT NULL,
    name TEXT NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    png BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS revisions (
    id INTEGER PRIMARY KEY,
    sample_id TEXT NOT NULL REFERENCES samples(id),
    confirmed INTEGER NOT NULL CHECK(confirmed IN (0, 1)),
    boxes TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
CREATE INDEX IF NOT EXISTS revisions_by_sample ON revisions(sample_id, id);
"""


class Box(BaseModel):
    class_id: int = Field(strict=True, ge=0, lt=len(CLASSES))
    left: float = Field(ge=0, le=1, allow_inf_nan=False)
    top: float = Field(ge=0, le=1, allow_inf_nan=False)
    right: float = Field(ge=0, le=1, allow_inf_nan=False)
    bottom: float = Field(ge=0, le=1, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_area(self):
        if self.right <= self.left or self.bottom <= self.top:
            raise ValueError("Рамка должна иметь положительную площадь.")
        return self


class RevisionInput(BaseModel):
    expected_revision: int = Field(strict=True, ge=1)
    confirmed: bool = Field(strict=True)
    boxes: list[Box] = Field(max_length=500)


class RevisionConflict(Exception):
    """The editor's current revision has already been superseded."""


def image_identity(image: Image.Image) -> str:
    digest = hashlib.sha256(f"{image.width}x{image.height}:".encode())
    digest.update(image.tobytes())
    return digest.hexdigest()


class AnnotationStore:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(SCHEMA)

    @contextmanager
    def connection(self):
        with closing(sqlite3.connect(self.path, timeout=10)) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys=ON")
            with conn:
                yield conn

    def add_image(self, name: str, payload: bytes) -> dict:
        image = decode_image(payload)
        sample_id = image_identity(image)
        png = io.BytesIO()
        image.save(png, format="PNG", compress_level=1)
        with self.connection() as conn:
            cursor = conn.execute(
                "INSERT OR IGNORE INTO samples VALUES (?, ?, ?, ?, ?, ?)",
                (
                    sample_id,
                    hashlib.sha256(payload).hexdigest(),
                    name,
                    image.width,
                    image.height,
                    png.getvalue(),
                ),
            )
            if cursor.rowcount:
                conn.execute(
                    "INSERT INTO revisions(sample_id, confirmed, boxes) VALUES (?, 0, '[]')",
                    (sample_id,),
                )
            return self._get(conn, sample_id)

    def list_samples(self) -> list[dict]:
        with self.connection() as conn:
            return [
                dict(row)
                for row in conn.execute(
                    """SELECT s.id, s.name, r.id AS revision, r.confirmed, r.created_at
                       FROM samples s JOIN revisions r
                         ON r.id = (SELECT max(id) FROM revisions WHERE sample_id = s.id)
                       ORDER BY r.id DESC"""
                )
            ]

    def _get(self, conn: sqlite3.Connection, sample_id: str) -> dict:
        row = conn.execute(
            """SELECT s.id, s.name, s.width, s.height, r.id AS revision, r.confirmed,
                      r.boxes, (SELECT max(id) FROM revisions
                                WHERE sample_id = s.id AND confirmed = 1) AS confirmed_revision
               FROM samples s JOIN revisions r ON r.sample_id = s.id
               WHERE s.id = ? ORDER BY r.id DESC LIMIT 1""",
            (sample_id,),
        ).fetchone()
        if row is None:
            raise KeyError(sample_id)
        return {**dict(row), "boxes": json.loads(row["boxes"])}

    def confirmed_metadata(self) -> list[dict]:
        with self.connection() as conn:
            return [
                dict(row)
                for row in conn.execute(
                    """SELECT s.id AS sample_id, s.source_sha256, max(r.id) AS revision
                   FROM samples s JOIN revisions r ON r.sample_id = s.id
                   WHERE r.confirmed = 1 GROUP BY s.id ORDER BY s.id"""
                )
            ]

    def get(self, sample_id: str) -> dict:
        with self.connection() as conn:
            return self._get(conn, sample_id)

    def png(self, sample_id: str) -> bytes:
        with self.connection() as conn:
            row = conn.execute("SELECT png FROM samples WHERE id = ?", (sample_id,)).fetchone()
        if row is None:
            raise KeyError(sample_id)
        return row["png"]

    def save(self, sample_id: str, update: RevisionInput) -> dict:
        with self.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            current = self._get(conn, sample_id)
            if current["revision"] != update.expected_revision:
                raise RevisionConflict
            boxes = [box.model_dump() for box in update.boxes]
            if any(
                (box.right - box.left) * current["width"] < 1
                or (box.bottom - box.top) * current["height"] < 1
                for box in update.boxes
            ):
                raise ValueError("Ширина и высота рамки должны быть не менее одного пикселя.")
            conn.execute(
                "INSERT INTO revisions(sample_id, confirmed, boxes) VALUES (?, ?, ?)",
                (sample_id, update.confirmed, json.dumps(boxes)),
            )
            return self._get(conn, sample_id)


def yolo_labels(boxes: list[dict]) -> str:
    lines = []
    for raw in boxes:
        box = Box.model_validate(raw)
        width = box.right - box.left
        height = box.bottom - box.top
        x = (box.left + box.right) / 2
        y = (box.top + box.bottom) / 2
        lines.append(f"{box.class_id} {x:.10f} {y:.10f} {width:.10f} {height:.10f}\n")
    return "".join(lines)


def export_confirmed(store: AnnotationStore, output: Path) -> int:
    if output.exists():
        raise FileExistsError(f"Каталог уже существует: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".labels-", dir=output.parent) as directory:
        staging = Path(directory) / "snapshot"
        (staging / "images").mkdir(parents=True)
        (staging / "labels").mkdir()
        count = 0
        with (
            store.connection() as conn,
            (staging / "manifest.jsonl").open("w", encoding="utf-8") as manifest,
        ):
            rows = conn.execute(
                """SELECT s.*, r.id AS revision, r.boxes, r.created_at
                   FROM samples s JOIN revisions r
                     ON r.id = (SELECT max(id) FROM revisions
                                WHERE sample_id = s.id AND confirmed = 1)
                   ORDER BY s.id"""
            )
            for row in rows:
                image_path = f"images/{row['id']}.png"
                label_path = f"labels/{row['id']}.txt"
                labels = yolo_labels(json.loads(row["boxes"])).encode()
                (staging / image_path).write_bytes(row["png"])
                (staging / label_path).write_bytes(labels)
                record = {
                    "sample_id": row["id"],
                    "revision": row["revision"],
                    "confirmed_at": row["created_at"],
                    "source_name": row["name"],
                    "source_sha256": row["source_sha256"],
                    "image": image_path,
                    "label": label_path,
                    "sha256": hashlib.sha256(row["png"]).hexdigest(),
                    "label_sha256": hashlib.sha256(labels).hexdigest(),
                }
                manifest.write(json.dumps(record, sort_keys=True) + "\n")
                count += 1
        (staging / "classes.json").write_text(json.dumps(CLASSES, indent=2) + "\n")
        staging.rename(output)
    return count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, default=DEFAULT_STORE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.store.is_file():
        parser.error(f"База разметки не найдена: {args.store}")
    try:
        count = export_confirmed(AnnotationStore(args.store), args.output.resolve())
    except (OSError, sqlite3.Error) as error:
        logging.error("%s", error)
        return 1
    print(f"Экспортировано примеров: {count}")
    return 0
