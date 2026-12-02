import json
from pathlib import Path

import pytest

from ppe_detection.annotations import (
    AnnotationStore,
    Box,
    RevisionConflict,
    RevisionInput,
    export_confirmed,
)


def test_draft_does_not_replace_confirmation_or_change_existing_export(workspace, photo, tmp_path):
    store = AnnotationStore(Path(workspace.settings["store"]))
    sample = store.add_image("sample.png", photo)
    assert store.add_image("duplicate.png", photo)["id"] == sample["id"]
    assert len(store.list_samples()) == 1

    def save(revision, *, confirmed, boxes):
        return store.save(
            sample["id"],
            RevisionInput(expected_revision=revision, confirmed=confirmed, boxes=boxes),
        )

    assert export_confirmed(store, tmp_path / "draft") == 0
    confirmed = save(
        sample["revision"],
        confirmed=True,
        boxes=[Box(class_id=3, left=0.25, top=0.25, right=0.75, bottom=0.75)],
    )
    with pytest.raises(RevisionConflict):
        save(sample["revision"], confirmed=True, boxes=[])
    draft = save(confirmed["revision"], confirmed=False, boxes=[])
    first = tmp_path / "first"
    assert export_confirmed(store, first) == 1
    record = json.loads((first / "manifest.jsonl").read_text(encoding="utf-8"))
    label = first / record["label"]
    assert record["revision"] == confirmed["revision"]
    assert label.read_text().split() == [
        "3",
        "0.5000000000",
        "0.5000000000",
        "0.5000000000",
        "0.5000000000",
    ]

    empty = save(draft["revision"], confirmed=True, boxes=[])
    second = tmp_path / "second"
    assert export_confirmed(store, second) == 1
    second_record = json.loads((second / "manifest.jsonl").read_text(encoding="utf-8"))
    assert second_record["revision"] == empty["revision"]
    assert (second / second_record["label"]).read_bytes() == b""
    assert label.read_text().startswith("3 ")
