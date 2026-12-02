"""Persistent local schedule for the shared PPE training pipeline."""

import argparse
import hashlib
import json
import logging
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Thread
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, Field, field_validator

from ppe_detection.annotations import DEFAULT_STORE, AnnotationStore
from ppe_detection.job_data import eligible_annotations
from ppe_detection.jobs import (
    DEFAULT_DATA,
    DEFAULT_GATE,
    DEFAULT_ROOT,
    DEFAULT_WEIGHTS,
    LIVE,
    JobBusy,
    JobOptions,
    Workspace,
    now,
    read_json,
    write_json,
)
from ppe_detection.runtime import default_device, sha256

POLL_SECONDS = 10
RETRY_SECONDS = 60


class Schedule(BaseModel):
    weekday: int = Field(default=6, strict=True, ge=0, le=6)
    hour: int = Field(default=3, strict=True, ge=0, le=23)
    minute: int = Field(default=0, strict=True, ge=0, le=59)
    timezone: str = "Asia/Yekaterinburg"
    minimum: int = Field(default=100, strict=True, ge=1, le=100_000)

    @field_validator("timezone")
    @classmethod
    def validate_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ValueError, ZoneInfoNotFoundError) as error:
            raise ValueError("Укажите часовой пояс IANA.") from error
        return value


def next_slot(schedule: Schedule, after: datetime) -> datetime:
    local = after.astimezone(ZoneInfo(schedule.timezone))
    date = local.date() + timedelta(days=(schedule.weekday - local.weekday()) % 7)
    slot = datetime(
        date.year, date.month, date.day, schedule.hour, schedule.minute, tzinfo=local.tzinfo
    )
    if slot.astimezone(UTC) <= after:
        slot += timedelta(days=7)
    return slot.astimezone(UTC)


def read_schedule(root: Path) -> Schedule:
    return Schedule.model_validate(read_json(root / "schedule.json") or {})


def status(workspace: Workspace) -> dict:
    state = read_json(workspace.root / "scheduler.json") or {}
    try:
        with workspace.mutex("scheduler"):
            online = False
    except JobBusy:
        online = True
    return {
        "schedule": read_schedule(workspace.root).model_dump(),
        "online": online,
        "state": state,
    }


def append_event(workspace: Workspace, state: dict, event: str, message: str, **fields) -> None:
    row = {"at": now(), "event": event, "message": message, **fields}
    state["last"] = row
    state["history"] = [row, *state.get("history", [])][:25]
    logging.info("%s: %s", event, message)
    write_json(workspace.root / "scheduler.json", state)


def tick(workspace: Workspace, moment: datetime) -> None:
    schedule = read_schedule(workspace.root)
    path = workspace.root / "scheduler.json"
    state = read_json(path) or {}
    state["heartbeat"] = moment.isoformat()
    if state.get("schedule") != schedule.model_dump():
        state.update(
            schedule=schedule.model_dump(), next_due=next_slot(schedule, moment).isoformat()
        )
        state.pop("retry_at", None)
    if pending := state.get("running"):
        job = read_json(workspace.root / pending["id"] / "state.json")
        current = workspace.status(details=False)
        if job and job["phase"] in LIVE and current and current["id"] == pending["id"]:
            job = current
        if not job or job["phase"] not in LIVE:
            phase = job["phase"] if job else "failed"
            if phase in {"promoted", "rejected"}:
                state["consumed"] = sorted(set(state.get("consumed", [])) | set(pending["ids"]))
            state.pop("running")
            append_event(
                workspace,
                state,
                phase,
                job["message"] if job else "Запуск не найден.",
                job_id=pending["id"],
            )
    retry = state.get("retry_at")
    due = datetime.fromisoformat(state["next_due"])
    if moment < due or (retry and moment < datetime.fromisoformat(retry)):
        write_json(path, state)
        return
    if state.get("running"):
        write_json(path, state)
        return

    def finish(event: str, message: str, **fields) -> None:
        state["next_due"] = next_slot(schedule, moment).isoformat()
        state.pop("retry_at", None)
        append_event(workspace, state, event, message, **fields)

    def deferred() -> None:
        first_notice = not state.get("retry_at")
        state["retry_at"] = (moment + timedelta(seconds=RETRY_SECONDS)).isoformat()
        if first_notice:
            append_event(workspace, state, "busy", "Устройство занято. Проверка отложена.")
        else:
            write_json(path, state)

    try:
        try:
            with workspace.lock():
                pass
        except JobBusy:
            deferred()
            return
        store = AnnotationStore(Path(workspace.settings["store"]))
        confirmed = store.confirmed_metadata()
        consumed = set(state.get("consumed", []))
        new = [row for row in confirmed if row["sample_id"] not in consumed]
        if len(new) < schedule.minimum:
            finish("insufficient", f"Новых подтверждённых фото: {len(new)} из {schedule.minimum}.")
            return
        data = Path(workspace.settings["data"])
        eligible, _ = eligible_annotations(data, new)
        if len(eligible) < schedule.minimum:
            finish("insufficient", f"Новых уникальных фото: {len(eligible)} из {schedule.minimum}.")
            return
        input_version = {
            "annotations": [(row["sample_id"], row["revision"]) for row in confirmed],
            "data": sha256(data.with_name("manifest.jsonl")),
            "gate": sha256(Path(workspace.settings["gate"])),
            "initial": sha256(Path(workspace.settings["initial"])),
            "device": workspace.settings["device"],
        }
        fingerprint = hashlib.sha256(json.dumps(input_version, sort_keys=True).encode()).hexdigest()
        if fingerprint == state.get("last_attempt"):
            finish("unchanged", "Этот набор и настройки уже использованы в предыдущем запуске.")
            return
        try:
            job_id, worker = workspace.start(JobOptions())
            Thread(target=worker.wait, daemon=True).start()
        except JobBusy:
            deferred()
            return
        state["last_attempt"] = fingerprint
        state["running"] = {"id": job_id, "ids": [row["sample_id"] for row in eligible]}
        finish("started", f"Запуск поставлен: {len(eligible)} новых фото.", job_id=job_id)
    except Exception as error:
        logging.exception("Scheduled check failed")
        finish("failed", str(error))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("run", "once", "install", "start", "stop", "remove", "status")
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--gate", type=Path, default=DEFAULT_GATE)
    parser.add_argument("--initial", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--store", type=Path, default=DEFAULT_STORE)
    parser.add_argument("--device", default=default_device())
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    workspace = Workspace(args.root, args.data, args.gate, args.initial, args.store, args.device)
    if args.action == "status":
        print(json.dumps(status(workspace), indent=2, ensure_ascii=False))
        return 0
    if args.action not in {"run", "once"}:
        from ppe_detection.service import manage

        try:
            manage(args.action, workspace)
        except (RuntimeError, OSError) as error:
            logging.error("%s", error)
            return 1
        return 0
    if args.action == "run":
        from logging.handlers import RotatingFileHandler

        logfile = RotatingFileHandler(
            workspace.root / "scheduler.log", maxBytes=1_000_000, backupCount=2, encoding="utf-8"
        )
        logfile.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logging.getLogger().addHandler(logfile)
    try:
        with workspace.mutex("scheduler"):
            while True:
                tick(workspace, datetime.now(UTC))
                if args.action == "once":
                    return 0
                time.sleep(POLL_SECONDS)
    except JobBusy:
        logging.error("Планировщик для этого каталога уже запущен.")
        return 1
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
