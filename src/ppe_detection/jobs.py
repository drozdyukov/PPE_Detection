"""Shared local training jobs for the web app, terminal and background service."""

import argparse
import json
import logging
import os
import signal
import subprocess
import sys
import time
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import portalocker
import yaml
from PIL import Image
from pydantic import BaseModel, Field, model_validator

from ppe_detection.annotations import DEFAULT_STORE
from ppe_detection.job_data import prepare_job_data
from ppe_detection.promotion import read_gate, reject_reasons
from ppe_detection.runtime import default_device, sha256

DEFAULT_ROOT = Path("artifacts/jobs")
DEFAULT_DATA = Path("artifacts/datasets/ppe-v1/data.yaml")
DEFAULT_GATE = Path("configs/quality-gate.toml")
DEFAULT_WEIGHTS = Path("artifacts/weights/yolov8n.pt")
LIVE = {"queued", "preparing", "training", "evaluating", "checking"}


class JobBusy(Exception):
    """The compute slot is in use."""


class JobCancelled(Exception):
    """The user requested cancellation."""


class JobOptions(BaseModel):
    epochs: int = Field(default=12, strict=True, ge=1, le=300)
    batch: int = Field(default=4, strict=True, ge=1, le=128)
    train_limit: int | None = Field(default=None, strict=True, ge=1)
    val_limit: int | None = Field(default=None, strict=True, ge=1)

    @model_validator(mode="after")
    def check_limits(self):
        if (self.train_limit is None) != (self.val_limit is None):
            raise ValueError("Укажите оба ограничения или ни одного.")
        return self


def now() -> str:
    return datetime.now(UTC).isoformat()


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def write_json(path: Path, data: dict) -> None:
    temporary = path.with_name(f".{path.name}-{uuid4().hex}")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    try:
        for attempt in range(10):
            try:
                temporary.replace(path)
                break
            except PermissionError:
                if attempt == 9:
                    raise
                time.sleep(0.02)
    finally:
        temporary.unlink(missing_ok=True)


class Workspace:
    def __init__(self, root: Path, data: Path, gate: Path, initial: Path, store: Path, device: str):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.settings = {
            "data": str(data.resolve()),
            "gate": str(gate.resolve()),
            "initial": str(initial.resolve()),
            "store": str(store.resolve()),
            "device": device,
        }

    @contextmanager
    def mutex(self, name: str):
        with (self.root / f"{name}.lock").open("a+b") as lock:
            try:
                portalocker.lock(lock, portalocker.LOCK_EX | portalocker.LOCK_NB)
            except portalocker.exceptions.AlreadyLocked as error:
                raise JobBusy from error
            yield lock.fileno()

    @contextmanager
    def lock(self):
        with self.mutex("dispatch"), self.mutex("compute"):
            yield

    def status(self, *, details: bool = True) -> dict | None:
        latest = read_json(self.root / "latest.json")
        if latest is None:
            return None
        folder = self.root / latest["id"]
        state = read_json(folder / "state.json")
        if state["phase"] in LIVE:
            try:
                with self.mutex("dispatch"), self.mutex("compute"):
                    state.update(phase="failed", message="Процесс завершился без результата.")
            except JobBusy:
                pass
        if not details:
            return state
        results = folder / "training/fit/results.csv"
        if results.is_file():
            rows = results.read_text(encoding="utf-8").splitlines()[1:]
            state["completed_epochs"] = sum(bool(row.strip()) for row in rows)
        log = folder / "job.log"
        if log.is_file():
            with log.open("rb") as file:
                file.seek(max(0, log.stat().st_size - 10_000))
                state["log"] = "\n".join(file.read().decode(errors="replace").splitlines()[-25:])
        state["evaluation"] = read_json(folder / "candidate.json")
        return state

    def start(self, options: JobOptions) -> tuple[str, subprocess.Popen]:
        with self.mutex("dispatch"):
            with self.mutex("compute"):
                pass
            gate = Path(self.settings["gate"])
            read_gate(gate)
            for key in ("data", "initial"):
                if not Path(self.settings[key]).is_file():
                    raise ValueError(f"Файл не найден: {self.settings[key]}")
            job_id = uuid4().hex
            folder = self.root / job_id
            folder.mkdir()
            paths = [*sorted(Path(__file__).parent.glob("*.py"))]
            code_hashes = {path.name: sha256(path) for path in paths}
            write_json(
                folder / "request.json",
                {
                    **self.settings,
                    "options": options.model_dump(),
                    "code_sha256": code_hashes,
                },
            )
            (folder / "quality-gate.toml").write_bytes(gate.read_bytes())
            write_json(
                folder / "state.json",
                {
                    "id": job_id,
                    "phase": "queued",
                    "message": "Запуск…",
                    "epochs": options.epochs,
                    "started_at": now(),
                },
            )
            with (folder / "job.log").open("wb") as log:
                process = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "ppe_detection.jobs",
                        "_worker",
                        str(folder),
                    ],
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    **detached(),
                    env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                )
            write_json(self.root / "latest.json", {"id": job_id})
            deadline = time.monotonic() + 30
            while not (folder / "worker-ready").exists() and process.poll() is None:
                if time.monotonic() >= deadline:
                    (folder / "cancel").touch()
                    terminate(process)
                    raise RuntimeError("Процесс обучения не подтвердил запуск.")
                time.sleep(0.05)
            return job_id, process

    def cancel(self, job_id: str) -> bool:
        state = self.status(details=False)
        if not state or state["id"] != job_id or state["phase"] not in LIVE:
            return False
        (self.root / job_id / "cancel").touch()
        return True

    def active(self) -> dict | None:
        return read_json(self.root / "active.json")


def detached() -> dict:
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NO_WINDOW}
    return {"start_new_session": True}


def terminate(process: subprocess.Popen) -> None:
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if process.poll() is None:
            process.kill()
    else:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
    process.wait()


def run_worker(folder: Path, descriptor: int) -> int:
    state = read_json(folder / "state.json")
    request = read_json(folder / "request.json")
    options = JobOptions.model_validate(request["options"])
    cancelled = folder / "cancel"

    def update(phase: str, message: str, **fields) -> None:
        state.update(phase=phase, message=message, updated_at=now(), **fields)
        write_json(folder / "state.json", state)

    def check_cancelled() -> None:
        if cancelled.exists():
            raise JobCancelled

    def command(script: str, arguments: list[str]) -> None:
        check_cancelled()
        module = {"ppe-train": "train", "ppe-evaluate": "evaluate"}[script]
        inheritance = {} if os.name == "nt" else {"pass_fds": (descriptor,)}
        child = subprocess.Popen(
            [sys.executable, "-m", f"ppe_detection.{module}", *arguments],
            **detached(),
            **inheritance,
            env={
                **os.environ,
                "PYTHONUNBUFFERED": "1",
                "PYTORCH_ENABLE_MPS_FALLBACK": "1",
                "PYTHONIOENCODING": "utf-8",
            },
        )
        try:
            while child.poll() is None:
                check_cancelled()
                time.sleep(0.25)
            check_cancelled()
            if child.returncode:
                raise RuntimeError(f"{script} завершился с кодом {child.returncode}.")
        finally:
            if child.poll() is None:
                terminate(child)

    def evaluate(weights: Path, name: str, settings: list[str]) -> dict:
        output = folder / f"{name}.json"
        command("ppe-evaluate", ["--weights", str(weights), "--output", str(output), *settings])
        report = read_json(output)
        if report["checkpoint_sha256"] != sha256(weights):
            raise ValueError("Веса изменились после оценки.")
        return report

    signal.signal(signal.SIGTERM, lambda *_: cancelled.touch())
    signal.signal(signal.SIGINT, lambda *_: cancelled.touch())
    try:
        gate = read_gate(folder / "quality-gate.toml")
        original = Path(request["data"])
        validation_manifest = sha256(original.with_name("manifest.jsonl"))
        validation_yaml = sha256(original)
        check_cancelled()
        update("preparing", "Подготовка снимка данных…")
        training_data = prepare_job_data(original, Path(request["store"]), folder, check_cancelled)
        device = request["device"]
        common = [
            "--device",
            device,
            "--imgsz",
            str(gate["image_size"]),
            "--batch",
            str(options.batch),
        ]
        update("training", "Обучение модели…")
        limits = []
        if options.train_limit is not None:
            limits = [
                "--train-limit",
                str(options.train_limit),
                "--val-limit",
                str(options.val_limit),
            ]
        run = folder / "training"
        command(
            "ppe-train",
            [
                "--data",
                str(training_data),
                "--run",
                str(run),
                "--model",
                request["initial"],
                "--epochs",
                str(options.epochs),
                "--warmup-epochs",
                "0.25",
                *common,
                *limits,
            ],
        )
        update("evaluating", "Оценка на фиксированной выборке…")
        weights = run / "fit/weights/best.pt"
        evaluation = ["--data", str(original), "--split", "val", *common]
        candidate = evaluate(weights, "candidate", evaluation)
        if (
            candidate["manifest_sha256"] != validation_manifest
            or candidate["data_yaml_sha256"] != validation_yaml
        ):
            raise ValueError("Валидационные данные изменились во время запуска.")
        active_path = folder.parent / "active.json"
        current = read_json(active_path)
        incumbent = None
        if current:
            old_weights = Path(current["weights"])
            if sha256(old_weights) != current["sha256"]:
                raise ValueError("Контрольная сумма рабочей модели изменилась.")
            incumbent = evaluate(old_weights, "incumbent", evaluation)
        reasons = reject_reasons(candidate, incumbent, gate)
        if options.train_limit is not None:
            reasons.insert(0, "Пробный запуск не предназначен для подключения модели.")
        check_cancelled()
        if reasons:
            update("rejected", "Кандидат отклонён.", reasons=reasons)
            return 0
        from ppe_detection.inference import Detector

        update("checking", "Проверка загрузки модели…")
        config = yaml.safe_load(original.read_text(encoding="utf-8"))
        control = next(
            path for path in sorted((original.parent / config["val"]).iterdir()) if path.is_file()
        )
        with Image.open(control) as image:
            result = Detector(weights, device, gate["image_size"]).predict(
                image.convert("RGB"), 0.25
            )
        json.dumps(result, allow_nan=False)
        check_cancelled()
        write_json(
            active_path,
            {
                "weights": str(weights),
                "sha256": candidate["checkpoint_sha256"],
                "job_id": folder.name,
                "image_size": gate["image_size"],
                "evaluation": str(folder / "candidate.json"),
                "previous": {key: value for key, value in current.items() if key != "previous"}
                if current
                else None,
            },
        )
        update("promoted", "Новая модель подключена.")
        return 0
    except JobCancelled:
        update("cancelled", "Обучение остановлено.")
        return 130
    except Exception as error:
        logging.exception("Ошибка запуска")
        update("failed", str(error))
        return 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--gate", type=Path, default=DEFAULT_GATE)
    parser.add_argument("--initial", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--store", type=Path, default=DEFAULT_STORE)
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--val-limit", type=int)
    args = parser.parse_args()
    workspace = Workspace(args.root, args.data, args.gate, args.initial, args.store, args.device)
    try:
        options = JobOptions(
            epochs=args.epochs,
            batch=args.batch,
            train_limit=args.train_limit,
            val_limit=args.val_limit,
        )
        job_id, process = workspace.start(options)
    except JobBusy:
        parser.error("Обучение или распознавание уже выполняется.")
    except (ValueError, KeyError, OSError, RuntimeError) as error:
        parser.error(str(error))
    print(f"Журнал: {workspace.root / job_id / 'job.log'}", flush=True)
    try:
        result = process.wait()
    except KeyboardInterrupt:
        workspace.cancel(job_id)
        return process.wait()
    print(read_json(workspace.root / job_id / "state.json")["message"])
    return result


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "_worker":
        folder = Path(sys.argv[2])
        request = read_json(folder / "request.json")
        workspace = Workspace(
            folder.parent,
            *(Path(request[key]) for key in ("data", "gate", "initial", "store")),
            request["device"],
        )
        with workspace.mutex("compute") as descriptor:
            (folder / "worker-ready").touch()
            sys.exit(run_worker(folder, descriptor))
    sys.exit(main())
