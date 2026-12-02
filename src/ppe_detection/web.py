"""Serve the local photo and webcam interface."""

import argparse
import logging
from pathlib import Path
from threading import Lock, Thread

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from ppe_detection.annotation_api import annotation_router, read_payload
from ppe_detection.annotations import DEFAULT_STORE, AnnotationStore
from ppe_detection.images import MAX_BYTES, InvalidImage, decode_image
from ppe_detection.inference import (
    Detector,
    DetectorBusy,
    model_arguments,
    validate_confidence,
)
from ppe_detection.jobs import (
    DEFAULT_DATA,
    DEFAULT_GATE,
    DEFAULT_ROOT,
    DEFAULT_WEIGHTS,
    LIVE,
    JobBusy,
    JobOptions,
    Workspace,
    write_json,
)
from ppe_detection.runtime import sha256
from ppe_detection.scheduler import Schedule
from ppe_detection.scheduler import status as scheduler_status


def create_app(
    detector: Detector | None,
    preview: bool = False,
    *,
    store_path: Path = DEFAULT_STORE,
    workspace: Workspace,
) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])

    app.include_router(annotation_router(AnnotationStore(store_path)))

    current_detector = detector
    current_id = None
    load_lock = Lock()

    @app.get("/api/schedule")
    def schedule_status() -> dict:
        return scheduler_status(workspace)

    @app.put("/api/schedule")
    async def update_schedule(request: Request) -> dict:
        payload = await read_payload(request, "application/json", 4096)
        try:
            schedule = Schedule.model_validate_json(payload)
        except ValidationError as error:
            raise HTTPException(
                422, "Проверьте время, часовой пояс IANA и минимум фотографий."
            ) from error
        await run_in_threadpool(write_json, workspace.root / "schedule.json", schedule.model_dump())
        return scheduler_status(workspace)

    @app.get("/api/jobs")
    def job_status() -> dict:
        return {"job": workspace.status(), "active": workspace.active() is not None}

    @app.post("/api/jobs", status_code=202)
    async def start_job(request: Request) -> dict:
        payload = await read_payload(request, "application/json", 4096)
        try:
            options = JobOptions.model_validate_json(payload)
            job_id, process = await run_in_threadpool(workspace.start, options)
        except ValidationError as error:
            raise HTTPException(422, "Проверьте число эпох и размер батча.") from error
        except JobBusy as error:
            raise HTTPException(409, "Обучение или распознавание уже выполняется.") from error
        except (OSError, KeyError, ValueError, RuntimeError) as error:
            raise HTTPException(422, str(error)) from error
        Thread(target=process.wait, daemon=True).start()
        return {"id": job_id}

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str, request: Request) -> dict:
        if request.headers.get("content-type") != "application/json":
            raise HTTPException(415, "Ожидается запрос приложения.")
        if not workspace.cancel(job_id):
            raise HTTPException(409, "Запуск уже завершён или не найден.")
        return {"cancel_requested": True}

    @app.get("/api/status")
    def status() -> dict:
        job = workspace.status(details=False)
        paused = job is not None and job["phase"] in LIVE
        active = workspace.active()
        return {
            "ready": not paused and (active is not None or current_detector is not None),
            "preview": active is None and preview,
            "paused": paused,
        }

    def predict_with_model(payload: bytes, confidence: float) -> dict:
        nonlocal current_detector, current_id
        with workspace.lock():
            image = decode_image(payload)
            active = workspace.active()
            with load_lock:
                if active and active["job_id"] != current_id:
                    weights = Path(active["weights"])
                    if sha256(weights) != active["sha256"]:
                        raise RuntimeError("Контрольная сумма рабочей модели изменилась.")
                    current_detector = Detector(
                        weights, workspace.settings["device"], active["image_size"]
                    )
                    current_id = active["job_id"]
                model = current_detector
            if model is None:
                raise HTTPException(503, "Модель не подключена.")
            return model.predict(image, confidence)

    @app.post("/api/predict")
    async def predict(request: Request, confidence: float = 0.25) -> dict:
        try:
            validate_confidence(confidence)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        payload = await read_payload(request, "application/octet-stream", MAX_BYTES)
        try:
            return await run_in_threadpool(predict_with_model, payload, confidence)
        except JobBusy as error:
            raise HTTPException(423, "Распознавание приостановлено на время обучения.") from error
        except InvalidImage as error:
            raise HTTPException(422, str(error)) from error
        except DetectorBusy as error:
            raise HTTPException(429, str(error)) from error
        except RuntimeError as error:
            logging.exception("Inference failed")
            raise HTTPException(500, "Ошибка распознавания. Подробности в журнале.") from error

    app.mount("/", StaticFiles(directory=Path(__file__).with_name("static"), html=True))
    return app


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    model_arguments(parser)
    parser.add_argument("--annotation-store", type=Path, default=DEFAULT_STORE)
    parser.add_argument("--jobs-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--training-data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--quality-gate", type=Path, default=DEFAULT_GATE)
    parser.add_argument("--initial-weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    detector = None
    if args.weights is not None:
        try:
            detector = Detector(args.weights, args.device, args.imgsz)
        except (OSError, RuntimeError, ValueError, EOFError) as error:
            logging.error("Модель не подключена: %s", error)
    workspace = Workspace(
        args.jobs_root,
        args.training_data,
        args.quality_gate,
        args.initial_weights,
        args.annotation_store,
        args.device,
    )
    uvicorn.run(
        create_app(
            detector,
            preview=detector is not None,
            store_path=args.annotation_store,
            workspace=workspace,
        ),
        host="127.0.0.1",
        port=args.port,
        access_log=False,
    )
    return 0
