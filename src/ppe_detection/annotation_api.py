"""HTTP routes for the local annotation editor."""

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect

from ppe_detection.annotations import AnnotationStore, RevisionConflict, RevisionInput
from ppe_detection.images import MAX_BYTES, InvalidImage


async def read_payload(request: Request, media_type: str, limit: int) -> bytes:
    if request.headers.get("content-type", "").split(";", 1)[0].strip() != media_type:
        raise HTTPException(415, "Неподдерживаемый тип данных.")
    payload = bytearray()
    try:
        async for chunk in request.stream():
            if len(payload) + len(chunk) > limit:
                raise HTTPException(413, "Данные превышают допустимый размер.")
            payload.extend(chunk)
    except ClientDisconnect as error:
        raise HTTPException(499, "Запрос отменён.") from error
    return bytes(payload)


def annotation_router(store: AnnotationStore) -> APIRouter:
    router = APIRouter(prefix="/api/annotations")

    @router.get("")
    def list_samples():
        return store.list_samples()

    @router.post("")
    async def upload(request: Request, name: str = "Фото"):
        name = name.replace("\\", "/").rsplit("/", 1)[-1].strip()[:200] or "Фото"
        payload = await read_payload(request, "application/octet-stream", MAX_BYTES)
        try:
            return await run_in_threadpool(store.add_image, name, payload)
        except InvalidImage as error:
            raise HTTPException(422, str(error)) from error

    @router.get("/{sample_id}")
    def get(sample_id: str):
        try:
            return store.get(sample_id)
        except KeyError as error:
            raise HTTPException(404, "Фото не найдено.") from error

    @router.get("/{sample_id}/image")
    def image(sample_id: str):
        try:
            return Response(store.png(sample_id), media_type="image/png")
        except KeyError as error:
            raise HTTPException(404, "Фото не найдено.") from error

    @router.put("/{sample_id}")
    async def save(sample_id: str, request: Request):
        payload = await read_payload(request, "application/json", 100_000)
        try:
            update = RevisionInput.model_validate_json(payload)
            return await run_in_threadpool(store.save, sample_id, update)
        except ValidationError as error:
            raise HTTPException(422, "Проверьте классы, границы и количество рамок.") from error
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        except KeyError as error:
            raise HTTPException(404, "Фото не найдено.") from error
        except RevisionConflict as error:
            raise HTTPException(
                409, "Разметка изменилась в другой вкладке. Откройте фото заново."
            ) from error

    return router
