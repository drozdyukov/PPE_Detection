"""Decode bounded image uploads and normalize their orientation."""

import io

from PIL import Image, ImageOps, UnidentifiedImageError

MAX_BYTES = 12 * 1024 * 1024
MAX_PIXELS = 24_000_000


class InvalidImage(ValueError):
    """The input is outside the supported image formats or limits."""


def decode_image(payload: bytes) -> Image.Image:
    if len(payload) > MAX_BYTES:
        raise InvalidImage("Размер файла превышает 12 МиБ.")
    try:
        with Image.open(io.BytesIO(payload), formats=("JPEG", "PNG")) as source:
            if source.width * source.height > MAX_PIXELS:
                raise InvalidImage("Разрешение превышает 24 мегапикселя.")
            return ImageOps.exif_transpose(source).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise InvalidImage("Не удалось прочитать изображение JPEG или PNG.") from error
