import base64
import binascii
from io import BytesIO
from PIL import Image


class ImageDecodeError(ValueError):
    pass


def decode_data_url(data_url: str, max_bytes: int, max_dimension: int = 512) -> Image.Image:
    if not data_url.startswith("data:image/"):
        raise ImageDecodeError("Expected an image data URL.")

    try:
        header, encoded = data_url.split(",", 1)
    except ValueError as exc:
        raise ImageDecodeError("Malformed data URL.") from exc

    if ";base64" not in header:
        raise ImageDecodeError("Expected base64 encoded image data.")

    estimated_size = (len(encoded) * 3) // 4
    if estimated_size > max_bytes:
        raise ImageDecodeError("Image payload is too large.")

    try:
        raw = base64.b64decode(encoded, validate=True)
    except binascii.Error as exc:
        raise ImageDecodeError("Invalid base64 image data.") from exc

    if len(raw) > max_bytes:
        raise ImageDecodeError("Image payload is too large.")

    try:
        image = Image.open(BytesIO(raw))
        image.load()
    except Exception as exc:
        raise ImageDecodeError("Could not decode image.") from exc

    image = image.convert("RGB")
    image.thumbnail((max_dimension, max_dimension), Image.Resampling.LANCZOS)
    return image


def decode_image_bytes(raw: bytes, max_bytes: int, max_dimension: int = 512) -> Image.Image:
    if len(raw) > max_bytes:
        raise ImageDecodeError("Image payload is too large.")

    try:
        image = Image.open(BytesIO(raw))
        image.load()
    except Exception as exc:
        raise ImageDecodeError("Could not decode image.") from exc

    image = image.convert("RGB")
    image.thumbnail((max_dimension, max_dimension), Image.Resampling.LANCZOS)
    return image
