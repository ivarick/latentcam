from io import BytesIO
from PIL import Image
import pytest

from app.services.image_codec import ImageDecodeError, decode_data_url


def make_data_url() -> str:
    image = Image.new("RGB", (8, 8), (255, 0, 0))
    buffer = BytesIO()
    image.save(buffer, format="JPEG")
    import base64

    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def test_decode_data_url_returns_rgb_image() -> None:
    image = decode_data_url(make_data_url(), max_bytes=100_000)
    assert image.mode == "RGB"
    assert image.size == (8, 8)


def test_decode_data_url_rejects_non_image_url() -> None:
    with pytest.raises(ImageDecodeError):
        decode_data_url("data:text/plain;base64,AAAA", max_bytes=100_000)
