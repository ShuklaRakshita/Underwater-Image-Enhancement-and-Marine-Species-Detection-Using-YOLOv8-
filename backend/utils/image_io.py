import base64
import io
from typing import Tuple

import cv2
import numpy as np
from PIL import Image
from fastapi import UploadFile


def read_imagefile_to_bgr(file: UploadFile) -> np.ndarray:
    content = file.file.read()
    image = Image.open(io.BytesIO(content)).convert("RGB")
    # Convert to BGR for OpenCV processing
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def bgr_to_png_bytes(image_bgr: np.ndarray) -> bytes:
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(image_rgb)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return buf.getvalue()


def bgr_to_base64_png(image_bgr: np.ndarray) -> str:
    png_bytes = bgr_to_png_bytes(image_bgr)
    return base64.b64encode(png_bytes).decode("utf-8")


def base64_png_to_bgr(b64: str) -> np.ndarray:
    raw = base64.b64decode(b64)
    image = Image.open(io.BytesIO(raw)).convert("RGB")
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
