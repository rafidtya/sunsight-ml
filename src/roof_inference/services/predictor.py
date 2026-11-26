import time

import cv2
import numpy as np
from PIL import Image

from roof_inference.core.config import settings
from roof_inference.models.loader import model_loader


def run_prediction(image: Image.Image, min_confidence: float | None = None):
    """Jalankan segmentasi atap atas satu citra.

    Mengembalikan `(detections, inference_time_ms)`. Ambang keyakinan mengikuti
    `min_confidence` dari query string bila diberikan, selain itu memakai
    `MODEL_CONFIDENCE` dari konfigurasi.
    """
    model = model_loader.get_model()

    # PIL -> BGR, karena CLAHE LAB di engine memakai konvensi kanal OpenCV.
    rgb = np.asarray(image.convert("RGB"))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    threshold = settings.MODEL_CONFIDENCE if min_confidence is None else min_confidence

    start_time = time.perf_counter()
    detections = model.predict(bgr, threshold)
    inference_time = (time.perf_counter() - start_time) * 1000

    return detections, round(inference_time, 2)
