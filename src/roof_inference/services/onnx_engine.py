"""
Mesin inferensi ONNX Runtime untuk bobot YOLO-Seg SunSight.

Modul ini menggantikan pemakaian `ultralytics.YOLO` saat melayani permintaan.
Ultralytics tetap dipakai untuk training, tetapi tidak lagi untuk serving karena
tiga alasan yang terukur saat migrasi bobot v3:

1. Setiap `predict()` membungkus ulang model sehingga satu gambar 1280 px butuh
   30-40 detik, sementara dekode ONNX langsung 6-8 detik pada CPU yang sama.
2. Ultralytics memicu auto-install `onnxruntime-gpu[cuda]` (multi-GB) saat runtime
   bila hanya `onnxruntime` CPU yang terpasang, yang menggantung di container.
3. Preprocessing bawaan tidak menyertakan CLAHE LAB, padahal bobot v3 dilatih
   dengan itu.

Kontrak keluaran sengaja dijaga identik dengan layanan sebelumnya: poligon mentah
dari kontur mask, bukan hasil regularisasi. Regularisasi poligon tetap menjadi
wewenang backend Laravel (`PolygonGeometry::regularize`) supaya tidak terjadi
regularisasi ganda.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort

from roof_inference.core.config import settings


def apply_clahe_lab(
    bgr_image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid: int = 8,
) -> np.ndarray:
    """Normalisasi luminansi adaptif CLAHE pada kanal L ruang warna CIE-LAB.

    Bobot v3 dilatih memakai preprocessing ini. Tanpa langkah yang sama saat
    inferensi, model menerima distribusi kontras berbeda dan akurasi turun.
    """
    lab = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
    merged = cv2.merge((clahe.apply(l_chan), a_chan, b_chan))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def letterbox(
    image: np.ndarray,
    new_shape: int,
    color: Tuple[int, int, int] = (114, 114, 114),
) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    """Resize menjaga rasio aspek plus padding simetris (konvensi Ultralytics)."""
    h, w = image.shape[:2]
    scale = min(new_shape / h, new_shape / w)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    pad_w = (new_shape - new_w) / 2.0
    pad_h = (new_shape - new_h) / 2.0

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
    left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )
    return padded, scale, (pad_w, pad_h)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _shoelace_area(points: List[List[float]]) -> float:
    n = len(points)
    if n < 3:
        return 0.0
    acc = 0.0
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        acc += x1 * y2 - x2 * y1
    return abs(acc) * 0.5


class OnnxRoofSegmenter:
    """Wrapper ONNX Runtime untuk model segmentasi atap satu kelas (`roof`)."""

    def __init__(self) -> None:
        self.session: Optional[ort.InferenceSession] = None
        self.input_name: str = ""
        self.input_size: int = settings.MODEL_IMAGE_SIZE

    @property
    def is_loaded(self) -> bool:
        return self.session is not None

    def load(self) -> None:
        model_file = Path(settings.MODEL_PATH)
        if not model_file.is_absolute() and not model_file.exists():
            candidate = Path(__file__).resolve().parents[1] / model_file
            if candidate.exists():
                model_file = candidate
        if not model_file.exists():
            raise FileNotFoundError(f"Bobot ONNX tidak ditemukan: {model_file}")

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(model_file),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

        model_input = self.session.get_inputs()[0]
        self.input_name = model_input.name
        if (
            len(model_input.shape) == 4
            and isinstance(model_input.shape[2], int)
            and model_input.shape[2] > 0
        ):
            self.input_size = int(model_input.shape[2])

        # Warm-up agar permintaan pertama tidak menanggung biaya alokasi arena
        dummy = np.zeros((1, 3, self.input_size, self.input_size), dtype=np.float32)
        self.session.run(None, {self.input_name: dummy})

    def predict(
        self,
        bgr_image: np.ndarray,
        min_confidence: float,
    ) -> List[dict[str, Any]]:
        if self.session is None:
            raise RuntimeError("Model ONNX belum dimuat.")

        orig_h, orig_w = bgr_image.shape[:2]
        work_img = apply_clahe_lab(bgr_image) if settings.USE_CLAHE_LAB else bgr_image
        padded, scale, (pad_w, pad_h) = letterbox(work_img, self.input_size)

        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        blob = np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]

        outputs = self.session.run(None, {self.input_name: blob})
        if len(outputs) < 2:
            raise ValueError(
                "Output ONNX tidak memuat tensor prototipe mask; bukan model segmentasi."
            )

        # output0: (1, 4 + nc + 32, jumlah_anchor) -> (jumlah_anchor, ...)
        pred = outputs[0][0].T
        protos = outputs[1][0]  # (32, mask_h, mask_w)
        num_masks, mask_h, mask_w = protos.shape
        num_classes = pred.shape[1] - 4 - num_masks
        if num_classes < 1:
            raise ValueError(f"Dimensi output ONNX tidak valid: {outputs[0].shape}")

        boxes_xywh = pred[:, :4]
        class_scores = pred[:, 4 : 4 + num_classes]
        mask_coeffs = pred[:, 4 + num_classes :]

        class_ids = np.argmax(class_scores, axis=1)
        confidences = class_scores[np.arange(len(pred)), class_ids]

        keep = confidences >= min_confidence
        if not np.any(keep):
            return []

        boxes_xywh = boxes_xywh[keep]
        confidences = confidences[keep]
        class_ids = class_ids[keep]
        mask_coeffs = mask_coeffs[keep]

        x1 = boxes_xywh[:, 0] - boxes_xywh[:, 2] * 0.5
        y1 = boxes_xywh[:, 1] - boxes_xywh[:, 3] * 0.5
        w = boxes_xywh[:, 2]
        h = boxes_xywh[:, 3]

        indices = cv2.dnn.NMSBoxes(
            np.stack([x1, y1, w, h], axis=1).tolist(),
            confidences.tolist(),
            min_confidence,
            settings.MODEL_IOU_THRESHOLD,
        )
        if len(indices) == 0:
            return []
        selected = np.array(indices).reshape(-1)

        protos_flat = protos.reshape(num_masks, -1)
        gain_x = mask_w / float(self.input_size)
        gain_y = mask_h / float(self.input_size)
        mx1_pad = int(round(pad_w * gain_x))
        my1_pad = int(round(pad_h * gain_y))
        mx2_pad = int(round((self.input_size - pad_w) * gain_x))
        my2_pad = int(round((self.input_size - pad_h) * gain_y))

        detections: List[dict[str, Any]] = []
        for idx in selected:
            raw_mask = _sigmoid(mask_coeffs[idx] @ protos_flat).reshape(mask_h, mask_w)
            cropped = raw_mask[
                max(0, my1_pad) : min(mask_h, max(my1_pad + 1, my2_pad)),
                max(0, mx1_pad) : min(mask_w, max(mx1_pad + 1, mx2_pad)),
            ]
            if cropped.size == 0:
                continue

            full_mask = cv2.resize(
                cropped, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR
            )

            # Kotak regresi diproyeksikan balik dari ruang letterbox ke piksel asli.
            bx1 = max(0.0, min(float(orig_w - 1), (x1[idx] - pad_w) / scale))
            by1 = max(0.0, min(float(orig_h - 1), (y1[idx] - pad_h) / scale))
            bx2 = max(0.0, min(float(orig_w - 1), (x1[idx] + w[idx] - pad_w) / scale))
            by2 = max(0.0, min(float(orig_h - 1), (y1[idx] + h[idx] - pad_h) / scale))
            if bx2 - bx1 < 1.0 or by2 - by1 < 1.0:
                continue

            # Kontur dicari di dalam kotak ini saja. Mencari di seluruh citra
            # membuat kontur terbesar menyatu dengan atap tetangga sehingga bbox
            # melebar sampai 0,0 - W,H.
            margin = max(4, int(round(0.06 * max(bx2 - bx1, by2 - by1))))
            ix1 = max(0, int(np.floor(bx1)) - margin)
            iy1 = max(0, int(np.floor(by1)) - margin)
            ix2 = min(orig_w, int(np.ceil(bx2)) + margin)
            iy2 = min(orig_h, int(np.ceil(by2)) + margin)

            region = (full_mask[iy1:iy2, ix1:ix2] >= 0.5).astype(np.uint8)
            contours, _ = cv2.findContours(
                region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            if not contours:
                continue
            contour = max(contours, key=cv2.contourArea)
            if float(cv2.contourArea(contour)) < settings.MIN_CONTOUR_AREA_PX:
                continue
            if len(contour) < 3:
                continue

            # Kembalikan koordinat kontur dari ruang crop ke ruang citra penuh.
            pts = contour.reshape(-1, 2).astype(np.float64)
            pts[:, 0] += ix1
            pts[:, 1] += iy1

            polygon = [
                [round(float(px), 2), round(float(py), 2)] for px, py in pts
            ]
            bbox = {
                "x1": round(float(pts[:, 0].min()), 2),
                "y1": round(float(pts[:, 1].min()), 2),
                "x2": round(float(pts[:, 0].max()), 2),
                "y2": round(float(pts[:, 1].max()), 2),
            }

            class_id = int(class_ids[idx])
            detections.append(
                {
                    "id": f"det_{uuid.uuid4().hex[:8]}",
                    "class_id": class_id,
                    "class_name": settings.CLASS_NAMES.get(class_id, "roof"),
                    "confidence": round(float(confidences[idx]), 4),
                    "bbox": bbox,
                    "polygon": polygon,
                    "area_px": round(_shoelace_area(polygon), 2),
                }
            )

        detections.sort(key=lambda d: d["confidence"], reverse=True)
        return detections


segmenter = OnnxRoofSegmenter()
