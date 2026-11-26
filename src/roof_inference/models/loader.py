"""Pemuatan model segmentasi atap.

Loader kini hanya menjembatani singleton `segmenter` dari `services.onnx_engine`.
Ultralytics tidak lagi dipakai saat serving: model dimuat langsung oleh ONNX
Runtime supaya waktu inferensi tetap 6-8 detik per gambar 1280 px di CPU, bukan
30-40 detik seperti pembungkusan `YOLO.predict()`.
"""

from roof_inference.services.onnx_engine import segmenter


class ModelLoader:
    def load(self):
        segmenter.load()
        return segmenter

    def get_model(self):
        if not segmenter.is_loaded:
            raise RuntimeError("Model has not been loaded")
        return segmenter

    def is_loaded(self) -> bool:
        return segmenter.is_loaded


model_loader = ModelLoader()
