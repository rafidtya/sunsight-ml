# Configuration layanan ML SunSight.
# Seluruh nilai punya default di sini; env var menimpa tanpa perlu mengubah kode.

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# config.py -> core -> roof_inference (paket yang menyimpan weights/)
PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    APP_NAME: str = "Sunsight"
    APP_VERSION: str = "1.0.0"
    API_V1_PREFIX: str = "/api/v1"

    # --- Bobot & inferensi ---
    # Bisa di-override lewat env MODEL_PATH. Path relatif dicari dari root paket.
    MODEL_PATH: Path = PACKAGE_ROOT / "weights" / "best_v3.onnx"
    # Imgsz mengikuti bentuk input ONNX saat runtime; nilai ini hanya cadangan.
    MODEL_IMAGE_SIZE: int = 1280
    # Angka dipertahankan sama dengan layanan sebelumnya (kontrak perilaku tidak
    # berubah saat hanya bobot yang diganti). Rekomendasi v3 Pro — 0.18 untuk
    # keyakinan dan 0.40 untuk NMS — tersedia sebagai override env di .env.example.
    MODEL_CONFIDENCE: float = 0.25
    MODEL_IOU_THRESHOLD: float = 0.70
    # Bobot v3 dilatih dengan CLAHE LAB pada kanal L. Ini bukan penyetelan angka
    # melainkan bagian dari cara bobot baru harus dipakai: mematikannya membuat
    # model menerima distribusi kontras yang berbeda dari saat training.
    USE_CLAHE_LAB: bool = True

    # Nama kelas model. Bobot v3 hanya punya satu kelas.
    CLASS_NAMES: dict[int, str] = {0: "roof"}

    # Versi bobot yang benar-benar dimuat. Diisi dari env saat deploy supaya
    # setiap hasil deteksi dapat ditelusuri ke satu rilis bobot tertentu.
    MODEL_VERSION: str = "latest"

    # Filter noise kontur. 0 berarti tidak ada kontur yang dibuang, sama seperti
    # perilaku layanan lama; naikkan lewat env bila noise muncul.
    MIN_CONTOUR_AREA_PX: float = 0.0

    # --- Keamanan & batas permintaan ---
    # Rahasia bersama yang wajib dikirim pemanggil pada header X-Api-Key. Kosong
    # berarti pemeriksaan dimatikan, sehingga layanan hanya boleh dibuka tanpa
    # kunci ketika berjalan di mesin yang sama dengan backend.
    ML_API_KEY: str = ""

    MAX_IMAGE_SIZE: int = 10 * 1024 * 1024
    MAX_IMAGE_PIXELS: int = 20_000_000

    MAX_CONCURRENT_INFERENCES: int = 1

    LOG_LEVEL: str = "INFO"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )


settings = Settings()
