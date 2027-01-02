"""Phase 2 tests: bounded concurrency and timeout handling inside EmbeddedMedDeidGate."""
from __future__ import annotations

import io
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from PIL import Image

from src.safety.privacy_gate import DEFAULT_PROFILE_PATH, EmbeddedMedDeidGate, PrivacyGateError, PrivacyStatus
from meddeid_vn.config import load_profile
from meddeid_vn.pixel import OcrDetection

TEST_KEY = b"test-only-project-key-32-bytes-long!"
TEST_RECEIPT_KEY = b"test-only-receipt-key-32-bytes-long!"


class _SlowOcr:
    def __init__(self, delay_s: float) -> None:
        self._delay_s = delay_s
        self._lock = threading.Lock()
        self.active = 0
        self.peak = 0

    def detect(self, frame: np.ndarray) -> list[OcrDetection]:
        with self._lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
        try:
            time.sleep(self._delay_s)
            return []
        finally:
            with self._lock:
                self.active -= 1


def _sample_png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (100, 100, 100)).save(buf, format="PNG")
    return buf.getvalue()


def test_concurrency_semaphore_caps_parallel_ocr_workers() -> None:
    slow = _SlowOcr(0.08)
    gate = EmbeddedMedDeidGate(
        profile=load_profile(DEFAULT_PROFILE_PATH),
        project_key=TEST_KEY,
        receipt_key=TEST_RECEIPT_KEY,
        ocr_engine=slow,
        max_concurrent=2,
        timeout_seconds=10.0,
    )
    png = _sample_png()
    try:
        with ThreadPoolExecutor(max_workers=5) as pool:
            results = list(pool.map(lambda _: gate.process(png), range(5)))
        assert all(r.status is PrivacyStatus.CLEAN for r in results)
        assert slow.peak <= 2
    finally:
        gate.close()


def test_ocr_timeout_fails_closed_with_503() -> None:
    slow = _SlowOcr(0.4)
    gate = EmbeddedMedDeidGate(
        profile=load_profile(DEFAULT_PROFILE_PATH),
        project_key=TEST_KEY,
        receipt_key=TEST_RECEIPT_KEY,
        ocr_engine=slow,
        max_concurrent=1,
        timeout_seconds=0.1,
    )
    try:
        with pytest.raises(PrivacyGateError) as exc:
            gate.process(_sample_png())
        assert exc.value.http_status == 503
        assert exc.value.error_code == "PRIVACY_UNAVAILABLE"
    finally:
        gate.close()
