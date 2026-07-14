import threading
import time
import logging
import cv2
import numpy as np

logger = logging.getLogger(__name__)

_cameras: dict = {}
_lock = threading.Lock()

_workers: dict = {}
_workers_lock = threading.Lock()


class CameraCapture:
    def __init__(self, camera_id: int, source: str):
        self.camera_id = camera_id
        self.source = source
        self._frame: np.ndarray | None = None
        self._frame_lock = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None
        self._clients = 0
        self._clients_lock = threading.Lock()

    def _open_cap(self):
        raw = self.source.strip()
        if raw.isdigit():
            return cv2.VideoCapture(int(raw), cv2.CAP_DSHOW)
        return cv2.VideoCapture(raw)

    def _run(self):
        from . import audit
        from .models import AuditLogEntry

        cap = self._open_cap()
        if not cap.isOpened():
            logger.error('CameraCapture: не удалось открыть %s', self.source)
            audit.log_event(
                AuditLogEntry.EVENT_SENSOR_LOST, 'camera_thread',
                description=f'Камера {self.camera_id} ({self.source}): не удалось открыть соединение',
            )
            self._running = False
            return

        logger.info('CameraCapture: камера %s открыта', self.source)
        while self._running:
            ret, frame = cap.read()
            if ret:
                with self._frame_lock:
                    self._frame = frame
            else:
                time.sleep(0.05)

        cap.release()
        logger.info('CameraCapture: камера %s закрыта', self.source)

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False

    def get_frame(self) -> np.ndarray | None:
        with self._frame_lock:
            return self._frame.copy() if self._frame is not None else None

    def add_client(self):
        with self._clients_lock:
            self._clients += 1
            if self._clients == 1:
                self.start()

    def remove_client(self):
        with self._clients_lock:
            self._clients = max(0, self._clients - 1)
            if self._clients == 0:
                self.stop()


def get_capture(camera_id: int, source: str) -> CameraCapture:
    with _lock:
        if camera_id not in _cameras:
            _cameras[camera_id] = CameraCapture(camera_id, source)
        return _cameras[camera_id]


class RecognitionWorker:

    def __init__(self, camera_id: int, camera, room):
        self.camera_id = camera_id
        self.camera = camera
        self.room = room
        self._results: list = []
        self._results_lock = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None
        self._clients = 0
        self._clients_lock = threading.Lock()

    def _run(self):
        from . import room_recognition

        capture = get_capture(self.camera_id, self.camera.source)
        logger.info('RecognitionWorker: запущен для камеры %s (комната %s, режим %s)',
                    self.camera_id, self.room.pk, self.camera.mode)
        while self._running:
            frame = capture.get_frame()
            if frame is None:
                time.sleep(0.05)
                continue
            try:
                results = room_recognition.process_room_frame(self.camera, self.room, frame)
                with self._results_lock:
                    self._results = results
            except Exception:
                logger.exception('RecognitionWorker: ошибка анализа кадра (камера %s)', self.camera_id)
                time.sleep(0.5)
        logger.info('RecognitionWorker: остановлен для камеры %s', self.camera_id)

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        with self._results_lock:
            self._results = []

    def get_results(self) -> list:
        with self._results_lock:
            return list(self._results)

    def add_client(self):
        with self._clients_lock:
            self._clients += 1
            if self._clients == 1:
                self.start()

    def remove_client(self):
        with self._clients_lock:
            self._clients = max(0, self._clients - 1)
            if self._clients == 0:
                self.stop()


def get_recognition_worker(camera) -> RecognitionWorker:
    with _workers_lock:
        if camera.pk not in _workers:
            _workers[camera.pk] = RecognitionWorker(camera.pk, camera, camera.room)
        return _workers[camera.pk]
