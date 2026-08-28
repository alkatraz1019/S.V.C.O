"""Acquisizione camera + inferenza live con smoothing.

Usa solo OpenCV per capture; tutta l'inferenza è NumPy da zero.

Example:
    >>> from svco.camera import CameraProcessor  # doctest: +SKIP
"""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np
import numpy.typing as npt

from svco.actions import GestureActionMapper
from svco.gesture_model import GestureNet
from svco.preprocessing import FramePreprocessor


@dataclass
class CameraProcessor:
    """Pipeline camera → preprocessing → predizione → azione.

    Attributes:
        gesture_net: Rete gesture addestrata.
        preprocessor: Preprocessore frame.
        mapper: Mapper gesto→azione.
        class_names: Lista nomi classi (indice = output rete).
        device: ID camera OpenCV (default 0 = webcam principale).
        threshold: Soglia confidenza minima ``[0,1]`` per considerare predizione.
        smoothing: Finestra votazione a maggioranza per stabilizzare.
        _history: Coda interna di predizioni recenti.

    Example:
        >>> from svco.preprocessing import FramePreprocessor
        >>> from svco.gesture_model import GestureNet
        >>> from svco.actions import GestureActionMapper
        >>> from svco.camera import CameraProcessor
        >>> pre = FramePreprocessor(size=32)
        >>> net = GestureNet(num_classes=2, img_size=32)
        >>> mapper = GestureActionMapper()
        >>> proc = CameraProcessor(net, pre, mapper, ["fist","open"], threshold=0.7)
        >>> proc.threshold
        0.7
    """

    gesture_net: GestureNet
    preprocessor: FramePreprocessor
    mapper: GestureActionMapper
    class_names: list[str]
    device: int = 0
    threshold: float = 0.7
    smoothing: int = 5
    _history: deque[str] = field(default_factory=lambda: deque(maxlen=5), init=False)

    def _stable_prediction(self, gesture: str) -> str | None:
        """Votazione a maggioranza su finestra.

        Args:
            gesture: Predizione corrente.

        Returns:
            Gesto stabilizzato se maggioranza >= 2/3, altrimenti None.
        """
        self._history.append(gesture)
        if len(self._history) < self.smoothing:
            return None
        most = max(set(self._history), key=lambda x: list(self._history).count(x))
        if list(self._history).count(most) >= (self.smoothing * 2 // 3):
            return most
        return None

    def predict_frame(self, frame: npt.NDArray[np.uint8]) -> tuple[str, float]:
        """Predice gesto per un singolo frame.

        Args:
            frame: Immagine BGR ``(H,W,3)`` uint8.

        Returns:
            Tupla ``(etichetta, confidenza)``.

        Example:
            >>> import numpy as np
            >>> from svco.preprocessing import FramePreprocessor
            >>> from svco.gesture_model import GestureNet
            >>> from svco.actions import GestureActionMapper
            >>> from svco.camera import CameraProcessor
            >>> pre = FramePreprocessor(size=64)
            >>> net = GestureNet(num_classes=2, img_size=64)
            >>> proc = CameraProcessor(net, pre, GestureActionMapper(), ["a","b"])
            >>> label, conf = proc.predict_frame(np.zeros((480,640,3), dtype=np.uint8))
            >>> label in ["a","b"]
            True
        """
        tensor = self.preprocessor.process(frame)
        probs = self.gesture_net.predict_proba(tensor)
        idx = int(np.argmax(probs))
        conf = float(probs[0, idx])
        label = self.class_names[idx] if idx < len(self.class_names) else str(idx)
        return label, conf

    def run(self) -> None:
        """Loop bloccante camera con overlay OpenCV.

        Mostra finestra ``S.V.C.O - Gesture``; premi ``q`` per uscire.

        Raises:
            RuntimeError: Se la camera non si apre.
        """
        cap = cv2.VideoCapture(self.device)
        if not cap.isOpened():
            raise RuntimeError(f"Impossibile aprire camera {self.device}")
        print("Camera avviata. Premi 'q' per uscire.")
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                label, conf = self.predict_frame(frame)  # type: ignore[arg-type]
                stable: str | None = None
                if conf >= self.threshold:
                    stable = self._stable_prediction(label)
                display = frame.copy()
                cv2.putText(
                    display,
                    f"{label} {conf:.2f}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 0),
                    2,
                )
                if stable:
                    cv2.putText(
                        display,
                        f"ACTION: {stable}",
                        (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (255, 0, 0),
                        2,
                    )
                    self.mapper.trigger(stable)
                cv2.imshow("S.V.C.O - Gesture", display)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()

    async def run_async(self) -> None:
        """Versione async non-bloccante (usa ``run_in_executor``).

        Raises:
            RuntimeError: Se la camera non si apre.
        """
        loop = asyncio.get_running_loop()
        cap = cv2.VideoCapture(self.device)
        if not cap.isOpened():
            raise RuntimeError(f"Impossibile aprire camera {self.device}")
        try:
            while True:
                ok, frame = await loop.run_in_executor(None, cap.read)
                if not ok:
                    await asyncio.sleep(0.01)
                    continue
                label, conf = await loop.run_in_executor(None, self.predict_frame, frame)  # type: ignore[arg-type]
                if conf >= self.threshold:
                    stable = self._stable_prediction(label)
                    if stable:
                        self.mapper.trigger(stable)
                await asyncio.sleep(0.03)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()
