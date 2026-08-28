"""Preprocessing frame fotocamera per la rete.

Converte BGR → grayscale → resize → blur → normalizzazione.

Example:
    >>> import numpy as np
    >>> from svco.preprocessing import FramePreprocessor
    >>> pre = FramePreprocessor(size=32)
    >>> frame = np.zeros((480, 640, 3), dtype=np.uint8)
    >>> pre.process(frame).shape
    (1, 1, 32, 32)
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt


@dataclass(frozen=True)
class FramePreprocessor:
    """Preprocessore deterministico + augmentazione opzionale.

    Attributes:
        size: Lato quadrato di output (es. 64 → 64x64).
        normalize: Se True, normalizza in ``[-1, 1]`` (``(x/255 - 0.5)/0.5``).

    Example:
        >>> from svco.preprocessing import FramePreprocessor
        >>> pre = FramePreprocessor(size=64, normalize=True)
        >>> pre.size
        64
    """

    size: int = 64
    normalize: bool = True

    def process(self, frame: npt.NDArray[np.uint8]) -> npt.NDArray[np.float64]:
        """Preprocessa un singolo frame BGR.

        Args:
            frame: Immagine BGR ``(H, W, 3)`` dtype ``uint8`` da OpenCV.

        Returns:
            Tensore ``(1, 1, size, size)`` dtype ``float64`` pronto per la CNN.

        Example:
            >>> import numpy as np
            >>> from svco.preprocessing import FramePreprocessor
            >>> p = FramePreprocessor(size=32)
            >>> out = p.process(np.zeros((100, 100, 3), dtype=np.uint8))
            >>> out.shape
            (1, 1, 32, 32)
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (self.size, self.size), interpolation=cv2.INTER_AREA)
        blurred = cv2.GaussianBlur(resized, (5, 5), 0)
        out = blurred.astype(np.float64)
        if self.normalize:
            out = out / 255.0
            out = (out - 0.5) / 0.5
        return out[np.newaxis, np.newaxis, :, :]

    def process_batch(self, frames: list[npt.NDArray[np.uint8]]) -> npt.NDArray[np.float64]:
        """Preprocessa una lista di frame.

        Args:
            frames: Lista di immagini BGR ``uint8``.

        Returns:
            Batch ``(N, 1, size, size)``.

        Example:
            >>> import numpy as np
            >>> from svco.preprocessing import FramePreprocessor
            >>> p = FramePreprocessor(size=16)
            >>> batch = p.process_batch([np.zeros((10,10,3),dtype=np.uint8)]*2)
            >>> batch.shape
            (2, 1, 16, 16)
        """
        batch = [self.process(f)[0, 0] for f in frames]
        stacked = np.stack(batch, axis=0)
        out: npt.NDArray[np.float64] = stacked[:, np.newaxis, :, :]
        if self.normalize:
            return out
        return out

    def augment(self, img: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Augmentazione leggera per training.

        Applica flip orizzontale casuale, rotazione ±15°, rumore gaussiano.

        Args:
            img: Batch ``(N, 1, H, W)`` già normalizzato.

        Returns:
            Batch aumentato della stessa forma, clip in ``[-1.5, 1.5]``.

        Example:
            >>> import numpy as np
            >>> from svco.preprocessing import FramePreprocessor
            >>> p = FramePreprocessor(size=32)
            >>> aug = p.augment(np.zeros((1,1,32,32)))
            >>> aug.shape
            (1, 1, 32, 32)
        """
        out = img.copy()
        if np.random.rand() > 0.5:
            out = np.flip(out, axis=2).copy()
        angle = float(np.random.uniform(-15, 15))
        h, w = out.shape[2], out.shape[3]
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        for i in range(out.shape[0]):
            for c in range(out.shape[1]):
                out[i, c] = cv2.warpAffine(out[i, c], m, (w, h), borderMode=cv2.BORDER_REPLICATE)
        noise = np.random.randn(*out.shape) * 0.02
        out = np.clip(out + noise, -1.5, 1.5)
        return out
