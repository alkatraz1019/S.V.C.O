"""Dataset gesture da cartelle su disco.

Struttura attesa::

    data/
        fist/  -> *.jpg, *.png ...
        open/
        peace/

Ogni sottocartella è una classe. Il nome cartella = etichetta.

Example:
    >>> from pathlib import Path
    >>> from svco.preprocessing import FramePreprocessor
    >>> from svco.dataset import GestureDataset
    >>> # GestureDataset.from_directory(Path("data"), FramePreprocessor(size=64))
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt

from svco.preprocessing import FramePreprocessor


@dataclass(frozen=True)
class GestureDataset:
    """Dataset caricato da directory con sottocartelle per classe.

    Attributes:
        root: Cartella radice contenente sottocartelle classe.
        preprocessor: Preprocessore per convertire immagini in tensori.
        classes: Nomi classi ordinati alfabeticamente.

    Example:
        >>> from pathlib import Path
        >>> from svco.preprocessing import FramePreprocessor
        >>> from svco.dataset import GestureDataset
        >>> pre = FramePreprocessor(size=32)
        >>> ds = GestureDataset(root=Path("data"), preprocessor=pre, classes=["fist","open"])
        >>> ds.idx_to_class(0)
        'fist'
    """

    root: Path
    preprocessor: FramePreprocessor
    classes: list[str]

    @classmethod
    def from_directory(cls, root: Path, preprocessor: FramePreprocessor) -> GestureDataset:
        """Crea dataset scansionando sottocartelle.

        Args:
            root: Cartella contenente sottocartelle classe.
            preprocessor: Preprocessore frame.

        Returns:
            Istanza ``GestureDataset`` con classi ordinate.

        Raises:
            ValueError: Se nessuna sottocartella trovata.

        Example:
            >>> from pathlib import Path  # doctest: +SKIP
            >>> from unittest.mock import MagicMock  # doctest: +SKIP
            >>> pre = MagicMock()  # doctest: +SKIP
            >>> result = pre  # doctest: +SKIP
        """
        classes = sorted([p.name for p in root.iterdir() if p.is_dir()])
        if not classes:
            raise ValueError(f"Nessuna classe trovata in {root}")
        return cls(root=root, preprocessor=preprocessor, classes=classes)

    def load(self) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]:
        """Carica tutte le immagini e le converte in tensori.

        Returns:
            Tupla ``(X, y)`` dove ``X`` è ``(N, 1, H, W)`` e ``y`` è ``(N,)``.
            Ordine mescolato casualmente.

        Raises:
            ValueError: Se nessuna immagine valida trovata.
        """
        xs: list[npt.NDArray[np.float64]] = []
        ys: list[int] = []
        for idx, cls_name in enumerate(self.classes):
            folder = self.root / cls_name
            for img_path in folder.glob("*.*"):
                frame = cv2.imread(str(img_path))
                if frame is None:
                    continue
                tensor = self.preprocessor.process(frame)  # type: ignore[arg-type]
                xs.append(tensor[0])
                ys.append(idx)
        if not xs:
            raise ValueError("Dataset vuoto")
        x = np.stack(xs, axis=0)
        y = np.array(ys, dtype=np.int64)
        perm = np.random.permutation(len(y))
        return x[perm], y[perm]

    def class_to_idx(self, name: str) -> int:
        """Converte nome classe → indice.

        Args:
            name: Nome classe.

        Returns:
            Indice intero.

        Raises:
            ValueError: Se nome non esistente.
        """
        return self.classes.index(name)

    def idx_to_class(self, idx: int) -> str:
        """Converte indice → nome classe.

        Args:
            idx: Indice classe.

        Returns:
            Nome classe.

        Raises:
            IndexError: Se indice fuori range.
        """
        return self.classes[idx]


def train_val_split(
    x: npt.NDArray[np.float64], y: npt.NDArray[np.int64], val_ratio: float = 0.2
) -> tuple[
    tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]],
    tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]],
]:
    """Split train/validation sequenziale (dati già mescolati).

    Args:
        x: Batch ``(N, ...)``.
        y: Etichette ``(N,)``.
        val_ratio: Frazione per validation in ``(0, 1)``.

    Returns:
        ``((x_train, y_train), (x_val, y_val))``.

    Example:
        >>> import numpy as np
        >>> from svco.dataset import train_val_split
        >>> x = np.zeros((10, 1, 4, 4))
        >>> y = np.zeros(10, dtype=np.int64)
        >>> (xt, yt), (xv, yv) = train_val_split(x, y, val_ratio=0.2)
        >>> len(xt)
        8
    """
    n = len(y)
    split = int(n * (1 - val_ratio))
    return (x[:split], y[:split]), (x[split:], y[split:])
