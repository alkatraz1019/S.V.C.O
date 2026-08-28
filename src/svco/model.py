"""Modello sequenziale e utilities di training/inferenza.

Il modello è una lista di ``Layer`` con forward/backward manuali.
Supporta salvataggio/caricamento pesi via ``np.savez``.

Example:
    >>> import numpy as np
    >>> from svco.model import Sequential
    >>> from svco.layers import Dense, ReLU
    >>> model = Sequential(layers=[Dense(4, 8), ReLU(), Dense(8, 3)])
    >>> probs = model.predict_proba(np.random.randn(2, 4))
    >>> probs.shape
    (2, 3)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from svco.activations import softmax
from svco.layers import Layer
from svco.losses import cross_entropy_loss


@dataclass
class Sequential:
    """Contenitore sequenziale di layer.

    Attributes:
        layers: Lista ordinata di layer.

    Example:
        >>> from svco.model import Sequential
        >>> from svco.layers import Dense
        >>> m = Sequential()
        >>> m.add(Dense(2, 2))
        >>> len(m.layers)
        1
    """

    layers: list[Layer] = field(default_factory=list)

    def add(self, layer: Layer) -> None:
        """Aggiunge un layer in coda.

        Args:
            layer: Layer da accodare.
        """
        self.layers.append(layer)

    def forward(self, x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Forward pass attraverso tutti i layer.

        Args:
            x: Input ``(N, ...)``.

        Returns:
            Logits di output. La forma dipende dall'ultimo layer.
        """
        out: npt.NDArray[np.float64] = x
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def predict_proba(self, x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Probabilità softmax.

        Args:
            x: Input ``(N, ...)``.

        Returns:
            Probabilità ``(N, C)`` normalizzate per riga.
        """
        logits = self.forward(x)
        return softmax(logits)

    def predict(self, x: npt.NDArray[np.float64]) -> npt.NDArray[np.int64]:
        """Classe predetta (argmax).

        Args:
            x: Input ``(N, ...)``.

        Returns:
            Vettore ``(N,)`` di indici classe.
        """
        probs = self.predict_proba(x)
        return np.argmax(probs, axis=1).astype(np.int64)

    def compute_loss_and_grad(
        self, x: npt.NDArray[np.float64], y: npt.NDArray[np.int64]
    ) -> tuple[float, float]:
        """Forward + loss + backward in un colpo solo.

        Calcola cross-entropy e popola i gradienti interni dei layer.

        Args:
            x: Batch ``(N, ...)``.
            y: Etichette ``(N,)`` in ``[0, C)``.

        Returns:
            Tupla ``(loss, accuracy)``.

        Example:
            >>> import numpy as np
            >>> from svco.model import Sequential
            >>> from svco.layers import Dense, ReLU
            >>> m = Sequential([Dense(4, 3)])
            >>> loss, acc = m.compute_loss_and_grad(np.random.randn(5, 4), np.array([0,1,2,0,1]))
            >>> isinstance(loss, float)
            True
        """
        logits = self.forward(x)
        probs = softmax(logits)
        loss, dlogits = cross_entropy_loss(probs, y)
        acc = float(np.mean(np.argmax(probs, axis=1) == y))
        dout: npt.NDArray[np.float64] = dlogits
        for layer in reversed(self.layers):
            dout = layer.backward(dout)
        return loss, acc

    def params_and_grads(self) -> list[tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]]:
        """Raccoglie tutti i parametri e gradienti.

        Returns:
            Lista di coppie ``(param, grad)`` per ottimizzatori.
        """
        out: list[tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]] = []
        for layer in self.layers:
            out.extend(layer.params_and_grads())
        return out

    def save(self, path: str) -> None:
        """Salva pesi su disco.

        Args:
            path: Percorso ``.npz`` di destinazione.
        """
        params = [p.copy() for p, _ in self.params_and_grads()]
        np.savez(path, *params)

    def load(self, path: str) -> None:
        """Carica pesi da disco.

        Args:
            path: Percorso ``.npz`` sorgente.

        Raises:
            FileNotFoundError: Se il file non esiste.
            ValueError: Se il numero di array non corrisponde.
        """
        data = np.load(path)
        for (param, _), key in zip(self.params_and_grads(), data.files, strict=False):
            param[:] = data[key]
