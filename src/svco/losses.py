"""Loss e metriche per classificazione gesture.

Example:
    >>> import numpy as np
    >>> from svco.losses import cross_entropy_loss, accuracy
    >>> probs = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]])
    >>> y = np.array([0, 1])
    >>> loss, grad = cross_entropy_loss(probs, y)
    >>> loss > 0
    True
    >>> accuracy(probs, y)
    1.0
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt


def cross_entropy_loss(
    probs: npt.NDArray[np.float64], y_true: npt.NDArray[np.int64]
) -> tuple[float, npt.NDArray[np.float64]]:
    """Cross-entropy + gradiente rispetto ai logits softmax.

    Args:
        probs: Probabilità softmax di forma ``(N, C)``, già normalizzate.
        y_true: Etichette intere di forma ``(N,)`` in ``[0, C)``.

    Returns:
        Tupla ``(loss, dlogits)`` dove ``loss`` è lo scalare medio e
        ``dlogits`` è il gradiente ``(N, C)`` da propagare.

    Raises:
        IndexError: Se ``y_true`` contiene indici fuori range.

    Example:
        >>> import numpy as np
        >>> from svco.losses import cross_entropy_loss
        >>> p = np.array([[0.9, 0.1], [0.2, 0.8]])
        >>> y = np.array([0, 1])
        >>> loss, grad = cross_entropy_loss(p, y)
        >>> grad.shape
        (2, 2)
    """
    n = probs.shape[0]
    eps = 1e-12
    clipped = np.clip(probs, eps, 1 - eps)
    correct = clipped[np.arange(n), y_true]
    loss = float(-np.mean(np.log(correct)))
    dlogits = clipped.copy()
    dlogits[np.arange(n), y_true] -= 1
    dlogits /= n
    return loss, dlogits


def accuracy(probs: npt.NDArray[np.float64], y_true: npt.NDArray[np.int64]) -> float:
    """Accuratezza di classificazione.

    Args:
        probs: Probabilità ``(N, C)``.
        y_true: Etichette ``(N,)``.

    Returns:
        Frazione di predizioni corrette in ``[0, 1]``.

    Example:
        >>> import numpy as np
        >>> from svco.losses import accuracy
        >>> accuracy(np.array([[0.1, 0.9],[0.8, 0.2]]), np.array([1,0]))
        1.0
    """
    preds = np.argmax(probs, axis=1)
    return float(np.mean(preds == y_true))
