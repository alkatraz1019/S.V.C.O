"""Funzioni di attivazione pure NumPy per la rete S.V.C.O.

Questo modulo implementa attivazioni e relative derivate usate
dai layer. Tutte le funzioni operano su ``np.float64`` e sono
pensate per essere ``mypy --strict`` compliant.

Example:
    >>> import numpy as np
    >>> from svco.activations import relu, softmax
    >>> relu(np.array([[-1.0, 2.0]]))
    array([[0., 2.]])
    >>> round(float(softmax(np.array([[1.0, 2.0, 3.0]])).sum()), 5)
    1.0
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt


def relu(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Applica ReLU element-wise.

    Args:
        x: Tensore di input di forma arbitraria.

    Returns:
        Tensore della stessa forma di ``x`` con valori negativi azzerati.

    Example:
        >>> import numpy as np
        >>> from svco.activations import relu
        >>> relu(np.array([[-1.0, 0.0, 2.5]]))
        array([[0. , 0. , 2.5]])
    """
    return np.maximum(0.0, x)


def relu_backward(
    dout: npt.NDArray[np.float64], cache: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Gradiente di ReLU per backprop.

    Args:
        dout: Gradiente upstream (stessa forma di ``cache``).
        cache: Input originale salvato in forward (``x``).

    Returns:
        Gradiente rispetto all'input, con zero dove ``cache <= 0``.

    Example:
        >>> import numpy as np
        >>> from svco.activations import relu_backward
        >>> relu_backward(np.array([[1.0, 1.0]]), np.array([[-1.0, 2.0]]))
        array([[0., 1.]])
    """
    dx = dout.copy()
    dx[cache <= 0] = 0
    return dx


def softmax(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Softmax numericamente stabile su righe (axis=1).

    Args:
        x: Logits di forma ``(N, C)``.

    Returns:
        Probabilità di forma ``(N, C)`` che sommano a 1 per riga.

    Example:
        >>> import numpy as np
        >>> from svco.activations import softmax
        >>> softmax(np.array([[1.0, 1.0]]))
        array([[0.5, 0.5]])
    """
    shifted = x - np.max(x, axis=1, keepdims=True)
    e = np.exp(shifted)
    return e / np.sum(e, axis=1, keepdims=True)


def sigmoid(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Sigmoide con clipping per stabilità numerica.

    Args:
        x: Input di forma arbitraria.

    Returns:
        Valori in ``(0, 1)`` della stessa forma di ``x``.

    Example:
        >>> import numpy as np
        >>> from svco.activations import sigmoid
        >>> float(sigmoid(np.array([[0.0]]))[0, 0])
        0.5
    """
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))
