"""Ottimizzatori SGD e Adam implementati da zero.

Entrambi operano in-place sui parametri NumPy. Lo stato è
per-parametro (dict indicizzato da ``param_id``).

Example:
    >>> import numpy as np
    >>> from svco.optimizers import Adam
    >>> param = np.array([1.0, 2.0])
    >>> grad = np.array([0.1, 0.2])
    >>> opt = Adam(lr=0.001)
    >>> opt.step(0, param, grad)
    >>> bool(param[0] != 1.0)
    True
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt


@dataclass
class SGD:
    """SGD con momentum.

    Attributes:
        lr: Learning rate.
        momentum: Fattore di momentum ``[0, 1)``.
        velocity: Stato per-parametro (inizializzato lazy).

    Example:
        >>> from svco.optimizers import SGD
        >>> import numpy as np
        >>> sgd = SGD(lr=0.01, momentum=0.9)
        >>> p = np.array([1.0])
        >>> sgd.step(0, p, np.array([1.0]))
    """

    lr: float = 0.01
    momentum: float = 0.9
    velocity: dict[int, npt.NDArray[np.float64]] = field(default_factory=dict)

    def step(
        self, param_id: int, param: npt.NDArray[np.float64], grad: npt.NDArray[np.float64]
    ) -> None:
        """Aggiorna ``param`` in-place.

        Args:
            param_id: ID univoco del parametro (es. indice in ``params_and_grads``).
            param: Tensore parametro da aggiornare.
            grad: Gradiente della stessa forma di ``param``.
        """
        if param_id not in self.velocity:
            self.velocity[param_id] = np.zeros_like(param)
        v = self.velocity[param_id]
        v *= self.momentum
        v -= self.lr * grad
        param += v


@dataclass
class Adam:
    """Adam optimizer.

    Attributes:
        lr: Learning rate.
        beta1: Decadimento primo momento.
        beta2: Decadimento secondo momento.
        eps: Termine di stabilità numerica.
        t: Contatore step globali.
        m: Primo momento per-parametro.
        v: Secondo momento per-parametro.

    Example:
        >>> from svco.optimizers import Adam
        >>> import numpy as np
        >>> adam = Adam(lr=0.001)
        >>> p = np.zeros(2)
        >>> adam.step(1, p, np.ones(2))
    """

    lr: float = 0.001
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    t: int = 0
    m: dict[int, npt.NDArray[np.float64]] = field(default_factory=dict)
    v: dict[int, npt.NDArray[np.float64]] = field(default_factory=dict)

    def step(
        self, param_id: int, param: npt.NDArray[np.float64], grad: npt.NDArray[np.float64]
    ) -> None:
        """Aggiorna ``param`` con stima adattiva dei momenti.

        Args:
            param_id: ID univoco del parametro.
            param: Tensore parametro da aggiornare in-place.
            grad: Gradiente corrente.
        """
        self.t += 1
        if param_id not in self.m:
            self.m[param_id] = np.zeros_like(param)
            self.v[param_id] = np.zeros_like(param)
        m = self.m[param_id]
        v = self.v[param_id]
        m[:] = self.beta1 * m + (1 - self.beta1) * grad
        v[:] = self.beta2 * v + (1 - self.beta2) * (grad * grad)
        m_hat = m / (1 - self.beta1**self.t)
        v_hat = v / (1 - self.beta2**self.t)
        param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
