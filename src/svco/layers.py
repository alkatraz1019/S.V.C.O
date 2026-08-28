"""Layer neurali implementati da zero (forward + backward manuali).

Tutti i layer seguono l'interfaccia ``Layer`` e sono ``mypy --strict`` compliant.
I pesi sono inizializzati con He initialization.

Example:
    >>> import numpy as np
    >>> from svco.layers import Dense, ReLU
    >>> dense = Dense(in_features=4, out_features=2)
    >>> out = dense.forward(np.random.randn(3, 4))
    >>> out.shape
    (3, 2)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from svco.activations import relu, relu_backward


class Layer(ABC):
    """Interfaccia base per tutti i layer."""

    @abstractmethod
    def forward(self, x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Forward pass.

        Args:
            x: Input batch.

        Returns:
            Output batch.
        """
        ...

    @abstractmethod
    def backward(self, dout: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Backward pass.

        Args:
            dout: Gradiente upstream.

        Returns:
            Gradiente rispetto all'input.
        """
        ...

    @abstractmethod
    def params_and_grads(self) -> list[tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]]:
        """Ritorna lista di (parametro, gradiente)."""
        ...


@dataclass
class Dense(Layer):
    """Layer fully-connected.

    Attributes:
        in_features: Dimensione input.
        out_features: Dimensione output.
        weights: Matrice ``(in_features, out_features)`` (He init).
        bias: Vettore ``(out_features,)`` inizializzato a zero.
        d_weights: Gradiente pesi.
        d_bias: Gradiente bias.

    Example:
        >>> import numpy as np
        >>> from svco.layers import Dense
        >>> l = Dense(3, 2)
        >>> l.forward(np.ones((1, 3))).shape
        (1, 2)
    """

    in_features: int
    out_features: int
    weights: npt.NDArray[np.float64] = field(init=False)
    bias: npt.NDArray[np.float64] = field(init=False)
    d_weights: npt.NDArray[np.float64] = field(init=False)
    d_bias: npt.NDArray[np.float64] = field(init=False)
    _cache: npt.NDArray[np.float64] | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        scale = np.sqrt(2.0 / self.in_features)
        self.weights = (
            np.random.randn(self.in_features, self.out_features).astype(np.float64) * scale
        )
        self.bias = np.zeros(self.out_features, dtype=np.float64)
        self.d_weights = np.zeros_like(self.weights)
        self.d_bias = np.zeros_like(self.bias)

    def forward(self, x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Applica ``x @ W + b``.

        Args:
            x: Input ``(N, in_features)``.

        Returns:
            Output ``(N, out_features)``.
        """
        self._cache = x
        return x @ self.weights + self.bias

    def backward(self, dout: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Calcola gradienti e propaga.

        Args:
            dout: Gradiente upstream ``(N, out_features)``.

        Returns:
            Gradiente ``(N, in_features)``.
        """
        assert self._cache is not None
        x = self._cache
        self.d_weights = x.T @ dout
        self.d_bias = np.sum(dout, axis=0)
        return dout @ self.weights.T

    def params_and_grads(self) -> list[tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]]:
        return [(self.weights, self.d_weights), (self.bias, self.d_bias)]


@dataclass
class ReLU(Layer):
    """Attivazione ReLU.

    Example:
        >>> import numpy as np
        >>> from svco.layers import ReLU
        >>> ReLU().forward(np.array([[-1.0, 2.0]]))
        array([[0., 2.]])
    """

    _cache: npt.NDArray[np.float64] | None = field(default=None, init=False)

    def forward(self, x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Forward ReLU.

        Args:
            x: Input arbitrario.

        Returns:
            Output con negativi azzerati.
        """
        self._cache = x
        return relu(x)

    def backward(self, dout: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Backward ReLU.

        Args:
            dout: Gradiente upstream.

        Returns:
            Gradiente mascherato dove ``x <= 0``.
        """
        assert self._cache is not None
        return relu_backward(dout, self._cache)

    def params_and_grads(self) -> list[tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]]:
        return []


@dataclass
class Flatten(Layer):
    """Appiattisce ``(N, C, H, W)`` → ``(N, C*H*W)``.

    Example:
        >>> import numpy as np
        >>> from svco.layers import Flatten
        >>> Flatten().forward(np.zeros((2, 3, 4, 4))).shape
        (2, 48)
    """

    _input_shape: tuple[int, ...] | None = field(default=None, init=False)

    def forward(self, x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Appiattisce eccetto batch.

        Args:
            x: Input ``(N, ...)``.

        Returns:
            Output ``(N, -1)``.
        """
        self._input_shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, dout: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Ripristina forma originale.

        Args:
            dout: Gradiente ``(N, -1)``.

        Returns:
            Gradiente ``(N, C, H, W)``.
        """
        assert self._input_shape is not None
        return dout.reshape(self._input_shape)

    def params_and_grads(self) -> list[tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]]:
        return []


@dataclass
class Conv2D(Layer):
    """Convoluzione 2D con stride/padding.

    Attributes:
        in_channels: Canali input.
        out_channels: Numero filtri.
        kernel_size: Lato kernel quadrato.
        stride: Passo convoluzione.
        padding: Padding zero su H/W.

    Example:
        >>> import numpy as np
        >>> from svco.layers import Conv2D
        >>> c = Conv2D(1, 4, kernel_size=3, padding=1)
        >>> c.forward(np.random.randn(2, 1, 8, 8)).shape
        (2, 4, 8, 8)
    """

    in_channels: int
    out_channels: int
    kernel_size: int = 3
    stride: int = 1
    padding: int = 1
    weights: npt.NDArray[np.float64] = field(init=False)
    bias: npt.NDArray[np.float64] = field(init=False)
    d_weights: npt.NDArray[np.float64] = field(init=False)
    d_bias: npt.NDArray[np.float64] = field(init=False)
    _cache: npt.NDArray[np.float64] | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        scale = np.sqrt(2.0 / (self.in_channels * self.kernel_size * self.kernel_size))
        self.weights = (
            np.random.randn(
                self.out_channels, self.in_channels, self.kernel_size, self.kernel_size
            ).astype(np.float64)
            * scale
        )
        self.bias = np.zeros(self.out_channels, dtype=np.float64)
        self.d_weights = np.zeros_like(self.weights)
        self.d_bias = np.zeros_like(self.bias)

    def forward(self, x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Convoluzione forward.

        Args:
            x: Input ``(N, C_in, H, W)``.

        Returns:
            Output ``(N, C_out, H_out, W_out)``.
        """
        self._cache = x
        n, _, h, w = x.shape
        kh = self.kernel_size
        ph = self.padding
        sh = self.stride
        x_padded = np.pad(x, ((0, 0), (0, 0), (ph, ph), (ph, ph)))
        out_h = (h + 2 * ph - kh) // sh + 1
        out_w = (w + 2 * ph - kh) // sh + 1
        out = np.zeros((n, self.out_channels, out_h, out_w), dtype=np.float64)
        for i in range(out_h):
            for j in range(out_w):
                patch = x_padded[:, :, i * sh : i * sh + kh, j * sh : j * sh + kh]
                for oc in range(self.out_channels):
                    out[:, oc, i, j] = (
                        np.sum(patch * self.weights[oc], axis=(1, 2, 3)) + self.bias[oc]
                    )
        return out

    def backward(self, dout: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Backward convoluzione.

        Args:
            dout: Gradiente ``(N, C_out, H_out, W_out)``.

        Returns:
            Gradiente ``(N, C_in, H, W)``.
        """
        assert self._cache is not None
        x = self._cache
        n, _, h, w = x.shape
        kh = self.kernel_size
        ph = self.padding
        sh = self.stride
        x_padded = np.pad(x, ((0, 0), (0, 0), (ph, ph), (ph, ph)))
        dx_padded = np.zeros_like(x_padded)
        self.d_weights = np.zeros_like(self.weights)
        self.d_bias = np.sum(dout, axis=(0, 2, 3))
        _, _, out_h, out_w = dout.shape
        for i in range(out_h):
            for j in range(out_w):
                patch = x_padded[:, :, i * sh : i * sh + kh, j * sh : j * sh + kh]
                for oc in range(self.out_channels):
                    self.d_weights[oc] += np.sum(
                        patch * dout[:, oc, i, j][:, None, None, None], axis=0
                    )
                    dx_padded[:, :, i * sh : i * sh + kh, j * sh : j * sh + kh] += (
                        self.weights[oc] * dout[:, oc, i, j][:, None, None, None]
                    )
        if ph > 0:
            return dx_padded[:, :, ph:-ph, ph:-ph]
        return dx_padded

    def params_and_grads(self) -> list[tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]]:
        return [(self.weights, self.d_weights), (self.bias, self.d_bias)]


@dataclass
class MaxPool2D(Layer):
    """Max pooling 2D.

    Attributes:
        kernel_size: Lato finestra pooling.
        stride: Passo pooling.

    Example:
        >>> import numpy as np
        >>> from svco.layers import MaxPool2D
        >>> MaxPool2D(2, 2).forward(np.random.randn(2, 3, 8, 8)).shape
        (2, 3, 4, 4)
    """

    kernel_size: int = 2
    stride: int = 2
    _cache: tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]] | None = field(
        default=None, init=False
    )

    def forward(self, x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Forward max-pool.

        Args:
            x: Input ``(N, C, H, W)``.

        Returns:
            Output ``(N, C, H_out, W_out)``.
        """
        n, c, h, w = x.shape
        out_h = (h - self.kernel_size) // self.stride + 1
        out_w = (w - self.kernel_size) // self.stride + 1
        out = np.zeros((n, c, out_h, out_w), dtype=np.float64)
        mask = np.zeros((n, c, out_h, out_w), dtype=np.int64)
        for i in range(out_h):
            for j in range(out_w):
                patch = x[
                    :,
                    :,
                    i * self.stride : i * self.stride + self.kernel_size,
                    j * self.stride : j * self.stride + self.kernel_size,
                ]
                patch_flat = patch.reshape(n, c, -1)
                idx = np.argmax(patch_flat, axis=2)
                out[:, :, i, j] = np.take_along_axis(patch_flat, idx[:, :, None], axis=2).squeeze(2)
                mask[:, :, i, j] = idx
        self._cache = (x, mask)
        return out

    def backward(self, dout: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Backward max-pool (instrada gradiente al max).

        Args:
            dout: Gradiente ``(N, C, H_out, W_out)``.

        Returns:
            Gradiente ``(N, C, H, W)`` con zero ovunque tranne sui max.
        """
        assert self._cache is not None
        x, mask = self._cache
        n, c, h, w = x.shape
        _, _, out_h, out_w = dout.shape
        dx = np.zeros_like(x)
        for i in range(out_h):
            for j in range(out_w):
                for b in range(n):
                    for ch in range(c):
                        k = int(mask[b, ch, i, j])
                        kh = k // self.kernel_size
                        kw = k % self.kernel_size
                        dx[b, ch, i * self.stride + kh, j * self.stride + kw] += dout[b, ch, i, j]
        return dx

    def params_and_grads(self) -> list[tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]]:
        return []
