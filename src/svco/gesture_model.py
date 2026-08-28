"""Modello CNN per gesture + loop di training.

Architettura di default (per 64x64x1)::

    Conv 16@5x5 + ReLU → MaxPool 2x2
    Conv 32@3x3 + ReLU → MaxPool 2x2
    Conv 64@3x3 + ReLU → MaxPool 2x2
    Flatten → Dense 128 + ReLU → Dense num_classes

Example:
    >>> import numpy as np
    >>> from svco.gesture_model import GestureNet, TrainerConfig
    >>> net = GestureNet(num_classes=3, img_size=64)
    >>> net.predict_proba(np.random.randn(2, 1, 64, 64)).shape
    (2, 3)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from svco.layers import Conv2D, Dense, Flatten, MaxPool2D, ReLU
from svco.model import Sequential
from svco.optimizers import Adam


def build_gesture_net(num_classes: int, img_size: int = 64) -> Sequential:
    """Costruisce la CNN gesture di default.

    Args:
        num_classes: Numero di classi gesture in output.
        img_size: Lato immagine (attualmente solo 64 supportato pienamente,
            altri valori usano comunque 8x8 dopo 3 pooling).

    Returns:
        Modello ``Sequential`` pronto per training.

    Example:
        >>> from svco.gesture_model import build_gesture_net
        >>> m = build_gesture_net(num_classes=5)
        >>> len(m.layers)
        13
    """
    _ = img_size
    model = Sequential(
        layers=[
            Conv2D(in_channels=1, out_channels=16, kernel_size=5, stride=1, padding=2),
            ReLU(),
            MaxPool2D(kernel_size=2, stride=2),
            Conv2D(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1),
            ReLU(),
            MaxPool2D(kernel_size=2, stride=2),
            Conv2D(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1),
            ReLU(),
            MaxPool2D(kernel_size=2, stride=2),
            Flatten(),
            Dense(in_features=64 * 8 * 8, out_features=128),
            ReLU(),
            Dense(in_features=128, out_features=num_classes),
        ]
    )
    return model


@dataclass
class TrainerConfig:
    """Config per training.

    Attributes:
        epochs: Numero epoche.
        batch_size: Dimensione batch.
        lr: Learning rate Adam.
        augment: Se True, applica augmentazione (non ancora integrata nel fit).

    Example:
        >>> from svco.gesture_model import TrainerConfig
        >>> cfg = TrainerConfig(epochs=5, batch_size=16, lr=0.001)
        >>> cfg.epochs
        5
    """

    epochs: int = 20
    batch_size: int = 32
    lr: float = 0.001
    augment: bool = True


@dataclass
class GestureNet:
    """Wrapper alto livello per training/inferenza gesture.

    Attributes:
        num_classes: Numero classi.
        img_size: Lato immagine.
        model: Modello sequenziale sottostante (auto-creato se None).
        class_names: Nomi classi opzionali per mapping indice→nome.

    Example:
        >>> from svco.gesture_model import GestureNet
        >>> net = GestureNet(num_classes=2, img_size=8)
        >>> net.class_names = ["fist", "open"]
    """

    num_classes: int
    img_size: int = 64
    model: Sequential = None  # type: ignore[assignment]
    class_names: list[str] | None = None

    def __post_init__(self) -> None:
        if self.model is None:
            self.model = build_gesture_net(self.num_classes, self.img_size)

    def fit(
        self,
        x_train: npt.NDArray[np.float64],
        y_train: npt.NDArray[np.int64],
        x_val: npt.NDArray[np.float64] | None = None,
        y_val: npt.NDArray[np.int64] | None = None,
        config: TrainerConfig | None = None,
    ) -> dict[str, list[float]]:
        """Allena la rete con Adam.

        Args:
            x_train: Training batch ``(N, 1, H, W)``.
            y_train: Etichette training ``(N,)``.
            x_val: Validation batch opzionale.
            y_val: Etichette validation opzionali.
            config: Config training (default: ``TrainerConfig()``).

        Returns:
            History dict con chiavi ``loss``, ``acc``, ``val_loss``, ``val_acc``.

        Example:
            >>> h = {"loss": [0.5], "acc": [0.9]}
            >>> "loss" in h
            True
        """
        if config is None:
            config = TrainerConfig()
        opt = Adam(lr=config.lr)
        history: dict[str, list[float]] = {"loss": [], "acc": [], "val_loss": [], "val_acc": []}
        n = x_train.shape[0]
        for epoch in range(config.epochs):
            perm = np.random.permutation(n)
            x_train, y_train = x_train[perm], y_train[perm]
            epoch_loss = 0.0
            epoch_acc = 0.0
            batches = 0
            for i in range(0, n, config.batch_size):
                xb = x_train[i : i + config.batch_size]
                yb = y_train[i : i + config.batch_size]
                loss, acc = self.model.compute_loss_and_grad(xb, yb)
                for pid, (param, grad) in enumerate(self.model.params_and_grads()):
                    opt.step(pid, param, grad)
                epoch_loss += loss
                epoch_acc += acc
                batches += 1
            avg_loss = epoch_loss / max(batches, 1)
            avg_acc = epoch_acc / max(batches, 1)
            history["loss"].append(avg_loss)
            history["acc"].append(avg_acc)
            if x_val is not None and y_val is not None:
                logits = self.model.forward(x_val)
                from svco.activations import softmax
                from svco.losses import accuracy, cross_entropy_loss

                probs = softmax(logits)
                v_loss, _ = cross_entropy_loss(probs, y_val)
                v_acc = accuracy(probs, y_val)
                history["val_loss"].append(v_loss)
                history["val_acc"].append(v_acc)
                msg = (
                    f"epoch {epoch+1}/{config.epochs} loss={avg_loss:.4f} "
                    f"acc={avg_acc:.4f} val_loss={v_loss:.4f} val_acc={v_acc:.4f}"
                )
                print(msg)
            else:
                print(f"epoch {epoch+1}/{config.epochs} loss={avg_loss:.4f} acc={avg_acc:.4f}")
        return history

    def predict(self, x: npt.NDArray[np.float64]) -> npt.NDArray[np.int64]:
        """Predice classe.

        Args:
            x: Batch ``(N, 1, H, W)``.

        Returns:
            Vettore ``(N,)`` indici.
        """
        return self.model.predict(x)

    def predict_proba(self, x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Probabilità per classe.

        Args:
            x: Batch ``(N, 1, H, W)``.

        Returns:
            Matrice ``(N, C)``.
        """
        return self.model.predict_proba(x)

    def save(self, path: str) -> None:
        """Salva pesi.

        Args:
            path: File ``.npz``.
        """
        self.model.save(path)

    def load(self, path: str) -> None:
        """Carica pesi.

        Args:
            path: File ``.npz``.

        Raises:
            FileNotFoundError: Se file non esiste.
        """
        self.model.load(path)
