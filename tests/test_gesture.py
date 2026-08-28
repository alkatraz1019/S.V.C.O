from __future__ import annotations

import numpy as np

from svco.actions import GestureActionMapper
from svco.gesture_model import GestureNet, TrainerConfig
from svco.preprocessing import FramePreprocessor


def test_gesture_net_forward() -> None:
    net = GestureNet(num_classes=3, img_size=64)
    x = np.random.randn(2, 1, 64, 64).astype(np.float64)
    probs = net.predict_proba(x)
    assert probs.shape == (2, 3)


def test_trainer_one_epoch() -> None:
    net = GestureNet(num_classes=2, img_size=8)
    from svco.layers import Dense, Flatten, ReLU
    from svco.model import Sequential

    net.model = Sequential(
        layers=[
            Flatten(),
            Dense(in_features=64, out_features=8),
            ReLU(),
            Dense(in_features=8, out_features=2),
        ]
    )
    x = np.random.randn(8, 1, 8, 8).astype(np.float64)
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int64)
    hist = net.fit(x, y, config=TrainerConfig(epochs=1, batch_size=4, lr=0.01))
    assert "loss" in hist
    assert len(hist["loss"]) == 1


def test_preprocessor() -> None:
    pre = FramePreprocessor(size=32)
    frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    out = pre.process(frame)
    assert out.shape == (1, 1, 32, 32)
    assert out.dtype == np.float64


def test_action_mapper_cooldown() -> None:
    mapper = GestureActionMapper(cooldown=10.0)
    calls: list[str] = []
    mapper.register("fist", lambda: calls.append("fist"))
    assert mapper.trigger("fist") is True
    assert mapper.trigger("fist") is False
    assert calls == ["fist"]


def test_action_mapper_unknown() -> None:
    mapper = GestureActionMapper()
    assert mapper.trigger("unknown") is False
