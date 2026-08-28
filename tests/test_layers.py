from __future__ import annotations

import numpy as np

from svco.activations import relu, softmax
from svco.layers import Conv2D, Dense, Flatten, MaxPool2D, ReLU
from svco.losses import accuracy, cross_entropy_loss
from svco.model import Sequential


def test_relu_forward() -> None:
    x = np.array([[-1.0, 2.0], [0.0, -3.0]], dtype=np.float64)
    assert np.allclose(relu(x), np.array([[0, 2], [0, 0]], dtype=np.float64))


def test_softmax_sums_to_one() -> None:
    x = np.array([[1.0, 2.0, 3.0]], dtype=np.float64)
    p = softmax(x)
    assert abs(float(np.sum(p)) - 1.0) < 1e-6


def test_dense_forward_backward() -> None:
    layer = Dense(in_features=4, out_features=2)
    x = np.random.randn(3, 4).astype(np.float64)
    out = layer.forward(x)
    assert out.shape == (3, 2)
    dout = np.ones_like(out)
    dx = layer.backward(dout)
    assert dx.shape == (3, 4)
    assert layer.d_weights.shape == (4, 2)


def test_conv_forward_shape() -> None:
    conv = Conv2D(in_channels=1, out_channels=4, kernel_size=3, padding=1)
    x = np.random.randn(2, 1, 8, 8).astype(np.float64)
    out = conv.forward(x)
    assert out.shape == (2, 4, 8, 8)
    dx = conv.backward(np.ones_like(out))
    assert dx.shape == x.shape


def test_pool_forward() -> None:
    pool = MaxPool2D(kernel_size=2, stride=2)
    x = np.random.randn(2, 3, 8, 8).astype(np.float64)
    out = pool.forward(x)
    assert out.shape == (2, 3, 4, 4)
    dx = pool.backward(np.ones_like(out))
    assert dx.shape == x.shape


def test_sequential_predict() -> None:
    model = Sequential(layers=[Dense(4, 8), ReLU(), Dense(8, 3)])
    x = np.random.randn(5, 4).astype(np.float64)
    probs = model.predict_proba(x)
    assert probs.shape == (5, 3)
    assert abs(float(np.sum(probs[0])) - 1.0) < 1e-6


def test_flatten() -> None:
    f = Flatten()
    x = np.random.randn(2, 3, 4, 4).astype(np.float64)
    out = f.forward(x)
    assert out.shape == (2, 48)
    assert f.backward(out).shape == x.shape


def test_cross_entropy() -> None:
    probs = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]], dtype=np.float64)
    y = np.array([0, 1], dtype=np.int64)
    loss, grad = cross_entropy_loss(probs, y)
    assert loss > 0
    assert grad.shape == probs.shape
    assert accuracy(probs, y) == 1.0
