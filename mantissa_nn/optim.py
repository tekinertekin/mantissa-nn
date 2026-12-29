"""Parameter updates for the training loops: SGD and Adam.

An optimizer is made once per ``fit`` and dropped afterwards, state included.
"""
from __future__ import annotations

import math

import numpy as np

from .layers import forget_momentum

__all__ = ["SGD", "Adam", "make_optimizer"]


class SGD:
    """Plain or with momentum. With momentum the update is ``Layer.step``; without
    it all parameters go to the backend in one call."""

    def __init__(self, layers, lr: float, momentum: float = 0.0):
        self.layers, self.lr, self.momentum = layers, lr, momentum
        forget_momentum(layers)
        self._W = [getattr(layer, name) for layer in layers for name in layer.params]
        self._dW = [getattr(layer, "d" + name) for layer in layers for name in layer.params]

    def step(self, backend) -> None:
        if not self.momentum:
            backend.sgd_update_list(self._W, self._dW, self.lr)
            return
        for layer in self.layers:
            layer.step(backend, self.lr, self.momentum)

    def close(self) -> None:
        forget_momentum(self.layers)


class Adam:
    """Kingma & Ba (2015), "Adam: A Method for Stochastic Optimization",
    Algorithm 1 with its default constants.

    Keeps two running averages per parameter, so the parameters take three times
    their memory while training. Works through each array in pieces that fit in
    cache, which also keeps the temporaries small.
    """

    BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
    _CHUNK = 1 << 13

    def __init__(self, layers, lr: float):
        self.lr = lr
        self._t = 0
        self._state = []
        for layer in layers:
            for name in layer.params:
                W = getattr(layer, name)
                self._state.append((W.reshape(-1), getattr(layer, "d" + name).reshape(-1),
                                    np.zeros(W.size, np.float32), np.zeros(W.size, np.float32)))
        self._a = np.empty(self._CHUNK, np.float32)
        self._b = np.empty(self._CHUNK, np.float32)

    def step(self, backend) -> None:
        self._t += 1
        rate = self.lr / (1 - self.BETA1 ** self._t)
        # math, not np: a np.float64 would turn every chunk into float64 and back
        unbias = 1 / math.sqrt(1 - self.BETA2 ** self._t)
        for arrays in self._state:
            for start in range(0, arrays[0].size, self._CHUNK):
                W, g, mean, square = (a[start:start + self._CHUNK] for a in arrays)
                a, b = self._a[:W.size], self._b[:W.size]
                mean *= self.BETA1
                mean += np.multiply(g, 1 - self.BETA1, out=a)
                square *= self.BETA2
                np.multiply(g, g, out=a)
                a *= 1 - self.BETA2
                square += a
                np.sqrt(square, out=b)
                b *= unbias
                b += self.EPS
                np.multiply(mean, rate, out=a)
                a /= b
                W -= a

    def close(self) -> None:
        self._state.clear()


def make_optimizer(name: str, layers, lr: float, momentum: float = 0.0):
    if name == "sgd":
        return SGD(layers, lr, momentum)
    if name == "adam":
        if momentum:
            raise ValueError("momentum is for optimizer='sgd'; Adam has its own")
        forget_momentum(layers)              # an interrupted fit may have left some
        return Adam(layers, lr)
    raise ValueError(f"optimizer must be 'sgd' or 'adam', got {name!r}")
