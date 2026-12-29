"""Parameter updates for the training loops: SGD and Adam.

An optimizer is made once per ``fit`` and dropped afterwards, state included.
"""
from __future__ import annotations

import math

import numpy as np

from .layers import forget_momentum

__all__ = ["SGD", "Adam", "make_optimizer", "ramp"]


def ramp(step: int, steps: int) -> float:
    """Share of the learning rate at a step, counted from 1: up over the first 5% of
    training, level until the middle, then straight down to almost nothing.

    Large first steps of Adam can switch off relu units for good, which the rise
    prevents; the fall lets the weights settle (Goyal et al., 2017, for the first
    half; Smith & Topin, 2018, for the shape as a whole)."""
    if step > steps:
        raise RuntimeError(f"step {step} of a training planned for {steps}")
    return min(step / (0.05 * steps), 1.0, 2.0 * (1.0 - (step - 1) / steps))


class _Rate:
    """The learning rate of every step in turn: fixed, or on the ramp when the number
    of steps is known."""

    def __init__(self, lr: float, steps: int | None):
        self.lr, self.steps, self.taken = lr, steps, 0

    def next(self) -> float:
        self.taken += 1
        return self.lr if self.steps is None else self.lr * ramp(self.taken, self.steps)


class SGD:
    """Plain or with momentum. With momentum the update is ``Layer.step``; without
    it all parameters go to the backend in one call."""

    def __init__(self, layers, lr: float, momentum: float = 0.0,
                 steps: int | None = None):
        self.layers, self.momentum = layers, momentum
        self._rate = _Rate(lr, steps)
        forget_momentum(layers)
        self._W = [getattr(layer, name) for layer in layers for name in layer.params]
        self._dW = [getattr(layer, "d" + name) for layer in layers for name in layer.params]

    def step(self, backend) -> None:
        lr = self._rate.next()
        if not self.momentum:
            backend.sgd_update_list(self._W, self._dW, lr)
            return
        for layer in self.layers:
            layer.step(backend, lr, self.momentum)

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

    def __init__(self, layers, lr: float, steps: int | None = None):
        self._rate = _Rate(lr, steps)
        self._state = []
        for layer in layers:
            for name in layer.params:
                W = getattr(layer, name)
                self._state.append((W.reshape(-1), getattr(layer, "d" + name).reshape(-1),
                                    np.zeros(W.size, np.float32), np.zeros(W.size, np.float32)))
        self._a = np.empty(self._CHUNK, np.float32)
        self._b = np.empty(self._CHUNK, np.float32)

    def step(self, backend) -> None:
        lr, t = self._rate.next(), self._rate.taken
        rate = lr / (1 - self.BETA1 ** t)
        # math, not np: a np.float64 would turn every chunk into float64 and back
        unbias = 1 / math.sqrt(1 - self.BETA2 ** t)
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


def make_optimizer(name: str, layers, lr: float, momentum: float = 0.0,
                   steps: int | None = None):
    """``steps`` puts the learning rate on the :func:`ramp`; it is the number of
    times step() will be called."""
    if name == "sgd":
        return SGD(layers, lr, momentum, steps)
    if name == "adam":
        if momentum:
            raise ValueError("momentum is for optimizer='sgd'; Adam has its own")
        forget_momentum(layers)              # an interrupted fit may have left some
        return Adam(layers, lr, steps)
    raise ValueError(f"optimizer must be 'sgd' or 'adam', got {name!r}")
