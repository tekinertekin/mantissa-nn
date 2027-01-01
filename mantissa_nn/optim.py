"""Parameter updates for the training loops: SGD and Adam.

An optimizer is made once per ``fit`` and dropped afterwards, state included.
"""
from __future__ import annotations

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

    Keeps two running averages per parameter. Large arrays have them in bfloat16, half
    the memory; for small ones that saves nothing and costs 4% of the time.
    """

    BF16_FROM = 1 << 17                          # weights in the array
    BETA1, BETA2, EPS = 0.9, 0.999, 1e-8

    def __init__(self, layers, lr: float, steps: int | None = None):
        self._rate = _Rate(lr, steps)
        self._state = []                         # (W, dW, mean, square)
        for layer in layers:
            for name in layer.params:
                W = getattr(layer, name)
                kind = np.uint16 if W.size >= self.BF16_FROM else np.float32
                self._state.append((W, getattr(layer, "d" + name),
                                    np.zeros(W.shape, kind), np.zeros(W.shape, kind)))

    def step(self, backend) -> None:
        lr = self._rate.next()
        for W, dW, mean, square in self._state:
            update = (backend.adam_update_bf16 if mean.dtype == np.uint16
                      else backend.adam_update)
            update(W, dW, mean, square, W.size, self._rate.taken, lr,
                   self.BETA1, self.BETA2, self.EPS)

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
