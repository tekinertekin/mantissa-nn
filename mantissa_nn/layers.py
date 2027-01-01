"""Base neural-net layers: the ``Layer`` contract, Dense, Flatten.

These are the spatial-structure-free building blocks every model in the
family shares. Convolutional layers (Conv2D, MaxPool2D) are more specialized
and live in :mod:`mantissa_cnn.layers`, which builds on the ``Layer`` base and
the init/activation helpers here.

Layers own their parameters as float32 numpy arrays and are backend-agnostic:
``forward``/``backward`` receive a backend object (a ``mantissa.Mantissa``
instance or the :mod:`mantissa_nn._numpy_backend` module — identical call
signatures) and hand it caller-allocated buffers.

Memory: scratch is a :class:`Scratch` per purpose -- one block, as large as the
largest batch seen, with smaller batches (the epoch tail) getting a view of it.
Steady-state training allocates nothing.

- Z is kept only when the gradient needs it. For relu and identity it does not:
  y > 0 exactly when z > 0, so the backward pass is handed Y instead.
- ``forward(..., train=False)`` keeps neither the input nor anything else a
  backward pass would want.
- :func:`share_scratch` puts the training buffers of one model in one block, input
  gradients where outputs are no longer needed, and lets its layers take turns on two
  inference buffers. Models call it from build().

Parameter gradients (dW/db) are allocated once at build time.

Initialization (seeded via the rng handed to ``build``):
- relu -> He normal, std = sqrt(2/fan_in) (He, Zhang, Ren & Sun, 2015,
  "Delving Deep into Rectifiers", ICCV).
- tanh/sigmoid/identity -> Glorot uniform, limit sqrt(6/(fan_in+fan_out))
  (Glorot & Bengio, 2010, "Understanding the difficulty of training deep
  feedforward neural networks", AISTATS).
Biases start at zero.
"""
from __future__ import annotations

import numpy as np

from . import _numpy_backend as _ids

__all__ = ["Layer", "Dense", "Flatten", "Scratch", "share_scratch",
           "forget_momentum"]

_ACT_IDS = {
    "identity": _ids.IDENTITY,
    "relu": _ids.RELU,
    "sigmoid": _ids.SIGMOID,
    "tanh": _ids.TANH,
}


def _act_id(act: str) -> int:
    if act not in _ACT_IDS:
        raise ValueError(f"act must be one of {sorted(_ACT_IDS)}, got {act!r}")
    return _ACT_IDS[act]


_INIT_CHUNK = 1 << 16       # values drawn at a time; numpy draws them in float64


def _init_weights(rng, shape, fan_in, fan_out, act_id):
    w = np.empty(shape, dtype=np.float32)
    flat = w.reshape(-1)
    for start in range(0, flat.size, _INIT_CHUNK):
        part = flat[start:start + _INIT_CHUNK]
        if act_id == _ids.RELU:                  # He normal
            part[:] = rng.normal(0.0, np.sqrt(2.0 / fan_in), size=part.size)
        else:                                    # Glorot uniform
            limit = np.sqrt(6.0 / (fan_in + fan_out))
            part[:] = rng.uniform(-limit, limit, size=part.size)
    return w


def _grad_reads_z(act_id: int) -> bool:
    """False when act'(z) can be read off y = act(z)."""
    return act_id not in (_ids.IDENTITY, _ids.RELU)


class Scratch:
    """One reusable block of memory, handed out as arrays of any shape.

    The block grows to the largest request and never shrinks. Views are kept so
    that asking for the same shape returns the same object: the engine's Session
    looks pointers up by identity.
    """

    _MAX_VIEWS = 16

    def __init__(self, dtype=np.float32):
        self._dtype = dtype
        self.per_sample = 0         # the most values anyone will want per sample
        self._block = None
        self._views = {}

    def get(self, shape):
        view = self._views.get(shape)
        if view is None:
            size = int(np.prod(shape))
            if self._block is None or self._block.size < size:
                self._block = np.empty(max(size, shape[0] * self.per_sample),
                                       dtype=self._dtype)
                self._views.clear()
            elif len(self._views) >= self._MAX_VIEWS:
                self._views.clear()
            view = self._views[shape] = self._block[:size].reshape(shape)
        return view

    @property
    def nbytes(self) -> int:
        return 0 if self._block is None else self._block.nbytes


class _Arena:
    """One block of memory in which several buffers have fixed places."""

    def __init__(self):
        self.per_sample = 0
        self.block = np.empty(0, dtype=np.float32)

    def reserve(self, samples: int):
        if self.block.size < samples * self.per_sample:
            self.block = np.empty(samples * self.per_sample, dtype=np.float32)
        return self.block


class _Place(Scratch):
    """A Scratch whose memory is part of an arena, ``offset`` values per sample
    from its start."""

    def __init__(self, arena, size: int, offset: int):
        super().__init__()
        self._arena, self._size, self._offset = arena, size, offset

    def get(self, shape):
        view = self._views.get(shape)
        if view is None or self._block is not self._arena.block:
            count = int(np.prod(shape))
            samples = count // self._size
            block = self._arena.reserve(samples)
            if self._block is not block or len(self._views) >= self._MAX_VIEWS:
                self._views.clear()
                self._block = block
            at = samples * self._offset
            view = self._views[shape] = block[at:at + count].reshape(shape)
        return view


def _place(buffers):
    """Offsets for buffers given as (size, first, last), the two being the steps at
    which a buffer is written first and read last. Buffers in use at the same time
    must not overlap. Largest first, each into the lowest gap that holds it (greedy by
    size; Pisarchyk & Lee, 2020, arXiv:2001.03288). Returns (offsets, total size)."""
    offsets = [0] * len(buffers)
    placed = []                                  # (offset, end, first, last)
    for i in sorted(range(len(buffers)), key=lambda i: -buffers[i][0]):
        size, first, last = buffers[i]
        at = 0
        for start, end, f, l in sorted(placed):
            if f <= last and first <= l:         # in use at the same time
                if start - at >= size:
                    break
                at = max(at, end)
        offsets[i] = at
        placed.append((at, at + size, first, last))
    return offsets, max((end for _, end, _, _ in placed), default=0)


def share_scratch(layers) -> None:
    """Give the layers of a model common memory.

    For training, the outputs and the input gradients get places in one block. The
    outputs pile up on the way forward and are done with one by one on the way back,
    where each input gradient is needed only until the layer below has read it, so
    most gradients fit where outputs were. The backward pass therefore overwrites
    what the forward pass left.

    For inference, consecutive layers alternate between two buffers. Layers that only
    reshape pass their input through and own nothing."""
    layers = [layer for layer in layers if not layer.is_view]
    arena, infer = _Arena(), (Scratch(), Scratch())
    end = 2 * len(layers) - 1                    # layer i runs at i and at end - i
    owners, buffers = [], []
    for i, layer in enumerate(layers):
        layer._infer = infer[i % 2]
        wanted = [("_y", layer.out_shape, i, end - i)]
        if _grad_reads_z(getattr(layer, "act", _ids.IDENTITY)):
            wanted.append(("_z", layer.out_shape, i, end - i))
        if i > 0:                                # the first one's dX is never asked for
            wanted.append(("_dx", layer.in_shape, end - i, end - i + 1))
        for name, shape, first, last in wanted:
            size = int(np.prod(shape))
            owners.append((layer, name, size))
            buffers.append((-(-size // 16) * 16, first, last))   # whole cache lines
    offsets, arena.per_sample = _place(buffers)
    for (layer, name, size), offset in zip(owners, offsets):
        setattr(layer, name, _Place(arena, size, offset))


def forget_momentum(layers) -> None:
    """Drop every layer's velocity: the next step starts from rest."""
    for layer in layers:
        layer._velocity.clear()


class Layer:
    """Base: build(in_shape, rng) -> out_shape; forward/backward/step."""

    is_view = False     # True: output is the input's own memory, reshaped
    only_calls = False  # True: in training, all that changes from batch to batch happens
                        # in backend calls (see replay.py); not inherited
    params = ()         # names of the trained arrays; the gradient of W is dW

    def __init__(self):
        self._y, self._z = Scratch(), Scratch()
        self._dx, self._infer = Scratch(), Scratch()
        self._X = None              # input of the last training forward
        self._velocity = {}
        self.in_shape = None
        self.out_shape = None

    def build(self, in_shape, rng):
        raise NotImplementedError

    def param_count(self) -> int:
        return sum(getattr(self, name).size for name in self.params)

    def step(self, backend, lr: float, momentum: float = 0.0) -> None:
        """SGD on this layer's parameters: v = momentum * v + dW, W -= lr * v
        (Polyak, 1964, as PyTorch writes it). The
        velocities double the parameter memory and exist only if momentum does.
        """
        for name in self.params:
            W, dW = getattr(self, name), getattr(self, "d" + name)
            if not momentum:
                backend.sgd_update(W, dW, W.size, lr)
                continue
            v = self._velocity.get(name)
            if v is None:
                v = self._velocity[name] = np.zeros_like(W)
            backend.momentum_update(W, dW, v, W.size, lr, momentum)

    def _outputs(self, X, train: bool):
        """(Z, Y) buffers for a layer with an activation; Z is None when nothing
        will read it."""
        shape = (X.shape[0],) + self.out_shape
        if not train:
            self._X = None
            return None, self._infer.get(shape)
        self._X = X
        Z = self._z.get(shape) if _grad_reads_z(self.act) else None
        return Z, self._y.get(shape)

    def _saved(self, dY):
        """(X, Z) from the last training forward, for backward(). Z is really Y
        when the gradient can be read off it."""
        if self._X is None:
            raise RuntimeError(f"{type(self).__name__}.backward() needs a "
                               f"forward(train=True) first")
        n = self._X.shape[0]
        if dY.shape[0] != n:
            raise ValueError(f"{type(self).__name__}.backward(): got {dY.shape[0]} "
                             f"rows, the last forward had {n}")
        keep = self._z if _grad_reads_z(self.act) else self._y
        return self._X, keep.get((n,) + self.out_shape)


class Flatten(Layer):
    """(n, c, h, w) -> (n, c*h*w). Pure reshape of contiguous buffers — a
    view both ways, no copies, no scratch."""

    is_view = True
    only_calls = True

    def build(self, in_shape, rng):
        self.in_shape = tuple(in_shape)
        self.out_shape = (int(np.prod(in_shape)),)
        return self.out_shape

    def forward(self, X, backend, train: bool = True):
        return X.reshape(X.shape[0], -1)

    def backward(self, dY, backend, need_dx: bool = True):
        return dY.reshape((dY.shape[0],) + self.in_shape)


class Dense(Layer):
    """Fully connected: Y = act(X @ W^T + b). W: (units, in_dim) float32.

    The classifier head of a model ends with ``Dense(classes)`` — the
    default identity activation emits logits; softmax lives in the loss.
    """

    params = ("W", "b")
    only_calls = True

    def __init__(self, units: int, act: str = "identity"):
        super().__init__()
        self.units = int(units)
        self.act = _act_id(act)

    def build(self, in_shape, rng):
        if len(in_shape) != 1:
            raise ValueError(f"Dense needs flat input — add Flatten() before it "
                             f"(got in_shape {tuple(in_shape)})")
        self.in_shape = tuple(in_shape)
        in_dim = in_shape[0]
        self.W = _init_weights(rng, (self.units, in_dim),
                               in_dim, self.units, self.act)
        self.b = np.zeros(self.units, dtype=np.float32)
        self.dW = np.empty_like(self.W)
        self.db = np.empty_like(self.b)
        self.out_shape = (self.units,)
        return self.out_shape

    def forward(self, X, backend, train: bool = True):
        Z, Y = self._outputs(X, train)
        backend.linear_forward_batch(self.W, X, self.b, Z, Y, X.shape[0],
                                     self.units, self.in_shape[0], self.act)
        return Y

    def backward(self, dY, backend, need_dx: bool = True):
        X, Z = self._saved(dY)
        n = X.shape[0]
        dX = self._dx.get((n,) + self.in_shape) if need_dx else None
        backend.linear_backward_batch(self.W, X, Z, dY, self.dW, self.db, dX,
                                      n, self.units, self.in_shape[0], self.act)
        return dX
