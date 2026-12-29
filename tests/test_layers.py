"""Shape propagation and scratch reuse for the base layers (Dense, Flatten).
All on the numpy backend — no engine needed."""
import weakref

import numpy as np
import pytest

from mantissa_nn import _numpy_backend as B
from mantissa_nn.layers import (Dense, Flatten, Layer, forget_momentum,
                                _place, share_scratch)


def _built(layer, in_shape, seed=0):
    layer.build(in_shape, np.random.default_rng(seed))
    return layer


def test_flatten_roundtrip():
    fl = _built(Flatten(), (16, 5, 5))
    assert fl.out_shape == (400,)
    X = np.random.default_rng(3).normal(size=(2, 16, 5, 5)).astype(np.float32)
    Y = fl.forward(X, B)
    assert Y.shape == (2, 400)
    assert np.array_equal(fl.backward(Y, B), X)


def test_dense_shapes_and_flat_input_required():
    d = _built(Dense(120, act="relu"), (400,))
    assert d.W.shape == (120, 400) and d.out_shape == (120,)
    X = np.random.default_rng(4).normal(size=(5, 400)).astype(np.float32)
    assert d.forward(X, B).shape == (5, 120)
    with pytest.raises(ValueError, match="Flatten"):
        Dense(10).build((16, 5, 5), np.random.default_rng(0))


def test_dense_backward_shapes_and_param_count():
    d = _built(Dense(8), (5,))
    assert d.param_count() == 8 * 5 + 8
    X = np.random.default_rng(0).normal(size=(4, 5)).astype(np.float32)
    Y = d.forward(X, B)
    dX = d.backward(np.ones_like(Y), B)
    assert dX.shape == (4, 5)
    assert d.dW.shape == d.W.shape and d.db.shape == d.b.shape


def test_dense_rejects_bad_activation():
    with pytest.raises(ValueError, match="act must be one of"):
        Dense(4, act="softmax")


def _data(n, d, seed=5):
    return np.random.default_rng(seed).normal(size=(n, d)).astype(np.float32)


def test_scratch_reused_across_batches():
    d = _built(Dense(6), (8,))
    X = _data(6, 8)
    Y = d.forward(X, B)
    assert d.forward(X, B) is Y                        # same Y buffer
    assert d.backward(Y, B) is d.backward(Y, B)        # same dX buffer


def test_smaller_batches_use_the_same_memory():
    d = _built(Dense(6, act="tanh"), (8,))
    big = d.forward(_data(32, 8), B)
    held = d._y.nbytes + d._z.nbytes
    for n in range(1, 32):
        assert np.shares_memory(d.forward(_data(n, 8), B), big)
    assert d._y.nbytes + d._z.nbytes == held


@pytest.mark.parametrize("act", ["identity", "relu", "tanh", "sigmoid"])
def test_gradient_does_not_depend_on_which_buffer_is_kept(act):
    d = _built(Dense(6, act=act), (8,))
    X, dY = _data(5, 8), _data(5, 6, seed=9)
    Z, Y = np.empty((5, 6), np.float32), np.empty((5, 6), np.float32)
    B.linear_forward_batch(d.W, X, d.b, Z, Y, 5, 6, 8, d.act)
    dW, db, dX = np.empty_like(d.W), np.empty_like(d.b), np.empty_like(X)
    B.linear_backward_batch(d.W, X, Z, dY, dW, db, dX, 5, 6, 8, d.act)

    assert np.array_equal(d.forward(X, B), Y)
    assert np.array_equal(d.backward(dY, B), dX)
    assert np.array_equal(d.dW, dW) and np.array_equal(d.db, db)
    assert (d._z.nbytes == 0) == (act in ("identity", "relu"))


def test_inference_keeps_nothing():
    d = _built(Dense(6, act="tanh"), (8,))
    X = _data(4, 8)
    want = d.forward(X, B).copy()
    ref = weakref.ref(X)
    assert np.array_equal(d.forward(X, B, train=False), want)
    del X
    assert ref() is None
    with pytest.raises(RuntimeError, match="forward"):
        d.backward(want, B)


def test_backward_rejects_another_batch_size():
    d = _built(Dense(6), (8,))
    d.forward(_data(4, 8), B)
    with pytest.raises(ValueError, match="last forward had 4"):
        d.backward(_data(3, 6), B)


def test_shared_scratch_gives_the_same_gradients():
    def run(shared):
        layers = [Dense(7, act="relu"), Dense(5, act="tanh"), Flatten(),
                  Dense(9, act="relu"), Dense(3)]
        rng, shape = np.random.default_rng(1), (6,)
        for l in layers:
            shape = l.build(shape, rng)
        if shared:
            share_scratch(layers)
        out = X = _data(8, 6)
        for l in layers:
            out = l.forward(out, B)
        grad = out.copy()
        for l in reversed(layers):
            grad = l.backward(grad, B)
        infer = X
        for l in layers:
            infer = l.forward(infer, B, train=False)
        return [l.dW for l in layers if hasattr(l, "dW")] + [grad, infer]

    for a, b in zip(run(False), run(True)):
        assert np.array_equal(a, b)


def test_buffers_in_use_together_do_not_overlap():
    rng = np.random.default_rng(0)
    for _ in range(200):
        buffers = []
        for _ in range(rng.integers(1, 12)):
            first = int(rng.integers(0, 10))
            buffers.append((int(rng.integers(1, 100)), first, first + int(rng.integers(0, 6))))
        offsets, total = _place(buffers)
        for i, (size, first, last) in enumerate(buffers):
            assert 0 <= offsets[i] and offsets[i] + size <= total
            for j, (size2, first2, last2) in enumerate(buffers[:i]):
                if first <= last2 and first2 <= last:
                    assert offsets[i] + size <= offsets[j] or offsets[j] + size2 <= offsets[i]
        live = max(sum(s for s, a, b in buffers if a <= t <= b) for t in range(16))
        assert live <= total <= sum(s for s, _, _ in buffers)


def test_gradients_reuse_the_memory_of_outputs():
    layers, shape = [Dense(64, act="relu") for _ in range(6)], (64,)
    for l in layers:
        shape = l.build(shape, np.random.default_rng(0))
    share_scratch(layers)
    out = _data(16, 64)
    for l in layers:
        out = l.forward(out, B)
    grad = out.copy()
    for l in reversed(layers):
        grad = l.backward(grad, B, need_dx=l is not layers[0])
    assert layers[0]._y._arena.block.nbytes == 7 * 16 * 64 * 4     # six outputs, one gradient


def test_layer_base_is_abstract():
    with pytest.raises(NotImplementedError):
        Layer().build((3,), np.random.default_rng(0))


def test_momentum_follows_the_formula():
    d = _built(Dense(3), (4,))
    W, v = d.W.copy(), np.zeros_like(d.W)
    for seed in range(3):
        d.dW[...] = _data(3, 4, seed)
        d.db[...] = 0
        d.step(B, 0.1, momentum=0.9)
        v = 0.9 * v + d.dW
        W -= 0.1 * v
    assert np.allclose(d.W, W, rtol=1e-5)
    forget_momentum([d])
    before = d.W.copy()
    d.step(B, 0.1, momentum=0.9)                 # from rest: a plain step
    assert np.allclose(d.W, before - 0.1 * d.dW, rtol=1e-5)


def test_no_momentum_no_velocity():
    d = _built(Dense(3), (4,))
    d.dW[...], d.db[...] = 1, 1
    d.step(B, 0.1)
    assert not d._velocity
    assert d.param_count() == 15


@pytest.mark.parametrize("act", ["relu", "tanh"])
def test_init_in_chunks_draws_the_same_weights(act):
    layer, rng = Dense(300, act=act), np.random.default_rng(5)
    layer.build((700,), rng)                    # more than two chunks
    ref = np.random.default_rng(5)
    want = ref.normal(0.0, np.sqrt(2 / 700), (300, 700)) if act == "relu" else \
        ref.uniform(-np.sqrt(6 / 1000), np.sqrt(6 / 1000), (300, 700))
    assert np.array_equal(layer.W, want.astype(np.float32))
    assert rng.random() == ref.random()
