import numpy as np
import pytest

from mantissa_nn import _numpy_backend as B
from mantissa_nn._engine import engine
from mantissa_nn.layers import Dense
from mantissa_nn.optim import SGD, Adam, make_optimizer, ramp


def dense(units=3, inputs=4):
    d = Dense(units)
    d.build((inputs,), np.random.default_rng(0))
    return d


@pytest.mark.parametrize("backend", [B, engine().session()])
def test_adam_follows_the_paper(backend):
    d = dense(200, 100)                          # more than one chunk
    rng = np.random.default_rng(1)
    W, m, v = d.W.astype(np.float64), 0.0, 0.0
    opt = Adam([d], lr=0.01)
    for t in range(1, 6):
        d.dW[...] = rng.normal(size=d.dW.shape)
        d.db[...] = 0
        g = d.dW.astype(np.float64)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        W -= 0.01 * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        opt.step(backend)
    np.testing.assert_allclose(d.W, W, atol=1e-5)
    assert not d.b.any()                         # no gradient, no movement


def test_adams_first_step_is_the_learning_rate():
    d = dense()
    before = d.W.copy()
    d.dW[...] = np.where(np.arange(12).reshape(3, 4) % 2, 1e-3, -50)
    d.db[...] = 0
    Adam([d], lr=0.01).step(B)
    np.testing.assert_allclose(before - d.W, 0.01 * np.sign(d.dW), rtol=1e-3)


@pytest.mark.parametrize("backend", [B, engine().session()])
@pytest.mark.parametrize("momentum", [0.0, 0.9])
def test_sgd_is_layer_step(backend, momentum):
    a, b = dense(), dense()
    opt = SGD([a], 0.1, momentum)
    for _ in range(3):
        for d in (a, b):
            d.dW[...] = d.W
            d.db[...] = 1
        opt.step(backend)
        b.step(backend, 0.1, momentum)
    np.testing.assert_array_equal(a.W, b.W)
    np.testing.assert_array_equal(a.b, b.b)
    opt.close()
    assert not a._velocity


def test_an_interrupted_fit_leaves_no_velocity():
    d = dense()
    d.dW[...], d.db[...] = 1, 1
    SGD([d], 0.1, momentum=0.9).step(B)          # and no close()
    make_optimizer("adam", [d], 0.001)
    assert not d._velocity


def test_make_optimizer_checks_its_arguments():
    assert isinstance(make_optimizer("adam", [dense()], 0.001), Adam)
    assert isinstance(make_optimizer("sgd", [dense()], 0.01, 0.9), SGD)
    with pytest.raises(ValueError, match="'sgd' or 'adam'"):
        make_optimizer("rmsprop", [dense()], 0.01)
    with pytest.raises(ValueError, match="momentum"):
        make_optimizer("adam", [dense()], 0.001, momentum=0.9)


@pytest.mark.parametrize("steps", [1, 2, 3, 19, 20, 21, 1000])
def test_ramp_stays_positive_and_reaches_the_top(steps):
    shares = [ramp(t, steps) for t in range(1, steps + 1)]
    assert min(shares) > 0
    assert max(shares) == 1.0
    top = shares.index(1.0)
    assert shares[:top + 1] == sorted(shares[:top + 1])
    assert shares[top:] == sorted(shares[top:], reverse=True)
    with pytest.raises(RuntimeError, match="planned for"):
        ramp(steps + 1, steps)


@pytest.mark.parametrize("name", ["sgd", "adam"])
def test_steps_scale_the_learning_rate(name):
    a, b = dense(), dense()
    ramped = make_optimizer(name, [a], 0.1, steps=4)
    for d in (a, b):
        d.dW[...], d.db[...] = 1, 1
    for _ in range(4):
        before = a.W.copy()
        ramped.step(B)
    make_optimizer(name, [b], 0.05).step(B)      # the last of 4 steps is at half
    np.testing.assert_allclose(before - a.W, 0.05, rtol=1e-3)
    if name == "sgd":
        np.testing.assert_allclose(before - a.W, dense().W - b.W, atol=1e-6)


@pytest.mark.parametrize("backend", [B, engine().session()])
def test_large_arrays_have_bfloat16_averages(backend, monkeypatch):
    """Half the memory, and nearly the same weights after as many steps."""
    def train():
        d = dense(200, 100)
        rng = np.random.default_rng(1)
        opt = Adam([d], lr=0.01)
        for _ in range(50):
            d.dW[...] = rng.normal(0.2, size=d.dW.shape)
            d.db[...] = 0
            opt.step(backend)
        return d, opt._state[0][2].dtype

    start = dense(200, 100).W
    wide, kind = train()
    assert kind == np.float32
    monkeypatch.setattr(Adam, "BF16_FROM", wide.W.size)
    narrow, kind = train()
    assert kind == np.uint16
    assert np.linalg.norm(narrow.W - wide.W) < 0.01 * np.linalg.norm(wide.W - start)
    assert not np.any(narrow.db) and np.array_equal(narrow.b, wide.b)
