import numpy as np
import pytest

from mantissa_nn import _numpy_backend as B
from mantissa_nn._engine import engine
from mantissa_nn.layers import Dense
from mantissa_nn.optim import SGD, Adam, make_optimizer


def dense(units=3, inputs=4):
    d = Dense(units)
    d.build((inputs,), np.random.default_rng(0))
    return d


def test_adam_follows_the_paper():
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
        opt.step(B)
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
