"""Repeating the recorded calls must change nothing, and must not skip Python work."""
import numpy as np
import pytest

from mantissa_nn.layers import Dense, Flatten
from mantissa_nn.replay import Passes


@pytest.fixture
def session():
    mantissa = pytest.importorskip("mantissa")
    s = mantissa.Mantissa().session()
    if not hasattr(s, "record"):
        pytest.skip("the engine has no Session.record")
    return s


class Counting(Dense):
    """Does something in Python on every batch, as a dropout layer would."""

    def forward(self, X, backend, train=True):
        self.seen = getattr(self, "seen", 0) + 1
        return super().forward(X, backend, train)


def network(last=Dense):
    rng = np.random.default_rng(3)
    layers = [Flatten(), Dense(9, act="tanh"), Dense(7, act="relu"), last(4)]
    shape = (2, 5)
    for layer in layers:
        shape = layer.build(shape, rng)
    return layers


def train(passes, layers, sizes):
    rng = np.random.default_rng(5)
    X, grad = np.empty((8, 2, 5), np.float32), np.empty((8, 4), np.float32)
    views = {n: (X[:n], grad[:n]) for n in set(sizes)}
    left = []
    for n in sizes:
        bx, bd = views[n]
        bx[:] = rng.normal(size=bx.shape)
        out = passes.forward(bx)
        bd[:] = out - 1
        left.append(out.copy())
        passes.backward(bd)
        for layer in layers[1:]:
            layer.W -= 0.1 * layer.dW
            layer.b -= 0.1 * layer.db
            left += [layer.W.copy(), layer.b.copy()]
    return left


def test_same_bits_with_and_without_recording(session):
    sizes = [8, 8, 3, 8, 3, 8]
    a, b = network(), network()
    recorded, plain = Passes(a, session), Passes(b, session)
    assert recorded._record is not None
    plain._record = None
    for x, y in zip(train(recorded, a, sizes), train(plain, b, sizes)):
        np.testing.assert_array_equal(x, y)
    assert set(recorded._forward) == {8, 3} and not plain._forward


def test_a_layer_of_ones_own_is_never_skipped(session):
    layers = network(Counting)
    train(Passes(layers, session), layers, [8] * 5)
    assert layers[-1].seen == 5


def test_another_array_is_not_mistaken_for_the_first(session):
    layers = network()
    passes = Passes(layers, session)
    for value in (1, 2, 3):
        X = np.full((8, 2, 5), value, np.float32)
        out = passes.forward(X).copy()
        h = X
        for layer in layers:
            h = layer.forward(h, session, train=False)
        np.testing.assert_array_equal(out, h)
