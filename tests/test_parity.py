"""Dense on the C engine against the numpy reference, above and below the size
where the engine starts using threads."""
import numpy as np
import pytest

from mantissa_nn import _numpy_backend as B
from mantissa_nn._engine import engine
from mantissa_nn.layers import Dense

try:
    ENGINE = engine()
except (ImportError, OSError) as e:      # anything else is a real failure
    pytest.skip(f"mantissa engine not available: {e}", allow_module_level=True)


@pytest.mark.parametrize("act", ["identity", "relu", "tanh", "sigmoid"])
@pytest.mark.parametrize("units, d", [(1, 5), (3, 8), (4, 33), (10, 64), (66, 784)])
@pytest.mark.parametrize("n", [1, 7, 64])
def test_dense_matches_numpy(act, units, d, n):
    rng = np.random.default_rng(units * 100 + n)
    X = rng.normal(size=(n, d)).astype(np.float32)
    dY = rng.normal(size=(n, units)).astype(np.float32)
    got = []
    for backend in (ENGINE.session(), B):
        layer = Dense(units, act=act)
        layer.build((d,), np.random.default_rng(0))
        Y = layer.forward(X, backend).copy()
        dX = layer.backward(dY, backend).copy()
        layer.step(backend, 0.1)
        got.append((Y, dX, layer.dW, layer.db, layer.W, layer.b))
    for a, b in zip(*got):
        scale = np.abs(b).max() + 1e-6
        assert np.abs(a - b).max() <= 2e-5 * scale
