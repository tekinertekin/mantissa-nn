import numpy as np
import pytest

from mantissa_nn import _numpy_backend as B
from mantissa_nn.batches import as_samples, check_diverged, check_finite, gather, infer
from mantissa_nn.layers import Dense, Flatten

U8 = np.random.default_rng(0).integers(0, 256, size=(20, 1, 4, 4), dtype=np.uint8)
F32 = U8.astype(np.float32) / 255.0


def test_uint8_batches_equal_scaled_floats():
    idx = np.array([3, 19, 0, 3])
    a, b = np.empty((4, 1, 4, 4), np.float32), np.empty((4, 1, 4, 4), np.float32)
    assert np.array_equal(gather(U8, idx, a), gather(F32, idx, b))


def test_as_samples_keeps_uint8_only_for_images():
    assert as_samples(U8, uint8_images=True) is U8
    assert as_samples(U8).dtype == np.float32
    assert as_samples(F32) is F32
    assert as_samples([[1, 2]]).dtype == np.float32


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_check_finite_names_the_position(bad):
    X = np.zeros((5, 3), np.float32)
    check_finite(X)
    X[4, 1] = bad
    with pytest.raises(ValueError, match=r"\(4, 1\)"):
        check_finite(X)


def test_check_finite_allows_large_values():
    check_finite(np.full((4, 4), 3e38, np.float32))     # the sum overflows


@pytest.mark.parametrize("chunk", [None, 1, 7, 20, 64])
def test_infer_does_not_depend_on_chunk_or_dtype(chunk):
    layers, shape, rng = [Flatten(), Dense(5, act="tanh"), Dense(3)], (1, 4, 4), \
        np.random.default_rng(1)
    for l in layers:
        shape = l.build(shape, rng)
    want = infer(layers, F32, (3,), B, 20)
    assert np.allclose(infer(layers, F32, (3,), B, chunk), want, rtol=1e-5)
    assert np.array_equal(infer(layers, U8, (3,), B, chunk),
                          infer(layers, F32, (3,), B, chunk))


def test_check_diverged_looks_at_loss_and_parameters():
    layer = Dense(2)
    layer.build((3,), np.random.default_rng(0))
    check_diverged(0.5, [Flatten(), layer], 0.1)
    with pytest.raises(ValueError, match="diverged: lr=0.1"):
        check_diverged(np.nan, [layer], 0.1)
    layer.b[1] = np.inf
    with pytest.raises(ValueError, match="diverged"):
        check_diverged(0.5, [layer], 0.1)
