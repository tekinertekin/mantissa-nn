"""Getting samples in and predictions out, shared by every model's fit/predict.

Images may be given as uint8: they stay that size in memory, and each batch is
scaled to [0, 1] on its way into the network. The values are the same as those
of ``X.astype(np.float32) / 255``, at a quarter of the memory.
"""
from __future__ import annotations

import numpy as np

__all__ = ["as_samples", "check_diverged", "check_finite", "gather", "infer"]


def as_samples(X, uint8_images: bool = False):
    """X as a C-contiguous float32 array; copied only if it is not one already.
    uint8 is left alone when it stands for images."""
    X = np.asarray(X)
    keep = uint8_images and X.dtype == np.uint8
    return np.ascontiguousarray(X, dtype=np.uint8 if keep else np.float32)


def check_finite(X, name: str = "X") -> None:
    """Raise ValueError if X holds a nan or an infinity."""
    if X.dtype == np.uint8:
        return
    # The sum costs no temporary. It can overflow on finite input, so it only
    # decides whether the real test is needed.
    with np.errstate(over="ignore", invalid="ignore"):
        suspicious = not np.isfinite(X.sum())
    if suspicious and not np.isfinite(X).all():
        bad = np.argwhere(~np.isfinite(X))[0]
        raise ValueError(f"{name} contains nan or infinity, first at index "
                         f"{tuple(int(i) for i in bad)}")


def check_diverged(loss, layers, lr) -> None:
    """Raise ValueError if an epoch left a nan or an infinity in the loss or in
    a parameter. The loss alone would miss the update after the last batch."""
    params = (getattr(layer, name) for layer in layers for name in layer.params)
    if not np.isfinite(loss) or not all(np.isfinite(p).all() for p in params):
        raise ValueError(f"training diverged: lr={lr:g} is too large for this "
                         "model and data; lower it or scale X")


def gather(X, idx, out):
    """out = X[idx], scaled to [0, 1] if X is uint8. idx must be in range."""
    if X.dtype == np.uint8:
        np.divide(X[idx], 255, out=out, dtype=np.float32)
    else:
        # The default mode="raise" fills a temporary copy of out first.
        np.take(X, idx, axis=0, out=out, mode="clip")
    return out


_CHUNK_VALUES = 1 << 20      # aim for 4 MiB in the widest layer's output


def _chunk_for(layers) -> int:
    """Samples per chunk. Small layers want many samples per engine call; for
    wide ones the call overhead is already invisible at 32 (measured from 16 to
    256 on LeNet-5 and minivgg) and a larger chunk only costs memory."""
    widest = max([int(np.prod(l.out_shape)) for l in layers], default=1)
    return min(max(_CHUNK_VALUES // widest, 32), 1024)


def infer(layers, X, out_shape, backend, chunk=None):
    """Run X through layers, a chunk of samples at a time -> (n,) + out_shape."""
    n = len(X)
    chunk = _chunk_for(layers) if chunk is None else int(chunk)
    out = np.empty((n,) + tuple(out_shape), dtype=np.float32)
    stage = None
    if X.dtype == np.uint8:
        stage = np.empty((min(chunk, n),) + X.shape[1:], dtype=np.float32)
    for s in range(0, n, chunk):
        h = X[s:s + chunk]
        if stage is not None:
            h = np.divide(h, 255, out=stage[:len(h)], dtype=np.float32)
        for layer in layers:
            h = layer.forward(h, backend, train=False)
        out[s:s + chunk] = h               # layer scratch is reused
    return out
