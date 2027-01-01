"""One forward and backward pass over the training buffers of a fit.

Every batch of the same size makes the same C calls on the same buffers. So the first
one goes through the layers and is written down (``mantissa.Session.record``), and the
later ones repeat the calls without the Python in between: 2 to 4 µs per call, half the
time of a small dense network.
"""
from __future__ import annotations

__all__ = ["Passes"]


def _only_calls(layer) -> bool:
    # A subclass may do more than its parent, so it has to say so itself.
    return vars(type(layer)).get("only_calls", False)


class Passes:
    """``forward(bx)`` and ``backward(grad)`` through ``layers``.

    Both must get the same array for every batch of one size, filled in place.
    Nothing is repeated unless every layer's class has ``only_calls = True`` and the
    backend can record; the layers then run as usual."""

    def __init__(self, layers, backend):
        self._layers, self._backend = layers, backend
        self._record = getattr(backend, "record", None)
        if not all(map(_only_calls, layers)):
            self._record = None
        self._forward, self._backward = {}, {}   # batch size -> (program, its array, output)

    def _run(self, known, array, through):
        n = len(array)
        if n in known:
            program, first, out = known[n]
            if first is array:
                program.run()
                return out
        if self._record is None:
            return through(array)
        with self._record() as program:
            out = through(array)
        known[n] = program, array, out
        return out

    def forward(self, bx):
        """The output of the last layer."""
        return self._run(self._forward, bx, self._through)

    def backward(self, grad) -> None:
        """Leaves the gradients in the layers; the loss must have filled ``grad``."""
        self._run(self._backward, grad, self._back)

    def _through(self, h):
        for layer in self._layers:
            h = layer.forward(h, self._backend)
        return h

    def _back(self, grad):
        for i in range(len(self._layers) - 1, -1, -1):
            grad = self._layers[i].backward(grad, self._backend, need_dx=i > 0)
