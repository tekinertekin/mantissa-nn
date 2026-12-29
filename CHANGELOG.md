# Changelog

Release notes for **mantissa-nn**, newest first.

---

## v0.2.0 — unreleased

- `Layer` has one set of rules for scratch memory: one growing block per layer,
  gradients and inference outputs shared between layers, and no saved
  pre-activation where the backward pass does not read it.
- `forward(X, backend, train=False)` for inference. Own layers must accept
  `train`, and name their trained arrays in `params`.
- `mantissa_nn.batches`: the batching, input checks and chunked inference every
  model package used to carry a copy of.
- Optional momentum in `Layer.step`.
- `mantissa_nn.optim`: SGD and Adam behind one `make_optimizer`.
- `batches.check_diverged` stops training that has run into nan or infinity.
- Initial weights are drawn in chunks: the same values, without a float64 copy of
  the whole layer.
- The numpy backend's max pooling follows the engine on nan.
- The engine is found when Python runs from the folder that holds the checkouts.

Earlier versions: see the [commit history](https://github.com/tekinertekin/mantissa-nn/commits/main).
