# Changelog

Release notes for **mantissa-nn**, newest first.

---

## v0.3.1 (January 1, 2027)

- The numpy backend's max pooling no longer finds the winners twice per training step.
  0.3.0 did, and LeNet-5 trained up to a third slower in numpy for it. Same bits. The C engine
  is not affected.

## v0.3.0 (January 1, 2027)

- `replay.Passes`: a training step is written down once and repeated without the Python
  between the C calls. On an M4 covertype trains in 0.64 of the time, flat MNIST in 0.73,
  higgsml in 0.79 and LeNet-5 in 0.88, with the same weights.
- Adam keeps its averages in bfloat16 for arrays of 131,072 weights or more:
  `alexnet_small` peaks at 185 MiB instead of 212, as fast and as accurate. Weights from
  the same seed differ slightly from before.
- `maxpool2d_grad` in the numpy backend.
- Needs mantissa-core 0.3.0.

## v0.2.1 (December 30, 2026)

- `share_scratch` places the training buffers of a model in one block, input gradients
  where outputs are no longer needed. `minivgg` on CIFAR-10 trains in 76 MiB instead
  of 85, `alexnet_small` in 168 instead of 180, at the same speed and with the same
  weights. A layer's output is overwritten during the backward pass.
- `conv2d_predict` in the numpy backend, as in mantissa-core 0.2.13.

## v0.2.0 (December 29, 2026)

- `Layer` has one set of rules for scratch memory: one growing block per layer,
  gradients and inference outputs shared between layers, and no saved
  pre-activation where the backward pass does not read it.
- `forward(X, backend, train=False)` for inference. Own layers must accept
  `train`, and name their trained arrays in `params`.
- `mantissa_nn.batches`: the batching, input checks and chunked inference every
  model package used to carry a copy of.
- Optional momentum in `Layer.step`.
- `mantissa_nn.optim`: SGD and Adam behind one `make_optimizer`. Plain SGD updates
  all parameters in one call, momentum and Adam are computed by the engine: training
  a small network with Adam takes half the time.
- `batches.check_diverged` stops training that has run into nan or infinity.
- `make_optimizer(..., steps=n)` puts the learning rate on a ramp: up over the first
  5% of the steps, down to zero over the second half.
- The shared gradient buffers start at their final size, which saves the smaller
  ones on the way there: 3 to 4 MiB on a Mini-VGG.
- Initial weights are drawn in chunks: the same values, without a float64 copy of
  the whole layer.
- The numpy backend's max pooling follows the engine on nan.
- Needs mantissa-core 0.2.12.
- The engine is found when Python runs from the folder that holds the checkouts.

Earlier versions: see the [commit history](https://github.com/tekinertekin/mantissa-nn/commits/main).
