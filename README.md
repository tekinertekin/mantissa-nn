# mantissa-nn

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.9%2B-3776AB.svg)
[![Engine](https://img.shields.io/badge/engine-mantissa-00599C.svg)](https://github.com/tekinertekin/mantissa)

**The shared neural-net base for the mantissa family.**

`mantissa-nn` holds the primitives every other package in the family reuses,
so that the specialized packages depend on this base rather than on each
other:

- the **C-engine binding** (`mantissa_nn._engine.engine`) — loads
  [mantissa](https://github.com/tekinertekin/mantissa) once and gates on the
  dense primitive every model needs;
- the **pure-numpy reference backend** (`mantissa_nn._numpy_backend`) — the
  identical call signatures in numpy, the correctness oracle;
- the **fully-connected layers** `Dense` / `Flatten` and the `Layer` contract
  (`mantissa_nn.layers`).
- SGD with optional momentum, and Adam (`mantissa_nn.optim`), with a fixed learning
  rate or one that rises first and falls at the end.

Datasets are deliberately *not* here — each package owns and downloads its own,
so they stay independent.

Built on top of it:

| package | adds |
|---------|------|
| [mantissa-cnn](https://github.com/tekinertekin/mantissa-cnn) | convolution + pooling layers, a CNN model zoo |
| [mantissa-mlp](https://github.com/tekinertekin/mantissa-mlp) | the tabular training loop + tabular datasets |
| [mantissa-rnn](https://github.com/tekinertekin/mantissa-rnn) | recurrent + embedding layers, a character-level language model |
| [mantissa-gru](https://github.com/tekinertekin/mantissa-gru) | a gated recurrent layer on top of mantissa-rnn |
| [mantissa-autoencoder](https://github.com/tekinertekin/mantissa-autoencoder) | encoder/decoder model + decoder layers |

```python
from mantissa_nn import layers
from mantissa_nn._engine import engine     # the shared mantissa.Mantissa
```

A layer's `forward(X, backend)` keeps what `backward` will need;
`forward(X, backend, train=False)` keeps nothing. Scratch memory is one block per
purpose, sized for the largest batch, and `layers.share_scratch(stack)` lets the
layers of a model reuse each other's. One model is therefore for one thread at a time, in
`predict` too; give each thread its own.

`replay.Passes` runs the forward and backward pass of a training loop. Every batch of one
size makes the same C calls, so the first is written down and the others repeat it without
the Python in between. A layer of your own is run as usual, unless its class says
`only_calls = True`.

The default compute path is the mantissa C engine (>= 0.3.0); `backend="numpy"`
in the model packages selects the pure-numpy reference implementation.

## The mantissa family

Part of the **mantissa** family: a low-precision engine written in C, with
small Python packages built on top. Each package sits under the one it depends
on — ⭐ marks where you are, and every other name links to its repo.

- [mantissa](https://github.com/tekinertekin/mantissa) — low-precision neural-network engine in C (the core)
  - [mantissa-perceptron](https://github.com/tekinertekin/mantissa-perceptron) — perceptron & ADALINE, the linear classics
  - ⭐ **mantissa-nn** — shared neural-net primitives (layers, engine binding) *(you are here)*
    - [mantissa-cnn](https://github.com/tekinertekin/mantissa-cnn) — convolutional networks for images
      - [mantissa-auto-encoder](https://github.com/tekinertekin/mantissa-auto-encoder) — autoencoders for denoising & super-resolution
      - [mantissa-interpret](https://github.com/tekinertekin/mantissa-interpret) — CNN interpretability (occlusion, saliency, Grad-CAM)
      - [mantissa-embed](https://github.com/tekinertekin/mantissa-embed) — CNN metric learning (image embeddings for similarity & retrieval)
    - [mantissa-mlp](https://github.com/tekinertekin/mantissa-mlp) — multilayer perceptrons, fully-connected nets
    - [mantissa-rnn](https://github.com/tekinertekin/mantissa-rnn) — a simple recurrent network for sequences
      - [mantissa-gru](https://github.com/tekinertekin/mantissa-gru) — a gated recurrent unit


## Install

```
pip install mantissa-nn
```

For the development layout, clone the family repos as siblings and
`pip install -e .` — a sibling `mantissa/` checkout is picked up automatically
when `mantissa-core` is not installed.
