# Predictive Coding: Theory and Applications

BSc thesis code, Computer Engineering, Budapest University of Technology and Economics (BME).
Supervisor: Márk Dániel Szalai.

A convolutional predictive coding (PC) network is trained on the familiar classes 0–4. Unseen classes 5–9 are
detected with a PC-energy novelty gate, and the network is then adapted without labels so that its five spare
outputs (5–9) learn the new classes. The same pipeline is compared with a matched backpropagation (BP)
counterpart on MNIST and on CIFAR-10.

## Contents
- `src/`: the code. Start with [`src/README.md`](src/README.md) for the reading order and where each
  equation is implemented.
  - `mnist_b24/`: PC discovery on MNIST (B24).
  - `mnist_b28/`: PC versus BP on MNIST (B28).
  - `cifar_b31/`: PC versus BP on CIFAR-10 (B31).
  - `checks/`: recounts, tables and figures.
- `data/`: MNIST (downloaded by torchvision if missing). CIFAR-10 expects `data/cifar-10-python.tar.gz`, which is
  not included.
- `notebooks/`

## Setup
```
pip install torch torchvision numpy scipy scikit-learn matplotlib
```
Run from the project root, since the data path is `data/`. Trained checkpoints (`models/`) and run outputs
(`results/`) are not included in this repository.
