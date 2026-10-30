# Predictive Coding: Theory and Applications

BSc thesis code, Computer Engineering, Budapest University of Technology and Economics (BME).
Supervisor: Márk Dániel Szalai.

A convolutional predictive coding (PC) network is trained on MNIST digits 0–4. Unseen digits 5–9 are
detected with a PC-energy novelty gate, and the network is then adapted without labels so that its five
spare outputs (5–9) learn the new digits.

## Contents
- `src/`: the code. Start with [`src/README.md`](src/README.md) for the reading order and where each
  equation is implemented.
- `data/`: MNIST (downloaded by torchvision if missing).
- `notebooks/`

## Setup
```
pip install torch torchvision numpy scipy
```
Run from the project root, since the data path is `data/`. Trained checkpoints (`models/`) and run outputs
(`results/`) are not included in this repository.
