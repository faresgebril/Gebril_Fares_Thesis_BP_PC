# Meeting source: B24, B28 and B31

This folder holds the code for three experiments:
- B24: discovery of unseen MNIST digits with the PC network;
- B28: B24 against a matched BP counterpart on MNIST;
- B31: the corrected PC-versus-BP comparison on CIFAR-10.

The files in the experiment folders contain the methods only. They have no train or evaluate commands, so nothing here can overwrite a result. The six scripts in `checks/` are runnable: they read saved results and write tables and figures. Checkpoints (`models/`) and run outputs (`results/`) are read from the project root and are not part of the repository.

## Open in this order

| # | File | What it does |
|---|---|---|
| 1 | [pc_cnn.py](pc_cnn.py) | PC CNN: layers, energy, hidden-state inference, local learning |
| 2 | [data_mnist.py](data_mnist.py) | MNIST split: digits 0–4 familiar, 5–9 unseen |
| 3 | [train_base_cnn.py](train_base_cnn.py) | PC training of the MNIST bases |
| 4 | [novelty_gate.py](novelty_gate.py) | PC gate score, conformal threshold, adaptation pool |
| 5 | [adaptation_data.py](adaptation_data.py) | Split file, base checkpoint, replay pool, centre μ |
| 6 | [mnist_b24/b24_frozen_states.py](mnist_b24/b24_frozen_states.py) | B24: graph objective, output-choice inference, new-row learning |
| 7 | [mnist_b28/b28_bp_base.py](mnist_b28/b28_bp_base.py) | B28 settings, cells, BP training of the same CNN |
| 8 | [mnist_b28/b28_detection.py](mnist_b28/b28_detection.py) | PC, BP and max-softmax novelty scores; pools |
| 9 | [mnist_b28/b28_discovery.py](mnist_b28/b28_discovery.py) | PC rule (B24) and BP rule; step-size rule; running a cell |
| 10 | [mnist_b28/b28_evaluate.py](mnist_b28/b28_evaluate.py) | All-ten evaluation, cell differences, readings |
| 11 | [cifar_b31/cifar_data.py](cifar_b31/cifar_data.py) | CIFAR-10 split: classes 0–4 familiar, 5–9 unseen |
| 12 | [cifar_b31/cifar_models.py](cifar_b31/cifar_models.py) | CIFAR network and the exact conv-bias PC update |
| 13 | [cifar_b31/b31_train_bases.py](cifar_b31/b31_train_bases.py) | PC and BP base training, stability rule |
| 14 | [cifar_b31/b31_discovery.py](cifar_b31/b31_discovery.py) | The six B28 cells on CIFAR-10 |
| 15 | [cifar_b31/b31_evaluate.py](cifar_b31/b31_evaluate.py) | Retention offset c*, evaluation at c = 0 and c* |
| – | [checks/](checks/) | Recounts, tables and figures for B28 and B31 |

Symbols:
- h1, h2: conv1 and conv2 states.
- y: scores of outputs 5–9. z: logits of the five new-output choices.
- p = softmax(z), σ = softmax(y/τ), τ = 0.1.
- t(x): the level target, the largest output 0–4 of the frozen base.
- J: the soft normalized cut on the 20-nearest-neighbour graph of the pool's conv2 features.
- μ, η: the centre and learning rate of the new-row update. N: images in the batch.

## 1. PC network and base training (MNIST)
- Energy E = ½(‖ε1‖² + ‖ε2‖² + ‖ε_out‖²), with ε = state − f(W·state below): [`CNNPCNetwork.energy_per_image`](pc_cnn.py#L188)
- Inference h ← max(0, h + 0.1·(error from above − ε)), 10 steps: [`CNNPCNetwork.infer`](pc_cnn.py#L175), [`PCConvLayer.update_state`](pc_cnn.py#L53)
- Local learning ΔW = η·(ε ⊙ f′) ⋆ h_below / B. The conv bias uses the spatial mean, Δb = η·mean(ε ⊙ f′): [`PCConvLayer.update_weights`](pc_cnn.py#L63)
- Training loop (batch 4, η = 0.001, 20 epochs): [`run_training`](train_base_cnn.py#L40)

## 2. Novelty gate and pool
- PC score s(x) = min over c ∈ {0..4} of E(x | output clamped to c): [`pc_energy_score`](novelty_gate.py#L14)
- Threshold = the ⌈(n+1)(1−α)⌉-th smallest calibration score: [`conformal_threshold`](novelty_gate.py#L27). Pool = stream images with s(x) > threshold at α = 0.10.

## 3. B24: discovery with frozen hidden states (PC rule)
- h1 and h2 stay at the forward pass. Only z is inferred: 500 steps on E_C1 + λ_g·J(p), where E_C1 = (5/2)(t − mean y)² + τ·KL(p‖σ): [`ncut_inference`](mnist_b24/b24_frozen_states.py#L113), [`c1_energy`](mnist_b24/b24_frozen_states.py#L44)
- Graph term J, with the rest of the pool held at its forward σ: [`ncut_batch`](mnist_b24/b24_frozen_states.py#L91)
- New-row learning, centred: e = (t − mean y) + p − σ, ΔW = η·mean[e(h − μ)ᵀ], Δb = η·mean(e) − ΔW·μ: [`anchor_learn`](mnist_b24/b24_frozen_states.py#L166), [`rule_deltas`](mnist_b24/b24_frozen_states.py#L147)
- Replay: forward states, target 0 for outputs 5–9: [`replay_learn`](mnist_b24/b24_frozen_states.py#L181)

## 4. B28: matched BP counterpart of B24 (MNIST)
Everything is matched except the learning method: the same CNN class, seeds, initial weights, batch orders, split, graph, μ/η rule, level targets, λ_g, τ, updates per seed and evaluation.

| Cell | Base | Pool chosen by | Discovery rule |
|---|---|---|---|
| PP (= B24) | PC | PC gate | PC |
| BB | BP | BP gate | BP |
| BP-pcrule | BP | BP gate | PC |
| PC-bprule | PC | PC gate | BP |
| BP-pcpool | BP | PC gate | BP |
| PC-bppool | PC | BP gate | BP |

- BP base: the loss ½‖one_hot(label) − f(x)‖² over all ten outputs, trained with plain SGD and exact gradients (batch 4, η = 0.001, 20 epochs): [`train_bp_base`](mnist_b28/b28_bp_base.py#L106)
- BP gate score min over c of ½‖e_c − f(x)‖², i.e. the PC score without inference: [`bp_energy_scores`](mnist_b28/b28_detection.py#L41). Max-softmax baseline: [`msp_scores`](mnist_b28/b28_detection.py#L54)
- BP rule: there is no z inference. The loss (5/2)(t − mean y)² + λ_g·J(softmax(y/τ)) acts on y directly, with e = −N·∂loss/∂y: [`bp_error`](mnist_b28/b28_discovery.py#L163)
- One update, with the PC rule (= B24) or the BP rule, then replay: [`adapt`](mnist_b28/b28_discovery.py#L178)
- Centre μ = ½(pool mean + replay mean), step η = min(1, 0.4047)/L: [`calibrate_base`](mnist_b28/b28_discovery.py#L130)
- Evaluation: winner over all ten outputs; digits matched to outputs 5–9 by the Hungarian method: [`summarise`](mnist_b28/b28_evaluate.py#L50), [`evaluate`](mnist_b28/b28_evaluate.py#L138)
- Reading over seeds: all > +1 pp, all < −1 pp, all within 1 pp, otherwise mixed: [`reading`](mnist_b28/b28_evaluate.py#L113)

## 5. B31: corrected comparison on CIFAR-10
- The same layers as the MNIST CNN on 3×32×32 input, with widths (32, 64): [`CifarPCNetwork`](cifar_b31/cifar_models.py#L14)
- Exact PC conv-bias step, Δb = η·mean over the batch of the sum over positions (the MNIST class uses the mean, 1/(H·W) of the gradient): [`CifarPCNetworkExactBias.learn`](cifar_b31/cifar_models.py#L24)
- Base training, PC (η = 0.0001) and BP (η = 0.003), 20 epochs, batch 4: [`train`](cifar_b31/b31_train_bases.py#L76)
- Stability rule:
  - S1: every epoch is finite;
  - S2: no drop in familiar-dev accuracy larger than 10 pp after epoch 5;
  - S3: familiar-dev accuracy at epoch 20 is at least 40 %.
  - Code: [`stability`](cifar_b31/b31_train_bases.py#L163)
- The six B28 cells, with the same `adapt`, and budget U = 40·⌈n_0.05/128⌉: [`run_cell`](cifar_b31/b31_discovery.py#L117), [`budget`](cifar_b31/b31_discovery.py#L68)
- Retention offset c*: one common shift of outputs 5–9. It is the largest shift that keeps calibration accuracy ≥ base − 2 % of the calibration split: [`offset_star`](cifar_b31/b31_evaluate.py#L42), [`decide`](cifar_b31/b31_evaluate.py#L50)
- Evaluation at c = 0 and c = c*: [`evaluate`](cifar_b31/b31_evaluate.py#L107)

## B24, B28 and B31 side by side

| | B24 | B28 | B31 |
|---|---|---|---|
| Data | MNIST | MNIST | CIFAR-10 (development sets only) |
| Compared | PC pipeline (reference) | PC (= B24) vs BP, six cells | the same six cells, PC with the exact bias |
| Hidden states during discovery | frozen at the forward pass | frozen (both rules) | frozen (both rules) |
| Discovery rule | PC: infer z, then a local update | PC rule or BP gradient on y | as B28 |
| Main finding | 45.62 % identification (seed 99) | BB − PP +16.2 pp identification, AUROC +3.5 pp, familiar +1.6 pp | BB 15.8–18.2 % vs PP 1.2–2.1 % at c = 0; about 3–5 % both at c* (difference +0.05 pp) |

## checks/ (runnable)

```
python src/checks/recount_b28.py <B28 run folder>
python src/checks/plot_b28.py <B28 run folder>
python src/checks/recount_b31.py <B31 run folder>
python src/checks/recount_b31_stability.py <B31 run folder> results/phase9_cifar10/B30_pc_bias_fix_and_lr_budget/tuning
python src/checks/tables_b31.py <B31 run folder>
python src/checks/plot_b31.py <B31 run folder>
```

The numbers in the side-by-side table come from the B24, B28 and B31 results records.
