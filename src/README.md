# Meeting source: seed-99 base, novelty gate, B27, B24 reference

Code for the seed-99 PC CNN base, the novelty gate, B27, and the B24 and B19/B25 references. The scripts read checkpoints from `models/` and run outputs from `results/` at the project root; these folders are not part of the repository.

## Open in this order

| # | File | What it does |
|---|---|---|
| 1 | [pc_cnn.py](pc_cnn.py) | PC CNN: layers, energy, hidden-state inference, local learning |
| 2 | [data.py](data.py) | MNIST split: 0–4 familiar, 5–9 unseen |
| 3 | [train_base_cnn.py](train_base_cnn.py) | Training of the seed-99 base that B24 and B27 adapt |
| 4 | [novelty_gate.py](novelty_gate.py) | Gate score, conformal threshold, α = 0.10 adaptation pool |
| 5 | [adaptation_data.py](adaptation_data.py) | Split file, base checkpoint, replay pool, views, centre μ |
| 6 | [b27_full_pc.py](b27_full_pc.py) | B27: objectives A/B, hidden-state inference, local learning, training loop |
| 7 | [b27_evaluate.py](b27_evaluate.py) | Evaluation with all ten outputs competing |
| 8 | [b27_gradient_check.py](b27_gradient_check.py) | Autograd check: forces and updates equal the energy gradients |
| 9 | [b24_reference/b24_frozen_states.py](b24_reference/b24_frozen_states.py) | B24 per-batch update, for comparison only |
| 10 | [b19_b25_reference/b19_b25_entropy_penalties.py](b19_b25_reference/b19_b25_entropy_penalties.py) | Confidence + diversity penalties (B19/B20, stronger diversity in B25) |

Symbols: h1, h2 = conv1/conv2 states; z = logits of the five new-output choices; p = softmax(z); y = W_new·h2 + b_new (outputs 5–9); σ = softmax(y/τ); t(x) = max over outputs 0–4 of the frozen base; e1, e2 = layer errors; N = images in the batch.

## 1. Original CNN training
Network 1×28×28 → h1 (8×14×14) → h2 (16×7×7) → 10 outputs (ReLU). Each batch has 4 labelled images (digits 0–4). The input and one-hot label are clamped, 10 inference steps of size 0.1 update h1 and h2, and then every layer is updated locally with η = 0.001.

- Energy E = ½(‖ε1‖² + ‖ε2‖² + ‖ε_out‖²), ε = state − f(W·state below): [`CNNPCNetwork.energy_per_image`](pc_cnn.py#L188)
- Inference h ← max(0, h + 0.1·(error from above − ε)): [`CNNPCNetwork.infer`](pc_cnn.py#L175), [`PCConvLayer.update_state`](pc_cnn.py#L53)
- Local learning ΔW = η·(ε ⊙ f′) ⋆ h_below / B, Δb = η·mean(ε ⊙ f′): [`PCConvLayer.update_weights`](pc_cnn.py#L63) (conv), [`PCLinearLayer.update_weights`](pc_cnn.py#L113) (output)
- Training loop: [`run_training`](train_base_cnn.py#L40). Seed-99 recipe, T1 (epochs 1–5) followed by T3 (6–20): [`train_seed99_base`](train_base_cnn.py#L75)

## 2. Novelty gate and adaptation pool
- Score s(x) = min over c ∈ {0..4} of E(x | output clamped to c), after 10 inference steps: [`pc_energy_score`](novelty_gate.py#L14)
- Threshold = the ⌈(n+1)(1−α)⌉-th smallest calibration score: [`conformal_threshold`](novelty_gate.py#L27)
- Pool = stream images with s(x) > threshold at α = 0.10: [`adaptation_pool`](novelty_gate.py#L40). B27 reuses B24's stored pool (11,295 images): [`load_train_data`](b27_full_pc.py#L46)

## 3. B27 adaptation objectives: condition A vs condition B
Same network, pool, views, initialization, budget and λ = 0.1599. The only difference is R:

| | A: `confidence_diversity` | B: `paired_information` |
|---|---|---|
| R | mean H(p) − H(mean p) | −I(P) + ρ·mean JS(pᴬ, pᴮ), ρ = 1 |
| Use of the two views | 2B images treated independently | view A and view B of the same image paired; P = symmetrised joint |

- R and its gradient: [`regularizer`](b27_full_pc.py#L93)
- Total energy E = mean[½(‖e1‖² + ‖e2‖²) + τ·KL(p‖σ) + (5/2)(mean y − t)²] + λR, τ = 0.1: [`energy`](b27_full_pc.py#L136)
- New rows 5–9 start from the common base row plus fixed random contrasts: [`initialize_new_rows`](b27_full_pc.py#L66)

## 4. Hidden-state inference (B27)
Weights are fixed. h1, h2 and z take 500 simultaneous steps, starting from the forward pass with step 0.1. h1 and h2 stay ≥ 0, and the step is halved whenever E rises.

- Forces N·∂E/∂state: z: τ·Jᵀ(log p − log σ) + Nλ·∂R/∂z; h2: e2 − e_out·W_new, with e_out = (t − mean y) + p − σ; h1: e1 − conv2ᵀ(e2 ⊙ ReLU′): [`forces`](b27_full_pc.py#L153)
- Inference loop: [`anchor_inference`](b27_full_pc.py#L177)
- Replay images: 10 steps on h1 and h2, with the output clamped to one-hot(label) over all ten outputs: [`replay_infer`](b27_full_pc.py#L311)
- Autograd confirmation: [`gradient_checks`](b27_gradient_check.py#L55)

## 5. Local weight and bias updates (B27)
Learned: conv2 and output rows 5–9. Fixed: conv1 and rows 0–4 (hash checked every pass).

- conv2: ΔW2 = η·(e2 ⊙ ReLU′) ⋆ h1 / N, and Δb2 = η·mean over batch and positions. New rows (centred): ΔW = η·mean[e_out(h2 − μ)ᵀ], Δb = η·mean(e_out) − ΔW·μ: [`anchor_deltas`](b27_full_pc.py#L223)
- Replay uses the same blocks with new-row error −y_new: [`replay_deltas`](b27_full_pc.py#L341)
- An update is kept only if the fixed-state energy does not rise; otherwise η is halved: [`anchor_learn`](b27_full_pc.py#L268), [`replay_learn`](b27_full_pc.py#L357)
- η₀ = min(0.032, 1/L_max) = 0.003347: [`initial_learning_rate`](b27_full_pc.py#L429)
- One update = two views → inference → anchor learning → replay inference → replay learning: [`one_update`](b27_full_pc.py#L478). 40 passes = 3,560 updates: [`train_arm`](b27_full_pc.py#L513)

## 6. Evaluation with all ten outputs competing
Winner = argmax over outputs 0–9 of the ordinary forward pass. No gate and no inferred states are used. Digits 5–9 are matched to outputs 5–9 by the Hungarian method (evaluation only). "Restricted grouping" lets only outputs 5–9 compete and is a secondary measure.

- [`evaluate_model`](b27_evaluate.py#L36), [`summarise`](b27_evaluate.py#L48); label-free pool probe: [`probe`](b27_evaluate.py#L97)

## B24 vs B27: do not confuse the hidden states

| | B24 (reference) | B27 |
|---|---|---|
| h1, h2 | **frozen** at the forward pass | **inferred**, 500 steps |
| Inferred variables | z only | h1, h2, z |
| Extra term | graph soft normalized cut λ_g·J (20-NN graph, λ_g = 5.7589) | λR (A or B) |
| Level target t(x) | base on the pool image | base on each view |
| Views | none | two augmented views per image |
| Learned | output rows 5–9 | conv2 + output rows 5–9 |
| Replay | forward states, target 0 for outputs 5–9 | inferred states, one-hot clamp |
| η | 0.002419 (seed 99), no energy check | η₀ = 0.003347, halved if E rises |
| Raw all-ten identification (seed 99) | 45.62 % | A 21.02 %, B 34.40 % (epoch 40) |

B24 code: C1 energy [`c1_energy`](b24_reference/b24_frozen_states.py#L44), graph term [`ncut_batch`](b24_reference/b24_frozen_states.py#L91), z inference [`ncut_inference`](b24_reference/b24_frozen_states.py#L113), row updates [`anchor_learn`](b24_reference/b24_frozen_states.py#L166) and [`replay_learn`](b24_reference/b24_frozen_states.py#L181), one batch [`b24_batch_update`](b24_reference/b24_frozen_states.py#L190).

## Confidence and diversity penalties: B19/B20 and B25
Hidden states are frozen as in B24, and there is no graph term. Only z is inferred, and only output rows 5–9 learn. Gate pool at α = 0.05.

- Objective E = C1 energy + α·mean H(p) − β·(N/b)·H(p̄): [`mi_objective`](b19_b25_reference/b19_b25_entropy_penalties.py#L70). p̄ is the pool-mean choice: [`mi_pool_batch`](b19_b25_reference/b19_b25_entropy_penalties.py#L57)
- z inference (500 steps): [`mi_inference`](b19_b25_reference/b19_b25_entropy_penalties.py#L86). One batch: [`penalty_batch_update`](b19_b25_reference/b19_b25_entropy_penalties.py#L181)
- B19/B20: α = β = λ₀ = 0.1599. B25: α = λ₀ and β = 4, 16, 64 × λ₀.
- B27 condition A uses the same two terms (mean H(p) − H(mean p), λ = 0.1599). It differs in three ways: the mean is over the batch, h1 and h2 are inferred, and conv2 learns: [`regularizer`](b27_full_pc.py#L93)

Numbers are from the B24 and B27 results records and from the B24 run's `config.json` and `preflight/s99/calibration.json`.
