# Rectified Energy Transport (RET): Revised Architecture

**Rectified Flow for Energy-Based Models — Implementation v2**
*Atirath Chunduri — Stevens Institute of Technology, ECE*

---

## 1. Overview

The Rectified Energy Transport (RET) framework trains two cooperating neural networks — an Energy-Based Model (EBM) and a Rectified Flow velocity field — in an alternating loop. The EBM defines a learned density over the data manifold; the velocity field transports Gaussian noise to high-quality samples in a small number of explicit Euler steps. Neither network requires autograd through the ODE solver at any point during training or inference.

This document describes the full revised architecture, including all changes made to the original formulation to address training instability, circular regression, and mode collapse.

---

## 2. Problem Statement

Standard EBMs require MCMC to draw negative samples from p_φ(x) ∝ exp(−E_φ(x)) at each training step. MCMC is slow, scales as O(exp(ΔE)) near energy barriers, and becomes impractical for high-dimensional data.

The original RET formulation replaces MCMC with a learned rectified flow sampler. However, the cooperative training loop suffers from two failure modes identified during implementation:

1. **Circular regression**: The flow is trained on targets derived from its own output. Once the flow partially converges, the target x_target ≈ x_hat and the flow loss trivially approaches zero — the EBM signal stops propagating.

2. **EBM landscape inversion**: The L2 regularisation coefficient controls an equilibrium energy scale. With a poorly chosen coefficient or aggressive mining, the EBM energy ordering (e_neg > e_pos) can invert, causing mining to push samples *away* from the data manifold.

Both failure modes are addressed in v2 through architectural and training procedure changes described below.

---

## 3. Network Components

### 3.1 Energy Model E_φ(x, y)

**Architecture — Patch-Aware MLP with Spectral Normalisation**

The energy model splits the input x into N spatial patches and processes them through a shared patch embedding, mirroring the spatial decomposition of the DiT velocity field. This ensures that mining gradients ∇_x E_φ are patch-coherent rather than pixel-independent.

```
Input x ∈ R^D
  │
  ├─► Reshape → (B, N, patch_dim)          N = D / patch_dim
  │
  ├─► Shared SN-Linear(patch_dim, H) + SiLU    [per-patch projection]
  │
  ├─► Mean-pool over N patches → (B, H)
  │
  ├─► [+ class_emb(y)]                          [if class-conditional]
  │
  ├─► SN-Linear(H, H) + SiLU                   [integration layer]
  │
  ├─► ResBlock × n_layers                       [each: SN-Linear + SiLU + SN-Linear + skip]
  │
  └─► SN-Linear(H, 1) → scalar E_φ(x[, y])
```

Spectral normalisation on every linear layer bounds the Lipschitz constant of the energy landscape, preventing gradient explosion during the multi-step mining descent.

**Class Conditioning**: For labeled datasets, a learned embedding matrix maps integer class labels y ∈ {0,...,K−1} to a hidden-dim vector added to the pooled patch representation before the integration layer:

```
h = patch_pool(x) + class_emb(y)
```

**Energy Gradient (Mining)**: The gradient ∇_x E_φ(x, y) is computed by detaching x from the graph, enabling grad on the detached leaf, and calling autograd.grad. The model is set to eval mode during this computation to disable dropout and ensure deterministic gradients:

```python
x_leaf = x.detach().requires_grad_(True)
energy = E_φ(x_leaf, y)
grad   = autograd.grad(energy.sum(), x_leaf)[0]
```

**Hyperparameters (MNIST)**:

| Parameter | Value |
|-----------|-------|
| hidden_dim | 512 |
| n_layers | 6 |
| patch_dim | 16 |
| n_classes | 10 |
| dropout | 0.1 |

---

### 3.2 Velocity Field v_θ(x_t, t, z) — DiT

**Architecture — Diffusion Transformer with adaLN-Zero Conditioning**

The velocity field is implemented as a Diffusion Transformer (DiT). The input x_t ∈ R^D is split into N = D/patch_dim patches, projected to hidden_dim, and processed as a sequence of tokens. Time t and optional class latent z are injected into every DiT block via adaLN-Zero conditioning.

```
x_t ∈ R^D
  │
  ├─► PatchEmbed: (B, D) → (B, N, H)            linear projection per patch
  │
  ├─► [+ positional encoding]
  │
  ├─► DiT Block × n_layers:
  │     ├─► adaLN-Zero(t, z) → (α, β, γ, α', β', γ')
  │     ├─► LayerNorm → scale/shift → Multi-Head Self-Attention → gate
  │     └─► LayerNorm → scale/shift → MLP(H, mlp_ratio·H, H) → gate
  │
  ├─► Final LayerNorm
  │
  └─► Linear(H, patch_dim) → unpatch → v_θ(x_t, t, z) ∈ R^D
```

**Class Conditioning**: For class-conditional training, the class label y is encoded as a one-hot vector z = one_hot(y) ∈ R^K. This is projected through the adaLN-Zero conditioning MLP alongside the time embedding, giving each class a separate learned modulation of every DiT block.

**Hyperparameters (MNIST)**:

| Parameter | Value |
|-----------|-------|
| hidden_dim | 512 |
| n_layers | 6 |
| n_heads | 8 (64 dim/head) |
| patch_dim | 16 (784/16 = 49 tokens) |
| mlp_ratio | 4 |
| time_dim | 256 |
| latent_dim (z) | 10 |
| dropout | 0.1 |

---

### 3.3 Mode Encoder q_ψ(z | x_target) — Optional

For unlabeled multi-modal datasets where class labels are unavailable, a learned encoder maps x_target to a latent mode selector z. This prevents the velocity field from averaging velocities across distinct modes, which would cause trajectories to land in low-density inter-mode regions.

Two variants are supported:
- **Continuous**: z ~ N(μ_ψ(x), σ_ψ(x)), reparameterised. KL(q ‖ N(0,I)) added to L_Flow.
- **Discrete**: z ~ Categorical(π_ψ(x)), Gumbel-softmax relaxation for gradients.

For MNIST (labeled), the mode encoder is bypassed: z = one_hot(y) is passed directly, which is strictly superior to a learned encoder when ground-truth labels are available.

---

## 4. Training Procedure

### 4.1 Phase I — EBM Update (Contrastive Divergence)

The EBM is trained to assign lower energy to real data x⁺ and higher energy to flow-generated samples x⁻ = x̂_1:

```
L_EBM(φ) = E_{x⁺ ~ D}[E_φ(x⁺, y)] − E_{x⁻ ~ p_θ}[E_φ(x⁻, y)]
           + λ_reg · (E[E_φ(x⁺)²] + E[E_φ(x⁻)²])
```

The L2 regularisation term λ_reg bounds the energy magnitude and stabilises the EBM landscape. Its equilibrium values are:

```
E(x⁺)* = −1 / (2λ_reg),    E(x⁻)* = +1 / (2λ_reg)
```

With λ_reg = 0.1 the equilibrium is ±5, giving a contrast of 10 at full convergence.

**Negative sampling with replay buffer**: To stabilise the negative distribution as the flow improves, EBM negatives are drawn 50% from the current x̂_1 and 50% from a replay buffer of past x̂_1 values (buffer size 10,000). This prevents the EBM from overfitting to the current flow distribution at any single step.

**Contrast monitoring**: After each EBM update, the contrast

```
c = E[E_φ(x⁻)] − E[E_φ(x⁺)]
```

is checked against a threshold (0.1). If c < threshold, mining is skipped for the next step. This prevents mining from running when the EBM landscape has inverted and gradients point in the wrong direction.

---

### 4.2 Phase II — Flow Update (Mixed Objective)

#### Original Formulation

The original RET paper trains the velocity field purely on EBM-mined targets:

```
L_Flow(θ) = E_{t~U(0,1)} [ ‖ v_θ(x_t, t, z) − (x_target − x_0) ‖² ]
```

where x_target = x̂_1 − η ∇_x E_φ(x̂_1) and x_t = (1−t)x_0 + t·x_target.

#### Failure Mode: Circular Regression

In the original formulation, x_target is derived from x̂_1 = ODE(v_θ, x_0), using the *same* x_0 as the flow loss. This creates a fixed-point:

```
x_target = ODE(v_θ, x_0) − η∇E ≈ x̂_1    (when η is small)
```

The flow trivially satisfies L_Flow → 0 by predicting its own output. The EBM signal stops propagating.

#### v2 Fix: Mixed Objective with Decoupled Noise

The flow loss is split into two components:

```
L_Flow(θ) = (1 − w) · L_real + w · L_guided
```

**Real data component** (always active):
```
L_real = E_t [ ‖ v_θ(x_t, t, z) − (x_pos − x_0) ‖² ]

where  x_t = (1−t)x_0 + t·x_pos,   x_pos ~ D (real data)
```

This anchors the flow to the true data distribution at every step and prevents circular regression from collapsing the loop.

**EBM-guided component** (post-warmup only):
```
L_guided = E_t [ ‖ v_θ(x_t, t, z) − (x_target − x_0_guide) ‖² ]

where  x_t      = (1−t)x_0_guide + t·x_target
       x_target = x̂_1 − η ∇_x E_φ(x̂_1)     [mined from x_hat via original x_0]
       x_0_guide ~ N(0, I)                     [fresh, independent of x_hat]
```

The key change: **x_0_guide is freshly sampled and independent of the x_0 that generated x_hat**. The flow loss for the guided component therefore cannot be trivially minimised by predicting the current ODE trajectory — it must genuinely learn to reach the EBM-mined target from a new starting point.

The weight w = 0.3 means 70% of the gradient always comes from real data, and 30% from EBM guidance.

#### Multi-Step Mining

x_target is computed by running K gradient descent steps on E_φ from x̂_1:

```
x^(0) = x̂_1
x^(k+1) = x^(k) − η · clip(∇_x E_φ(x^(k), y), −c_grad, +c_grad)    k = 0,...,K−1
x_target = clip(x^(K), −c_clamp, +c_clamp)
```

With K = 10 steps and η = 0.1, the target can travel up to 1.0 units per dimension from x̂_1, placing it substantially closer to the data manifold than a single small step would allow.

An energy improvement check is applied per sample: if E_φ(x_target) ≥ E_φ(x̂_1), the mining overshot or the landscape is miscalibrated for that sample, and x_target falls back to x̂_1.

**Mining hyperparameters**:

| Parameter | Value | Role |
|-----------|-------|------|
| mining_eta η | 0.1 | Step size per gradient step |
| mining_steps K | 10 | Number of gradient descent steps |
| mining_grad_clamp c_grad | 1.0 | Per-element gradient clamp |
| mining_clamp c_clamp | 1.5 | Output range clamp |
| ebm_guidance_weight w | 0.3 | Fraction of flow loss from mined targets |

---

### 4.3 Warmup Phase

Before mining activates, the flow is trained exclusively on real data:

```
Steps 0 → flow_warmup_steps:    L_Flow = L_real  (w = 0, no mining)
Steps > flow_warmup_steps:       L_Flow = (1−w)·L_real + w·L_guided
```

Warmup serves two purposes:
1. The flow learns a baseline transport from N(0,I) to the data distribution before the EBM provides refinement
2. The EBM builds sufficient contrast (c > 0.1) before its gradients are trusted for mining

For MNIST (DiT): warmup_steps = 5000 ≈ 21 epochs.

---

### 4.4 Dual Reflow Pass

Standard rectified flow trajectories are curved after training because x_0 and x_1 are randomly coupled. The reflow procedure generates (x_0, x_1) pairs from the *current* trained flow and retrains v_θ on them, straightening trajectories for single-step or few-step inference.

**v2 introduces two reflow passes:**

| Pass | Epoch | Purpose |
|------|-------|---------|
| First reflow | 50 | Initial trajectory straightening after EBM loop stabilises |
| Second reflow | 102 | Further straightening with a better-trained flow; enables 1-step inference |

Each pass:
1. Generates N = 60,000 (x_0, x_1[, z]) pairs using RK4 integration at 200 steps
2. Retrains v_θ for 30 epochs on these pairs using standard flow matching loss
3. Switches train_euler_steps from 20 → 3 for the remainder of training

The second reflow at epoch 102 uses the flow at a later stage of joint EBM+flow training, producing higher-quality x_1 targets and therefore straighter reflowed paths.

---

## 5. Full Training Algorithm

```
─────────────────────────────────────────────────────────────────────────────
Algorithm: RET v2 Training
─────────────────────────────────────────────────────────────────────────────
Input:    Dataset D, E_φ, v_θ, TrainerConfig
Output:   Trained E_φ, v_θ

Initialize: E_φ, v_θ with spectral-norm / Xavier init
            replay_buffer ← empty deque (maxlen=10,000)

For each training step:

  1. Sample batch:   x_pos, y ~ D
     Sample noise:   x_0 ~ N(0, I)
     Build label:    z_flow = one_hot(y)   [if class-conditional]

  2. Generate flow output (no grad):
        x_hat = Euler(v_θ, x_0, n_steps=train_euler_steps, z=z_flow)

  3. If step ≥ warmup_steps AND contrast_ok:
        Mine target (K steps):
          x_target = x_hat
          for k = 1..K:
            x_target ← x_target − η · clip(∇_x E_φ(x_target, y), ±c_grad)
          x_target ← clip(x_target, ±c_clamp)
          Accept x_target[i] only if E_φ(x_target[i]) < E_φ(x_hat[i])

  4. Flow update:
        x_0_guide ~ N(0, I)                          [fresh, independent]
        L_real   = FlowLoss(v_θ, x_0,       x_pos,    z_flow)
        L_guided = FlowLoss(v_θ, x_0_guide, x_target, z_flow)  [if mining active]
        L_Flow   = (1 − w)·L_real + w·L_guided
        θ ← θ − α_θ · ∇_θ L_Flow

  5. EBM update:
        replay_buffer.push(x_hat, y)
        x_neg = concat(x_hat[:B/2], sample(replay_buffer, B/2))
        L_EBM = mean(E_φ(x_pos, y)) − mean(E_φ(x_neg, y))
              + λ_reg · (mean(E_φ(x_pos)²) + mean(E_φ(x_neg)²))
        φ ← φ − α_φ · ∇_φ L_EBM

  6. Contrast check:
        c = mean(E_φ(x_neg)) − mean(E_φ(x_pos))
        contrast_ok ← (c ≥ 0.1)

  7. At epoch 50:  run Reflow(v_θ, n_samples=60k, epochs=30, steps=200)
                   train_euler_steps ← 3

  8. At epoch 102: run Reflow(v_θ, n_samples=60k, epochs=30, steps=200)

─────────────────────────────────────────────────────────────────────────────
Reflow(v_θ, n_samples, epochs, steps):
  Pairs ← {(x_0^i, RK4(v_θ, x_0^i, steps)[, z^i])}  for i = 1..n_samples
  For each reflow epoch:
    For each batch (x_0, x_1[, z]) from Pairs:
      L_reflow = FlowLoss(v_θ, x_0, x_1, z)
      θ ← θ − α_θ · ∇_θ L_reflow
─────────────────────────────────────────────────────────────────────────────
```

---

## 6. Inference

At inference time only v_θ is required — E_φ is not evaluated:

```
x_0 ~ N(0, I)
z   = one_hot(y)     [sample y uniformly from {0,...,K−1} or provide]

x_sample = x_0 + Σ_{i=0}^{N−1} v_θ(x_i, t_i, z) · Δt

N ∈ {1, 2, 3} after dual reflow
```

Post-reflow, trajectories are sufficiently straight that N = 1 reduces to a single forward pass:

```
x_sample ≈ x_0 + v_θ(x_0, 0, z)
```

---

## 7. Key Differences from Original Formulation

| Aspect | Original (v1) | Revised (v2) |
|--------|--------------|--------------|
| **Flow objective** | Pure mined targets: L(x_0, x_target) | Mixed: (1−w)·L(x_0, x_real) + w·L(x_0_guide, x_target) |
| **Circular regression** | Present — x_0 generates both x_hat and enters L_Flow | Broken — x_0_guide is fresh and independent of x_hat |
| **Mining** | Single step, small η | K=10 gradient steps, η=0.1, with energy improvement check |
| **EBM negatives** | Current x_hat only | 50% current x_hat + 50% replay buffer |
| **EBM architecture** | Unspecified | Patch-aware MLP with full spectral normalisation |
| **Class conditioning** | Latent z ~ q_ψ(z\|x_target) (learned encoder) | z = one_hot(y) from dataset labels; q_ψ available for unlabeled data |
| **Reflow** | Single pass | Dual pass (epoch 50 + epoch 102) with 30 epochs each |
| **Stability guards** | None | Warmup, contrast monitoring, mining energy check |
| **Velocity arch** | Generic | DiT with adaLN-Zero class+time conditioning |

---

## 8. Hyperparameter Summary

### Training

| Parameter | Value | Description |
|-----------|-------|-------------|
| lr_flow | 2×10⁻⁴ | AdamW LR for v_θ |
| lr_ebm | 1×10⁻⁵ | AdamW LR for E_φ |
| betas | (0.9, 0.999) | Adam momentum |
| flow_warmup_steps | 5000 | Steps before mining activates |
| train_euler_steps | 20 (→ 3 post-reflow) | Euler steps for x_hat during training |
| ebm_l2_reg λ_reg | 0.1 | EBM energy magnitude regularisation |
| ebm_grad_clip | 1.0 | Max gradient norm for E_φ |
| contrast_threshold | 0.1 | Min e_neg − e_pos to allow mining |
| replay_buffer_size | 10,000 | EBM negative replay buffer |
| mining_eta η | 0.1 | Mining gradient step size |
| mining_steps K | 10 | Mining gradient descent steps |
| mining_grad_clamp | 1.0 | Per-element gradient clamp during mining |
| mining_clamp | 1.5 | Output clamp on x_target |
| ebm_guidance_weight w | 0.3 | Fraction of L_Flow from EBM-mined targets |
| n_epochs | 300 | Total training epochs |
| batch_size | 256 | Mini-batch size |
| reflow midpoints | 50, 102 | Epochs at which reflow is triggered |
| reflow epochs | 30 | Reflow training epochs per pass |
| reflow euler steps | 200 | RK4 steps for generating reflow pairs |
| post_reflow_euler_steps | 3 | Training Euler steps after reflow |

### LR Schedule

Cosine annealing with η_min = 10⁻⁶ (flow) and 10⁻⁸ (EBM) over the full training horizon.

---

## 9. Notation Reference

| Symbol | Meaning |
|--------|---------|
| E_φ(x[, y]) | Energy function, params φ |
| v_θ(x_t, t[, z]) | Velocity field, params θ |
| q_ψ(z\|x) | Mode encoder, params ψ (optional) |
| x_0 | Noise sample ~ N(0, I) used for EBM training |
| x_0_guide | Independent noise sample ~ N(0, I) for guided flow loss |
| x̂_1 | Unrefined flow output from x_0 |
| x_target | EBM-mined refinement of x̂_1 |
| x_pos | Real data sample from dataset D |
| x_t | Linear interpolant (1−t)x_0 + t·x_1 |
| z | Class conditioning vector (one-hot or encoder output) |
| y | Integer class label |
| η | Mining step size |
| K | Number of mining gradient steps |
| w | EBM guidance weight in mixed flow objective |
| λ_reg | EBM L2 regularisation coefficient |
| c | EBM contrast = E[E_φ(x⁻)] − E[E_φ(x⁺)] |
