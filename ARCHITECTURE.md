# Rectified Energy Transport (RET): Architecture Document

**Rectified Flow for Energy-Based Models**
*Atirath Chunduri — Stevens Institute of Technology, ECE*

---

## 1. Problem Statement

Energy-Based Models (EBMs) define unnormalized densities as:

```
p_φ(x) = exp(-E_φ(x)) / Z_φ
```

Training requires drawing **negative samples** from `p_φ` at each iteration. Traditional MCMC methods fail here because they scale as `O(exp(ΔE))` in the presence of high energy barriers.

Existing unified frameworks that combine optimal transport with EBMs achieve high-fidelity generation but are **bottlenecked at inference**: their velocity field is analytically defined as the gradient of the energy potential (`-∇_x V_θ(x)`), so every ODE integration step requires an autograd backward pass.

### Goal

Decouple the velocity field from the energy potential by replacing MCMC with a **dedicated learned neural sampler** (Rectified Flow). This yields:

- Distillation-free generative model
- State-of-the-art EBM density estimation
- **1–5 explicit Euler steps** at inference — no autograd overhead

---

## 2. The RET Framework

Two cooperating networks trained in an alternating loop:

| Component | Symbol | Role |
|-----------|--------|------|
| Energy model | `E_φ(x)` | Scores sample quality; defines the target density |
| Velocity field | `v_θ(x_t, t)` | Transports noise to data; generates negative samples for EBM |

```
┌───────────────────────────────────────────────────────┐
│                    RET Training Loop                  │
│                                                       │
│  x_0 ~ N(0,I) ──► [v_θ ODE integration] ──► x̂_1       │
│                                          │            │
│         ┌────────────────────────────────┘            │
│         ▼                                             │
│  x_target = x̂_1 - η ∇_x E_φ(x̂_1)   (Target Mining)    │
│         │                                             │
│         ├──► Update θ via L_Flow      (Flow Update)   │
│         └──► Update φ via L_EBM       (EBM Update)    │
└───────────────────────────────────────────────────────┘
```

---

## 3. Phase I — EBM Update (Contrastive Divergence)

The energy model is trained using **flow-generated negative samples** instead of MCMC chains. Let `p_θ(x̂_1)` be the implicit distribution of the velocity field's output.

**Objective:**

```
L_EBM(φ) = E_{x⁺ ~ D}[E_φ(x⁺)]  −  E_{x⁻ ~ p_θ(x̂_1)}[E_φ(x⁻)]
```

- `x⁺` — real data samples (low energy encouraged)
- `x⁻` — flow-generated samples, i.e. `x̂_1` (high energy encouraged)

The flow acts as a fast, amortized negative sampler, replacing the slow MCMC chain.

---

## 4. Phase II — Flow Update (Energy-Guided Reflow)

### 4.1 ODE Integration

Starting from Gaussian noise, the flow produces an unrefined sample by solving:

```
dx_t/dt = v_θ(x_t, t),    x_0 ~ N(0,I),    t ∈ [0,1]

x̂_1 = x_0 + ∫₀¹ v_θ(x_t, t) dt
```

### 4.2 Step 1 — Target Mining

The unrefined output `x̂_1` is refined toward a true energy minimum with a single gradient step:

```
x_target = x̂_1 − η ∇_x E_φ(x̂_1)
```

This decouples the energy gradient from the ODE integration — the autograd pass occurs once per training step on a fixed point, not inside the ODE solver.

### 4.3 Step 2 — Rectified Regression

The flow is trained to map noise directly to the energy-refined targets along **straight-line (linear) paths**:

```
L_Flow(θ) = E_{t~U(0,1), x_0~N(0,I)} [ ‖ v_θ(x_t, t) − (x_target − x_0) ‖² ]
```

where the linear interpolant along the path is:

```
x_t = (1−t) x_0 + t x_target
```

This is the core rectified flow objective: the target velocity is the **constant straight-line direction** from noise to target.

---

## 5. Multi-Modal Extension & Inverse Problems

### 5.1 Latent Variable Conditioning (Mode Separation)

Standard rectified flow averages velocities across modes, potentially landing in low-density regions between them. To preserve mode separation, condition the velocity field on a latent mode selector `z`:

```
v_θ(x_t, t, z),    z ~ q_ψ(z | x_target)
```

The encoder `q_ψ` infers which mode a target belongs to; the flow then learns a separate transport path per mode.

### 5.2 Inverse Problems (Constrained Generation)

For partial observations `y = Ax` (compressed sensing, inpainting, etc.), augment the energy with a data-fidelity term:

```
E_total(x) = E_φ(x) + λ ‖y − Ax‖²
```

The target mining step automatically minimizes this joint energy — **zero-shot constraint satisfaction** without retraining.

---

## 6. Training Algorithm

```
Initialize: E_φ, v_θ

For each iteration:
  1. Sample x_0 ~ N(0,I)
  2. Integrate ODE:  x̂_1 = x_0 + ∫₀¹ v_θ(x_t,t) dt
  3. Target mining:  x_target = x̂_1 − η ∇_x E_φ(x̂_1)
  4. Flow update:    θ ← θ − α ∇_θ L_Flow(x_0, x_target)
  5. EBM update:     φ ← φ − α ∇_φ L_EBM(x⁺, x̂_1)

[Optional] Reflow pass:
  - Generate (x_0, x_1) pairs from trained flow
  - Retrain v_θ on these pairs to straighten trajectories further
```

---

## 7. Inference

At inference only `v_θ` is needed — no energy gradient required:

```
x_sample = x_0 + Σᵢ₌₀^{N−1} v_θ(xᵢ, tᵢ) Δt
```

`N ∈ {1, 2, 3, 4, 5}` Euler steps. With `N=1` this reduces to a single forward pass:

```
x_sample ≈ x_0 + v_θ(x_0, 0)
```

---

## 8. Key Theoretical Advantages

| Property | Mechanism |
|----------|-----------|
| **Optimal Transport Efficiency** | Linear paths minimize kinetic energy of transport (straight = shortest) |
| **Simulation-Free Flow Training** | `∇_θ L_Flow` depends only on current network evals; no ODE backprop |
| **Energy Barrier Tunneling** | Global transport maps skip over high-energy barriers that trap local MCMC |
| **Ultra-Fast Inference** | Decoupled feed-forward `v_θ` needs only 1–5 Euler steps; 100–200× faster than MCMC |
| **Stable Min-Max Dynamics** | Avoiding ODE backprop stabilizes the adversarial EBM training loop |

---

## 9. Component Summary

```
┌─────────────────────────────────────────────────────────────┐
│  TRAINING                                                   │
│                                                             │
│  Real data x⁺ ──────────────────────────────┐              │
│                                             ▼              │
│  x_0 ~ N(0,I) ──► v_θ (ODE) ──► x̂_1 ──► E_φ ◄── L_EBM   │
│                              │                             │
│                              ▼                             │
│                       Target Mining                        │
│                    x_target = x̂_1 - η∇E_φ(x̂_1)           │
│                              │                             │
│                              ▼                             │
│                  Rectified Regression ──► L_Flow ──► v_θ   │
│                                                             │
├─────────────────────────────────────────────────────────────┤
│  INFERENCE  (v_θ only, no E_φ)                              │
│                                                             │
│  x_0 ~ N(0,I) ──► v_θ (1–5 Euler steps) ──► x_sample      │
└─────────────────────────────────────────────────────────────┘
```

---

## 10. Notation Reference

| Symbol | Meaning |
|--------|---------|
| `E_φ(x)` | Energy function (neural net, params φ) |
| `v_θ(x_t, t)` | Velocity field (neural net, params θ) |
| `x_0` | Noise sample from `N(0,I)` |
| `x̂_1` | Unrefined flow output |
| `x_target` | Energy-refined target |
| `x_t` | Linear interpolant at time t |
| `η` | Target mining step size |
| `λ` | Inverse problem constraint weight |
| `z` | Latent mode selector |
| `A` | Linear measurement operator |
| `y` | Partial observation |
