# RET Framework — Issues and Fixes Log

## 1. Multi-modal averaging floor

**Issue:** Unconditional flow on MNIST plateaued at flow loss ~0.61 and would not go lower. Samples looked like blurry average blobs rather than distinct digits.

**Cause:** Without class conditioning, the velocity field tries to map noise to all 10 digit classes simultaneously. The optimal solution for an unconditional MSE-based flow is to average over all modes — producing a single blurry "average digit" rather than any real digit.

**Fix:** Enabled the `ModeEncoder` (Gumbel-softmax, `latent_dim=10`, `tau=0.5`) to condition the velocity field on a discrete latent class variable `z`. During warmup, `z` is encoded from the real target `x_pos`; at inference, `z` is sampled from the prior.

```yaml
model:
  velocity:
    latent_dim: 10
  encoder:
    latent_type: "discrete"
    latent_dim: 10
    tau: 0.5
```

---

## 2. Flow warmup too short for encoder to learn

**Issue:** Mode encoder was enabled but flow loss still plateaued near 0.61. Digits were not forming even after 21 warmup epochs.

**Cause:** `flow_warmup_steps: 5000` (~21 epochs) was not enough time for the encoder to learn the class structure of MNIST before mining activated.

**Fix:** Increased warmup to 20000 steps (~85 epochs), giving the encoder time to associate `z` with digit identity before EBM mining takes over.

```yaml
training:
  flow_warmup_steps: 20000
```

---

## 3. `velocity_field.input_dim` attribute missing

**Issue:** `Trainer.sample()` crashed trying to access `self.velocity_field.input_dim`.

**Cause:** `VelocityField.__init__` did not store `input_dim` as an instance attribute.

**Fix:** Added `self.input_dim = input_dim` in `VelocityField.__init__`.

---

## 4. Duplicate training log lines

**Issue:** Every log line printed twice (or more), making it hard to read progress.

**Cause:** Multiple `python train.py` processes were running simultaneously from prior interrupted runs.

**Fix:** Kill all python processes before restarting:
```bash
taskkill /F /IM python.exe
```

---

## 5. Pure noise from `samples.pt`

**Issue:** Loading `outputs/mnist/samples.pt` showed pure noise even though training appeared to be working.

**Cause:** `samples.pt` was written by a previous failed run and was never overwritten during the current run (which had not yet finished).

**Fix:** Added `save_every: 25` periodic checkpoints so intermediate model weights are saved every 25 epochs. Use `visualize.py --ckpt_epoch N` to generate fresh images from any checkpoint.

---

## 6. Periodic checkpoints not saving mode encoder (early runs)

**Issue:** Checkpoints at epochs 25, 50, 75 had `velocity_field_epochNNNN.pt` and `energy_model_epochNNNN.pt` but no `mode_encoder_epochNNNN.pt`.

**Cause:** The mode encoder save was added to `trainer.py` after those epochs had already been trained.

**Fix:** The periodic checkpoint code in `Trainer.train()` was updated to include the mode encoder. Takes effect from epoch 100 onward:

```python
if self.mode_encoder is not None:
    torch.save(self.mode_encoder.state_dict(),
               ckpt_dir / f"mode_encoder_epoch{display_epoch+1:04d}.pt")
```

---

## 7. `mining_clamp: 0.5` truncating MNIST pixels

**Issue:** Samples collapsed to low-contrast gray blobs — digits lost all bright strokes and dark backgrounds, resulting in noise at inference.

**Cause:** `mine_targets()` was clamping the output `x_target` to `[-0.5, 0.5]`. MNIST pixels are normalized to `[-1, 1]`, so this cut off all white strokes (clamped from +1 to +0.5) and all black backgrounds (clamped from -1 to -0.5). The flow was then trained toward these low-contrast targets.

**Fix:** Set `mining_clamp: null` to remove output clamping entirely. Added a separate `grad_clamp` parameter that clamps the energy gradient per-element *before* the eta step, controlling step size without truncating the output space.

```yaml
training:
  mining_clamp: null
  mining_grad_clamp: 1.0
```

```python
# In mine_targets():
grad = energy_model.energy_gradient(x)
if grad_clamp is not None:
    grad = grad.clamp(-grad_clamp, grad_clamp)   # clamp gradient, not output
x = x - eta * grad
```

---

## 8. Mining collapse — EBM gradient destroys the flow

**Issue:** Every mining configuration tested caused the velocity field to collapse to producing pure noise within 25 epochs of mining activation, regardless of `eta` value.

- `eta=0.05, steps=3` — max per-element displacement 0.225, immediate collapse
- `eta=0.005, steps=1` — perturbation too small, flow loss dropped to ~0.0002 (circular regression / stasis), no learning
- `eta=0.02, steps=1, grad_clamp=1.0` — collapse again within 25 epochs

**Cause:** The EBM's gradient at near-good flow samples (epoch 75+ quality) does not reliably point toward the real data manifold. The cooperative EBM-flow loop is fundamentally unstable: mining moves targets off the data manifold, flow trains toward those corrupted targets, quality degrades, EBM negatives worsen, repeat.

**Fix:** Disabled mining entirely for resumed runs by setting `flow_warmup_steps` to an impossibly large value so `ebm_active` is never True:

```python
# In train.py, resume block:
trainer_cfg.flow_warmup_steps = 10_000_000
```

The EBM still trains (it updates on `x_hat` negatives vs real `x_pos`), but its output never perturbs the flow targets. Pure class-conditional rectified flow proved stable across all tested epochs.

---

## 9. Resume code only disabling mining when mode encoder missing

**Issue:** After epoch 200, resuming with `--resume_epoch 200` triggered mining immediately. Flow loss collapsed from ~0.59 to 0.0005 within a few hundred steps — same collapse signature as issue #8.

**Cause:** The `flow_warmup_steps = 10_000_000` override was inside the `else` branch (mode encoder not found). Once `mode_encoder_epoch0200.pt` existed, the code took the `if` branch and left `flow_warmup_steps=20000` unchanged. With `resume_step=46800 > 20000`, `ebm_active=True` immediately.

**Fix:** Moved the mining-disable line outside the conditional so it always applies on resume, regardless of whether the mode encoder checkpoint exists:

```python
if mode_encoder is not None and me_path.exists():
    mode_encoder.load_state_dict(torch.load(me_path, map_location=device))
    print(f"Loaded mode encoder from {me_path}")
else:
    print("No mode encoder checkpoint found — skipping encoder load.")

# Always disable mining on resume
trainer_cfg.flow_warmup_steps = 10_000_000
```

---

## 10. Reflow not z-aware

**Issue:** Reflow generated `(x_0, x_1)` pairs but discarded the `z` latent used during generation. The reflowed velocity field was then trained without `z`, stripping out all class conditioning.

**Cause:** Original `_reflow()` did not store or pass `z` alongside the pair data.

**Fix:** Rewrote `_reflow()` to sample `z` from the prior before generation, store it alongside `(x_0, x_1)`, include it in the `TensorDataset`, and pass it as `z_override` to `flow_loss()` during reflow training.

```python
z_b = self.mode_encoder.sample_prior(b, self.device) if self.mode_encoder else None
x1 = rk4_integrate(self.velocity_field, x0, n_steps=cfg.reflow_euler_steps, z=z_b)
# ...
dataset = torch.utils.data.TensorDataset(x0_all, x1_all, z_all)
```

---

## 11. `flow_loss` not accepting pre-computed z

**Issue:** During the mining phase, `z_prior` was sampled once (for x_hat generation) but `flow_loss` would re-encode `x_target` through the mode encoder, producing an inconsistent `z`. This broke the conditional branch alignment between generation and training.

**Fix:** Added `z_override` parameter to `flow_loss()`. When provided, it skips the encoder entirely and uses the supplied `z` directly:

```python
def flow_loss(velocity_field, x_0, x_target, mode_encoder=None, z_override=None):
    z = z_override
    if z_override is None and mode_encoder is not None:
        z, enc_info = mode_encoder(x_target)
```

---

## 12. LR scheduler not fast-forwarded on resume

**Issue:** Resuming from epoch N would restart the cosine annealing LR schedule from the beginning, giving a high learning rate that had already decayed to a lower value at epoch N.

**Fix:** Added `resume()` method to `Trainer` that recreates the LR schedulers with `last_epoch=step` to continue the cosine decay curve from the correct position:

```python
def resume(self, step: int, epoch_offset: int = 0):
    self.step = step
    self._epoch_offset = epoch_offset
    self.sched_flow = optim.lr_scheduler.CosineAnnealingLR(
        self.opt_flow, T_max=self.config.total_steps, eta_min=1e-6, last_epoch=step)
    self.sched_ebm = optim.lr_scheduler.CosineAnnealingLR(
        self.opt_ebm, T_max=self.config.total_steps, eta_min=1e-8, last_epoch=step)
```

---

## 13. Epoch display incorrect after resume

**Issue:** After resuming from epoch 75, the log showed `[000 | ...]`, `[001 | ...]` instead of `[075 | ...]`, `[076 | ...]`. Checkpoint filenames were also wrong.

**Fix:** Added `_epoch_offset` to `Trainer`. Display epoch = loop epoch + `_epoch_offset`. Checkpoints use `display_epoch` for correct labelling.

```python
display_epoch = epoch + self._epoch_offset
```

---

## Summary of stable training recipe

1. Train unconditionally first — the mode encoder needs warm-up time (~85 epochs) to learn class structure before it helps.
2. **Never enable mining** (`flow_warmup_steps: 10_000_000` on any resume) — EBM gradient consistently destroys the flow regardless of `eta` or clamping settings.
3. `mining_clamp` must be `null` for MNIST — any output clamping below 1.0 truncates the pixel range and corrupts targets.
4. Always save periodic checkpoints (`save_every: 25`) — the final `samples.pt` may be from a previous failed run.
5. Reflow at the end — run after the main loop converges for clean single-step inference. Ensure reflow stores and passes `z`.
