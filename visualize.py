"""
visualize.py — Generate and save sample grids from a trained RET model.

Usage:
    python visualize.py --config configs/mnist.yaml
    python visualize.py --config configs/mnist.yaml --steps 5 --n 128
    python visualize.py --config configs/mnist.yaml --compare_steps   # side-by-side step comparison
    python visualize.py --config configs/mnist.yaml --ckpt_epoch 25   # load periodic checkpoint
"""

import argparse
import math
import torch
import torch.nn.functional as F
import torchvision
import matplotlib.pyplot as plt
from pathlib import Path

from train import load_config, build_models, build_dataset, build_mode_encoder


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_velocity_field(cfg: dict, device: torch.device, ckpt_epoch: int | None = None):
    _, velocity_field = build_models(cfg)
    out_dir = Path(cfg["experiment"]["output_dir"])
    suffix = f"_epoch{ckpt_epoch:04d}" if ckpt_epoch else ""
    ckpt = out_dir / f"velocity_field{suffix}.pt"
    velocity_field.load_state_dict(torch.load(ckpt, map_location=device))
    velocity_field.eval().to(device)
    print(f"Loaded velocity field from {ckpt}")
    return velocity_field


def load_energy_model(cfg: dict, device: torch.device, ckpt_epoch: int | None = None):
    energy_model, _ = build_models(cfg)
    out_dir = Path(cfg["experiment"]["output_dir"])
    suffix = f"_epoch{ckpt_epoch:04d}" if ckpt_epoch else ""
    ckpt = out_dir / f"energy_model{suffix}.pt"
    energy_model.load_state_dict(torch.load(ckpt, map_location=device))
    energy_model.eval().to(device)
    print(f"Loaded energy model from {ckpt}")
    return energy_model


def load_mode_encoder(cfg: dict, device: torch.device, ckpt_epoch: int | None = None):
    mode_encoder = build_mode_encoder(cfg)
    if mode_encoder is None:
        return None
    out_dir = Path(cfg["experiment"]["output_dir"])
    suffix = f"_epoch{ckpt_epoch:04d}" if ckpt_epoch else ""
    ckpt = out_dir / f"mode_encoder{suffix}.pt"
    if not ckpt.exists():
        print(f"No mode encoder checkpoint found at {ckpt}")
        return None
    mode_encoder.load_state_dict(torch.load(ckpt, map_location=device))
    mode_encoder.eval().to(device)
    print(f"Loaded mode encoder from {ckpt}")
    return mode_encoder


def get_n_classes(cfg: dict) -> int:
    """Returns the number of classes for conditioning, or 0 if unconditional."""
    if not cfg["data"].get("use_labels", False):
        return 0
    return cfg["model"]["energy"].get("n_classes", 0)


def sample_z(n: int, n_classes: int, device: torch.device) -> torch.Tensor | None:
    """Sample random class one-hot vectors for conditioning, or None if unconditional."""
    if n_classes <= 0:
        return None
    y = torch.randint(n_classes, (n,), device=device)
    return F.one_hot(y, n_classes).float()


def sample_flow_condition(
    cfg: dict,
    velocity_field,
    mode_encoder,
    n: int,
    device: torch.device,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    n_classes = get_n_classes(cfg)
    if n_classes > 0:
        y = torch.randint(n_classes, (n,), device=device)
        return F.one_hot(y, n_classes).float(), y
    if getattr(velocity_field, "latent_dim", 0) > 0 and mode_encoder is not None:
        return mode_encoder.sample_prior(n, device), None
    return None, None


def get_real_batch(dataset, indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
    """
    Sample items from dataset, handling both labeled (x, y) and unlabeled (x) cases.
    Returns (x_batch, y_batch_or_None).
    """
    items = [dataset[i.item()] for i in indices]
    if isinstance(items[0], tuple):
        x = torch.stack([item[0] for item in items])
        y = torch.stack([item[1] for item in items])
        return x, y
    return torch.stack(items), None


def generate_samples(
    velocity_field,
    n: int,
    input_dim: int,
    n_steps: int,
    device: torch.device,
    cfg: dict,
    mode_encoder=None,
    energy_model=None,
    ebm_refine_steps: int = 0,
    ebm_refine_eta: float = 0.05,
    ebm_refine_clamp: float = 1.5,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Returns generated samples plus the class labels used for conditional scoring."""
    with torch.no_grad():
        x = torch.randn(n, input_dim, device=device)
        z, y = sample_flow_condition(cfg, velocity_field, mode_encoder, n, device)
        dt = 1.0 / n_steps
        for i in range(n_steps):
            t = torch.full((n,), i * dt, device=device)
            x = x + velocity_field(x, t, z) * dt

    if energy_model is not None and ebm_refine_steps > 0:
        for _ in range(ebm_refine_steps):
            grad = energy_model.energy_gradient(x, y)
            x = (x - ebm_refine_eta * grad).clamp(-ebm_refine_clamp, ebm_refine_clamp)

    return x.detach(), y


def to_image_grid(
    samples: torch.Tensor,
    dataset,
    nrow: int = 8,
) -> torch.Tensor:
    """
    Converts flat sample vectors to a torchvision image grid.
    Falls back gracefully if the dataset has no `to_image` method.
    """
    if hasattr(dataset, "to_image"):
        imgs = dataset.to_image(samples.cpu())       # (N, C, H, W)
    else:
        d = samples.shape[1]
        h = int(math.isqrt(d))
        imgs = ((samples.cpu().clamp(-1, 1) + 1.0) / 2.0).view(-1, 1, h, h)
    return torchvision.utils.make_grid(imgs, nrow=nrow, padding=2, normalize=False)


def langevin_sample(
    energy_model,
    n: int,
    input_dim: int,
    device: torch.device,
    n_classes: int = 0,
    n_steps: int = 500,
    step_size: float = 0.01,
    noise_scale: float = 1.0,
    clamp: float = 1.5,
) -> torch.Tensor:
    """
    Sample from p(x) ∝ exp(-E_φ(x)) via Langevin MCMC.

    Update rule (unadjusted Langevin):
        x ← x - (step_size/2) · ∇E(x) + sqrt(step_size) · noise_scale · ε,  ε ~ N(0,I)

    Setting noise_scale=0 gives pure gradient descent (converges to modes only).
    Setting noise_scale=1 gives the correct Langevin stationary distribution.
    """
    x = torch.randn(n, input_dim, device=device)
    y = torch.randint(n_classes, (n,), device=device) if n_classes > 0 else None

    for _ in range(n_steps):
        grad = energy_model.energy_gradient(x, y)
        noise = torch.randn_like(x) * noise_scale * (step_size ** 0.5)
        x = x - 0.5 * step_size * grad + noise
        x = x.clamp(-clamp, clamp)

    return x.detach()


# ── Plot functions ─────────────────────────────────────────────────────────────

def save_ebm_sample_grid(cfg: dict, device: torch.device, n: int, out_path: Path,
                         ckpt_epoch: int | None = None,
                         langevin_steps: int = 500, step_size: float = 0.01,
                         noise_scale: float = 1.0):
    """Sample purely from the EBM via Langevin MCMC and save a grid."""
    energy_model = load_energy_model(cfg, device, ckpt_epoch)
    dataset      = build_dataset(cfg)
    input_dim    = cfg["model"]["input_dim"]
    n_classes    = get_n_classes(cfg)

    samples = langevin_sample(energy_model, n, input_dim, device,
                              n_classes=n_classes,
                              n_steps=langevin_steps,
                              step_size=step_size,
                              noise_scale=noise_scale)
    grid = to_image_grid(samples, dataset, nrow=int(n ** 0.5))

    plt.figure(figsize=(10, 10))
    plt.imshow(grid.permute(1, 2, 0).squeeze(), cmap="gray")
    plt.axis("off")
    plt.title(f"{n} EBM samples — {langevin_steps} Langevin steps (η={step_size})", fontsize=14)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved EBM sample grid → {out_path}")


def save_sample_grid(cfg: dict, device: torch.device, n: int, n_steps: int, out_path: Path,
                     ckpt_epoch: int | None = None,
                     ebm_refine_steps: int = 0, ebm_refine_eta: float = 0.05):
    """Generates n samples and saves a grid image."""
    velocity_field = load_velocity_field(cfg, device, ckpt_epoch)
    energy_model   = load_energy_model(cfg, device, ckpt_epoch) if ebm_refine_steps > 0 else None
    mode_encoder   = load_mode_encoder(cfg, device, ckpt_epoch)
    dataset        = build_dataset(cfg)
    input_dim      = cfg["model"]["input_dim"]

    samples, _ = generate_samples(
        velocity_field,
        n,
        input_dim,
        n_steps,
        device,
        cfg,
        mode_encoder=mode_encoder,
        energy_model=energy_model,
        ebm_refine_steps=ebm_refine_steps,
        ebm_refine_eta=ebm_refine_eta,
    )
    grid    = to_image_grid(samples, dataset, nrow=int(n ** 0.5))

    plt.figure(figsize=(10, 10))
    plt.imshow(grid.permute(1, 2, 0).squeeze(), cmap="gray")
    plt.axis("off")
    refine_tag = f" + {ebm_refine_steps}×EBM (η={ebm_refine_eta})" if ebm_refine_steps > 0 else ""
    plt.title(f"{n} samples — {n_steps} Euler step(s){refine_tag}", fontsize=14)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved sample grid → {out_path}")


def save_step_comparison(cfg: dict, device: torch.device, n: int, out_path: Path,
                         ckpt_epoch: int | None = None):
    """
    Side-by-side grid comparing generation quality at 1, 2, 5, 10, 20 Euler steps.
    """
    velocity_field = load_velocity_field(cfg, device, ckpt_epoch)
    mode_encoder   = load_mode_encoder(cfg, device, ckpt_epoch)
    dataset        = build_dataset(cfg)
    input_dim      = cfg["model"]["input_dim"]
    step_counts    = [1, 2, 5, 10, 20]

    torch.manual_seed(0)
    x0_fixed = torch.randn(n, input_dim, device=device)
    z_fixed, _ = sample_flow_condition(cfg, velocity_field, mode_encoder, n, device)

    fig, axes = plt.subplots(1, len(step_counts), figsize=(4 * len(step_counts), 4))
    nrow = max(1, int(n ** 0.5))

    for ax, n_steps in zip(axes, step_counts):
        x  = x0_fixed.clone()
        dt = 1.0 / n_steps
        with torch.no_grad():
            for i in range(n_steps):
                t = torch.full((n,), i * dt, device=device)
                x = x + velocity_field(x, t, z_fixed) * dt

        grid = to_image_grid(x, dataset, nrow=nrow)
        ax.imshow(grid.permute(1, 2, 0).squeeze(), cmap="gray")
        ax.set_title(f"{n_steps} step(s)", fontsize=12)
        ax.axis("off")

    plt.suptitle("Euler steps comparison (same noise)", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved step comparison → {out_path}")


def save_energy_histogram(cfg: dict, device: torch.device, n: int, out_path: Path,
                          ckpt_epoch: int | None = None):
    """
    Overlaid energy histograms for real data vs generated samples.
    Shows how well E_φ separates the two distributions.
    """
    velocity_field = load_velocity_field(cfg, device, ckpt_epoch)
    energy_model   = load_energy_model(cfg, device, ckpt_epoch)
    mode_encoder   = load_mode_encoder(cfg, device, ckpt_epoch)
    dataset        = build_dataset(cfg)
    input_dim      = cfg["model"]["input_dim"]

    # Real data — sample n items, unpack labels if present
    idx = torch.randperm(len(dataset))[:n]
    x_real, y_real = get_real_batch(dataset, idx)
    x_real = x_real.to(device)
    y_real = y_real.to(device) if y_real is not None else None

    # Generated samples with matching class distribution
    x_gen, y_gen_idx = generate_samples(
        velocity_field,
        n,
        input_dim,
        n_steps=20,
        device=device,
        cfg=cfg,
        mode_encoder=mode_encoder,
    )

    with torch.no_grad():
        e_real = energy_model(x_real, y_real).cpu().numpy()
        e_gen  = energy_model(x_gen, y_gen_idx).cpu().numpy()

    plt.figure(figsize=(8, 4))
    plt.hist(e_real, bins=60, alpha=0.6, label=f"Real  (mean={e_real.mean():.3f})", color="steelblue")
    plt.hist(e_gen,  bins=60, alpha=0.6, label=f"Generated (mean={e_gen.mean():.3f})", color="tomato")
    plt.xlabel("Energy E_φ(x)")
    plt.ylabel("Count")
    plt.title("Energy distribution: real vs generated")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved energy histogram → {out_path}")


def save_trajectory(cfg: dict, device: torch.device, n: int, out_path: Path,
                    ckpt_epoch: int | None = None):
    """
    Shows the denoising trajectory for n samples at t=0, 0.25, 0.5, 0.75, 1.0.
    """
    velocity_field = load_velocity_field(cfg, device, ckpt_epoch)
    mode_encoder   = load_mode_encoder(cfg, device, ckpt_epoch)
    dataset        = build_dataset(cfg)
    input_dim      = cfg["model"]["input_dim"]
    n_steps        = 20
    checkpoints    = {0, 5, 10, 15, 20}

    torch.manual_seed(42)
    x  = torch.randn(n, input_dim, device=device)
    z, _ = sample_flow_condition(cfg, velocity_field, mode_encoder, n, device)
    dt = 1.0 / n_steps
    frames = []

    with torch.no_grad():
        if 0 in checkpoints:
            frames.append(x.clone())
        for i in range(n_steps):
            t = torch.full((n,), i * dt, device=device)
            x = x + velocity_field(x, t, z) * dt
            if (i + 1) in checkpoints:
                frames.append(x.clone())

    nrow     = max(1, int(n ** 0.5))
    t_labels = ["t=0.00", "t=0.25", "t=0.50", "t=0.75", "t=1.00"]
    fig, axes = plt.subplots(1, len(frames), figsize=(3 * len(frames), 3))

    for ax, frame, label in zip(axes, frames, t_labels):
        grid = to_image_grid(frame, dataset, nrow=nrow)
        ax.imshow(grid.permute(1, 2, 0).squeeze(), cmap="gray")
        ax.set_title(label, fontsize=11)
        ax.axis("off")

    plt.suptitle("Generation trajectory (noise → samples)", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved trajectory → {out_path}")


# ── Entry point ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Visualize trained RET model")
    parser.add_argument("--config",        default="configs/mnist.yaml")
    parser.add_argument("--device",        default=None)
    parser.add_argument("--n",             type=int, default=64,  help="Number of samples")
    parser.add_argument("--steps",         type=int, default=20,  help="Euler steps for sample grid")
    parser.add_argument("--ckpt_epoch",    type=int, default=None, help="Load checkpoint from epoch N")
    parser.add_argument("--compare_steps",   action="store_true",  help="Side-by-side step count comparison")
    parser.add_argument("--trajectory",      action="store_true",  help="Show denoising trajectory")
    parser.add_argument("--energy_hist",     action="store_true",  help="Energy histogram real vs generated")
    parser.add_argument("--refine_steps",    type=int,   default=0,    help="EBM gradient refinement steps after flow (0=off)")
    parser.add_argument("--refine_eta",      type=float, default=0.05, help="EBM refinement step size")
    parser.add_argument("--ebm_only",        action="store_true",      help="Sample purely from EBM via Langevin MCMC (no flow)")
    parser.add_argument("--langevin_steps",  type=int,   default=500,  help="Langevin MCMC steps for --ebm_only")
    parser.add_argument("--langevin_eta",    type=float, default=0.01, help="Langevin step size")
    parser.add_argument("--langevin_noise",  type=float, default=1.0,  help="Langevin noise scale (0=gradient descent, 1=full Langevin)")
    args = parser.parse_args()

    cfg = load_config(args.config)

    device_str = args.device or cfg["experiment"]["device"]
    if device_str == "cuda" and not torch.cuda.is_available():
        device_str = "cpu"
    device = torch.device(device_str)

    out_dir = Path(cfg["experiment"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    ep  = args.ckpt_epoch
    tag = f"_epoch{ep:04d}" if ep else ""

    if args.ebm_only:
        save_ebm_sample_grid(cfg, device, args.n,
                             out_dir / f"ebm_samples{tag}.png", ckpt_epoch=ep,
                             langevin_steps=args.langevin_steps,
                             step_size=args.langevin_eta,
                             noise_scale=args.langevin_noise)
    else:
        save_sample_grid(cfg, device, args.n, args.steps,
                         out_dir / f"samples{tag}.png", ckpt_epoch=ep,
                         ebm_refine_steps=args.refine_steps,
                         ebm_refine_eta=args.refine_eta)

    if args.compare_steps:
        save_step_comparison(cfg, device, args.n,
                             out_dir / f"step_comparison{tag}.png", ckpt_epoch=ep)

    if args.trajectory:
        save_trajectory(cfg, device, args.n,
                        out_dir / f"trajectory{tag}.png", ckpt_epoch=ep)

    if args.energy_hist:
        save_energy_histogram(cfg, device, args.n,
                              out_dir / f"energy_histogram{tag}.png", ckpt_epoch=ep)


if __name__ == "__main__":
    main()
