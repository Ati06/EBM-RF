import argparse
import csv
import random
import torch
import yaml
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from collections import defaultdict

from models.energy_model import EnergyModel
from models.velocity_field import VelocityField, MLPVelocityField
from models.mode_encoder import ModeEncoder
from training.trainer import Trainer, TrainerConfig
from data.dataset import (
    TensorDataset,
    NPZDataset,
    MNISTDataset,
    CIFAR10Dataset,
    make_gaussian_mixture,
    make_checkerboard,
    make_dataloader,
)


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_dataset(cfg: dict):
    data_cfg = cfg["data"]
    source    = data_cfg["source"]
    use_labels = data_cfg.get("use_labels", False)

    if source == "gaussian_mixture":
        return make_gaussian_mixture(n=data_cfg["n_samples"])
    elif source == "checkerboard":
        return make_checkerboard(n=data_cfg["n_samples"])
    elif source == "npz":
        return NPZDataset(data_cfg["npz_path"], normalize=data_cfg["normalize"])
    elif source == "mnist":
        return MNISTDataset(
            root=data_cfg.get("mnist_root", "./data/mnist"),
            train=data_cfg.get("train_split", True),
            digit=data_cfg.get("digit", None),
            return_labels=use_labels,
        )
    elif source == "cifar10":
        return CIFAR10Dataset(
            root=data_cfg.get("cifar10_root", "./data/cifar10"),
            train=data_cfg.get("train_split", True),
            label=data_cfg.get("label", None),
            return_labels=use_labels,
        )
    else:
        raise ValueError(f"Unknown data source: {source!r}")


def build_models(cfg: dict):
    m         = cfg["model"]
    input_dim = m["input_dim"]

    energy_model = EnergyModel(
        input_dim=input_dim,
        hidden_dim=m["energy"]["hidden_dim"],
        n_layers=m["energy"]["n_layers"],
        patch_dim=m["energy"].get("patch_dim", 16),
        n_classes=m["energy"].get("n_classes", 0),
        dropout=m["energy"]["dropout"],
    )

    arch    = m["velocity"].get("arch", "dit")
    vel_cls = MLPVelocityField if arch == "mlp" else VelocityField
    velocity_field = vel_cls(
        input_dim=input_dim,
        hidden_dim=m["velocity"]["hidden_dim"],
        n_layers=m["velocity"]["n_layers"],
        n_heads=m["velocity"].get("n_heads", 8),
        patch_dim=m["velocity"].get("patch_dim", 16),
        mlp_ratio=m["velocity"].get("mlp_ratio", 4),
        time_dim=m["velocity"]["time_dim"],
        latent_dim=m["velocity"].get("latent_dim", 0),
        dropout=m["velocity"]["dropout"],
    )

    return energy_model, velocity_field


def build_mode_encoder(cfg: dict) -> ModeEncoder | None:
    model_cfg = cfg.get("model", {})
    enc_cfg = model_cfg.get("mode_encoder", model_cfg.get("encoder", None))
    if enc_cfg is None:
        return None
    return ModeEncoder(
        input_dim=cfg["model"]["input_dim"],
        hidden_dim=enc_cfg.get("hidden_dim", 128),
        latent_dim=enc_cfg["latent_dim"],
        latent_type=enc_cfg.get("latent_type", "continuous"),
        n_layers=enc_cfg.get("n_layers", 3),
        tau=enc_cfg.get("tau", 1.0),
    )


def compute_total_steps(cfg: dict, dataset_len: int) -> int:
    steps_per_epoch = dataset_len // cfg["data"]["batch_size"]
    return steps_per_epoch * cfg["training"]["n_epochs"]


def build_trainer_config(cfg: dict, total_steps: int = 0) -> TrainerConfig:
    t = cfg["training"]
    r = cfg["reflow"]
    m = cfg["model"]
    d = cfg["data"]

    # n_classes: taken from velocity field's latent_dim when use_labels is on,
    # which should equal energy.n_classes. Both must be set consistently in config.
    use_labels = d.get("use_labels", False)
    n_classes  = m["energy"].get("n_classes", 0) if use_labels else 0

    return TrainerConfig(
        lr_flow=t["lr_flow"],
        lr_ebm=t["lr_ebm"],
        betas=tuple(t["betas"]),
        flow_train_enabled=t.get("flow_train_enabled", True),
        mining_eta=t["mining_eta"],
        mining_steps=t["mining_steps"],
        mining_clamp=t["mining_clamp"],
        mining_grad_clamp=t.get("mining_grad_clamp", None),
        mining_ramp_steps=t.get("mining_ramp_steps", 2000),
        ebm_l2_reg=t["ebm_l2_reg"],
        ebm_grad_clip=t["ebm_grad_clip"],
        contrast_threshold=t.get("contrast_threshold", 0.5),
        replay_buffer_size=t.get("replay_buffer_size", 10000),
        noise_neg_fraction=t.get("noise_neg_fraction", 0.0),
        flow_warmup_steps=t.get("flow_warmup_steps", 0),
        total_steps=total_steps,
        train_euler_steps=t["train_euler_steps"],
        post_reflow_euler_steps=t.get("post_reflow_euler_steps", 0),
        ebm_guidance_weight=t.get("ebm_guidance_weight", 0.3),
        target_buffer_size=t.get("target_buffer_size", 0),
        target_buffer_refresh_every=t.get("target_buffer_refresh_every", 0),
        use_labels=use_labels,
        n_classes=n_classes,
        log_every=t["log_every"],
        do_reflow=r["enabled"],
        reflow_midpoint=r.get("midpoint", None),
        reflow_second_midpoint=r.get("second_midpoint", None),
        reflow_n_samples=r["n_samples"],
        reflow_epochs=r["epochs"],
        reflow_euler_steps=r["euler_steps"],
        save_every=t.get("save_every", 0),
        save_dir=str(cfg["experiment"]["output_dir"]),
    )


def load_pretrained_flow_if_configured(
    cfg: dict,
    velocity_field: torch.nn.Module,
    device: torch.device,
) -> tuple[torch.nn.Module, bool]:
    flow_cfg = cfg.get("pretrained_flow", {})
    ckpt_path = flow_cfg.get("checkpoint", None)
    if not ckpt_path:
        return velocity_field, False

    ckpt = Path(ckpt_path)
    if not ckpt.is_absolute():
        ckpt = Path.cwd() / ckpt
    ckpt = ckpt.resolve()
    if not ckpt.exists():
        raise FileNotFoundError(f"Pretrained flow checkpoint not found: {ckpt}")

    velocity_field.load_state_dict(torch.load(ckpt, map_location=device))
    freeze = flow_cfg.get("freeze", True)
    if freeze:
        for param in velocity_field.parameters():
            param.requires_grad_(False)
    print(f"Loaded pretrained flow from {ckpt}")
    if freeze:
        print("Flow updates disabled; using checkpoint as frozen proposal model.")
    return velocity_field, freeze


def save_training_history(history: list[dict], out_dir: Path) -> None:
    if not history:
        return

    all_keys = sorted({key for row in history for key in row.keys()})
    csv_path = out_dir / "training_history.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=all_keys)
        writer.writeheader()
        writer.writerows(history)


def save_epoch_energy_plot(history: list[dict], out_dir: Path) -> None:
    if not history:
        return

    buckets: dict[int, dict[str, list[float]]] = defaultdict(
        lambda: {"e_pos": [], "e_neg": [], "contrast": [], "flow_loss": [], "ebm_loss": []}
    )
    for row in history:
        if "epoch" not in row:
            continue
        epoch = int(row["epoch"])
        if "ebm/e_pos" in row:
            buckets[epoch]["e_pos"].append(float(row["ebm/e_pos"]))
        if "ebm/e_neg" in row:
            buckets[epoch]["e_neg"].append(float(row["ebm/e_neg"]))
        if "ebm/contrast" in row:
            buckets[epoch]["contrast"].append(float(row["ebm/contrast"]))
        if "flow/loss" in row:
            buckets[epoch]["flow_loss"].append(float(row["flow/loss"]))
        if "ebm/loss" in row:
            buckets[epoch]["ebm_loss"].append(float(row["ebm/loss"]))

    if not buckets:
        return

    epochs = sorted(buckets.keys())
    e_pos = [np.mean(buckets[ep]["e_pos"]) if buckets[ep]["e_pos"] else np.nan for ep in epochs]
    e_neg = [np.mean(buckets[ep]["e_neg"]) if buckets[ep]["e_neg"] else np.nan for ep in epochs]
    contrast = [np.mean(buckets[ep]["contrast"]) if buckets[ep]["contrast"] else np.nan for ep in epochs]

    summary_path = out_dir / "epoch_metrics.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "e_pos_mean", "e_neg_mean", "contrast_mean", "flow_loss_mean", "ebm_loss_mean"])
        for ep in epochs:
            writer.writerow([
                ep,
                np.mean(buckets[ep]["e_pos"]) if buckets[ep]["e_pos"] else "",
                np.mean(buckets[ep]["e_neg"]) if buckets[ep]["e_neg"] else "",
                np.mean(buckets[ep]["contrast"]) if buckets[ep]["contrast"] else "",
                np.mean(buckets[ep]["flow_loss"]) if buckets[ep]["flow_loss"] else "",
                np.mean(buckets[ep]["ebm_loss"]) if buckets[ep]["ebm_loss"] else "",
            ])

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, e_pos, label="Positive Energy", linewidth=2, color="steelblue")
    plt.plot(epochs, e_neg, label="Negative Energy", linewidth=2, color="tomato")
    plt.plot(epochs, contrast, label="Contrast (neg - pos)", linewidth=2, color="darkgreen")
    plt.xlabel("Epoch")
    plt.ylabel("Energy")
    plt.title("EBM Energy Progress Over Training")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "energy_progress.png", dpi=150, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Train RET model")
    parser.add_argument("--config", default="config.yaml", help="Path to config file")
    parser.add_argument("--device", default=None, help="Override device (cuda/cpu)")
    parser.add_argument("--resume_epoch", type=int, default=None,
                        help="Resume from a periodic checkpoint at epoch N")
    parser.add_argument("--reset_ebm", action="store_true",
                        help="Reset EBM lr scheduler on resume (use when EBM has not converged)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["experiment"]["seed"])

    device_str = args.device or cfg["experiment"]["device"]
    if device_str == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU.")
        device_str = "cpu"
    device = torch.device(device_str)

    # Output directory
    out_dir = Path(cfg["experiment"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # Data
    dataset    = build_dataset(cfg)
    dataloader = make_dataloader(
        dataset,
        batch_size=cfg["data"]["batch_size"],
        num_workers=cfg["data"]["num_workers"],
    )

    # Models
    energy_model, velocity_field = build_models(cfg)
    velocity_field, flow_frozen = load_pretrained_flow_if_configured(cfg, velocity_field, device)
    mode_encoder = build_mode_encoder(cfg)

    # Trainer
    total_steps  = compute_total_steps(cfg, len(dataset))
    trainer_cfg  = build_trainer_config(cfg, total_steps=total_steps)
    if flow_frozen:
        trainer_cfg.flow_train_enabled = False
        cfg["reflow"]["enabled"] = False
    trainer      = Trainer(energy_model, velocity_field, trainer_cfg, device,
                           mode_encoder=mode_encoder)

    # Resume from checkpoint if requested
    total_epochs = cfg["training"]["n_epochs"]
    if args.resume_epoch:
        ep = args.resume_epoch
        steps_per_epoch = len(dataset) // cfg["data"]["batch_size"]
        resume_step     = ep * steps_per_epoch

        vf_path = out_dir / f"velocity_field_epoch{ep:04d}.pt"
        em_path = out_dir / f"energy_model_epoch{ep:04d}.pt"
        me_path = out_dir / f"mode_encoder_epoch{ep:04d}.pt"

        energy_model.load_state_dict(torch.load(em_path, map_location=device))
        velocity_field.load_state_dict(torch.load(vf_path, map_location=device))
        if mode_encoder is not None and me_path.exists():
            mode_encoder.load_state_dict(torch.load(me_path, map_location=device))
            print(f"Loaded mode encoder from {me_path}")

        if cfg["training"].get("disable_mining_on_resume", False):
            trainer_cfg.flow_warmup_steps = 10_000_000
            print("Mining disabled on resume by configuration.")

        trainer.resume(resume_step, epoch_offset=ep, reset_ebm_scheduler=args.reset_ebm)
        n_train_epochs = total_epochs - ep
        print(f"Resuming from epoch {ep} | {n_train_epochs} epochs remaining")
    else:
        n_train_epochs = total_epochs

    use_labels_str = " (class-conditional)" if trainer_cfg.use_labels else ""
    flow_mode_str = " | frozen proposal flow" if not trainer_cfg.flow_train_enabled else ""
    print(f"Training on {device_str} | {len(dataset)} samples | "
          f"{total_epochs} epochs total{use_labels_str}{flow_mode_str}")
    history = trainer.train(dataloader, n_epochs=n_train_epochs)

    # Save checkpoints
    torch.save(energy_model.state_dict(),   out_dir / "energy_model.pt")
    torch.save(velocity_field.state_dict(), out_dir / "velocity_field.pt")
    if mode_encoder is not None:
        torch.save(mode_encoder.state_dict(), out_dir / "mode_encoder.pt")
    print(f"Checkpoints saved to {out_dir}")

    save_training_history(history, out_dir)
    save_epoch_energy_plot(history, out_dir)

    # Generate samples
    inf_cfg = cfg["inference"]
    samples = trainer.sample(
        n_samples=inf_cfg["n_samples"],
        n_steps=inf_cfg["euler_steps"],
    )
    torch.save(samples.cpu(), out_dir / "samples.pt")
    print(f"Saved {inf_cfg['n_samples']} samples to {out_dir / 'samples.pt'}")


if __name__ == "__main__":
    main()
