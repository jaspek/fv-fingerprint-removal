"""Fidelity, gradient, and RTX 3090 speed/memory tests for feature_losses.py."""

from __future__ import annotations

import time
from pathlib import Path

import mahotas
import numpy as np
import torch
from PIL import Image

from pad_train.features.fourier import fourier_features
from pad_train.features.lbp import lbp_features

from feature_losses import (
    DifferentiableFourier,
    DifferentiableHaralick,
    DifferentiableLBP,
    DistributionFeatureLoss,
)

REPO = Path(__file__).resolve().parents[2]
DATASETS_DIR = REPO / "retrain" / "datasets"


def _load_batch(folder: Path, limit: int = 8) -> tuple[list[np.ndarray], torch.Tensor]:
    paths = sorted(folder.glob("*"))[:limit]
    arrays = [np.asarray(Image.open(p).convert("L"), dtype=np.uint8) for p in paths]
    # Make sure dimensions are multiples of 4 (as CycleGAN --preprocess none does)
    h, w = arrays[0].shape
    h4, w4 = int(round(h / 4) * 4), int(round(w / 4) * 4)
    if (h, w) != (h4, w4):
        arrays = [np.asarray(Image.fromarray(a).resize((w4, h4), Image.BICUBIC), dtype=np.uint8) for a in arrays]
    t = torch.stack([torch.from_numpy(a.copy()).float() / 127.5 - 1.0 for a in arrays], dim=0).unsqueeze(1)
    return arrays, t


def check_fidelity(device: torch.device) -> None:
    # Exact uint8 fidelity check using default exact-forward extractors
    fourier_mod = DifferentiableFourier().to(device)
    lbp_mod = DifferentiableLBP().to(device)
    hara_mod = DifferentiableHaralick(levels=256).to(device)

    for ds in ("plus_fv", "idiap_fv", "scut_fv"):
        arrs, batch = _load_batch(DATASETS_DIR / ds / "trainB", limit=8)
        batch_dev = batch.to(device)

        with torch.no_grad():
            f_pt = fourier_mod(batch_dev).cpu().numpy()
            l_pt = lbp_mod(batch_dev).cpu().numpy()
            h_pt = hara_mod(batch_dev).cpu().numpy()

        f_ref = np.stack([fourier_features(a) for a in arrs], axis=0)
        l_ref = np.stack([lbp_features(a) for a in arrs], axis=0)
        h_ref = np.stack([mahotas.features.haralick(a, return_mean=True) for a in arrs], axis=0)

        f_max = float(np.max(np.abs(f_pt - f_ref)))
        l_l1 = float(np.mean(np.sum(np.abs(l_pt - l_ref), axis=1)))
        l_l1_s1 = float(np.mean(np.sum(np.abs(l_pt[:, :10] - l_ref[:, :10]), axis=1)))
        l_l1_s2 = float(np.mean(np.sum(np.abs(l_pt[:, 10:] - l_ref[:, 10:]), axis=1)))
        h_rel = np.max(np.abs(h_pt - h_ref) / (np.abs(h_ref) + 1e-8), axis=0)

        print(f"[{ds}] shape={arrs[0].shape}")
        print(f"  Fourier max abs diff : {f_max:.3e}")
        print(f"  LBP mean L1 diff     : {l_l1:.4f} (s1={l_l1_s1:.4f}, s2={l_l1_s2:.4f})")
        print(f"  Haralick max rel diff: {float(np.max(h_rel)):.3e} per-feat={[round(float(v), 5) for v in h_rel]}")

        assert f_max < 1e-5, f"Fourier mismatch on {ds}: {f_max}"
        assert l_l1 < 0.015, f"LBP mismatch too high on {ds}: {l_l1}"
        assert float(np.max(h_rel)) < 1e-3, f"Haralick mismatch on {ds}: {h_rel}"


def check_gradients_and_speed(device: torch.device) -> None:
    _, real_b = _load_batch(DATASETS_DIR / "plus_fv" / "trainB", limit=8)
    _, fake_base = _load_batch(DATASETS_DIR / "plus_fv" / "trainA", limit=8)
    real_b = real_b.to(device)

    extractors = {
        "fourier": (DifferentiableFourier().to(device), True),
        "lbp": (DifferentiableLBP().to(device), True),
        "haralick": (DifferentiableHaralick(levels=256).to(device), True),
    }

    print("\n--- Gradient & Speed Benchmark (PLUS 736x192, batch=8, RTX 3090) ---")
    for name, (ext, stdize) in extractors.items():
        for mode in ("moments", "mmd", "ema_l1"):
            crit = DistributionFeatureLoss(ext, match_mode=mode, standardize=stdize).to(device)
            # Populate real queue with 16 samples
            crit.update_real(real_b)
            crit.update_real(real_b)

            # Test continuous generator output (slightly noisy)
            x = (fake_base.to(device) + 0.05 * torch.randn_like(fake_base.to(device))).clamp(-1, 1).detach().requires_grad_(True)

            # Warmup
            loss = crit(x)
            loss.backward()
            x.grad.zero_()

            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for _ in range(5):
                loss = crit(x)
                loss.backward()
                grad_norm = float(x.grad.norm().item())
                assert torch.isfinite(loss), f"Non-finite loss for {name}/{mode}"
                assert torch.isfinite(x.grad).all() and grad_norm > 0.0, f"Bad grad for {name}/{mode}: {grad_norm}"
                x.grad.zero_()
            torch.cuda.synchronize(device)
            dt_ms = (time.perf_counter() - t0) / 5.0 * 1000.0
            mem_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            print(f"  {name:8s} | {mode:7s} | loss={loss.item():.4f} | grad_norm={grad_norm:.4e} | {dt_ms:6.2f} ms/iter | peak_vram={mem_mb:6.1f} MB")


def check_noise_generator(device: torch.device) -> None:
    import sys
    cyc_dir = str(REPO / "retrain" / "pytorch-CycleGAN-and-pix2pix")
    if cyc_dir not in sys.path:
        sys.path.insert(0, cyc_dir)
    from models.fsc_networks import build_G

    netG = build_G("resnet_9blocks_fsc_noise", 1, 1, 64, "instance", False).to(device)
    _, real_b = _load_batch(DATASETS_DIR / "idiap_fv" / "trainB", limit=4)
    _, real_a = _load_batch(DATASETS_DIR / "idiap_fv" / "trainA", limit=4)
    real_b = real_b.to(device)
    real_a = real_a.to(device)

    crit = DistributionFeatureLoss(DifferentiableLBP().to(device), match_mode="moments", standardize=True).to(device)
    crit.update_real(real_b)
    crit.update_real(real_b)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        fake_b = netG(real_a)
    loss = crit(fake_b)
    loss.backward()
    head = netG.model[-2]
    assert torch.isfinite(loss) and head.white_scale.grad is not None and head.color_scale.grad is not None
    assert torch.isfinite(head.white_scale.grad).all() and torch.isfinite(head.color_scale.grad).all()
    print(
        f"\n[NoiseHead+AMP] loss={loss.item():.4f} "
        f"white_grad={head.white_scale.grad.abs().item():.4e} "
        f"color_grad={head.color_scale.grad.abs().item():.4e}"
    )


if __name__ == "__main__":
    assert torch.cuda.is_available(), "CUDA not available"
    dev = torch.device("cuda:0")
    print("Device:", torch.cuda.get_device_name(0))
    check_fidelity(dev)
    check_gradients_and_speed(dev)
    check_noise_generator(dev)
