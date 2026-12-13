"""Differentiable feature-extractor surrogates and distribution-matching losses for CycleGAN.

Mirrors the three PAD extractors in ``pad-train``:
  1. ``DifferentiableFourier``: 30 radial FFT power bands, log1p, L2-normalised.
  2. ``DifferentiableLBP``: smooth uniform LBP histograms at (8, 1) and (16, 2) -> 28 bins.
  3. ``DifferentiableHaralick``: bilinear soft GLCM at d=1 over 4 directions -> 13 mahotas stats.

``DistributionFeatureLoss`` matches the full feature distribution of ``fake`` against a
FIFO queue of ``real`` features (moments: mean + std + covariance, multi-scale RBF MMD, or
EMA L1) so the generator does not collapse all synthetic outputs to a single mean point.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _to_gray_255(x: torch.Tensor) -> torch.Tensor:
    """Convert (N, C, H, W) tensor in [-1, 1] to float32 grayscale (N, H, W) in [0, 255]."""
    return ((x.to(torch.float32).mean(dim=1) + 1.0) * 127.5).clamp(0.0, 255.0)


def _ste_round(g: torch.Tensor) -> torch.Tensor:
    """Straight-through estimator for uint8 pixel rounding."""
    return g + (g.round() - g).detach()


class DifferentiableFourier(nn.Module):
    """Differentiable PyTorch mirror of ``pad_train.features.fourier.fourier_features``."""

    def __init__(
        self,
        n_bands: int = 30,
        bands: list[int] | tuple[int, ...] | None = None,
        log_compression: bool = True,
        normalize: bool = True,
    ) -> None:
        super().__init__()
        self.n_bands = int(n_bands)
        self.bands = list(bands) if bands is not None else None
        self.log_compression = log_compression
        self.normalize = normalize
        self._key: tuple[int, int, str] | None = None
        self._band_idx: torch.Tensor | None = None

    def _build(self, h: int, w: int, device: torch.device) -> None:
        # Match pad_train.features.fourier._band_index in float64 NumPy.
        y, x = np.ogrid[:h, :w]
        dist = np.hypot(x - w // 2, y - h // 2)
        edges = np.linspace(0.0, float(dist.max()), self.n_bands + 1)
        idx = np.digitize(dist, edges) - 1
        idx = np.clip(idx, 0, self.n_bands)
        self._band_idx = torch.from_numpy(idx.reshape(-1)).to(device=device, dtype=torch.long)
        self._key = (h, w, str(device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = _to_gray_255(x)
        n, h, w = g.shape
        if self._key != (h, w, str(g.device)) or self._band_idx is None:
            self._build(h, w, g.device)

        spec = torch.fft.fftshift(torch.fft.fft2(g), dim=(-2, -1))
        power = (spec.real ** 2 + spec.imag ** 2).reshape(n, -1)

        feats = torch.zeros(n, self.n_bands + 1, device=g.device, dtype=torch.float32)
        feats = feats.index_add(1, self._band_idx, power)[:, : self.n_bands]

        if self.log_compression:
            feats = torch.log1p(feats)
        if self.normalize:
            feats = feats / (feats.norm(dim=1, keepdim=True) + 1e-12)
        if self.bands is not None:
            feats = feats[:, self.bands]
        return feats


def _uniform_bitstrings(points: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (M, A) for all circular bitstrings of length ``points`` with <= 2 transitions."""
    patterns: list[list[int]] = []
    popcounts: list[int] = []
    for code in range(1 << points):
        bits = [(code >> i) & 1 for i in range(points)]
        transitions = sum(bits[i] != bits[(i + 1) % points] for i in range(points))
        if transitions <= 2:
            patterns.append(bits)
            popcounts.append(sum(bits))
    m = torch.tensor(patterns, dtype=torch.float32)  # (U, P)
    a = torch.zeros(len(patterns), points + 1, dtype=torch.float32)
    for idx, cnt in enumerate(popcounts):
        a[idx, cnt] = 1.0
    return m, a


def _lbp_bilinear_kernel(points: int, radius: int) -> torch.Tensor:
    """Build (P, 1, 2*R+1, 2*R+1) bilinear sampling kernels matching skimage LBP."""
    ksize = 2 * radius + 1
    kernel = torch.zeros(points, 1, ksize, ksize, dtype=torch.float32)
    for p in range(points):
        angle = 2.0 * math.pi * p / points
        # skimage: rr = -R * sin(2*pi*p/P), cc = R * cos(2*pi*p/P)
        rr = radius - radius * math.sin(angle)
        cc = radius + radius * math.cos(angle)
        r0 = int(math.floor(rr))
        c0 = int(math.floor(cc))
        r1 = min(r0 + 1, ksize - 1)
        c1 = min(c0 + 1, ksize - 1)
        dr = rr - r0
        dc = cc - c0
        kernel[p, 0, r0, c0] += (1.0 - dr) * (1.0 - dc)
        kernel[p, 0, r0, c1] += (1.0 - dr) * dc
        kernel[p, 0, r1, c0] += dr * (1.0 - dc)
        kernel[p, 0, r1, c1] += dr * dc
    return kernel


class _SingleScaleLBP(nn.Module):
    """Soft uniform LBP histogram for one (points, radius) scale."""

    def __init__(self, points: int, radius: int, chunk_size: int = 16384) -> None:
        super().__init__()
        self.points = int(points)
        self.radius = int(radius)
        self.chunk_size = int(chunk_size)
        m, a = _uniform_bitstrings(self.points)
        self.register_buffer("kernel", _lbp_bilinear_kernel(self.points, self.radius))
        self.register_buffer("m", m)
        self.register_buffer("m_bar", 1.0 - m)
        self.register_buffer("a", a)

    @staticmethod
    def _chunk_probs(m: torch.Tensor, m_bar: torch.Tensor, lb: torch.Tensor, l1: torch.Tensor) -> torch.Tensor:
        log_p = torch.einsum("up,npk->nuk", m, lb) + torch.einsum("up,npk->nuk", m_bar, l1)
        return log_p.clamp(max=0.0).exp().sum(dim=-1)

    @torch.no_grad()
    def exact_hist(self, g_round: torch.Tensor) -> torch.Tensor:
        """Exact uint8 uniform LBP histogram matching skimage.feature.local_binary_pattern."""
        n, h, w = g_round.shape
        nbrs = F.conv2d(g_round.unsqueeze(1), self.kernel, padding=self.radius)
        bits = nbrs >= (g_round.unsqueeze(1) - 1e-5)
        trans = (bits != torch.roll(bits, shifts=-1, dims=1)).sum(dim=1)
        ones = bits.sum(dim=1)
        codes = torch.where(trans <= 2, ones, torch.full_like(ones, self.points + 1)).reshape(n, -1).long()
        hist = torch.zeros(n, self.points + 2, device=g_round.device, dtype=torch.float32)
        hist.scatter_add_(1, codes, torch.ones_like(codes, dtype=torch.float32))
        return hist / float(h * w)

    def forward(self, g: torch.Tensor, tau: float, tie_offset: float) -> torch.Tensor:
        n, h, w = g.shape
        nbrs = F.conv2d(g.unsqueeze(1), self.kernel, padding=self.radius)  # (N, P, H, W)
        z = (nbrs - g.unsqueeze(1) + tie_offset) / tau
        log_b = F.logsigmoid(z).reshape(n, self.points, -1)
        log_1mb = F.logsigmoid(-z).reshape(n, self.points, -1)

        total_px = h * w
        p_u = torch.zeros(n, self.m.shape[0], device=g.device, dtype=torch.float32)
        use_ckpt = g.requires_grad and torch.is_grad_enabled()
        for start in range(0, total_px, self.chunk_size):
            end = min(start + self.chunk_size, total_px)
            lb = log_b[:, :, start:end]
            l1 = log_1mb[:, :, start:end]
            if use_ckpt:
                chunk_sum = checkpoint(self._chunk_probs, self.m, self.m_bar, lb, l1, use_reentrant=False)
            else:
                chunk_sum = self._chunk_probs(self.m, self.m_bar, lb, l1)
            p_u = p_u + chunk_sum

        p_uni = (p_u @ self.a) / float(total_px)
        p_non = (1.0 - p_uni.sum(dim=1, keepdim=True)).clamp(min=0.0)
        hist = torch.cat([p_uni, p_non], dim=1)
        return hist / hist.sum(dim=1, keepdim=True).clamp(min=1e-12)


class DifferentiableLBP(nn.Module):
    """Differentiable PyTorch mirror of ``pad_train.features.lbp.lbp_features``."""

    def __init__(
        self,
        scales: tuple[tuple[int, int], ...] = ((8, 1), (16, 2)),
        tau: float = 0.35,
        tie_offset: float = 0.25,
        use_ste: bool = False,
        use_ste_hist: bool = True,
        chunk_size: int = 16384,
    ) -> None:
        super().__init__()
        self.tau = float(tau)
        self.tie_offset = float(tie_offset)
        self.use_ste = bool(use_ste)
        self.use_ste_hist = bool(use_ste_hist)
        self.branches = nn.ModuleList(
            [_SingleScaleLBP(points=p, radius=r, chunk_size=chunk_size) for p, r in scales]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = _to_gray_255(x)
        if self.use_ste_hist:
            g_round = g.detach().round()
            hist_exact = torch.cat([b.exact_hist(g_round) for b in self.branches], dim=1)
            if g.requires_grad and torch.is_grad_enabled():
                hist_soft = torch.cat([b(g, self.tau, self.tie_offset) for b in self.branches], dim=1)
                return hist_exact + (hist_soft - hist_soft.detach())
            return hist_exact
        if self.use_ste:
            g = _ste_round(g)
        return torch.cat([b(g, self.tau, self.tie_offset) for b in self.branches], dim=1)


class DifferentiableHaralick(nn.Module):
    """Differentiable PyTorch mirror of ``mahotas.features.haralick(..., return_mean=True)``."""

    # Mahotas _2d_deltas at distance=1: horizontal, nw-se, vertical, ne-sw.
    _DELTAS: tuple[tuple[int, int], ...] = ((0, 1), (1, 1), (1, 0), (1, -1))

    def __init__(self, levels: int = 256, use_ste: bool = False, use_ste_feat: bool = True) -> None:
        super().__init__()
        self.levels = int(levels)
        self.use_ste = bool(use_ste)
        self.use_ste_feat = bool(use_ste_feat)
        g = self.levels

        k = torch.arange(g, dtype=torch.float32)
        tk = torch.arange(2 * g, dtype=torch.float32)
        ii, jj = torch.meshgrid(k, k, indexing="ij")

        self.register_buffer("k", k)
        self.register_buffer("k2", k * k)
        self.register_buffer("tk", tk)
        self.register_buffer("tk2", tk * tk)
        self.register_buffer("ij_flat", (ii * jj).reshape(-1))
        self.register_buffer("idm_flat", (1.0 / (1.0 + (ii - jj) ** 2)).reshape(-1))
        self.register_buffer("sum_idx", (ii + jj).long().reshape(-1))
        self.register_buffer("diff_idx", (ii - jj).abs().long().reshape(-1))

    @staticmethod
    def _entropy_log2(p: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
        """Exact differentiable -sum(p * log2(p)) matching mahotas._entropy."""
        safe = p.clamp(min=eps)
        return -(p * torch.log2(safe)).sum(dim=-1)

    def _soft_glcm_4dirs(self, img: torch.Tensor) -> torch.Tensor:
        """Compute symmetric normalized GLCMs of shape (N, 4, G, G) via O(HW) bilinear binning."""
        g_levels = self.levels
        n = img.shape[0]
        v = img * ((g_levels - 1.0) / 255.0)
        if self.use_ste and g_levels == 256:
            v = _ste_round(v)
        v = v.clamp(0.0, float(g_levels - 1))

        i0 = v.detach().floor().long().clamp(0, g_levels - 2)
        i1 = i0 + 1
        w1 = (v - i0.to(v.dtype)).clamp(0.0, 1.0)
        w0 = 1.0 - w1

        glcms = []
        for dy, dx in self._DELTAS:
            h, w = img.shape[1], img.shape[2]
            r0 = max(0, -dy)
            r1 = min(h, h - dy)
            c0 = max(0, -dx)
            c1 = min(w, w - dx)

            a_i0 = i0[:, r0:r1, c0:c1].reshape(n, -1)
            a_i1 = i1[:, r0:r1, c0:c1].reshape(n, -1)
            a_w0 = w0[:, r0:r1, c0:c1].reshape(n, -1)
            a_w1 = w1[:, r0:r1, c0:c1].reshape(n, -1)

            b_i0 = i0[:, r0 + dy : r1 + dy, c0 + dx : c1 + dx].reshape(n, -1)
            b_i1 = i1[:, r0 + dy : r1 + dy, c0 + dx : c1 + dx].reshape(n, -1)
            b_w0 = w0[:, r0 + dy : r1 + dy, c0 + dx : c1 + dx].reshape(n, -1)
            b_w1 = w1[:, r0 + dy : r1 + dy, c0 + dx : c1 + dx].reshape(n, -1)

            cmat = torch.zeros(n, g_levels * g_levels, device=img.device, dtype=torch.float32)
            cmat = cmat.scatter_add(1, a_i0 * g_levels + b_i0, a_w0 * b_w0)
            cmat = cmat.scatter_add(1, a_i0 * g_levels + b_i1, a_w0 * b_w1)
            cmat = cmat.scatter_add(1, a_i1 * g_levels + b_i0, a_w1 * b_w0)
            cmat = cmat.scatter_add(1, a_i1 * g_levels + b_i1, a_w1 * b_w1)
            cmat = cmat.view(n, g_levels, g_levels)
            # Symmetric GLCM matching mahotas.cooccurence(..., symmetric=True)
            sym = cmat + cmat.transpose(1, 2)
            glcms.append(sym / sym.sum(dim=(1, 2), keepdim=True).clamp(min=1e-12))

        return torch.stack(glcms, dim=1)  # (N, 4, G, G)

    def _features_from_gray(self, g_img: torch.Tensor) -> torch.Tensor:
        p = self._soft_glcm_4dirs(g_img)  # (N, 4, G, G)
        n, ndirs, g_levels, _ = p.shape
        b = n * ndirs
        p = p.reshape(b, g_levels, g_levels)
        pravel = p.reshape(b, -1)

        px = p.sum(dim=1)  # (B, G)
        py = p.sum(dim=2)  # (B, G)

        ux = px @ self.k
        uy = py @ self.k
        vx = (px @ self.k2 - ux * ux).clamp(min=0.0)
        vy = (py @ self.k2 - uy * uy).clamp(min=0.0)
        sx = torch.sqrt(vx + 1e-12)
        sy = torch.sqrt(vy + 1e-12)

        px_plus_y = torch.zeros(b, 2 * g_levels, device=p.device, dtype=torch.float32)
        px_plus_y = px_plus_y.index_add(1, self.sum_idx, pravel)
        px_minus_y = torch.zeros(b, g_levels, device=p.device, dtype=torch.float32)
        px_minus_y = px_minus_y.index_add(1, self.diff_idx, pravel)

        f0 = (pravel * pravel).sum(dim=-1)
        f1 = px_minus_y @ self.k2
        f2 = ((pravel @ self.ij_flat) - ux * uy) / (sx * sy)
        f3 = vx
        f4 = pravel @ self.idm_flat
        f5 = px_plus_y @ self.tk
        f7 = self._entropy_log2(px_plus_y)
        f6 = (px_plus_y @ self.tk2) - f5 * f5
        f8 = self._entropy_log2(pravel)
        # mahotas default (use_x_minus_y_variance=False): px_minus_y.var() over length (f.max() + 1)
        if g_levels == 256:
            l_eff = g_img.amax(dim=(1, 2)).detach().round().clamp(min=1.0, max=255.0) + 1.0
            l_eff = l_eff.repeat_interleave(ndirs)
        else:
            l_eff = torch.full((b,), float(g_levels), device=p.device, dtype=torch.float32)
        f9 = (px_minus_y * px_minus_y).sum(dim=-1) / l_eff - 1.0 / (l_eff * l_eff)
        f10 = self._entropy_log2(px_minus_y)

        hx = self._entropy_log2(px)
        hy = self._entropy_log2(py)
        cross = (px.unsqueeze(2) * py.unsqueeze(1)).reshape(b, -1)
        cross_safe = cross.clamp(min=1e-12)
        hxy1 = -(pravel * torch.log2(cross_safe)).sum(dim=-1)
        hxy2 = self._entropy_log2(cross)

        max_h = torch.maximum(hx, hy).clamp(min=1e-12)
        f11 = (f8 - hxy1) / max_h
        f12 = torch.sqrt((1.0 - torch.exp(-2.0 * (hxy2 - f8))).clamp(min=1e-12))

        feats = torch.stack([f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12], dim=-1)
        return feats.view(n, ndirs, 13).mean(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g_img = _to_gray_255(x)
        if self.use_ste_feat and self.levels == 256:
            with torch.no_grad():
                feat_exact = self._features_from_gray(g_img.detach().round())
            if g_img.requires_grad and torch.is_grad_enabled():
                feat_soft = self._features_from_gray(g_img)
                return feat_exact + (feat_soft - feat_soft.detach())
            return feat_exact
        return self._features_from_gray(g_img)


class DistributionFeatureLoss(nn.Module):
    """Distribution-matching loss in (optionally standardized) differentiable feature space.

    Maintains a FIFO queue of detached ``real`` features (and ``fake`` features for batch-size-
    independent variance/covariance/MMD estimation) so the generator reproduces both the mean
    and the spread of real presentation attacks.
    """

    def __init__(
        self,
        extractor: nn.Module,
        match_mode: str = "moments",
        real_queue_size: int = 256,
        fake_queue_size: int = 32,
        standardize: bool = True,
        ema_momentum: float = 0.99,
    ) -> None:
        super().__init__()
        if match_mode not in ("moments", "mmd", "ema_l1"):
            raise ValueError(f"Unknown match_mode '{match_mode}'")
        self.extractor = extractor
        self.match_mode = match_mode
        self.real_queue_size = int(real_queue_size)
        self.fake_queue_size = int(fake_queue_size)
        self.standardize = bool(standardize)
        self.ema_momentum = float(ema_momentum)

        self.register_buffer("_real_queue", torch.empty(0))
        self.register_buffer("_fake_queue", torch.empty(0))
        self.register_buffer("_ema_mean", torch.empty(0))

    @staticmethod
    def _append_queue(queue: torch.Tensor, batch: torch.Tensor, max_size: int) -> torch.Tensor:
        if max_size <= 0:
            return queue
        b = batch.detach()
        joined = b if queue.numel() == 0 else torch.cat([queue, b], dim=0)
        if joined.shape[0] > max_size:
            joined = joined[-max_size:]
        return joined

    @torch.no_grad()
    def update_real(self, real: torch.Tensor) -> None:
        with torch.amp.autocast("cuda", enabled=False):
            feat = self.extractor(real.to(torch.float32)).detach()
        self._real_queue = self._append_queue(self._real_queue, feat, self.real_queue_size)
        batch_mean = feat.mean(dim=0)
        if self._ema_mean.numel() == 0:
            self._ema_mean = batch_mean
        else:
            self._ema_mean = self.ema_momentum * self._ema_mean + (1.0 - self.ema_momentum) * batch_mean

    def _standardize(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ref = self._real_queue
        if self.standardize and ref.shape[0] >= 4:
            mu = ref.mean(dim=0, keepdim=True)
            sd = ref.std(dim=0, unbiased=False, keepdim=True).clamp(min=1e-4)
            return (z - mu) / sd, (ref - mu) / sd
        return z, ref

    @staticmethod
    def _rbf_mmd(x: torch.Tensor, y: torch.Tensor, sigmas: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 8.0)) -> torch.Tensor:
        d_xx = torch.cdist(x, x).pow(2)
        d_yy = torch.cdist(y, y).pow(2)
        d_xy = torch.cdist(x, y).pow(2)
        k_xx = torch.zeros_like(d_xx)
        k_yy = torch.zeros_like(d_yy)
        k_xy = torch.zeros_like(d_xy)
        for s in sigmas:
            g = 1.0 / (2.0 * s * s)
            k_xx = k_xx + torch.exp(-g * d_xx)
            k_yy = k_yy + torch.exp(-g * d_yy)
            k_xy = k_xy + torch.exp(-g * d_xy)
        n = x.shape[0]
        m = y.shape[0]
        if n > 1:
            term_xx = (k_xx.sum() - k_xx.diagonal().sum()) / (n * (n - 1))
        else:
            term_xx = torch.zeros((), device=x.device, dtype=x.dtype)
        if m > 1:
            term_yy = (k_yy.sum() - k_yy.diagonal().sum()) / (m * (m - 1))
        else:
            term_yy = torch.zeros((), device=x.device, dtype=x.dtype)
        term_xy = 2.0 * k_xy.mean()
        return (term_xx + term_yy - term_xy).clamp(min=0.0)

    def forward(self, fake: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            z_fake = self.extractor(fake.to(torch.float32))
            if self._real_queue.numel() == 0:
                return torch.zeros((), device=fake.device, dtype=torch.float32)

            z_fake_s, z_real_s = self._standardize(z_fake)

            if self.match_mode == "ema_l1":
                if self.standardize and self._real_queue.shape[0] >= 4:
                    mu = self._real_queue.mean(dim=0, keepdim=True)
                    sd = self._real_queue.std(dim=0, unbiased=False, keepdim=True).clamp(min=1e-4)
                    target = (self._ema_mean.unsqueeze(0) - mu) / sd
                else:
                    target = self._ema_mean.unsqueeze(0)
                return F.l1_loss(z_fake_s, target.expand_as(z_fake_s))

            if self._real_queue.shape[0] < 8:
                # Warmup fallback before queue has enough samples for variance/covariance
                target = z_real_s.mean(dim=0, keepdim=True).expand_as(z_fake_s)
                return F.l1_loss(z_fake_s, target)

            if self._fake_queue.numel() > 0:
                fake_q_s, _ = self._standardize(self._fake_queue)
                z_pool = torch.cat([z_fake_s, fake_q_s], dim=0)
            else:
                z_pool = z_fake_s

            scale = float(z_pool.shape[0]) / float(max(z_fake_s.shape[0], 1))
            if self.match_mode == "mmd":
                raw_loss = self._rbf_mmd(z_pool, z_real_s)
            else:  # "moments"
                mu_fake = z_pool.mean(dim=0)
                mu_real = z_real_s.mean(dim=0)
                sd_fake = torch.sqrt(z_pool.var(dim=0, unbiased=False) + 1e-6)
                sd_real = torch.sqrt(z_real_s.var(dim=0, unbiased=False) + 1e-6)

                zc_fake = z_pool - mu_fake.unsqueeze(0)
                zc_real = z_real_s - mu_real.unsqueeze(0)
                cov_fake = (zc_fake.T @ zc_fake) / float(z_pool.shape[0])
                cov_real = (zc_real.T @ zc_real) / float(z_real_s.shape[0])

                d_mu = mu_fake - mu_real
                d_sd = sd_fake - sd_real
                d_cov = cov_fake - cov_real
                raw_loss = (
                    d_mu.abs().mean()
                    + 0.25 * (d_mu * d_mu).mean()
                    + d_sd.abs().mean()
                    + 0.25 * (d_sd * d_sd).mean()
                    + 0.5 * d_cov.abs().mean()
                )

            # Keep logged loss scale queue-independent while restoring full-batch gradient magnitude.
            loss = raw_loss.detach() + (raw_loss - raw_loss.detach()) * scale
            self._fake_queue = self._append_queue(self._fake_queue, z_fake, self.fake_queue_size)
            return loss
