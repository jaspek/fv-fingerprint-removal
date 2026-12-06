"""Spectral profile loss for CycleGAN: the ring x sector log energy of a generated image against a running
mean of the real target domain's profile.

The cells are the ones of our measurement (tools/common.py, cell_log_energy): rings of equal width over
0 .. 0.5*sqrt(2) cycles per pixel, sectors over [0, pi) so that a bin and its mirror bin share a cell.
The loss is the mean absolute difference of the log cell energies over the cells whose ring centre lies
above spec_rmin, i.e. the same window as the post hoc spectrum matching. The target profile is an
exponential moving average over the real images seen during training, so a single batch of two does
not set it. Natural log units; 1 dB = 0.23.
"""
import math

import numpy as np
import torch
import torch.nn as nn


class CellSpectrum(nn.Module):
    """Log of the mean |F|^2 per (ring, sector) cell of a batch of grey images."""

    def __init__(self, nbins=32, sectors=8, rmin=0.05):
        super().__init__()
        self.nbins, self.sectors, self.rmin = nbins, sectors, rmin
        self.n = nbins * sectors
        self._key = None

    def _build(self, h, w, device):
        # the index map is computed in float64 numpy exactly as tools/common.py does it, so that the cells are
        # identical to the measurement (float32 rounding would move axis and diagonal bins across sector borders)
        fy = np.fft.fftfreq(h)[:, None]
        fx = np.fft.fftfreq(w)[None, :]
        r = np.hypot(fy, fx)
        ring = np.minimum((r / (0.5 * np.sqrt(2)) * self.nbins).astype(int), self.nbins - 1)
        ang = np.mod(np.arctan2(fy, fx), np.pi)
        sec = np.minimum((ang / np.pi * self.sectors).astype(int), self.sectors - 1)
        self.cells = torch.from_numpy((ring * self.sectors + sec).reshape(-1)).to(device)
        count = torch.bincount(self.cells, minlength=self.n)
        self.count = count.clamp(min=1).to(torch.float32)
        ring_of_cell = torch.arange(self.n, device=device) // self.sectors
        centre = (ring_of_cell.to(torch.float32) + 0.5) / self.nbins * 0.5 * math.sqrt(2)
        self.mask = ((centre >= self.rmin) & (count > 0)).to(torch.float32)
        self._key = (h, w, str(device))

    def log_cell_energy(self, x):
        """x: (N, C, H, W) in [-1, 1]. Returns (N, n_cells)."""
        n, _, h, w = x.shape
        if self._key != (h, w, str(x.device)):
            self._build(h, w, x.device)
        f = torch.fft.fft2(x.to(torch.float32).mean(1))
        p = (f.real ** 2 + f.imag ** 2).reshape(n, -1)
        e = torch.zeros(n, self.n, device=x.device, dtype=p.dtype).index_add(1, self.cells, p) / self.count
        return torch.log(e + 1e-6)


class SpectralProfileLoss(nn.Module):
    """L1 between a fake batch's log cell energies and the running real-domain profile."""

    def __init__(self, nbins=32, sectors=8, rmin=0.05, momentum=0.99):
        super().__init__()
        self.spec = CellSpectrum(nbins, sectors, rmin)
        self.momentum = momentum
        self.target = None

    @torch.no_grad()
    def update(self, real):
        prof = self.spec.log_cell_energy(real).mean(0)
        self.target = prof if self.target is None else self.momentum * self.target + (1.0 - self.momentum) * prof

    def _masked_mean(self, d):
        m = self.spec.mask
        return (d * m).sum(1).div(m.sum()).mean()

    def forward(self, fake):
        return self._masked_mean((self.spec.log_cell_energy(fake) - self.target[None]).abs())

    @torch.no_grad()
    def deficit_db(self, fake):
        """Signed mean difference fake minus target over the window, in dB (negative = too little energy)."""
        return self._masked_mean(self.spec.log_cell_energy(fake) - self.target[None]) * (10.0 / math.log(10.0))
