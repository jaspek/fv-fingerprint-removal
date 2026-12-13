# Presentation Guide: Differentiable PAD-Feature Losses for CycleGAN

Companion notes for [slides_feature_losses.html](slides_feature_losses.html) (open in Chrome/Edge; use arrow keys or Space to navigate, `Ctrl+P` to export 1-slide-per-page PDF).

---

## Plain-English Summary: How We Made Non-Differentiable Features Differentiable

When training a CycleGAN generator $G_A$, PyTorch needs a smooth gradient $\partial \mathcal{L} / \partial \text{fake\_B}$ for every pixel. `pad-train`'s three detectors present three different levels of difficulty:

1. **Fourier (`DifferentiableFourier`) — Already Smooth (30-Band Audio Equalizer Analogy)**
   - `pad-train` takes a 2D FFT, computes power $|F|^2$, sums bins into 30 concentric rings, applies $\log(1+x)$, and L2-normalizes.
   - Every operation (`torch.fft.fft2`, squaring, summing into precomputed ring indices with `index_add`, `log1p`, L2 norm) is natively differentiable in PyTorch.
   - **Key insight**: Earlier `SpectralProfileLoss` missed low frequencies, used 32&times;8 cells instead of 30 pixel-radius rings, and compared only to a running mean (causing distribution collapse). Standardizing each band by `real_B`'s std prevents low frequencies from drowning out high-frequency deficits.

2. **Uniform LBP (`DifferentiableLBP`) — Exact Yes/No Forward, Smooth Dimmer Switch Backward**
   - **Problem**: `skimage` compares each neighbor $I_p \ge I_c$ (a hard step function with zero derivative everywhere and infinite derivative at 0), counts circular transitions, and puts the result into a 28-bin discrete histogram.
   - **Step A (Differentiable neighbor sampling)**: Express `skimage`'s 8 neighbors at radius 1 and 16 neighbors at radius 2 as fixed bilinear convolution kernels `F.conv2d`.
   - **Step B (Soft bit probabilities)**: Replace $I_p \ge I_c$ with $b_p = \sigma((I_p - I_c + \text{offset}) / \tau)$. Since there are only **58** uniform bitstrings for $P=8$ and **242** for $P=16$, we compute the exact probability of each uniform pattern $\prod_p b_p^{m_p}(1-b_p)^{1-m_p}$ in log-space (`F.logsigmoid` + `einsum` with gradient checkpointing over 16k-pixel chunks to save 2.1 GB VRAM), sum by popcount, and assign $1 - \sum \text{uniform}$ to the non-uniform bin.
   - **Step C (Exact-Forward / Smooth-Backward STE — crucial fix!)**:
     - If we quantize $g$ to integers before a sharp sigmoid ($\tau=0.03$), gradients vanish at every integer pixel difference ($\sigma'(5)=0.006$, $\sigma'(-28)\approx 0$).
     - Conversely, a very soft continuous sigmoid ($\tau=0.5$) under-reports the true hard-thresholding error on `uint8` images (`0.55` vs `0.89` std on IDIAP).
     - **Solution**: Compute `hist_exact` on rounded `uint8` pixels (`torch.no_grad()`, `< 0.011` L1 error vs `skimage`) for the forward value, and attach the gradient of `hist_soft` ($\tau=0.35$ on continuous pixels):
       `hist = hist_exact + (hist_soft - hist_soft.detach())`.
       The loss sees the *exact* `pad-train` error while backprop gets smooth gradients everywhere.

3. **Haralick (`DifferentiableHaralick`) — Why Floats & Fractional GLCM Votes?**
   - **Why floats (`12.3`, `14.7`) appear in the image patch**: During training, CycleGAN's `Tanh()` output is a continuous tensor scaled to $[0.0, 255.0]$, before ever being rounded to `uint8` PNG pixels.
   - **Problem with standard GLCMs**: A standard GLCM counts integer neighbor pairs $(i, j)$ by adding a whole $+1$ integer vote into one cell of a $256 \times 256$ table (`round(v) -> 1 hard bin`), which has zero derivative everywhere.
   - **Solution (`O(H·W)` fractional votes during backprop)**: Instead of casting a single `+1` vote into one cell, each continuous intensity $v \in [0, 255]$ casts **fractional votes summing to `1.00`** across its two adjacent integer bins ($i_0 = \lfloor v \rfloor$ with weight $w_0 = 1-(v-i_0)$ and $i_1 = i_0+1$ with $w_1 = v-i_0$). Every neighbor pair $(a, b)$ updates just 4 GLCM cells via `scatter_add` (e.g., `(12.3, 14.7)` splits into `0.21 + 0.49 + 0.09 + 0.21 = 1.00`), so nudging a pixel smoothly shifts bin weight and yields a live gradient.
   - Once normalized to $P$, all 13 `mahotas` formulas (contrast, correlation, IDM, entropies with $\log_2$, etc.) are closed-form differentiable tensor ops, wrapped in Exact-Forward / Smooth-Backward STE so the forward pass still uses exact integer `uint8` GLCM counts (`< 1.4e-6` relative error vs `mahotas`).

4. **Preventing Collapse & Restoring Sensor Noise (Why Queues & Noise?)**
   - **FIFO feature queues — *features only, NOT full images***: We do **not** store 256 raw images in memory; we store only their compact 1D feature vectors (`256 × 30` floats ≈ **30 KB** for Fourier, `28` dims for LBP, `13` dims for Haralick, plus `32` fake vectors ≈ **4 KB**). Because GPU training uses `batch_size = 4`, those rolling queues let `DistributionFeatureLoss` compute stable real-vs-fake class variance and covariance (`|Δμ| + 0.25·Δμ² + |Δσ| + 0.25·Δσ² + 0.5·|ΔΣ|`) after z-score standardization so fakes fill the full cloud instead of collapsing to a single centroid that 1-NN/6-NN exploits. Straight-through gradient scaling (`loss = raw.detach() + (raw - raw.detach()) * (N_pool / N_batch)`, `9×` for `36/4`) prevents the 32 detached queued vectors from diluting live generator gradients.
   - **Stochastic sensor noise (`LearnedNoiseHead`, `--netG resnet_9blocks_fsc_noise`)**: Standard CycleGAN with fixed `2×2` hold upsampling is **deterministic** and low-pass smooth, so it cannot synthesize random high-frequency camera grain on its own. Inserting `LearnedNoiseHead` right before `Tanh()` adds two fresh Gaussian noise branches at every forward pass (during both training and `test.py` inference):
     - `white_scale * z_white` (`z_white ~ N(0, I)`): pixel-independent white shot noise (`init 0.015`, learned `~0.010` on IDIAP).
     - `color_scale * shape_net(z_color)` (`Conv3x3(1→16) -> LeakyReLU(0.2) -> Conv1x1(16→1)` on fresh `N(0, I)`): spatially correlated grain (`init 0.015`, learned `~0.083` on IDIAP).
     All noise parameters learn end-to-end directly from `L_Fourier`, `L_LBP`, and `L_Haralick` gradients — eliminating post-hoc twin search or external noise operators.

---

## Joint Generator Loss Function

All three PAD feature surrogates are optimized simultaneously inside a single `CycleGANModel.backward_G()` call ([`models/cycle_gan_model.py`](file:///f:/FH_Salzburg/Media_Security/Proseminar/fv-fingerprint-removal/retrain/pytorch-CycleGAN-and-pix2pix/models/cycle_gan_model.py#L144-L149) &amp; [L249-L274](file:///f:/FH_Salzburg/Media_Security/Proseminar/fv-fingerprint-removal/retrain/pytorch-CycleGAN-and-pix2pix/models/cycle_gan_model.py#L249-L274)):

$$\mathcal{L}_G = \mathcal{L}_{\text{GAN}} + 10\,\mathcal{L}_{\text{cycle}} + 5\,\mathcal{L}_{\text{idt}} + 0.5\,\mathcal{L}_{\text{spec}} + 1.0\,\mathcal{L}_{\text{Fourier}} + 2.5\,\mathcal{L}_{\text{LBP}} + 0.5\,\mathcal{L}_{\text{Haralick}}$$

- **`L_GAN` (`1.0`, `A <-> B`):** Adversarial LSGAN loss — trains `G_A` and `G_B` to fool discriminators `D_A` and `D_B` so generated images look like realistic target-domain images.
- **`L_cycle` (`10.0`, `lambda_A = lambda_B = 10.0`, `A <-> B`):** Cycle-consistency `L1` loss (`||G_B(G_A(A)) - A||_1` and reverse) — ensures translating bona fide -> spoof -> bona fide recovers the original finger-vein anatomy.
- **`L_idt` (`5.0`, `lambda_identity = 0.5` &rarr; `0.5 * 10.0`, `A <-> B`):** Identity `L1` loss (`||G_A(B) - B||_1` and reverse) — preserves overall brightness, contrast, and tone when an image already belongs to the target domain.
- **`L_spec` (`0.5`, `--lambda_spec 0.5`, `A <-> B`):** Ring&times;sector spectral profile loss (`SpectralProfileLoss`, 32 radial rings &times; 8 orientation sectors above `rmin=0.05`) — closes directional and high-frequency spectral energy deficits against an EMA target profile.
- **`L_Fourier` (`1.0`, `--lambda_fourier 1.0`, `A -> B`):** Matches `pad-train`'s 30 concentric FFT radial bands (`log1p`, L2-normalized) via standardized `DistributionFeatureLoss` on `fake_B = G_A(real_A)` against `real_B` queues (`float32`).
- **`L_LBP` (`2.5`, `--lambda_lbp 2.5`, `A -> B`):** Matches `pad-train`'s 28-bin uniform LBP histograms (`(8, 1)` and `(16, 2)`) using Exact-Forward / Smooth-Backward STE.
- **`L_Haralick` (`0.5`, `--lambda_haralick 0.5`, `A -> B`):** Matches `pad-train`'s 13 Mahotas GLCM texture statistics using `O(H·W)` bilinear soft binning + STE.
- All seven terms are summed into `self.loss_G` and backpropagated together in a single `self.loss_G.backward()` / `optimizer_G.step()`.

---

## All 7 `pad-train 2.1.0` Extractors Summary (`CycleGAN-fsc-feat3`, No Post-Processing)

Evaluated across [`results_pad_train_v210_IDIAP_cyclegan_feat3_all_extractors.csv`](../results/results_pad_train_v210_IDIAP_cyclegan_feat3_all_extractors.csv), [`..._PLUS_cyclegan_feat3_all_extractors.csv`](../results/results_pad_train_v210_PLUS_cyclegan_feat3_all_extractors.csv), and [`..._SCUT_cyclegan_feat3_all_extractors.csv`](../results/results_pad_train_v210_SCUT_cyclegan_feat3_all_extractors.csv) (APCER in %: Baseline `spoof` -> `CycleGAN-fsc-feat3`):

| Extractor | Dims | IDIAP | PLUS | SCUT |
|---|---:|---:|---:|---:|
| `fourier` | 30 | 0.0 -> **0.0** | 4.8 -> **21.2** | 4.6 -> **12.6** |
| `fourier_best` | 10 | 0.0 -> **0.0** | 6.5 -> **17.7** | 5.0 -> **12.2** |
| `fourier_worst` | 10 | 0.0 -> **0.4** | 14.5 -> **18.5** | 11.3 -> **24.9** |
| `haralick` | 13 | 1.3 -> **4.2** | 0.0 -> **0.0** | 0.1 -> **0.7** |
| `haralick_best` | 12 | 0.4 -> **1.3** | 0.0 -> **0.0** | 1.4 -> **11.6** |
| `haralick_worst` | 12 | 4.6 -> **98.3** | 0.0 -> **0.0** | 2.6 -> **24.6** |
| `lbp` | 28 | 2.9 -> **56.7** | 0.0 -> **0.0** | 1.4 -> **72.8** |

---

## Slide-by-Slide Talking Points

- **Slide 1 (Title)**: Plain-English hook: instead of patching images with filters after generation, put the spoof detectors directly inside CycleGAN's training loop.
- **Slide 2 (Progress Since Last Checkpoint)**: Highlight the jump from `SpectralProfileLoss`-only on PLUS (`24.7%` Fourier) to full 3-extractor supervision across IDIAP, PLUS, and SCUT, plus the `pad-train 2.1.0` upgrade and hardware acceleration.
- **Slide 3 (Architecture)**: Walk left-to-right using the "four built-in quality inspectors" analogy: `real_A` &rarr; `G_A` (`bfloat16`) with `LearnedNoiseHead` &rarr; `fake_B` &rarr; four `float32` feature modules &rarr; standardized `DistributionFeatureLoss` against `real_B` queues.
- **Slide 4 (Joint Generator Loss & Code)**: Show the combined equation and verbatim `CycleGANModel` lines registering `self.feat_specs` and summing `feat_total` into `self.loss_G.backward()`, proving all three detectors are optimized together in one step.
- **Slide 5 (Fourier & Spectral Cells)**: Walk through the side-by-side diagram showing that **both** frequency losses run together: `L_spec` (`0.5`) divides the 2D FFT into `32` radial rings &times; `8` orientation wedges over `[0, π)` (ignoring `r < 0.05`) to fix directional peaks, while `L_Fourier` (`1.0`) merges all angles into `pad-train`'s `30` concentric radial rings (frequency bands from DC to corners, *not* 30 directions) with per-band z-scoring (`< 4.8e-8` exact match).
- **Slide 6 (Visualizing LBP — Standard vs. Ours)**: Walk through the 3-panel visual: (1) a concrete 3&times;3 pixel patch (`120` center &rarr; `11110000` &rarr; 2 transitions &rarr; uniform bin `#4`), (2) `skimage`'s discontinuous hard step (`slope = 0`, dead gradients), and (3) our smooth sigmoid `b_p = σ((Δ+0.25)/0.35)` overlaid with Exact-Forward / Smooth-Backward STE.
- **Slide 7 (LBP Implementation & Memory Checkpointing)**: Use the two-branch architecture diagram to show exact integer histogram forward (`< 0.011` L1 vs `skimage`) + log-space uniform pattern enumeration backward, with 16k-pixel gradient checkpointing cutting VRAM from 3.13 GB to 0.99 GB.
- **Slide 8 (Visualizing Haralick — Standard vs. Ours)**: Clarify immediately that Panel 1 is a **3&times;3 image patch** of continuous generator floats (`fake_B` after `Tanh`, before `uint8` rounding), while Panels 2 &amp; 3 zoom into the **256&times;256 GLCM count table**: (2) `mahotas` casts a `+1` whole integer vote into `(12, 15)` (`slope = 0`), whereas (3) our backward pass casts fractional votes summing to `1.00` (`0.21 + 0.49 + 0.09 + 0.21`) across the 4 nearest cells so gradients flow while the forward pass stays exact integers via STE.
- **Slide 9 (Haralick Equations & Verification)**: Use the 2&times;2 scatter math (`i0, i1, w0, w1`) and `1e-6` verification table to explain why soft GLCM stays $O(H \cdot W)$ (`342 MB` VRAM) and matches `mahotas` (`log2` entropies, `f6 = SumSq - f5^2`, `f9` length).
- **Slide 10 (Preventing Collapse — FIFO Feature Queues)**: Clarify that we store only 1D feature vectors (`~30 KB` per 256-real queue), *not* 256 full images; show the collapse vs. cloud-matching visual (`mean + std + cov + 0.25·MSE` across `z_pool = 36`) and the `9×` straight-through gradient scaling fix.
- **Slide 11 (Restoring Sensor Noise — `LearnedNoiseHead`)**: Walk through the two-branch noise injection right before `Tanh()` (`white_scale * N(0,I)` + `color_scale * Conv3x3_LReLU_Conv1x1(N(0,I))`), explain why deterministic ResNet+FSC smoothing needs stochastic grain, and highlight that noise stays active inside `G_A` at test time without post-processing (`~0.010 / ~0.083` learned on IDIAP).
- **Slide 12 (IDIAP Debugging Progression)**: Tell the engineering story from v1 (`99.6 / 100 / 96.7%`) to v4 (`0.0 / 56.7 / 4.2%`) — showing how diagnostics uncovered `SingleDataset.rglob("*")` overwriting `testA` with `trainB` and `__make_power_2` bicubic resizing blurring out `trainB`'s real texture.
- **Slide 13 (Core 3-Extractor Results)**: Present all three completed `pad-train 2.1.0` results (zero post-processing): **IDIAP** (`0.0%` Fourier, `4.2%` Haralick, `56.7%` LBP), **PLUS** (`21.2%` Fourier, `0.0%` LBP, `0.0%` Haralick), and **SCUT** (`12.6%` Fourier, `72.8%` LBP, `0.7%` Haralick — crushing the `24.5–30%` post-hoc Haralick floor and breaking the `99.7–100%` post-hoc LBP wall).
- **Slide 14 (All 7 Feature Extractors)**: Show that all Fourier thirds track consistently across datasets, while unaveraged `haralick_worst` (`homogeneity`, `ASM`, `energy` &times; 4 angles) exposes a `98.3%` blind spot on IDIAP (`24.6%` on SCUT) that direction-averaged `haralick` (`4.2%` / `0.7%`) masked — an actionable diagnostic pointing straight to an unaveraged homogeneity/ASM/tie-share term for future work.
- **Slide 15 (Data Splits & Evaluation Protocol)**: Show the exact `retrain/prepare_cyclegan_data.py` splits (`IDIAP`: 240/240/240; `PLUS`: 1800/393/1800; `SCUT`: 3600/3600/2048), clarify `testA` is translation input (not a held-out split), contrast `pad-train`'s 5-fold subject-disjoint PAD CV with single-split CycleGAN training, and present the three options to confirm with your professor via `--exclude-subjects`.
