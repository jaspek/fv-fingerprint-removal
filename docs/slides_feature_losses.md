# Presentation Guide: Differentiable PAD-Feature Losses for CycleGAN

Companion notes for [slides_feature_losses.html](slides_feature_losses.html) (open in Chrome/Edge; use arrow keys or Space to navigate, `Ctrl+P` to export 1-slide-per-page PDF).

---

## Plain-English Summary: How We Made Non-Differentiable Features Differentiable

When training a CycleGAN generator $G_A$, PyTorch needs a smooth gradient $\partial \mathcal{L} / \partial \text{fake\_B}$ for every pixel. `pad-train`'s three detectors present three different levels of difficulty:

1. **Fourier (`DifferentiableFourier`) — Already Smooth**
   - `pad-train` takes a 2D FFT, computes power $|F|^2$, sums bins into 30 concentric rings, applies $\log(1+x)$, and L2-normalizes.
   - Every operation (`torch.fft.fft2`, squaring, summing into precomputed ring indices with `index_add`, `log1p`, L2 norm) is natively differentiable in PyTorch.
   - **Key insight**: Earlier `SpectralProfileLoss` missed low frequencies, used 32&times;8 cells instead of 30 pixel-radius rings, and compared only to a running mean (causing distribution collapse). Standardizing each band by `real_B`'s std prevents low frequencies from drowning out high-frequency deficits.

2. **Uniform LBP (`DifferentiableLBP`) — Step Function + Discrete Histogram**
   - **Problem**: `skimage` compares each neighbor $I_p \ge I_c$ (a hard step function with zero derivative everywhere and infinite derivative at 0), counts circular transitions, and puts the result into a 28-bin discrete histogram.
   - **Step A (Differentiable neighbor sampling)**: Express `skimage`'s 8 neighbors at radius 1 and 16 neighbors at radius 2 as fixed bilinear convolution kernels `F.conv2d`.
   - **Step B (Soft bit probabilities)**: Replace $I_p \ge I_c$ with $b_p = \sigma((I_p - I_c + \text{offset}) / \tau)$. Since there are only **58** uniform bitstrings for $P=8$ and **242** for $P=16$, we compute the exact probability of each uniform pattern $\prod_p b_p^{m_p}(1-b_p)^{1-m_p}$ in log-space (`F.logsigmoid` + `einsum` with gradient checkpointing over 16k-pixel chunks to save 2.1 GB VRAM), sum by popcount, and assign $1 - \sum \text{uniform}$ to the non-uniform bin.
   - **Step C (Exact-Forward / Smooth-Backward STE — crucial fix!)**:
     - If we quantize $g$ to integers before a sharp sigmoid ($\tau=0.03$), gradients vanish at every integer pixel difference ($\sigma'(5)=0.006$, $\sigma'(-28)\approx 0$).
     - Conversely, a very soft continuous sigmoid ($\tau=0.5$) under-reports the true hard-thresholding error on `uint8` images (`0.55` vs `0.89` std on IDIAP).
     - **Solution**: Compute `hist_exact` on rounded `uint8` pixels (`torch.no_grad()`, `< 0.011` L1 error vs `skimage`) for the forward value, and attach the gradient of `hist_soft` ($\tau=0.35$ on continuous pixels):
       `hist = hist_exact + (hist_soft - hist_soft.detach())`.
       The loss sees the *exact* `pad-train` error while backprop gets smooth gradients everywhere.

3. **Haralick (`DifferentiableHaralick`) — 256&times;256 Integer GLCM**
   - **Problem**: Counting exact integer neighbor pairs $(i, j)$ in a $256 \times 256$ GLCM has zero gradient.
   - **Solution (`O(H·W)` bilinear soft scatter)**: Each continuous intensity $v \in [0, 255]$ is split linearly between only its two neighboring bins $i_0 = \lfloor v \rfloor$ and $i_1 = i_0 + 1$ with weights $w_0 = 1 - (v - i_0)$ and $w_1 = v - i_0$. Every neighbor pair $(a, b)$ updates just 4 cells in the $256 \times 256$ GLCM via `scatter_add`.
   - Once normalized to $P$, all 13 `mahotas` formulas (contrast, correlation, IDM, entropies with $\log_2$, etc.) are closed-form differentiable tensor ops, also wrapped in Exact-Forward / Smooth-Backward STE (`< 1.4e-6` relative error vs `mahotas`).

4. **Preventing Collapse & Restoring Sensor Noise**
   - **Distribution matching**: Matching only a mean collapses variance, which 1-NN / 6-NN exploits immediately. `DistributionFeatureLoss` maintains FIFO queues (`256` real, `32` fake) and matches standardized mean, std, and covariance + a quadratic outlier penalty, with straight-through batch gradient scaling so the queue doesn't dilute gradients by $9\times$.
   - **Stochastic noise head**: `ResnetGeneratorFSC` is deterministic and smooths outputs with its `2x2` hold layer. Adding `LearnedNoiseHead` (`white_scale * N(0,I) + color_scale * shape_net(N(0,I))` right before `Tanh`) lets CycleGAN learn the target sensor's white + colored noise floor directly inside the generator.

---

## Joint Generator Loss Function

All three PAD feature surrogates are optimized simultaneously inside a single `CycleGANModel.backward_G()` call ([`models/cycle_gan_model.py`](file:///f:/FH_Salzburg/Media_Security/Proseminar/fv-fingerprint-removal/retrain/pytorch-CycleGAN-and-pix2pix/models/cycle_gan_model.py#L144-L149) &amp; [L249-L274](file:///f:/FH_Salzburg/Media_Security/Proseminar/fv-fingerprint-removal/retrain/pytorch-CycleGAN-and-pix2pix/models/cycle_gan_model.py#L249-L274)):

$$\mathcal{L}_G = \mathcal{L}_{\text{GAN}} + 10\,\mathcal{L}_{\text{cycle}} + 5\,\mathcal{L}_{\text{idt}} + 0.5\,\mathcal{L}_{\text{spec}} + 1.0\,\mathcal{L}_{\text{Fourier}} + 2.5\,\mathcal{L}_{\text{LBP}} + 0.5\,\mathcal{L}_{\text{Haralick}}$$

- `L_GAN`, `L_cycle` (`lambda_A = lambda_B = 10.0`), `L_idt` (`0.5 * 10.0`), and `L_spec` (`--lambda_spec 0.5`) apply symmetrically on both `A <-> B` directions.
- `L_Fourier` (`--lambda_fourier 1.0`), `L_LBP` (`--lambda_lbp 2.5`), and `L_Haralick` (`--lambda_haralick 0.5`) are registered in `self.feat_specs`, evaluated on `fake_B = G_A(real_A)` against `real_B` distribution queues (`--feat_direction AtoB`) in `float32`, summed into `feat_total`, added into `self.loss_G`, and backpropagated in a single `self.loss_G.backward()` / `optimizer_G.step()`.

---

## Slide-by-Slide Talking Points

- **Slide 1 (Title)**: Frame the shift from post-processing (`peaks`, `specmatch`, `noisematch`) to pure generator-side retraining for all three `pad-train 2.1.0` extractors.
- **Slide 2 (Progress Since Last Checkpoint)**: Highlight the jump from `SpectralProfileLoss`-only on PLUS (24.7% Fourier) to full 3-extractor supervision across IDIAP, PLUS, and SCUT, plus the `pad-train 2.1.0` upgrade and hardware acceleration.
- **Slide 3 (Architecture)**: Walk left-to-right: `real_A` &rarr; `G_A` (`bfloat16`) with `LearnedNoiseHead` &rarr; `fake_B` &rarr; four `float32` feature modules &rarr; standardized `DistributionFeatureLoss` against `real_B` queues.
- **Slide 4 (Joint Generator Loss & Code)**: Show the combined equation and verbatim `CycleGANModel` lines registering `self.feat_specs` and summing `feat_total` into `self.loss_G.backward()`, proving all three detectors are optimized together in one backward pass.
- **Slide 5 (Fourier)**: Explain the alignment with `pad-train` (30 pixel-radius rings, `log1p`, L2 norm) and why per-band standardization makes high frequencies matter.
- **Slide 6 (LBP)**: Use the two-branch diagram to explain Exact-Forward / Smooth-Backward STE and why chunked gradient checkpointing kept RTX 3090 memory under 1 GB.
- **Slide 7 (Haralick)**: Show the 2&times;2 bilinear scatter diagram explaining why soft GLCM is $O(H \cdot W)$ instead of $O(256 \cdot H \cdot W)$ and matches `mahotas` to `1e-6`.
- **Slide 8 (Distribution Matching & Noise Head)**: Explain k-NN variance collapse, straight-through queue scaling, and why deterministic upsampling needs `LearnedNoiseHead`.
- **Slide 9 (IDIAP Debugging Progression)**: Tell the engineering story from v1 (99.6 / 100 / 96.7%) to v4 (0.0 / 56.7 / 4.2%) — professors appreciate seeing how diagnostics uncovered `SingleDataset.rglob("*")` overwriting `testA` with `trainB` and `__make_power_2` bicubic smoothing destroying `trainB`'s texture.
- **Slide 10 (All Datasets & Next Steps)**: Present all three completed `pad-train 2.1.0` results (zero post-processing): **IDIAP** (`0.0%` Fourier, `4.2%` Haralick, `56.7%` LBP), **PLUS** (`21.2%` Fourier, `0.0%` LBP, `0.0%` Haralick — beating `SpectralProfileLoss`-only `24.7%` and post-hoc CycleGAN `52.4%`), and **SCUT** (`12.6%` Fourier, `72.8%` LBP, `0.7%` Haralick — crushing the `24.5–30%` post-hoc Haralick floor and breaking the `99.7–100%` post-hoc LBP wall). Summarize next steps (`--feat_match mmd` / tie-share regularizer for LBP, PSNR/SSIM) and point to Slide 11 for the split/CV details.
- **Slide 11 (Data Splits & Evaluation Protocol)**: Show the exact `retrain/prepare_cyclegan_data.py` splits (`IDIAP`: `train+dev` 240/240/240; `PLUS`: `full` 1800/393/1800; `SCUT`: `train+dev+test` 3600/3600/2048) with no held-out CycleGAN test set, clarify that `testA` is the bona fide translation input rather than a held-out evaluation split, contrast `pad-train`'s 5-fold subject-disjoint PAD CV (`GroupKFold(n_splits=5)`) against single-split CycleGAN training (matching the course GAN/diffusion baselines), and surface the three verification options to confirm with your professor via `--exclude-subjects`: single-split parity with course GANs, a fold-0 subject-disjoint check (`1×` cost + `--per-fold`), or full 5-fold generator retraining (`5×` GPU time).
