# Bibliography & Literature Mapping

Academic references for the architecture, differentiable PAD-feature surrogates, and optimization techniques used on the `cyclegan-feature-losses` branch (companion BibTeX file: [references.bib](references.bib)).

---

## 1. Technique-to-Paper Mapping (Quick Reference for Talk & Report)

| Technique in `fv-fingerprint-removal` | Where Used | Primary Literature Reference(s) |
|---|---|---|
| Finger-vein PAI synthesis & PAD fingerprints (Fourier, LBP, Haralick) | Evaluation & motivation | **Vorderleitner & Uhl** (SAC 2025) |
| Unpaired bona-fide &rarr; PAI translation (`G_A`, `G_B`, cycle, identity) | `CycleGANModel` | **Zhu et al.** (ICCV 2017) |
| Checkerboard-free `2×2` hold upsampling / downsampling (`_fsc`) | `fsc_networks.py` | **Kinoshita & Kiya** (ICASSP 2020); **Osakabe et al.** (IWAIT 2021) |
| High-frequency GAN deficit & differentiable spectral regularization (`L_spec`, `L_Fourier`) | `spectral_loss.py`, `DifferentiableFourier` | **Durall et al.** (CVPR 2020); **Frank et al.** (ICML 2020); **Dzanic et al.** (NeurIPS 2020); **Wesselkamp et al.** (IEEE DLS 2022) |
| Uniform LBP `(8,1)+(16,2)` & 13 Mahotas GLCM texture features | `pad-train`, `DifferentiableLBP/Haralick` | **Ojala et al.** (IEEE TPAMI 2002); **Haralick et al.** (IEEE TSMC 1973); **Coelho** (JORS 2013) |
| Exact-Forward / Smooth-Backward Straight-Through Estimator (STE) | `DifferentiableLBP`, `DifferentiableHaralick` | **Bengio et al.** (arXiv:1308.3432, 2013); **van den Oord et al.** (NeurIPS 2017) |
| Differentiable linear/soft histogram binning & differentiable LBP | `DifferentiableHaralick`, `DifferentiableLBP` | **Ustinova & Lempitsky** (NeurIPS 2016); **Peeples et al.** (IEEE TAI 2021); **Lin et al.** (arXiv:1803.07125, 2018) |
| Moment & MMD distribution matching (instead of mean-only EMA) | `DistributionFeatureLoss` | **Li et al.** (ICML 2015); **Gretton et al.** (JMLR 2012) |
| FIFO queue of detached feature vectors to decouple pool size from batch size | `_real_queue` / `_fake_queue` | **He et al.** (MoCo, CVPR 2020) |
| Explicit learnable stochastic noise injection inside the generator | `LearnedNoiseHead` | **Karras et al.** (StyleGAN, CVPR 2019) |
| Sublinear-VRAM gradient checkpointing across pixel chunks | `_SingleScaleLBP` (`16k` chunks) | **Chen et al.** (arXiv:1604.06174, 2016) |

---

## 2. Annotated References by Topic

### A. Finger-Vein PAD, CycleGAN & Checkerboard/Spectral Forensics

1. **Vorderleitner, A., & Uhl, A. (2025).** *Finger Vein Spoof GANs: Issues in Presentation Attack Detector Training.* In Proceedings of the 40th ACM/SIGAPP Symposium on Applied Computing (SAC '25), DOI: `10.1145/3672608.3707714`.  
   *Directly motivates this project:* shows that synthetic finger-vein PAI samples carry GAN fingerprints detected by Fourier and Uniform LBP extractors, causing PAD classifiers trained on synthetic fakes to miss real spoofs.

2. **Zhu, J.-Y., Park, T., Isola, P., & Efros, A. A. (2017).** *Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks.* IEEE International Conference on Computer Vision (ICCV).  
   *Base architecture:* defines the adversarial (`L_GAN`), forward/backward cycle-consistency (`L_cycle`), and identity (`L_idt`) losses for unpaired domain translation.

3. **Kinoshita, Y., & Kiya, H. (2020).** *Fixed Smooth Convolutional Layer for Avoiding Checkerboard Artifacts in CNNs.* IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP).  
   *Introduces the non-trainable hold/smoothing kernel* inserted around strided convolutions and transposed convolutions to eliminate periodic upsampling checkerboards.

4. **Osakabe, T., Tanaka, M., Kinoshita, Y., & Kiya, H. (2021).** *CycleGAN without checkerboard artifacts for counter-forensics of fake-image detection.* International Workshop on Advanced Imaging Technology (IWAIT), SPIE Vol. 11766.  
   *Applies the fixed smooth convolutional layer directly to CycleGAN* (`resnet_9blocks_fsc`, `basic_fsc`) for counter-forensic artifact suppression.

5. **Durall, R., Keuper, M., & Keuper, J. (2020).** *Watch your Up-Convolution: CNN Based Generative Deep Neural Networks are Failing to Reproduce Spectral Distributions.* IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR).  
   *Shows that transposed-convolution generators drop high-frequency spectral energy* and introduces a spectral loss term directly inside GAN training — the foundation for `SpectralProfileLoss` (`L_spec`).

6. **Frank, J., Eisenhofer, T., Schönherr, L., Fischer, A., Kolossa, D., & Holz, T. (2020).** *Leveraging Frequency Analysis for Deep Fake Image Recognition.* International Conference on Machine Learning (ICML).  
   *Demonstrates that frequency-domain artifacts generalize across CNN/GAN generators*, motivating joint frequency + spatial supervision.

7. **Dzanic, T., Shah, K., & Witherden, F. (2020).** *Fourier Spectrum Discrepancies in Deep Network Generated Images.* Advances in Neural Information Processing Systems (NeurIPS).  
   *Analyzes systematic high-frequency Fourier magnitude discrepancies* across deep generative models relative to natural imagery.

8. **Wesselkamp, V., Rieck, K., Arp, D., & Quiring, E. (2022).** *Misleading Deep-Fake Detection with GAN Fingerprints.* IEEE Security and Privacy Workshops / Deep Learning and Security Workshop (DLS).  
   *Establishes frequency-peak and spectrum-matching counter-forensic attacks* against frequency-based synthetic-image detectors.

---

### B. Classical Texture Extractors (`pad-train`)

9. **Ojala, T., Pietikäinen, M., & Mäenpää, T. (2002).** *Multiresolution Gray-Scale and Rotation Invariant Texture Classification with Local Binary Patterns.* IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI).  
   *Defines Uniform LBP* (`<= 2` circular `0/1` transitions, `(P, R) = (8, 1)` and `(16, 2)`) used in `pad_train.features.lbp`.

10. **Haralick, R. M., Shanmugam, K., & Dinstein, I. (1973).** *Textural Features for Image Classification.* IEEE Transactions on Systems, Man, and Cybernetics (TSMC).  
    *Defines the symmetrized Gray-Level Co-occurrence Matrix (GLCM)* over 4 directions (`0°, 45°, 90°, 135°`) and the classic Haralick texture statistics.

11. **Coelho, L. P. (2013).** *Mahotas: Open source software for scriptable computer vision.* Journal of Open Research Software, 1(1):e3, DOI: `10.5334/jors.ac`.  
    *Implements `mahotas.features.haralick`* (including exact `log2` entropies, `f6` sum variance convention, and `f9` length `max(img)+1`), which `DifferentiableHaralick` mirrors to `< 1.4e-6` relative difference.

---

### C. Making Non-Differentiable Histograms & Operators Differentiable

12. **Bengio, Y., Léonard, N., & Courville, A. (2013).** *Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation.* arXiv:1308.3432.  
    *Formalizes the Straight-Through Estimator (STE)* for propagating gradients through discrete threshold/step operations.

13. **van den Oord, A., Vinyals, O., & Kavukcuoglu, K. (2017).** *Neural Discrete Representation Learning.* Advances in Neural Information Processing Systems (NeurIPS).  
    *Popularizes the `x_q = x_exact.detach() + (x - x.detach())` / `sg(·)` forward-exact, backward-smooth STE identity* used in both `DifferentiableLBP` and `DifferentiableHaralick`.

14. **Ustinova, E., & Lempitsky, V. (2016).** *Learning Deep Embeddings with Histogram Loss.* Advances in Neural Information Processing Systems (NeurIPS), arXiv:1611.00822.  
    *Introduces differentiable piecewise-linear triangular binning (`w0, w1` onto adjacent bins)* for gradient-based histogram losses — the exact mathematical principle behind our `O(H·W)` `DifferentiableHaralick` 2×2 GLCM scatter.

15. **Peeples, J., Xu, W., & Zare, A. (2021).** *Histogram Layers for Texture Analysis.* IEEE Transactions on Artificial Intelligence.  
    *Bridges handcrafted histogram texture descriptors and backpropagation* via end-to-end differentiable histogram layers.

16. **Lin, J.-H., Lazarow, J., Yang, Y., Hong, D., Gupta, R. K., & Tu, Z. (2018).** *Local Binary Pattern Networks.* arXiv:1803.07125.  
    *Approximates non-differentiable LBP pixel comparisons with smooth sigmoidal/tanh gates* so binary pattern extractors can be differentiated end-to-end.

---

### D. Distribution Matching, Memory Queues, Noise Injection & Checkpointing

17. **Li, Y., Swersky, K., & Zemel, R. (2015).** *Generative Moment Matching Networks.* International Conference on Machine Learning (ICML), arXiv:1502.02761.  
    *Motivates training generative models via feature-space moment / MMD distribution matching* (`mean`, `std`, `cov`, and RBF MMD in `DistributionFeatureLoss`).

18. **Gretton, A., Borgwardt, K. M., Rasch, M. J., Schölkopf, B., & Smola, A. (2012).** *A Kernel Two-Sample Test.* Journal of Machine Learning Research (JMLR).  
    *Defines the unbiased multi-scale RBF Maximum Mean Discrepancy (MMD)* implemented as `--feat_match mmd`.

19. **He, K., Fan, H., Wu, Y., Xie, S., & Girshick, R. (2020).** *Momentum Contrast for Unsupervised Visual Representation Learning.* IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR).  
    *Demonstrates using a FIFO queue of detached feature vectors* so distribution statistics span hundreds of recent samples without scaling GPU batch size.

20. **Karras, T., Laine, S., & Aila, T. (2019).** *A Style-Based Generator Architecture for Generative Adversarial Networks.* IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR).  
    *Introduces explicit learnable per-pixel Gaussian noise injection inside the generator* (`LearnedNoiseHead`), enabling stochastic micro-texture synthesis without post-processing.

21. **Chen, T., Xu, B., Zhang, C., & Guestrin, C. (2016).** *Training Deep Nets with Sublinear Memory Cost.* arXiv:1604.06174.  
    *Introduces gradient/activation checkpointing*, which cuts our `DifferentiableLBP` backward VRAM footprint from `3.13 GB` to `0.99 GB` over 16k-pixel chunks.

---

## 3. What Is Custom Engineering in This Repository?

While each building block above comes from established literature, combining them specifically for **finger-vein PAD counter-forensics without post-processing** is custom to this work (`retrain/cyclegan_fsc/`):

1. **Exact-Forward / Smooth-Backward STE + Exact Uniform Bitstring Enumeration (`DifferentiableLBP`):** Explicitly enumerating all `58` (`P=8`) and `242` (`P=16`) uniform codes in log-space with a separate continuous backward `tau` (`0.35`) so forward values match `skimage` `uint8` histograms without vanishing gradients at integer pixel differences.
2. **Exact-to-Mahotas `O(H·W)` Bilinear GLCM (`DifferentiableHaralick`):** Combining pairwise triangular/bilinear scatter across `256×256` GLCM levels with exact Mahotas conventions (`log2`, `f6`, dynamic `l_eff` for `f9`) and feature-level STE (`< 1.4e-6` relative diff).
3. **Joint Standardized Queue + Straight-Through Batch Scaling (`DistributionFeatureLoss` + `LearnedNoiseHead` + `--preprocess pad4`):** Co-optimizing 30-band Fourier, Uniform LBP, 13-stat Haralick, and 32×8 `SpectralProfileLoss` inside a single `CycleGANModel.backward_G()` step without bicubic resampling distortion.
