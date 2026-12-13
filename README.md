# fv-fingerprint-removal

Removing the model fingerprint from synthetic finger-vein presentation attack samples, and
measuring whether a presentation attack detector (PAD) trained on the cleaned samples still
detects real attacks.

Proseminar Media Security, University of Salzburg, winter term 2026/27. The evaluation harness is
the course package [pad-train](https://pypi.org/project/pad-train/)
([source](https://github.com/Kneidl18/PAD_train)). Its LBP extractor and its per-fold feature
scaling come from this project (pull requests 9 and 10).

## The problem

Synthetic attack samples from GANs and diffusion models carry a model fingerprint: too little
energy at high spatial frequencies (no sensor noise floor) and periodic peaks from the
upsampling layers. A k-NN PAD trained on bona fide versus synthetic attacks learns "camera
versus generator" instead of "finger versus attack" and then misses almost every real attack:
on PLUS the Fourier-band and LBP detectors reach an APCER of 98 % while a PAD trained on real
attacks reaches 5 % and 0 %.

## What we did

Two frequency-domain operators, both leaving the phase untouched, plus one pixel-domain operator:

- **Adaptive notch** (`peaks`): bins of the log spectrum that stick out above a local median
  window by more than a threshold are pressed down.
- **Spectrum matching** (`specmatch`): the energy of each ring and orientation sector of the
  spectrum (64 rings times 8 sectors) is rescaled to that of a randomly drawn real attack
  image, the twin. Rings below `rmin` cycles per pixel are left alone.
- **Noise-level matching** (`noisematch`): white noise is added per image until the share of
  equal-valued neighbour pixels matches that of a real attack twin, so the noise level is chosen
  by the data.
- **Spectrum filling** (`specfill`): random-phase noise whose energy per ring and sector is the
  deficit of the image against its twin, so nothing is taken away and the phase stays untouched.
- `dither` (probe only): flips flat 3x3 neighbourhoods by one grey level to change the share of
  equal-valued neighbours without touching the spectrum.

On the generator side, a **spectral profile loss** (`retrain/cyclegan_fsc/spectral_loss.py`, option
`--lambda_spec`): during CycleGAN training the log energy of the generated image in 32 rings times 8
orientation sectors is compared with a running mean of the real attack images (L1 over the cells
above 0.05 cycles per pixel). It follows the spectral regularisation of Durall et al. (CVPR 2020),
with ring times sector cells in place of the radial profile.

To optimize the CycleGAN generator directly for all three `pad-train` detectors without any
post-processing, **differentiable PAD-feature distribution losses**
(`retrain/cyclegan_fsc/feature_losses.py`, options `--lambda_fourier`, `--lambda_lbp`,
`--lambda_haralick`) mirror the `pad-train` Fourier (30 radial bands), uniform LBP (`(8, 1)` and
`(16, 2)`), and 256-level mahotas Haralick (13 GLCM statistics) extractors in PyTorch.
`DistributionFeatureLoss` matches standardized feature distributions against FIFO queues of real
(`256`) and detached fake (`32`) samples via `moments` (mean, standard deviation, and covariance
L1), multi-scale RBF `mmd`, or `ema_l1` (`--feat_match`).

## Results

pad-train 2.1.0 (Python 3.12, scikit-learn 1.9.1) with its defaults: `fourier` with all 30 bands,
`haralick` (the 13 mahotas statistics, mean over the four directions) scaled per fold, `lbp` raw.
The `_best` and `_worst` variants of the Fourier and Haralick extractors are not used. The k of the
k-NN is the package default per dataset: 6 on PLUS, 1 on IDIAP and SCUT. All cleaned rows are leak-free: the twins, or the noise level,
of each cross-validation fold come only from that fold's training subjects. APCER in percent of a
PAD trained on the synthetic set and tested on real attacks, five subject-disjoint folds,
baseline = trained on real attacks.

| dataset | recipe | Fourier | LBP | Haralick |
|---|---|---|---|---|
| PLUS untouched | | 98.0 | 98.4 | 0.0 |
| PLUS cleaned | notch + spectrum matching, rmin 0.05 | 11.6 | 0.7 | 0.0 |
| PLUS baseline | | 4.8 | 0.0 | 0.0 |
| IDIAP untouched | | 79.6 | 74.6 | 51.3 |
| IDIAP cleaned | noise-level matching, sigma 1.4 on average | 0.0 | 5.8 | 2.1 |
| IDIAP cleaned | spectrum matching only, rmin 0.05 | 0.0 | 20.4 | 1.7 |
| IDIAP cleaned | noise-level matching, then spectrum matching | 0.0 | 6.7 | 2.1 |
| IDIAP baseline | | 0.0 | 2.9 | 1.3 |
| SCUT untouched | | 94.1 | 100.0 | 59.6 |
| SCUT cleaned | spectrum matching only, rmin 0.05 | 11.6 | 99.8 | 29.3 |
| SCUT cleaned | spectrum filling, rmin 0.45, sigma 0.65 on average | 10.8 | 100.0 | 24.5 |
| SCUT cleaned | notch + spectrum matching, rmin 0.05 | 12.1 | 99.7 | 32.5 |
| SCUT cleaned | noise-level matching, sigma 0.3 on average | 23.0 | 99.8 | 30.4 |
| SCUT cleaned | noise-level matching, then spectrum matching | 12.0 | 99.8 | 44.2 |
| SCUT cleaned | white noise, sigma 0.5 (sweep, not a recipe) | 11.8 | 100.0 | 30.1 |
| SCUT baseline | | 4.6 | 1.4 | 0.1 |

PLUS and IDIAP are closed on all three extractors, IDIAP by the added noise: spectrum matching
alone closes its Fourier and Haralick detectors but leaves LBP at 20 % (one fold at 50 %), because
rescaling nearly empty spectrum cells cannot supply the missing noise floor that the LBP codes see.
On SCUT it is the other way round: spectrum matching brings the Fourier detector from 94 to 12 %
without any added noise, and spectrum filling (random-phase noise with the
per-cell energy deficit of the twin, rings above 0.45 cycles per pixel only) gives the same within
the fold spread. The notch adds nothing on SCUT. Two signatures stay: the Haralick detector keeps a
floor near 25 to 30 %, and LBP does not move under any spectral operator or noise level, nor under
the dither probe: flipping 40 % or all of the flat 3x3 neighbourhoods by one grey level brings the
share of equal-valued neighbours from 0.41 to 0.36 and 0.33 (the tie-matched set sits at 0.35) and
leaves LBP at 100 % (`results_pad_train_v210_SCUT_dither.csv`), so the LBP signature is not the
tie count but the pattern codes themselves. Added
noise alone does not solve it either: the tie statistic chooses too little for the full-band Fourier
detector (sigma 0.3 against the 0.5 of the sweep), and more noise is a fingerprint of its own
(sigma 1.0 gives Fourier 58 % and Haralick 84 %).

The two operators in sequence, both stages leak-free (noise-level matching per fold, then spectrum
matching per fold, each fold of the second stage reading only its own first-stage output), do not
merge the two recipes: on IDIAP the matching after the noise changes nothing (0.0 / 6.7 / 2.1 against
0.0 / 5.8 / 2.1), on SCUT the noise before the matching leaves the Fourier detector where matching
alone puts it (12.0) and raises the Haralick floor from 29 to 44 %. The reverse order, matching and
then noise, is a no-op by construction: the matched sets already sit at or below the real-PAI share
of equal-valued neighbour pairs (IDIAP 0.121 against 0.114, SCUT 0.265 against 0.329) and the noise
operator only adds noise, never removes it.

The chain of PLUS (notch, then leak-free spectrum matching) on the four GAN sets of the course,
360 images each, APCER in percent untouched / cleaned:

| source | Fourier | LBP | Haralick |
|---|---|---|---|
| DRIT | 100.0 / 37.4 | 98.9 / 0.7 | 98.1 / 0.3 |
| CycleGAN | 70.7 / 52.4 | 0.4 / 0.7 | 0.0 / 0.0 |
| DistanceGAN | 100.0 / 21.5 | 96.5 / 1.0 | 0.0 / 0.0 |
| StarGAN v2 | 100.0 / 18.9 | 99.2 / 0.7 | 0.0 / 0.0 |

LBP and Haralick are closed for every GAN without per-GAN tuning; the Fourier detector keeps 19 to
52 % with a fold spread of about 20 points, and the CycleGAN set, the least detectable one
untouched, ends up worst. Image quality of the cleaned sets against the untouched ones on fold 0
(`quality_PLUS_gan_<gan>_leakfree_v210_fold0.csv`): PSNR 32.3, 34.5, 34.5 and 33.2 dB, SSIM 0.88,
0.93, 0.92 and 0.88 in the order of the table.

Ablation on PLUS (`results_pad_train_v210_PLUS_development.csv`, twins drawn from all real attack
images, so not leak-free), Fourier / LBP APCER: notch alone 98.0 / 95.1, notch + ring-energy
matching without sectors 84.7 / 0.7, ring times sector matching at full strength 6.4 / 0.7 (rmin 0),
7.8 / 0.9 (rmin 0.03) and 11.1 / 1.0 (rmin 0.05, the operating point, chosen for image quality),
partial strengths 0.5 and 0.75 leave 94.3 / 82.5 and 34.2 / 21.4. Haralick is 0 in every row. On
IDIAP the notch alone is harmful: Fourier 79.6 to 100, LBP 74.6 to 95.8, Haralick 51.3 to 98.3, the
pressed-down bins are a fingerprint of their own (`results_pad_train_v210_IDIAP_notch.csv`).

Why the scaled Haralick detector shows 0 on PLUS (`tools/haralick_gap.py`,
`results/haralick_gap.json`): in the standardised feature space the class centres of bona fide and
real attack images are 8.4 apart on PLUS, against 4.4 on IDIAP and 4.5 on SCUT. Measured with the k
of the PAD, the k-th nearest synthetic sample of a real attack lies at 3.5 on PLUS and the k-th
nearest bona fide sample at 6.4, so the vote does not flip; on IDIAP the two distances are 2.2 and
2.0, on SCUT 3.0 and 2.8. The DRIT set is the exception on PLUS (9.3 against 8.1, APCER 98.1). The Haralick column on PLUS is
therefore no test of the fingerprint.

Generator side: a CycleGAN retrained on PLUS with the fixed smooth convolution layer of
Kinoshita and Kiya (Osakabe et al., IWAIT 2021) loses the checkerboard peaks but keeps the
high-frequency deficit. The Fourier detector still misses 99 % of real attacks, the cleaning chain
brings it to 8 to 10 %. At random initialisation the period-2 checkerboard energy on the Nyquist
lines drops from 49.5 to 0.25 times the spectrum mean. Training both generators on from epoch 60
to 100 with the learning rate restarted changes nothing: Fourier 99.3 and 98.1 %, LBP 0.5 and
10.4 % (stock and fixed layer), and the ring-energy deficit above 0.03 cycles per pixel stays at
2 to 4 dB, 1 dB deeper for the fixed layer. The deficit is not a matter of training length
(`results_pad_train_v210_PLUS_cyclegan100.csv`).

The spectral profile loss on the fixed-layer CycleGAN, PLUS, APCER in percent, and the ring energy
against real attacks in dB at rings 8, 24, 40 and 56 of 64:

| generator | Fourier | LBP | Haralick | ring energy, dB |
|---|---|---|---|---|
| fixed layer, 192 px crops | 99.2 | 3.0 | 0.0 | -3.3 / -1.7 / -1.8 / -8.1 |
| + spectral loss, 192 px crops | 84.3 | 0.5 | 0.0 | -2.6 / -1.9 / -0.9 / +0.0 |
| + spectral loss, full width, 10 epochs of fine-tuning | 27.9 | 9.1 | 0.0 | -0.3 / +0.2 / +0.5 / +0.3 |
| + spectral loss, full width, from scratch | 24.7 | 0.2 | 0.0 | -0.1 / +0.1 / +0.4 / +0.3 |
| no loss, full width, from scratch (control) | 98.0 | 84.9 | 0.0 | -0.0 / +0.2 / -0.8 / -9.3 |
| control, then notch + leak-free matching, rmin 0.05 | 10.4 | 0.7 | 0.0 | -0.5 / -0.5 / -0.5 / +0.1 |
| baseline | 4.8 | 0.0 | 0.0 | |

Trained on 192 px crops the loss closes the deficit only in that geometry: on full 736 x 192 images
the same generator keeps it, so the generator has to be trained on full-width images. The last
two generator rows differ only in the loss: the Fourier detector goes from 98.0 to 24.7 % with no
post-processing. The post hoc chain on the control set reaches 10.4 % at a PSNR of 34.3 dB and an
SSIM of 0.93. Fourier BPCER: 5.1 with the loss, 0.6 for the control, 7.0 for the chain, 9.1 for the
baseline.

Detector probe (`results_probe_PLUS_v210.csv`): a radial-spectrum SVM trained to separate real
attacks from untouched AE_Res samples (accuracy 0.999) calls 12 % of the cleaned fold-0 samples
and 0 % of the cleaned fixed-layer CycleGAN samples synthetic, with the ranking largely intact
(AUC 0.985 and 0.894). The cleaning moves the samples across the threshold of a detector trained
on untouched fakes; the harness's synthetic protocol retrains the detector on the cleaned set.

Earlier tables from pad_train 1.0.2 (lower-thirds Fourier bands on IDIAP and SCUT, unscaled
Haralick, scikit-learn 1.7.2) are kept in `results/` and must not be mixed with the 2.1.0 tables,
because the fold partition depends on the scikit-learn version, see
[results/README.md](results/README.md).

## Layout

| folder | content |
|---|---|
| `tools/` | removal operators (`apply_removal.py`), quality metrics, sweep scripts, runners for the harness, the batch driver `run_all_experiments.ps1`, the Haralick distance diagnostic `haralick_gap.py` |
| `retrain/` | CycleGAN data preparation and export, the fixed-smooth-convolution networks, the spectral profile loss, differentiable PAD-feature losses (`feature_losses.py`), the patch for the official CycleGAN code, the batch driver `run_feature_loss_experiments.ps1`, and the command log `executed_commands.txt` |
| `results/` | every result table as CSV, with an index |

## Data

Not included. The bona fide and attack samples of PLUS, IDIAP and SCUT, the diffusion sets
(`AE_Res-diff`, `VAE-diff`) and the GAN sets (`Data_prepared`) are provided for the course.
`pad-train download` fetches them into a data root, the scripts here take that root as
`--data-root`.

## Setup

The tools run on Python 3.12 with numpy, scipy, scikit-image, scikit-learn, pillow, pandas and
matplotlib. The harness needs Python 3.12 as well:

```
pip install --upgrade pad-train
```

The runners default to `fourier`, the mahotas Haralick extractor and `lbp`. The Haralick one is
registered as `haralick` in the released pad-train 2.x and as `haralick_mahotas` in its development
version; the scripts use whichever name the installation has.

## Reproducing the results

Notch, then the leak-free chain on PLUS (the runner draws the twins per fold from the training
subjects, cleans the notched set per fold and evaluates each fold with the harness):

```
python tools/apply_removal.py --in <root>/AE_Res-diff/PLUS_matched/spoof/samples --out <root>/AE_Res-notch/PLUS_matched/spoof/samples --op peaks:t=1.0,size=7,rmin=0.1
python tools/run_pad_train_leakfree.py --data-root <root> --dataset PLUS --notched AE_Res-notch --match "strength=1.0,mode=1,energy=1,sectors=8,rmin=0.05" --out-prefix AE_Res-leakfree --out results/results_pad_train_v210_leakfree_PLUS.csv
```

Noise-level matching on IDIAP and SCUT, and the fixed-sigma sweep on SCUT:

```
python tools/run_pad_train_leakfree.py --data-root <root> --dataset IDIAP --notched AE_Res-diff --op-name noisematch --match "strength=1.0,mode=1,stat=1" --out-prefix AE_Res-nmties --out results/results_pad_train_v210_leakfree_IDIAP.csv
python tools/run_pad_train_leakfree.py --data-root <root> --dataset SCUT --notched AE_Res-diff --op-name noisematch --match "strength=1.0,mode=1,stat=1" --out-prefix AE_Res-nmties --out results/results_pad_train_v210_leakfree_SCUT.csv
python tools/apply_removal.py --in <root>/AE_Res-diff/SCUT/spoof/samples --out <root>/AE_Res-noise0.5/SCUT/spoof/samples --op noise:sigma=0.5
python tools/run_pad_train_cleaned.py --data-root <root> --source AE_Res-noise0.5 --datasets SCUT --out results/results_pad_train_v210_recheck_SCUT.csv
```

Spectrum matching only on IDIAP and SCUT, spectrum filling on SCUT:

```
python tools/run_pad_train_leakfree.py --data-root <root> --dataset IDIAP --notched AE_Res-diff --op-name specmatch --match "strength=1.0,mode=1,energy=1,sectors=8,rmin=0.05" --out-prefix AE_Res-match --out results/results_pad_train_v210_leakfree_IDIAP_match.csv
python tools/run_pad_train_leakfree.py --data-root <root> --dataset SCUT --notched AE_Res-diff --op-name specmatch --match "strength=1.0,mode=1,energy=1,sectors=8,rmin=0.05" --out-prefix AE_Res-match --out results/results_pad_train_v210_leakfree_SCUT_match.csv
python tools/run_pad_train_leakfree.py --data-root <root> --dataset SCUT --notched AE_Res-diff --op-name specfill --match "strength=1.0,mode=1,sectors=8,rmin=0.45" --out-prefix AE_Res-fill --out results/results_pad_train_v210_leakfree_SCUT_fill.csv
```

The two-stage chain, where every fold of the second stage reads the first stage's folder of that fold:

```
python tools/run_pad_train_leakfree.py --data-root <root> --dataset IDIAP --notched AE_Res-nmties --per-fold-input --op-name specmatch --match "strength=1.0,mode=1,energy=1,sectors=8,rmin=0.05" --out-prefix AE_Res-nm-match --out results/results_pad_train_v210_leakfree_IDIAP_noise_match.csv
python tools/run_pad_train_leakfree.py --data-root <root> --dataset SCUT --notched AE_Res-nmties --per-fold-input --op-name specmatch --match "strength=1.0,mode=1,energy=1,sectors=8,rmin=0.05" --out-prefix AE_Res-nm-match --out results/results_pad_train_v210_leakfree_SCUT_noise_match.csv
```

Each leak-free run cleans the five folds one after the other; the runner extracts the features of
the real images once and reuses them for every fold, a SCUT run takes about 70 minutes on six
cores. `tools/run_all_experiments.ps1` runs the whole batch of 6 November (quality metrics, the
detector probe, the three SCUT variants, the four GAN sets, the PLUS ablation, the dither probe)
in order with checkpoints: it reads the data root from `PAD_DATA_ROOT`, expects `python` to be
the Python 3.12 with pad-train, and writes tables and logs below `results/`.

## Retraining the generator

`retrain/cyclegan_fsc/setup_cyclegan.ps1` clones the official CycleGAN code at the tested commit,
applies the patch (two new network names, `--netG resnet_9blocks_fsc` and `--netD basic_fsc`: a
hold kernel after every transposed convolution and before every stride-2 convolution; and the
options of the spectral profile loss in the CycleGAN model), copies `spectral_loss.py` and fetches
the fixed-smooth-convolution layer from its original repository, which has no licence file and is
therefore not redistributed here. Then, from `retrain/`:

```
python prepare_cyclegan_data.py --data-root <root> --dataset PLUS --out datasets/plus_fv --limit-test 2048
cd pytorch-CycleGAN-and-pix2pix
python train.py --dataroot ../datasets/plus_fv --name plus_fsc --model cycle_gan --netG resnet_9blocks_fsc --netD basic_fsc --input_nc 1 --output_nc 1 --preprocess crop --crop_size 192 --no_flip --batch_size 2 --n_epochs 30 --n_epochs_decay 30 --save_epoch_freq 5
python test.py --dataroot ../datasets/plus_fv --name plus_fsc --model test --model_suffix _A --netG resnet_9blocks_fsc --input_nc 1 --output_nc 1 --preprocess none --no_dropout --num_test 2048 --no_flip
python ../export_synthetic.py --results results/plus_fsc/test_latest/images --data-root <root> --name CycleGAN-fsc --dataset PLUS
```

The stock run is the same with `--netG resnet_9blocks --netD basic`. The exported folder is
evaluated like a cleaned set with `tools/run_pad_train_cleaned.py --source CycleGAN-fsc`.
`FSC_ORDER=1` selects the 3x3 triangle kernel instead of the 2x2 zero-order hold. Image sides must
be multiples of 4.

To train on from the epoch-60 weights (the official code does not save the optimiser state, so the
linear schedule restarts at its value for epoch 61, 1.57e-4, and reaches 0 at epoch 100; the result
is "30 + 30, then 40 more epochs with the learning rate restarted", not 50 + 50), then translate
with the epoch-100 generator into a separate results folder:

```
python train.py --dataroot ../datasets/plus_fv --name plus_fsc --model cycle_gan --netG resnet_9blocks_fsc --netD basic_fsc --input_nc 1 --output_nc 1 --preprocess crop --crop_size 192 --no_flip --batch_size 2 --n_epochs 50 --n_epochs_decay 50 --save_epoch_freq 5 --continue_train --epoch latest --epoch_count 61
python test.py --dataroot ../datasets/plus_fv --name plus_fsc --model test --model_suffix _A --epoch 100 --netG resnet_9blocks_fsc --input_nc 1 --output_nc 1 --preprocess none --no_dropout --num_test 2048 --no_flip --results_dir ./results_100
python ../export_synthetic.py --results results_100/plus_fsc/test_100/images --data-root <root> --name CycleGAN-fsc-100 --dataset PLUS
```

The spectral profile loss is switched on with `--lambda_spec 1` (`--spec_rings 32`, `--spec_sectors 8`,
`--spec_rmin 0.05` and `--spec_ema 0.99` are the defaults); the training log then shows `spec_A` and
`spec_B`, the weighted loss, and `db_A` and `db_B`, the signed deficit of the generated batch against
the running real profile in dB. Training on full-width images (`--preprocess none`), from scratch,
with the loss and as a control without it, then export and evaluation as above:

```
python train.py --dataroot ../datasets/plus_fv --name plus_fsc_spec1_scratch --model cycle_gan --netG resnet_9blocks_fsc --netD basic_fsc --input_nc 1 --output_nc 1 --preprocess none --no_flip --batch_size 8 --num_threads 8 --n_epochs 30 --n_epochs_decay 30 --save_epoch_freq 5 --lambda_spec 1
python train.py --dataroot ../datasets/plus_fv --name plus_fsc_scratch --model cycle_gan --netG resnet_9blocks_fsc --netD basic_fsc --input_nc 1 --output_nc 1 --preprocess none --no_flip --batch_size 8 --num_threads 8 --n_epochs 30 --n_epochs_decay 30 --save_epoch_freq 5
python test.py --dataroot ../datasets/plus_fv --name plus_fsc_spec1_scratch --model test --model_suffix _A --netG resnet_9blocks_fsc --input_nc 1 --output_nc 1 --preprocess none --no_dropout --num_test 2048 --no_flip
python ../export_synthetic.py --results results/plus_fsc_spec1_scratch/test_latest/images --data-root <root> --name CycleGAN-fsc-spec1-scratch --dataset PLUS
python ../../tools/run_pad_train_cleaned.py --data-root <root> --source CycleGAN-fsc-spec1-scratch --datasets PLUS --out ../../results/results_pad_train_v210_PLUS_cyclegan_spec1_scratch.csv
```

The control is tested and exported the same way under the name `CycleGAN-fsc-scratch`. Batch 8 at
full width needs a large GPU; a 12 GB card runs batch 1. On Windows `--preprocess none`
needs `--num_threads 0`. The crop-trained run is the first training command of this section with
`--lambda_spec 1` added, the fine-tuned run continues it with `--preprocess none --batch_size 1
--lr 0.0001 --n_epochs 5 --n_epochs_decay 5 --continue_train`.

The post hoc chain on the control set, leak-free, from the repository root:

```
python tools/apply_removal.py --in <root>/CycleGAN-fsc-scratch/PLUS_matched/spoof/samples --out <root>/CycleGAN-fsc-scratch-notch/PLUS_matched/spoof/samples --op peaks:t=1.0,size=7,rmin=0.1
python tools/run_pad_train_leakfree.py --data-root <root> --dataset PLUS --notched CycleGAN-fsc-scratch-notch --out-prefix CycleGAN-fsc-scratch-leakfree-v210 --out results/results_pad_train_v210_leakfree_PLUS_cyclegan_fsc_scratch.csv
```

### Multi-extractor feature-loss retraining (no post-processing)

On the `cyclegan-feature-losses` branch, `retrain/run_feature_loss_experiments.ps1` trains the
full-width fixed-layer CycleGAN with a learnable stochastic noise head (`--netG resnet_9blocks_fsc_noise`)
jointly against the spectral profile loss and all three differentiable PAD extractors
(`--lambda_spec 0.5 --lambda_fourier 1.0 --lambda_lbp 2.5 --lambda_haralick 0.5 --lbp_tau 0.35 --feat_match moments --feat_direction AtoB`)
using lossless reflection padding (`--preprocess pad4`, avoiding bicubic smoothing on `665 x 250`
IDIAP images, cropped back to native size on export via `--ref-dir`), straight-through exact
`uint8` forward / smooth backward LBP & Haralick histograms, `bfloat16` mixed precision
(`--amp`, with feature losses kept in `float32`), multi-threaded in-RAM dataset preloading
(`--preload_ram`), and 32-thread export/evaluation (`--workers 32`) under `pad-train 2.1.0`.
Every executed PowerShell command is appended verbatim to `retrain/executed_commands.txt` and
per-step logs are written to `results/logs/`:

```powershell
powershell -ExecutionPolicy Bypass -File retrain\run_feature_loss_experiments.ps1
```

Single-dataset run example (IDIAP):

```powershell
cd retrain\pytorch-CycleGAN-and-pix2pix
..\..\..\..\.venv\Scripts\python.exe train.py --dataroot ../datasets/idiap_fv --name idiap_fsc_feat3 --model cycle_gan --netG resnet_9blocks_fsc_noise --netD basic_fsc --input_nc 1 --output_nc 1 --preprocess pad4 --no_flip --preload_ram --batch_size 4 --num_threads 0 --amp --no_html --n_epochs 30 --n_epochs_decay 30 --save_epoch_freq 5 --lambda_spec 0.5 --lambda_fourier 1.0 --lambda_lbp 2.5 --lambda_haralick 0.5 --lbp_tau 0.35 --feat_match moments --feat_direction AtoB
..\..\..\..\.venv\Scripts\python.exe test.py --dataroot ../datasets/idiap_fv/testA --name idiap_fsc_feat3 --model test --model_suffix _A --netG resnet_9blocks_fsc_noise --input_nc 1 --output_nc 1 --preprocess pad4 --no_dropout --num_test 2048 --no_flip
..\..\..\..\.venv\Scripts\python.exe ../export_synthetic.py --results results/idiap_fsc_feat3/test_latest/images --data-root ../../../data --name CycleGAN-fsc-feat3-IDIAP --dataset IDIAP --ref-dir ../datasets/idiap_fv/testA --workers 32
..\..\..\..\.venv\Scripts\python.exe ../../tools/run_pad_train_cleaned.py --data-root ../../../data --source CycleGAN-fsc-feat3-IDIAP --datasets IDIAP --workers 32 --out ../../results/results_pad_train_v210_IDIAP_cyclegan_feat3.csv
```

Note that `idiap_fv` images (`665 x 250`) are reflection-padded to `668 x 252` during training/testing
and cropped back to `665 x 250` on export (for `PLUS` `736 x 192` and `SCUT` `288 x 640`, `--preprocess pad4`
is a no-op). An earlier deterministic run on IDIAP (`resnet_9blocks_fsc`, `tau=0.03` with
`use_ste=True` and queue-diluted gradients) stalled at 99.6 / 100.0 / 96.7 % APCER, and an initial
`resnet_9blocks_fsc_noise` run with `--preprocess none` (bicubic `665x250 -> 664x248` smoothing)
reached 2.1 % Fourier APCER but left Haralick / LBP at 71.3 / 90.4 % due to the smoothed target.

`pad-train 2.1.0` results for the joint three-extractor retraining (APCER / BPCER in percent,
no post-processing):

| dataset | source | epochs | Fourier | LBP | Haralick | result CSV |
|---|---|---|---|---|---|---|
| IDIAP | `CycleGAN-fsc-feat3-IDIAP` | 60 | 0.0 / 0.4 | 56.7 / 0.4 | 4.2 / 0.4 | `results/results_pad_train_v210_IDIAP_cyclegan_feat3.csv` |
| PLUS | `CycleGAN-fsc-feat3-PLUS` | 60 | 21.2 / 7.0 | 0.0 / 0.0 | 0.0 / 0.0 | `results/results_pad_train_v210_PLUS_cyclegan_feat3.csv` |
| SCUT | `CycleGAN-fsc-feat3-SCUT` | 30 | 12.6 / 0.2 | 72.8 / 0.6 | 0.7 / 0.0 | `results/results_pad_train_v210_SCUT_cyclegan_feat3.csv` |

With zero post-processing, PLUS closes LBP and Haralick (0.0 / 0.0 %) and cuts Fourier APCER to
21.2 % (below both the `SpectralProfileLoss`-only run at 24.7 % and the post-processed course
CycleGAN at 52.4 %), while IDIAP closes Fourier (0.0 %) and brings Haralick to 4.2 % (LBP 56.7 %).
On SCUT, where no post-processing operator moved Haralick below 24.5 % or LBP below 99.7 %, the
joint feature-loss generator matches post-hoc Fourier (12.6 %), crushes Haralick to 0.7 %, and
breaks the LBP wall down to 72.8 %. Like the course GAN and diffusion baselines, CycleGAN was
trained once on all subjects (`retrain/prepare_cyclegan_data.py --exclude-subjects` is available
for per-fold leak-free verification).

## References

- Vorderleitner, Uhl: synthetic finger-vein PAI data and the SAC 2025 PAD study.
- Osakabe, Tanaka, Kinoshita, Kiya: CycleGAN without checkerboard artifacts (IWAIT 2021), based
  on Kinoshita and Kiya, fixed smooth convolutional layer (ICASSP 2020).
- Wesselkamp et al.: frequency-domain attacks on GAN fingerprints (2022).
- Durall, Keuper, Keuper: Watch your Up-Convolution: CNN Based Generative Deep Neural Networks are
  Failing to Reproduce Spectral Distributions (CVPR 2020), the spectral regularisation behind the
  spectral profile loss.
