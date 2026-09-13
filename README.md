# Medical AI Adversarial Attack Demo — FGSM on a Real Chest X-ray Classifier

A demonstration that an imperceptible FGSM perturbation can flip a **real
pretrained chest X-ray diagnostic model's** prediction — shown honestly, with an
epsilon sweep and a simple robustness check.

## What this attacks (and why it's honest)

This attacks **TorchXRayVision's `densenet121-res224-all`**, a DenseNet trained on
large public chest X-ray datasets (NIH, CheXpert, MIMIC) that outputs real
pathology probabilities (Pneumonia, Effusion, Lung Opacity, etc.) via independent
sigmoids.

> **Note on an earlier version:** the first version of this project attacked an
> ImageNet-pretrained classifier, which does not actually diagnose anything — its
> outputs were generic object labels ("fountain", "toilet tissue"). This version
> was rebuilt against a real diagnostic model so that the "flipped diagnosis"
> claim is genuinely true.

## Result

On a sample chest X-ray, the model's baseline diagnosis was **Lung Opacity =
0.899** (a confident positive finding). An iterative FGSM attack targeting that
pathology drove the score to **0.293** — below the 0.5 decision threshold, i.e.
the model now reports the finding as absent — using a perturbation of magnitude ~5
on the model's input scale (roughly 0.24% of the value range).

The original and adversarial X-rays are near-identical to the eye; on close
inspection the perturbation is faint but slightly visible, concentrated along
anatomical edges (where the model's gradient is largest). No radiological
structure is altered.

### Epsilon sweep

| epsilon | Lung Opacity score |
|---------|--------------------|
| 0       | 0.899 |
| 5       | 0.293 |
| 10      | 0.063 |
| 25      | 0.003 |
| 50+     | ~0.000 |

The diagnosis crosses the decision threshold at small epsilon and collapses to
near-zero confidence as attack strength increases.

## How FGSM works here

1. Get the model's probability for the target pathology.
2. Backpropagate that output to the input pixels.
3. Step each pixel by epsilon in the sign direction of the gradient (iterated a
   few steps, PGD-style, for a stronger attack).
4. Result: a visually near-identical X-ray, a changed diagnosis.

The model is fully differentiable and multi-label (independent sigmoid per
pathology), so the attack targets one real pathology output —
`model(x)[:, target_idx]` — rather than a softmax class.

## Robustness check

A simple Gaussian input-smoothing defense partially recovers the score, at some
cost to the clean prediction — included to show the *direction* of robustness
work, not as a solved defense.

## Limitations

- **White-box:** FGSM requires gradient access to the model.
- **One model, one image:** this is a demonstration, not a robustness study. A
  study would report attack success rates over many images and models with
  confidence intervals.
- **FGSM is the simplest attack:** iterative attacks (PGD, C&W) flip at smaller
  epsilon.
- The defense is a weak baseline an adaptive attacker could bypass.
- Imperceptibility here is qualitative; a rigorous version would report an
  L-infinity / L2 norm bound.

## Related work

This replicates the known result (e.g. Finlayson et al., *Science* 2019, that
medical imaging models are vulnerable to adversarial perturbation); the
contribution here is a clean, honest, reproducible demonstration on a real
pretrained diagnostic model with an epsilon sweep.

## Run it

Open `medical_fgsm_attack.ipynb` in Google Colab and run all cells. It installs
TorchXRayVision and downloads the model and a sample X-ray automatically.

## Stack

Python, PyTorch, TorchXRayVision (DenseNet121), NumPy, Matplotlib.
