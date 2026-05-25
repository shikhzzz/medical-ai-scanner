# Medical AI Adversarial Attack Demo 🏥

A demonstration of FGSM (Fast Gradient Sign Method) adversarial attacks 
on medical image classifiers — showing how imperceptible pixel changes 
can completely flip an AI model's diagnosis.

---

## What this demonstrates

AI models used in medical diagnosis are vulnerable to adversarial attacks.
A chest X-ray that looks completely normal to a human can be manipulated 
at the pixel level to make an AI model give the wrong diagnosis — with 
high confidence.

This is not theoretical. This is a working implementation.

---

## How the attack works

**FGSM (Fast Gradient Sign Method)** — the original adversarial attack 
from Goodfellow et al. (2014):

1. Feed image to model → get prediction
2. Calculate how wrong the model could be (loss)
3. Backpropagate → model reveals which pixel direction maximises its error
4. Nudge every pixel by epsilon (0.02) in that direction
5. Result: visually identical image, completely different diagnosis

The model essentially tells you how to fool it.

---

## Results

| | Original | After Attack |
|---|---|---|
| Image | Chest X-ray | Same chest X-ray (imperceptible changes) |
| Diagnosis | fountain | toilet tissue |
| Confidence | 33.0% | 15.6% |

Both images look identical to the human eye.

![Attack Result](attack_result.png)

---

## Why this matters in healthcare

Medical AI systems are increasingly used for:
- Cancer detection in scans
- Pneumonia diagnosis from X-rays  
- Diabetic retinopathy screening

If deployed without adversarial robustness testing, these systems 
are vulnerable to manipulation. A malicious actor could alter a scan 
to cause a missed diagnosis or false positive.

This project demonstrates the attack mechanism and the need for 
adversarial robustness evaluation before clinical deployment.

---

## Tech stack
- Python
- PyTorch + torchvision (ResNet18)
- NumPy
- Pillow
- Matplotlib

---

## References
- Goodfellow et al. (2014) — Explaining and Harnessing Adversarial Examples
- OWASP Machine Learning Security Top 10 — ML05: Model Inversion Attack
