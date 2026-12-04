"""Evaluation metrics: PSNR, WPSNR, attack success rate (ASR) and AUC.

Conventions used in the whole project:
- images are float tensors in [0, 1], shape (N, 3, H, W) or (3, H, W);
- labels: REAL = 0, FAKE = 1;
- a detector score is the probability that the image is FAKE (sigmoid of the logit),
  and an image is classified as FAKE when score >= threshold (default 0.5).
"""
from functools import lru_cache

import numpy as np
import torch
from scipy.signal import fftconvolve
from sklearn.metrics import roc_auc_score, roc_curve

REAL, FAKE = 0, 1


def _as_batch(x):
    """(3, H, W) -> (1, 3, H, W); (N, 3, H, W) unchanged."""
    return x.unsqueeze(0) if x.dim() == 3 else x


# ---------------------------------------------------------------------------
# PSNR
# ---------------------------------------------------------------------------
def psnr(x, y, data_range=1.0):
    """PSNR in dB between two batches of images, one value per image.

    Args:
        x, y: tensors with the same shape, values in [0, data_range].
    Returns:
        tensor of shape (N,). Identical images give +inf.
    """
    x, y = _as_batch(x).double(), _as_batch(y).double()
    if x.shape != y.shape:
        raise ValueError(f"shape mismatch: {tuple(x.shape)} vs {tuple(y.shape)}")
    mse = ((x - y) ** 2).flatten(1).mean(dim=1)
    return 10.0 * torch.log10(data_range ** 2 / mse)  # mse = 0 -> +inf


# ---------------------------------------------------------------------------
# WPSNR (CSF-weighted PSNR)
# Adapted from watermark-watchdogs/src/wpsnr.py (DDMS labs), itself a translation
# of WPSNR.m. Two changes: colour images are evaluated on the luminance, and the
# convolution with the CSF filter is done with FFTs (same result, much faster on
# large images).
# ---------------------------------------------------------------------------
def _csffun(u, v):
    """Contrast Sensitivity Function at the spatial frequencies (u, v)."""
    f = np.sqrt(u ** 2 + v ** 2)
    w = 2 * np.pi * f / 60
    sigma = 2
    Sw = 1.5 * np.exp(-sigma ** 2 * w ** 2 / 2) - np.exp(-2 * sigma ** 2 * w ** 2 / 2)
    sita = np.arctan2(v, u)
    bita = 8
    f0 = 11.13
    w0 = 2 * np.pi * f0 / 60
    exp_term = np.exp(bita * (w - w0))
    Ow = (1 + exp_term * (np.cos(2 * sita)) ** 4) / (1 + exp_term)
    return Sw * Ow


@lru_cache(maxsize=1)
def _csf_filter():
    """41x41 spatial filter of the CSF (frequency sampling, as MATLAB fsamp2)."""
    freq = np.arange(-20, 21, 1)
    u, v = np.meshgrid(freq, freq, indexing="xy")
    Fmat = _csffun(u, v)
    return np.real(np.fft.ifftshift(np.fft.ifft2(np.fft.ifftshift(Fmat))))


def _luminance(x):
    """(N, 3, H, W) -> (N, H, W) with the ITU-R BT.601 weights; grey images pass through."""
    if x.shape[1] == 1:
        return x[:, 0]
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    return 0.299 * r + 0.587 * g + 0.114 * b


def _wpsnr_2d(a, b):
    """WPSNR of two 2D numpy images in [0, 1]."""
    if np.array_equal(a, b):
        return float("inf")
    k = _csf_filter()
    pad = k.shape[0] // 2
    # circular padding + 'valid' FFT convolution == convolve2d(mode='same', boundary='wrap')
    e = np.pad(a - b, pad, mode="wrap")
    weighted = fftconvolve(e, k, mode="valid")
    wmse = np.mean(weighted ** 2)
    return float("inf") if wmse == 0 else float(20 * np.log10(1.0 / np.sqrt(wmse)))


def wpsnr(x, y):
    """WPSNR in dB between two batches of images, one value per image.

    Colour images are compared on their luminance (the CSF of WPSNR is defined
    for a single channel). Values in [0, 1]; identical images give +inf.
    """
    x, y = _as_batch(x).double(), _as_batch(y).double()
    if x.shape != y.shape:
        raise ValueError(f"shape mismatch: {tuple(x.shape)} vs {tuple(y.shape)}")
    lx, ly = _luminance(x).cpu().numpy(), _luminance(y).cpu().numpy()
    return torch.tensor([_wpsnr_2d(a, b) for a, b in zip(lx, ly)], dtype=torch.float64)


# ---------------------------------------------------------------------------
# Attack success rate
# ---------------------------------------------------------------------------
def attack_success_rate(adv_scores, clean_scores=None, threshold=0.5):
    """Fraction of attacked FAKE images that the detector classifies as REAL.

    Args:
        adv_scores: P(fake) of the attacked fake images, shape (N,).
        clean_scores: optional P(fake) of the same images before the attack. If given,
            only the images the detector got right before the attack (score >= threshold)
            are counted: an image that was already misclassified is not a success of the attack.
        threshold: decision threshold on P(fake).
    Returns:
        float in [0, 1] (nan if no image is counted).
    """
    adv = torch.as_tensor(adv_scores, dtype=torch.float64).flatten()
    fooled = adv < threshold
    if clean_scores is not None:
        clean = torch.as_tensor(clean_scores, dtype=torch.float64).flatten()
        detected = clean >= threshold
        if detected.sum() == 0:
            return float("nan")
        return fooled[detected].double().mean().item()
    return fooled.double().mean().item() if len(adv) else float("nan")


# ---------------------------------------------------------------------------
# AUC and ROC
# ---------------------------------------------------------------------------
def auc(real_scores, fake_scores):
    """ROC AUC of the detector on REAL images vs (possibly attacked) FAKE images.

    1.0 = real and fake perfectly separated, 0.5 = chance,
    < 0.5 = fakes look "more real" than the real images (the attack overshoots).
    """
    real = np.asarray(torch.as_tensor(real_scores).flatten().cpu(), dtype=np.float64)
    fake = np.asarray(torch.as_tensor(fake_scores).flatten().cpu(), dtype=np.float64)
    labels = np.concatenate([np.full(len(real), REAL), np.full(len(fake), FAKE)])
    return float(roc_auc_score(labels, np.concatenate([real, fake])))


def roc(real_scores, fake_scores):
    """ROC curve (fpr, tpr, thresholds) for plotting, FAKE = positive class."""
    real = np.asarray(torch.as_tensor(real_scores).flatten().cpu(), dtype=np.float64)
    fake = np.asarray(torch.as_tensor(fake_scores).flatten().cpu(), dtype=np.float64)
    labels = np.concatenate([np.full(len(real), REAL), np.full(len(fake), FAKE)])
    return roc_curve(labels, np.concatenate([real, fake]), drop_intermediate=False)


def threshold_for_fpr(real_scores, fpr_target):
    """Smallest threshold whose empirical false-positive rate on REAL images is <= fpr_target.

    Adapted from tau_for_fpr() in watermark-watchdogs/src/ROC.py: an alternative to the
    fixed 0.5 threshold, e.g. threshold_for_fpr(real_scores, 0.05) for FPR <= 5%.
    """
    real = np.asarray(torch.as_tensor(real_scores).flatten().cpu(), dtype=np.float64)
    return float(np.quantile(real, 1.0 - fpr_target))
