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

REAL, FAKE = 0, 1  # class labels, the same in every module of the project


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
    # float64: the differences can be as small as 1/255, float32 would lose precision in the MSE
    x, y = _as_batch(x).double(), _as_batch(y).double()
    if x.shape != y.shape:
        raise ValueError(f"shape mismatch: {tuple(x.shape)} vs {tuple(y.shape)}")
    # mean squared error of each image: flatten(1) keeps the batch axis, mean over all pixels and channels
    mse = ((x - y) ** 2).flatten(1).mean(dim=1)
    # PSNR = 10 log10(MAX^2 / MSE)
    return 10.0 * torch.log10(data_range ** 2 / mse)  # mse = 0 -> +inf


# ---------------------------------------------------------------------------
# WPSNR (CSF-weighted PSNR)
# Adapted from watermark-watchdogs/src/wpsnr.py (DDMS labs), itself a translation
# of WPSNR.m. Two changes: colour images are evaluated on the luminance, and the
# convolution with the CSF filter is done with FFTs (same result, much faster on
# large images).
# ---------------------------------------------------------------------------
def _csffun(u, v):
    """Contrast Sensitivity Function at the spatial frequencies (u, v).

    The CSF says how visible a pattern is to the human eye, as a function of its
    frequency. It is the product of two terms:
    - Sw: radial term (band-pass): the eye is most sensitive to middle frequencies;
    - Ow: oblique term: at high frequencies the eye sees horizontal and vertical
      patterns better than diagonal ones.
    The constants are the ones of the original WPSNR.m.
    """
    f = np.sqrt(u ** 2 + v ** 2)            # radial frequency
    w = 2 * np.pi * f / 60                  # normalised angular frequency (scale factor 60 as in WPSNR.m)
    sigma = 2
    # radial term: difference of two Gaussians in w
    Sw = 1.5 * np.exp(-sigma ** 2 * w ** 2 / 2) - np.exp(-2 * sigma ** 2 * w ** 2 / 2)
    sita = np.arctan2(v, u)                 # orientation of the pattern
    bita = 8                                # steepness of the transition to the oblique effect
    f0 = 11.13                              # frequency where the oblique effect starts
    w0 = 2 * np.pi * f0 / 60
    exp_term = np.exp(bita * (w - w0))
    # oblique term: 1 at low frequencies; at high frequencies it goes to cos(2*theta)^4,
    # which is 1 for horizontal/vertical patterns and 0 for diagonal ones
    Ow = (1 + exp_term * (np.cos(2 * sita)) ** 4) / (1 + exp_term)
    return Sw * Ow


@lru_cache(maxsize=1)
def _csf_filter():
    """41x41 spatial filter of the CSF (frequency sampling, as MATLAB fsamp2)."""
    # 41x41 grid of frequencies from -20 to 20, with the zero frequency at the centre
    freq = np.arange(-20, 21, 1)
    u, v = np.meshgrid(freq, freq, indexing="xy")
    Fmat = _csffun(u, v)  # desired frequency response
    # inverse FFT of the frequency response -> spatial filter; the shifts move the
    # zero frequency (and then the filter origin) between the centre and the corner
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
        return float("inf")  # no difference: infinite quality, and avoids log10(0)
    k = _csf_filter()
    pad = k.shape[0] // 2
    # circular padding + 'valid' FFT convolution == convolve2d(mode='same', boundary='wrap')
    e = np.pad(a - b, pad, mode="wrap")
    # the error image filtered by the CSF: the errors the eye cannot see are attenuated
    weighted = fftconvolve(e, k, mode="valid")
    wmse = np.mean(weighted ** 2)  # weighted MSE
    # same formula as the PSNR with MAX = 1: 20 log10(1 / sqrt(WMSE)) = 10 log10(1 / WMSE)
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
    # one WPSNR per pair of images (the filter works on 2D numpy arrays)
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
    fooled = adv < threshold  # after the attack the detector says REAL
    if clean_scores is not None:
        clean = torch.as_tensor(clean_scores, dtype=torch.float64).flatten()
        detected = clean >= threshold  # before the attack the detector said FAKE (correct)
        if detected.sum() == 0:
            return float("nan")  # no image to count: the ASR is undefined
        # mean of a boolean tensor = fraction of True values
        return fooled[detected].double().mean().item()
    # no clean scores: every attacked image counts
    return fooled.double().mean().item() if len(adv) else float("nan")


# ---------------------------------------------------------------------------
# AUC and ROC
# ---------------------------------------------------------------------------
def auc(real_scores, fake_scores):
    """ROC AUC of the detector on REAL images vs (possibly attacked) FAKE images.

    1.0 = real and fake perfectly separated, 0.5 = chance,
    < 0.5 = fakes look "more real" than the real images (the attack overshoots).
    """
    # accept tensors, lists or numpy arrays; work in float64 numpy for sklearn
    real = np.asarray(torch.as_tensor(real_scores).flatten().cpu(), dtype=np.float64)
    fake = np.asarray(torch.as_tensor(fake_scores).flatten().cpu(), dtype=np.float64)
    # one label per score: first all the real images (0), then all the fakes (1)
    labels = np.concatenate([np.full(len(real), REAL), np.full(len(fake), FAKE)])
    return float(roc_auc_score(labels, np.concatenate([real, fake])))


def roc(real_scores, fake_scores):
    """ROC curve (fpr, tpr, thresholds) for plotting, FAKE = positive class."""
    real = np.asarray(torch.as_tensor(real_scores).flatten().cpu(), dtype=np.float64)
    fake = np.asarray(torch.as_tensor(fake_scores).flatten().cpu(), dtype=np.float64)
    labels = np.concatenate([np.full(len(real), REAL), np.full(len(fake), FAKE)])
    # drop_intermediate=False keeps every point of the curve (smoother plots)
    return roc_curve(labels, np.concatenate([real, fake]), drop_intermediate=False)


def threshold_for_fpr(real_scores, fpr_target):
    """Smallest threshold whose empirical false-positive rate on REAL images is <= fpr_target.

    Adapted from tau_for_fpr() in watermark-watchdogs/src/ROC.py: an alternative to the
    fixed 0.5 threshold, e.g. threshold_for_fpr(real_scores, 0.05) for FPR <= 5%.
    """
    real = np.asarray(torch.as_tensor(real_scores).flatten().cpu(), dtype=np.float64)
    # the (1 - fpr) quantile of the real scores: only a fraction fpr of the real images lies above it
    return float(np.quantile(real, 1.0 - fpr_target))
