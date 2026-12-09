"""Transformations applied to the images AFTER the attack (robustness tests).

In this project the attack is FGSM / PGD; these transformations model what can
happen to an attacked image afterwards (saving, sharing, re-encoding). They
usually remove part of the adversarial perturbation, so they work against the
attacker: the question is whether the attack survives them.

All functions take and return float tensors in [0, 1], shape (N, 3, H, W) or (3, H, W),
on the same device as the input.
"""
import io

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import gaussian_blur


def _as_batch(x):
    """(3, H, W) -> ((1, 3, H, W), True); (N, 3, H, W) -> (unchanged, False).

    The flag says whether the input was a single image, so the caller can remove the
    batch dimension again before returning.
    """
    return (x.unsqueeze(0), True) if x.dim() == 3 else (x, False)


def _to_uint8_hwc(img):
    """(3, H, W) float in [0, 1] -> (H, W, 3) uint8 numpy array."""
    # clamp -> scale to [0, 255] -> round to the nearest integer -> uint8 -> channels last (PIL layout)
    return (img.detach().clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy())


def _from_uint8_hwc(arr, device):
    """(H, W, 3) uint8 numpy array -> (3, H, W) float tensor in [0, 1]."""
    # np.array makes a writable copy (torch.from_numpy warns on read-only arrays from PIL)
    return torch.from_numpy(np.array(arr, dtype=np.uint8)).permute(2, 0, 1).float().div(255).to(device)


def quantize(x):
    """Round to 8 bits (1/255 steps), as when an image is saved as PNG.

    An attacked image only exists as a file after this step: any part of the
    perturbation smaller than 1/255 is lost.
    """
    return x.clamp(0, 1).mul(255).round().div(255)


def jpeg(x, quality):
    """JPEG compression in memory with quality factor `quality` (1-100, lower = stronger).

    Adapted from jpeg() in watermark-watchdogs/src/attacks.py (DDMS labs), extended to
    colour images and to batches of tensors. Pillow's default chroma subsampling is used
    (4:2:0, as most encoders and social networks).
    """
    xb, single = _as_batch(x)
    out = []
    for img in xb:  # PIL works on one image at a time
        buffer = io.BytesIO()  # the JPEG file is written in memory, never on disk
        # encode: the image is first rounded to 8 bits, then compressed
        Image.fromarray(_to_uint8_hwc(img)).save(buffer, "JPEG", quality=int(quality))
        buffer.seek(0)  # go back to the start of the "file" before reading it
        # decode: back to a float tensor in [0, 1] on the original device
        out.append(_from_uint8_hwc(np.asarray(Image.open(buffer).convert("RGB")), x.device))
    out = torch.stack(out)
    return out[0] if single else out


def blur(x, sigma):
    """Gaussian blur with standard deviation `sigma` (pixels); kernel size = 2*ceil(3*sigma)+1."""
    # the kernel covers +-3 sigma (99.7% of the Gaussian); it must be odd to have a centre pixel
    k = 2 * int(np.ceil(3 * sigma)) + 1
    return gaussian_blur(x, kernel_size=[k, k], sigma=[sigma, sigma])


def resize(x, scale):
    """Downscale by `scale` (0 < scale <= 1) and scale back to the original size (bilinear, antialiased)."""
    xb, single = _as_batch(x)
    h, w = xb.shape[-2:]
    # 1. downscale: the antialias filter removes the details finer than the new pixel size
    small = F.interpolate(xb, scale_factor=scale, mode="bilinear", antialias=True, align_corners=False)
    # 2. upscale back to (h, w): the lost details do not come back; clamp removes overshoots
    out = F.interpolate(small, size=(h, w), mode="bilinear", antialias=True, align_corners=False).clamp(0, 1)
    return out[0] if single else out


def gaussian_noise(x, std, seed=0):
    """Additive white Gaussian noise with standard deviation `std` (in [0, 1] units, e.g. 2/255)."""
    # The noise is drawn on the CPU with a fixed seed, then moved to the device:
    # the same seed gives the same noise on CPU and GPU (reproducible results).
    g = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn(x.shape, generator=g).to(x.device) * std
    return (x + noise).clamp(0, 1)


# name -> function, to run the robustness tests from a list of (name, parameter)
TRANSFORMS = {"jpeg": jpeg, "blur": blur, "resize": resize, "noise": gaussian_noise}


def apply(x, name, param):
    """apply(x, "jpeg", 75) == jpeg(x, 75)."""
    return TRANSFORMS[name](x, param)
