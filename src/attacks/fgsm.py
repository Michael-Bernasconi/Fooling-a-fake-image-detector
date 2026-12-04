"""FGSM: Fast Gradient Sign Method (Goodfellow, Shlens, Szegedy, ICLR 2015).

One step of size eps in the direction of the sign of the gradient:

    x_adv = clip_[0,1]( x - eps * sign( grad_x L(f(x), y_target) ) )

L is the binary cross-entropy between the detector output and the TARGET label.
We want a FAKE image to be classified as REAL, so the target is REAL and we move
x so that the loss towards REAL DECREASES (hence the minus sign: targeted attack).

Conventions (same as src/common/metrics.py):
- images: float tensors in [0, 1], shape (N, 3, H, W);
- the model takes images in [0, 1] (any normalisation is done inside the model)
  and returns one logit per image, shape (N,) or (N, 1): logit > 0 means FAKE;
- labels: REAL = 0, FAKE = 1.
"""
import torch
import torch.nn.functional as F

REAL, FAKE = 0, 1


def target_loss(model, x, target):
    """Binary cross-entropy between the model output on x and the target label (one value per image)."""
    logits = model(x).reshape(-1)
    y = torch.full_like(logits, float(target))
    return F.binary_cross_entropy_with_logits(logits, y, reduction="none")


def input_gradient(model, x, target):
    """Gradient of the target loss with respect to the INPUT image (not the weights)."""
    x = x.detach().clone().requires_grad_(True)
    loss = target_loss(model, x, target).sum()  # sum: each image gets the gradient of its own loss
    (grad,) = torch.autograd.grad(loss, x)
    return grad


def fgsm(model, x, eps, target=REAL):
    """FGSM attack.

    Args:
        model: detector, see the conventions above. It is used in eval mode.
        x: images to attack, (N, 3, H, W) in [0, 1].
        eps: L-infinity budget in [0, 1] units (e.g. 4/255): no pixel changes by more than eps.
        target: label the attacker wants the detector to output (default REAL).
    Returns:
        attacked images, same shape as x, in [0, 1], with |x_adv - x| <= eps.
    """
    was_training = model.training
    model.eval()
    grad = input_gradient(model, x, target)
    # step AGAINST the gradient: the loss towards the target label decreases
    x_adv = (x.detach() - eps * grad.sign()).clamp(0, 1)
    model.train(was_training)
    return x_adv.detach()
