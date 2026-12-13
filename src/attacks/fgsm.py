"""FGSM: Fast Gradient Sign Method (Goodfellow, Shlens, Szegedy, ICLR 2015).

One step of size eps in the direction of the sign of the gradient:

    x_adv = clip_[0,1]( x - eps * sign( grad_x L(f(x), y_target) ) )

L is the binary cross-entropy between the detector output and the TARGET label.
The goal is that a FAKE image is classified as REAL, so the target is REAL and x
moves so that the loss towards REAL DECREASES (hence the minus sign: targeted attack).

Conventions (same as src/common/metrics.py):
- images: float tensors in [0, 1], shape (N, 3, H, W);
- the model takes images in [0, 1] (any normalisation is done inside the model)
  and returns one logit per image, shape (N,) or (N, 1): logit > 0 means FAKE;
- labels: REAL = 0, FAKE = 1.

Every attack checks its own output with check_constraints(): after every step the
image must stay inside the eps-ball around x and inside [0, 1]. A violation raises
an error instead of silently producing a wrong result.
"""
import torch
import torch.nn.functional as F

REAL, FAKE = 0, 1  # class labels (same as src/common/metrics.py)


def check_constraints(x_adv, x, eps, tol=1e-6):
    """Raise ValueError unless |x_adv - x|_inf <= eps and x_adv is in [0, 1].

    tol absorbs float32 rounding (e.g. (x - eps) - x can be eps + 1e-8).
    Explicit raise instead of `assert`, so the check is not removed by `python -O`.
    Returns the largest perturbation found (a float), for logging.
    """
    x_adv, x = x_adv.detach(), x.detach()
    # L-infinity norm of the perturbation = largest change of a single pixel value
    linf = (x_adv - x).abs().max().item() if x_adv.numel() else 0.0
    lo, hi = x_adv.min().item(), x_adv.max().item()  # range of the attacked pixel values
    if linf > eps + tol:
        raise ValueError(f"eps-ball violated: |x_adv - x|_inf = {linf:.8f} > eps = {eps:.8f}")
    if lo < -tol or hi > 1 + tol:
        raise ValueError(f"[0, 1] violated: x_adv in [{lo:.8f}, {hi:.8f}]")
    return linf


def target_loss(model, x, target):
    """Binary cross-entropy between the model output on x and the target label (one value per image)."""
    logits = model(x).reshape(-1)  # (N,) whatever the model returns, (N,) or (N, 1)
    y = torch.full_like(logits, float(target))  # the same target label for every image
    # reduction="none": one loss per image (PGD needs it to keep the best iterate of each image)
    return F.binary_cross_entropy_with_logits(logits, y, reduction="none")


def input_gradient(model, x, target):
    """Gradient of the target loss with respect to the INPUT image (not the weights)."""
    # a fresh leaf tensor that tracks gradients; detach() cuts any previous graph
    x = x.detach().clone().requires_grad_(True)
    loss = target_loss(model, x, target).sum()  # sum: each image gets the gradient of its own loss
    # gradient only with respect to x: the weights are not touched (no .grad is stored on them)
    (grad,) = torch.autograd.grad(loss, x)
    return grad


def fgsm(model, x, eps, target=REAL, check=True):
    """FGSM attack.

    Args:
        model: detector, see the conventions above. It is used in eval mode.
        x: images to attack, (N, 3, H, W) in [0, 1].
        eps: L-infinity budget in [0, 1] units (e.g. 4/255): no pixel changes by more than eps.
        target: label the attacker wants the detector to output (default REAL).
        check: verify the eps-ball and [0, 1] constraints after the step (check_constraints).
    Returns:
        attacked images, same shape as x, in [0, 1], with |x_adv - x| <= eps.
    """
    # eval mode: BatchNorm uses its stored statistics and Dropout is off, so the attack
    # sees the same model that is evaluated; the previous mode is restored at the end
    was_training = model.training
    model.eval()
    grad = input_gradient(model, x, target)
    # step AGAINST the gradient: the loss towards the target label decreases
    # sign(): every pixel moves by exactly eps (the largest step allowed by the L-infinity
    # budget); clamp keeps the result a valid image
    x_adv = (x.detach() - eps * grad.sign()).clamp(0, 1)
    if check:
        check_constraints(x_adv, x, eps)
    model.train(was_training)
    return x_adv.detach()
