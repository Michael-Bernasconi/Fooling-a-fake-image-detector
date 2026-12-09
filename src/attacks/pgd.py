"""PGD: Projected Gradient Descent (Madry et al., ICLR 2018).

FGSM repeated many times with a small step alpha, starting from a random point
inside the eps-ball. After every step the image is PROJECTED back:
  1. into the L-infinity ball of radius eps around the original image x
     (no pixel may differ from x by more than eps);
  2. into the valid pixel range [0, 1].

    x_0     = x + uniform(-eps, eps)                               (random start)
    x_{t+1} = Proj( x_t - alpha * sign( grad_x L(f(x_t), y_target) ) )

Same conventions as fgsm.py (images in [0, 1], one logit per image, REAL = 0, FAKE = 1).
After the random start and after every step, check_constraints() verifies that the
iterate is inside the eps-ball and inside [0, 1].
"""
import torch

from .fgsm import REAL, check_constraints, input_gradient, target_loss


def project(x_adv, x, eps):
    """Projection onto {z : |z - x|_inf <= eps} intersected with [0, 1]^n."""
    x_adv = torch.max(torch.min(x_adv, x + eps), x - eps)  # inside the eps-ball around x
    return x_adv.clamp(0, 1)                                # valid pixel values


def pgd(model, x, eps, steps=10, alpha=None, target=REAL, random_start=True, seed=None,
        keep_best=True, check=True):
    """PGD attack (L-infinity, targeted).

    Args:
        model: detector, see fgsm.py. It is used in eval mode.
        x: images to attack, (N, 3, H, W) in [0, 1].
        eps: L-infinity budget in [0, 1] units (e.g. 4/255).
        steps: number of iterations.
        alpha: step size; default 2.5 * eps / steps (Madry et al.), so that the
            iterates can travel from one side of the ball to the other.
        target: label the attacker wants the detector to output (default REAL).
        random_start: start from a random point of the ball (as in Madry et al.).
        seed: seed of the random start, for reproducible results.
        keep_best: if True, return for every image the iterate with the LOWEST loss
            towards the target (not necessarily the last one); if False, return the
            last iterate, as torchattacks does (used to compare the two implementations).
        check: verify the eps-ball and [0, 1] constraints after the random start and
            after every step (check_constraints).
    Returns:
        attacked images, same shape as x, in [0, 1], with |x_adv - x| <= eps.
    """
    if alpha is None:
        alpha = 2.5 * eps / steps
    # eval mode during the attack (see fgsm.py); the previous mode is restored at the end
    was_training = model.training
    model.eval()
    x = x.detach()  # the original image: the centre of the eps-ball, never modified

    if random_start:
        # own generator: the random start does not depend on (or change) the global RNG
        g = torch.Generator(device=x.device)
        if seed is not None:
            g.manual_seed(seed)
        # uniform noise in [-eps, eps]: rand() is in [0, 1), so rand*2 - 1 is in [-1, 1)
        noise = (torch.rand(x.shape, generator=g, device=x.device) * 2 - 1) * eps
        x_adv = project(x + noise, x, eps)
    else:
        x_adv = x.clone()
    if check:
        check_constraints(x_adv, x, eps)

    # keep, for every image, the best iterate seen so far
    if keep_best:
        with torch.no_grad():
            best_loss = target_loss(model, x_adv, target)
        best_adv = x_adv.clone()

    for _ in range(steps):
        # one FGSM step of size alpha (against the gradient), then back into the allowed set
        grad = input_gradient(model, x_adv, target)
        x_adv = project(x_adv - alpha * grad.sign(), x, eps)
        if check:
            check_constraints(x_adv, x, eps)
        if not keep_best:
            continue
        with torch.no_grad():
            # the loss of the new iterate; the gradient is not needed here
            loss = target_loss(model, x_adv, target)
            improved = loss < best_loss  # (N,) boolean: which images got closer to the target
            best_loss = torch.where(improved, loss, best_loss)
            best_adv[improved] = x_adv[improved]  # update only those images

    model.train(was_training)
    return (best_adv if keep_best else x_adv).detach()
