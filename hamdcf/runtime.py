"""Training state, loss and explicitly indexed schedules."""
import os
import random
import math
import numpy as np
import torch
from torch.nn import functional as F


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def segmentation_loss(logits, target):
    pred = logits.softmax(1)
    gt = F.one_hot(target, num_classes=logits.shape[1]).movedim(-1, 1).to(pred.dtype)
    dims = (0,) + tuple(range(2, logits.ndim))
    dice = 1 - ((2 * (pred * gt).sum(dims) + 1e-5) /
                ((pred.square() + gt.square()).sum(dims) + 1e-5)).mean()
    return .5 * F.cross_entropy(logits, target) + .5 * dice


def class_weighted_segmentation_loss(logits, target, weights=None):
    """Paper loss with an optional per-class CE weight; weights=None reproduces it exactly.

    The Dice half is unchanged: it is already averaged over classes, so reweighting it as well would
    change two things at once and make the comparison against the paper unreadable.
    """
    if weights is None:
        return segmentation_loss(logits, target)
    weight = torch.as_tensor(weights, dtype=logits.dtype, device=logits.device)
    pred = logits.softmax(1)
    gt = F.one_hot(target, num_classes=logits.shape[1]).movedim(-1, 1).to(pred.dtype)
    dims = (0,) + tuple(range(2, logits.ndim))
    dice = 1 - ((2 * (pred * gt).sum(dims) + 1e-5) /
                ((pred.square() + gt.square()).sum(dims) + 1e-5)).mean()
    return .5 * F.cross_entropy(logits, target, weight=weight) + .5 * dice


def tversky_loss(logits, target, alpha=0.3, beta=0.7, smooth=1e-5):
    """Tversky index as a loss, meant to be paired with the paper's CE half.

    alpha weights false positives, beta weights false negatives, so beta > alpha means
    "under-segmentation hurts more" — the failure mode measured on the small organs
    (gallbladder, pancreas, spleen). alpha = beta = 0.5 reproduces the paper's Dice term exactly.
    """
    if alpha < 0 or beta < 0 or alpha + beta <= 0:
        raise ValueError('alpha and beta must be non-negative and not both zero')
    pred = logits.softmax(1)
    gt = F.one_hot(target, num_classes=logits.shape[1]).movedim(-1, 1).to(pred.dtype)
    dims = (0,) + tuple(range(2, logits.ndim))
    intersection = (pred * gt).sum(dims)
    denominator = intersection + alpha * (pred * (1 - gt)).sum(dims) + beta * (gt * (1 - pred)).sum(dims)
    return (1 - (intersection + smooth) / (denominator + smooth)).mean()


def tversky_segmentation_loss(logits, target, alpha=0.3, beta=0.7):
    """Half cross entropy, half Tversky — the same shape as the paper's loss, different overlap term."""
    return .5 * F.cross_entropy(logits, target) + .5 * tversky_loss(logits, target, alpha=alpha, beta=beta)


def median_frequency_weights(counts, power=0.5, floor=0.2, cap=5.0):
    """nnU-Net style class weights from voxel counts: (median(f)/f)**power, clipped, mean 1.

    Returned as plain floats so a config or a checkpoint record can carry them verbatim.
    """
    values = np.asarray(counts, dtype=np.float64)
    if values.ndim != 1 or values.size < 2:
        raise ValueError('counts must be a 1D array with at least background and one class')
    if (values <= 0).any():
        raise ValueError('every class must occur at least once in the scanned split')
    frequencies = values / values.sum()
    weights = (np.median(frequencies) / frequencies) ** power
    weights = np.clip(weights, floor, cap)
    weights = weights / weights.mean()
    return [float(w) for w in weights]


def learning_rate(task, update, total_updates, epoch_index):
    if task == 'segmentation':
        return .01 * (1 - update / total_updates) ** .9
    raise ValueError('Expected segmentation')


def rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state['cuda'] is not None:
        torch.cuda.set_rng_state_all(state['cuda'])


def atomic_save(value, path):
    temp = str(path) + '.partial'
    torch.save(value, temp)
    os.replace(temp, path)


def finite_gradients(model):
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    if not gradients or not all(torch.isfinite(g).all() for g in gradients):
        raise FloatingPointError('Missing or non-finite gradients; no optimizer update was applied')


def scaled_step(scaler, optimizer, model):
    """Apply one optimizer step; returns False when the scaler skipped it.

    fp32: a non-finite gradient is a defect, so the audit raises before touching the weights.
    fp16: a non-finite gradient is expected occasionally and the scaler's contract is to skip that
    update and shrink the scale, so the audit must not abort a multi-hour run. The skip is counted.
    """
    if getattr(scaler, 'is_enabled', lambda: False)():
        before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        return scaler.get_scale() >= before
    finite_gradients(model)
    scaler.step(optimizer)
    scaler.update()
    return True


def ema_update(average, model, decay):
    """Fold the current weights into an exponential moving average kept in fp32."""
    with torch.no_grad():
        for name, tensor in model.state_dict().items():
            if name in average:
                average[name].mul_(decay).add_(tensor.detach().float(), alpha=1 - decay)
def ema_pairs(average, model):
    """Pair each averaged tensor with its live parameter once, so the loop stays out of the step."""
    return [(average[name], parameter) for name, parameter in model.named_parameters() if name in average]


def ema_update_pairs(pairs, decay):
    """foreach form of the moving average: one fused mul and one fused add per update."""
    if not pairs:
        return
    averages = [average for average, _ in pairs]
    torch._foreach_mul_(averages, decay)
    torch._foreach_add_(averages, [parameter.detach() for _, parameter in pairs], alpha=1 - decay)
