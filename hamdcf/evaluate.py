"""Same evaluator during validation and standalone saved-model inference."""
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import zoom
import torch
from .data import load_pair
from .metrics import (segmentation_metrics, summarize_segmentation,
                      slice_dice_rows, summarize_slice_dice, case_spacings)


def dihedral_predict(model, tensor):
    """Average the softmax over the eight dihedral views of one 224x224 slice.

    Each view is mapped back through its own inverse before averaging, so a model that is
    equivariant under the group returns exactly its plain prediction (checked by a contract test).
    """
    views, inverse = [], []
    for flip_h in (False, True):
        for flip_v in (False, True):
            for rot in (False, True):
                view = tensor
                if rot:
                    view = torch.rot90(view, 1, dims=(2, 3))
                if flip_v:
                    view = torch.flip(view, dims=(2,))
                if flip_h:
                    view = torch.flip(view, dims=(3,))
                views.append(view)
                inverse.append((flip_h, flip_v, rot))
    logits = model(torch.cat(views))
    if not torch.isfinite(logits).all():
        raise FloatingPointError('Non-finite segmentation logits')
    restored = []
    for part, (flip_h, flip_v, rot) in zip(torch.softmax(logits, 1).chunk(len(views)), inverse):
        if flip_h:
            part = torch.flip(part, dims=(3,))
        if flip_v:
            part = torch.flip(part, dims=(2,))
        if rot:
            part = torch.rot90(part, -1, dims=(2, 3))
        restored.append(part)
    return torch.stack(restored).mean(0)


@torch.inference_mode()
def multi_scale_predict(model, tensor, scales=(1.0,)):
    """Average the softmax over a few effective resolutions while keeping the model canvas fixed.

    The segmentation model owns a learned positional grid of exactly ``canvas**2`` entries, so every
    view handed to it must keep that side length. A scale is therefore realised by zooming the slice
    and centre-cropping (scale > 1, zoom in) or zero-padding (scale < 1, wider context) back to the
    canvas; the probability is mapped back through the inverse geometry before averaging. Regions a
    scaled view never saw keep only the ``1.0`` contribution, which is what the weight accumulator is
    for. ``(1.0,)`` returns exactly the plain softmax, so the default path is bit-identical.
    """
    import torch.nn.functional as functional
    canvas = int(tensor.shape[-1])
    total, weight = None, None
    for scale in scales:
        scale = float(scale)
        if scale <= 0:
            raise ValueError('Every scale must be positive')
        side = max(2, int(round(canvas * scale)))
        if side == canvas:
            probability = torch.softmax(model(tensor), 1)
            contribution = probability
            mask = None
        else:
            zoomed = functional.interpolate(tensor, size=(side, side), mode='bilinear',
                                            align_corners=False)
            if side > canvas:
                offset = (side - canvas) // 2
                view = zoomed[..., offset:offset + canvas, offset:offset + canvas]
                probability = torch.softmax(model(view), 1)
                inner = max(2, int(round(canvas / scale)))
                contribution = functional.interpolate(probability, size=(inner, inner),
                                                      mode='bilinear', align_corners=False)
                low = (canvas - inner) // 2
                mask = (low, low + inner)
            else:
                low = (canvas - side) // 2
                view = functional.pad(zoomed, (low, canvas - side - low, low, canvas - side - low))
                probability = torch.softmax(model(view), 1)
                contribution = functional.interpolate(probability, size=(side, side),
                                                      mode='bilinear', align_corners=False)
                mask = (low, low + side)
        if total is None:
            total = torch.zeros(contribution.shape[0], contribution.shape[1], canvas, canvas,
                                dtype=contribution.dtype, device=contribution.device)
            weight = torch.zeros(contribution.shape[0], 1, canvas, canvas,
                                 dtype=contribution.dtype, device=contribution.device)
        if mask is None:
            total = total + contribution
            weight = weight + 1.0
        else:
            start, stop = mask
            total[..., start:stop, start:stop] = total[..., start:stop, start:stop] + contribution
            weight[..., start:stop, start:stop] = weight[..., start:stop, start:stop] + 1.0
    return total / weight.clamp(min=1.0)


@torch.inference_mode()
def sliding_window_predict(model, image, window, stride, device):
    """Tile the fixed 224 canvas over the ORIGINAL resolution slice and taper-blend the softmax.

    The declared protocol squeezes a 512x512 slice into one 224 canvas and stretches the argmax back,
    which throws away detail exactly where the small organs live. This path keeps native resolution:
    every 224 window is a model input, contributions are weighted by a separable Hann taper, and the
    covering weight is normalised per pixel. It is an inference-side addition, never used in training.
    """
    canvas = int(window)
    stride = int(stride)
    if canvas <= 0 or stride <= 0:
        raise ValueError('Window and stride must be positive')
    height, width = image.shape
    pad_h = max(0, canvas - height)
    pad_w = max(0, canvas - width)
    padded = np.pad(image, ((0, pad_h), (0, pad_w)),
                    mode='reflect' if min(image.shape) > 1 else 'edge')

    def starts(length):
        if length <= canvas:
            return [0]
        positions = list(range(0, length - canvas + 1, stride))
        if positions[-1] != length - canvas:
            positions.append(length - canvas)
        return positions

    taper = np.outer(np.hanning(canvas + 2)[1:-1], np.hanning(canvas + 2)[1:-1]).astype(np.float32)
    taper += 1e-3
    total = None
    weight = None
    for top in starts(padded.shape[0]):
        for left in starts(padded.shape[1]):
            tile = padded[top:top + canvas, left:left + canvas]
            tensor = torch.from_numpy(tile.astype(np.float32))[None, None].to(device)
            logits = model(tensor)
            if not torch.isfinite(logits).all():
                raise FloatingPointError('Non-finite segmentation logits')
            probability = torch.softmax(logits, 1)[0].detach().cpu().numpy()
            if total is None:
                total = np.zeros((probability.shape[0],) + padded.shape, np.float32)
                weight = np.zeros(padded.shape, np.float32)
            total[:, top:top + canvas, left:left + canvas] += probability * taper
            weight[top:top + canvas, left:left + canvas] += taper
    return (total / np.maximum(weight, 1e-6))[:, :height, :width]


def evaluate(model, manifest, split, device, image_size=224, probabilities=None,
             tta=False, scales=(1.0,), window=None, stride=None, upsample='nearest',
             spacing_by_case=None, segmentation_sink=None):
    records = [r for r in manifest['records'] if r['split'] == split]
    if not records:
        raise ValueError(f'No {split} cases')
    if manifest['task'] != 'segmentation':
        raise ValueError('Physical spacing and native masks are available for segmentation only')
    spacings = case_spacings(records, spacing_by_case) if spacing_by_case is not None else None
    was_training = model.training
    model.eval()
    rows = []
    slice_rows = []
    try:
        for record in records:
            x, gt = load_pair(manifest['root'], record)
            if x.shape != gt.shape or x.ndim != 3:
                raise ValueError('Evaluation requires matched full3D volumes')
            pred = np.zeros_like(gt)
            if x.min() < -1e-6 or x.max() > 1 + 1e-6:
                raise ValueError('Synapse volume is not normalized to[0,1]')
            if gt.min() < 0 or gt.max() > 8 or not np.all(gt == np.floor(gt)):
                raise ValueError('Synapse labels must be integers0..8')
            for index, image in enumerate(x):
                if window:
                    probability = sliding_window_predict(
                        model, image, window, stride if stride else max(1, int(window) // 2), device)
                    if probabilities is not None:
                        probabilities.setdefault(record['case_id'], []).append(
                            probability.astype(np.float16))
                    pred[index] = probability.argmax(0)
                    continue
                factors = (image_size / image.shape[0], image_size / image.shape[1])
                sample = zoom(image, factors, order=3)
                if sample.shape != (image_size, image_size):
                    raise ValueError(f'Segmentation canvas {sample.shape} is not {image_size} square')
                tensor = torch.from_numpy(sample.astype(np.float32))[None, None].to(device)
                if tta:
                    probability = dihedral_predict(model, tensor)
                    logits = probability.clamp_min(1e-8).log()
                elif tuple(float(s) for s in scales) != (1.0,):
                    probability = multi_scale_predict(model, tensor, scales)
                    logits = probability.clamp_min(1e-8).log()
                else:
                    logits = model(tensor)
                    if not torch.isfinite(logits).all():
                        raise FloatingPointError('Non-finite segmentation logits')
                plane = logits.argmax(1)[0].cpu().numpy()
                if probabilities is not None:
                    probabilities.setdefault(record['case_id'], []).append(
                        torch.softmax(logits, 1)[0].detach().cpu().numpy().astype(np.float16))
                factors_out = (image.shape[0] / image_size, image.shape[1] / image_size)
                if upsample == 'nearest':
                    pred[index] = zoom(plane, factors_out, order=0)
                elif upsample == 'bilinear':
                    # Stretch the probabilities smoothly instead of the hard labels: the
                    # declared protocol only says "resize back", so both are defensible and
                    # the choice is recorded in the metrics file.
                    stretched = np.stack([zoom(channel, factors_out, order=1)
                                          for channel in torch.softmax(logits, 1)[0].detach().cpu().numpy()])
                    normalizer = stretched.sum(0)
                    pred[index] = (stretched / np.maximum(normalizer, 1e-8)).argmax(0)
                else:
                    raise ValueError(f'Unknown upsample mode {upsample!r}')
            case = record['case_id']
            spacing = spacings[case] if spacings is not None else (1., 1., 1.)
            for metric in segmentation_metrics(pred, gt, spacing=spacing):
                rows.append(dict(case_id=case, **metric))
            if segmentation_sink is not None:
                segmentation_sink[case] = pred.astype(np.uint8, copy=False)
            slice_rows.extend(slice_dice_rows(pred, gt))
        summary = dict(summarize_segmentation(rows), distance_unit='mm' if spacings is not None else 'voxels')
        if spacings is not None:
            summary['spacing_by_case'] = spacings
        summary['slice_mean'] = summarize_slice_dice(slice_rows)
        return {'split': split, 'case_count': len(records), 'summary': summary, 'cases': rows}
    finally:
        model.train(was_training)


def source_drift(state):
    """Names whose bytes differ from the checkpoint's record, or None when the source matches."""
    from .train import source_hashes
    current = source_hashes()
    if current == state['source_hashes']:
        return None
    return sorted(set(current) ^ set(state['source_hashes']) |
                  {k for k in current if k in state['source_hashes'] and current[k] != state['source_hashes'][k]})


def main():
    import argparse
    from .data import read_manifest, audit_manifest, file_sha256
    from .train import build_model, source_hashes
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--manifest', required=True)
    p.add_argument('--split', choices=['validation', 'test'], required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--allow-source-drift', action='store_true',
                   help='Replay a checkpoint whose recorded source hashes differ (evaluation-only edits); '
                        'requires --drift-reason and the drift is recorded in the output')
    p.add_argument('--drift-reason', default=None,
                   help='Why the drifted source is believed not to change this checkpoint\'s behaviour; stored '
                        'verbatim in the output so the number can be audited later')
    p.add_argument('--weights', choices=['raw', 'ema'], default='raw',
                   help='Score the trained weights or the exponential moving average stored with them')
    p.add_argument('--tta', action='store_true',
                   help='Eight-way dihedral test-time ensemble (segmentation only)')
    p.add_argument('--window', type=int, default=None,
                   help='native-resolution sliding window (inference-side addition); window==canvas')
    p.add_argument('--stride', type=int, default=None, help='sliding-window stride, default window//2')
    p.add_argument('--upsample', choices=['nearest', 'bilinear'], default='nearest',
                   help='How the 224x224 prediction is stretched back to the slice resolution')
    p.add_argument('--scales', default='1.0',
                   help='Comma separated input resolutions averaged before the argmax, e.g. "1.0,0.85,1.15"')
    args = p.parse_args()
    scales = tuple(float(item) for item in args.scales.replace(' ', '').split(',') if item)
    if not scales:
        raise ValueError('--scales needs at least one positive factor')
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if file_sha256(args.manifest) != state['manifest_sha256']:
        raise ValueError('Evaluation manifest differs from training declaration')
    drift = source_drift(state)
    drift_override = None
    if drift is not None:
        from .evaluate_official import guard
        if args.allow_source_drift and args.drift_reason:
            drift_override = {'files': drift, 'reason': args.drift_reason}
        else:
            guard(state, drift, args.allow_source_drift)
    manifest = read_manifest(args.manifest)
    if audit_manifest(manifest) != state['data_hashes']:
        raise ValueError('Data bytes changed after training')
    model = build_model(state['config']).to(args.device)
    if args.weights == 'ema':
        # An exponential average of the weights does not come with matching BatchNorm statistics: the
        # stored ones were collected while the weights were still moving. Scoring the average directly
        # silently produces near-empty predictions (measured: internal Dice 0.000 for a model whose raw
        # weights score 73.963). Only a checkpoint whose statistics were re-estimated on training data
        # (`tools/recalibrate_bn.py`) may be scored through this path.
        if not state.get('bn_recalibrated'):
            raise ValueError('EMA weights without recalibrated BatchNorm statistics are not scoreable; '
                             'run tools/recalibrate_bn.py and score that checkpoint instead')
        weights = state['model']
    else:
        weights = state['model']
    if weights is None:
        raise ValueError('Checkpoint carries no weights')
    model.load_state_dict({k: v.float().to(args.device) for k, v in weights.items()}, strict=True)
    output = evaluate(model, manifest, args.split, args.device, state['config']['model'].get('image_size', 224),
                      tta=args.tta, scales=scales, upsample=args.upsample)
    output.update({'checkpoint_sha256': file_sha256(args.checkpoint), 'epoch': state['epoch'],
                   'config': state['config'], 'source_drift': drift, 'source_drift_override': drift_override,
                   'weights': args.weights, 'tta': bool(args.tta),
                   'scales': list(scales), 'upsample': args.upsample,
                   'training_amp': bool(state.get('amp', False)),
                   'paper_reproduction_verified': False})
    with open(args.output, 'x', encoding='utf-8') as stream:
        json.dump(output, stream, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
