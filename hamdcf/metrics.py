"""One declared evaluation protocol; preserve all cases, absent organs, and units."""
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure


def valid_spacing(values):
    try:
        spacing = tuple(float(v) for v in values)
    except (TypeError, ValueError) as exc:
        raise ValueError('Spacing must be three finite positive values in array order') from exc
    if len(spacing) != 3 or not all(np.isfinite(v) and v > 0 for v in spacing):
        raise ValueError('Spacing must be three finite positive values in array order')
    return spacing


def case_spacings(records, spacing_by_case):
    ids = [row['case_id'] for row in records]
    unique = set(ids)
    if (not ids or len(unique) != len(ids) or not isinstance(spacing_by_case, dict)
            or set(spacing_by_case) != unique):
        raise ValueError('Per-case spacing must cover the exact test roster')
    return {case: valid_spacing(spacing_by_case[case]) for case in ids}


def slice_dice_rows(prediction, target):
    """Per-axial-slice Dice for every organ that appears on that slice.

    Recorded because the manuscript never states the pooling level: volume Dice (the declared
    protocol) and slice-mean Dice give systematically different numbers, and the historical code base
    pooled per slice. Both are reported, neither is used to choose weights.
    """
    if prediction.shape != target.shape or prediction.ndim != 3:
        raise ValueError('Expected matching3D label maps')
    rows = []
    for index in range(target.shape[0]):
        gt_slice, pred_slice = target[index], prediction[index]
        for label in range(1, 9):
            gt, pred = gt_slice == label, pred_slice == label
            total = int(gt.sum()) + int(pred.sum())
            if not total:
                continue
            rows.append({'slice': index, 'class_id': label,
                         'dice': 2 * np.count_nonzero(gt & pred) / total})
    return rows


def summarize_slice_dice(rows):
    """Macro over organs of the slice-mean Dice, plus the number of scored slices per organ."""
    per_organ, slices = {}, {}
    for row in rows:
        per_organ.setdefault(row['class_id'], []).append(row['dice'])
        slices.setdefault(row['class_id'], set()).add(row['slice'])
    present = {label: values for label, values in per_organ.items() if values}
    if not present:
        return {'dice_percent': None, 'per_organ': {}, 'scored_slices': 0}
    per_organ_dice = {label: float(np.mean(values) * 100) for label, values in present.items()}
    return {'dice_percent': float(np.mean(list(per_organ_dice.values()))),
            'per_organ': {str(label): value for label, value in sorted(per_organ_dice.items())},
            'scored_slices': sum(len(values) for values in slices.values())}


def segmentation_metrics(prediction, target, spacing=(1., 1., 1.)):
    if prediction.shape != target.shape or prediction.ndim != 3:
        raise ValueError('Expected matching3D label maps')
    rows = []
    for label in range(1, 9):
        pred, gt = prediction == label, target == label
        p, g = int(pred.sum()), int(gt.sum())
        dice = 2 * np.count_nonzero(pred & gt) / (p + g) if p + g else None
        hd95 = None
        if p and g:
            # Crop joint support plus a voxel margin; preserves surface distances.
            support = np.where(pred | gt)
            region = tuple(slice(max(int(s.min()) - 1, 0), min(int(s.max()) + 2, pred.shape[i])) for i, s in enumerate(support))
            pred, gt = pred[region], gt[region]
            structure = generate_binary_structure(3, 1)
            ps = pred ^ binary_erosion(pred, structure=structure, border_value=0)
            gs = gt ^ binary_erosion(gt, structure=structure, border_value=0)
            distances = np.concatenate([distance_transform_edt(~gs, sampling=spacing)[ps],
                                        distance_transform_edt(~ps, sampling=spacing)[gs]])
            hd95 = float(np.percentile(distances, 95))
        rows.append({'class_id': label, 'dice': float(dice) if dice is not None else None,
                     'hd95': hd95, 'gt_voxels': g, 'pred_voxels': p})
    return rows


def summarize_segmentation(rows, tolerance='strict'):
    if tolerance != 'strict':
        raise ValueError('Only strict scoring is supported')
    means, distances = [], []
    for label in range(1, 9):
        present = [r for r in rows if r['class_id'] == label and r['gt_voxels'] > 0]
        if not present:
            raise ValueError(f'No ground truth for class{label}; cannot report8-organ macro')
        means.append(float(np.mean([r['dice'] for r in present])))
        distances.append(None if any(r['hd95'] is None for r in present)
                         else float(np.mean([r['hd95'] for r in present])))
    return {'protocol': 'present_GT_organ_macro', 'dice_percent': float(np.mean(means) * 100),
            'hd95': None if any(d is None for d in distances) else float(np.mean(distances)),
            'per_organ_dice_percent': [v * 100 for v in means],
            'missed_present_organs': sum(r['gt_voxels'] > 0 and r['pred_voxels'] == 0 for r in rows),
            'false_positive_absent_organs': sum(r['gt_voxels'] == 0 and r['pred_voxels'] > 0 for r in rows)}
