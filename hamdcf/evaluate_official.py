"""Official-split inference: one checkpoint, saved predictions and probabilities, metrics, report-ready JSON.

Uses the same inference implementation as training. Physical evaluation archives the exact native
label maps used for grading. Runs without a spacing manifest retain the legacy probability cache.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from filelock import FileLock
from .data import read_manifest, audit_manifest, file_sha256
from .evaluate import evaluate, source_drift
from .train import build_model
from .console import emit

EVALUATION_MODULES = ('evaluate.py', 'metrics.py', 'console.py', 'evaluate_official.py')
MODEL_SOURCE_MODULES = ('__init__.py', 'blocks.py', 'segmentation.py', 'data.py',
                        'vendor/resnet.py', 'vendor/__init__.py')
DATA_MODULES = ('data.py', 'vendor/resnet.py', 'vendor/__init__.py')


def guard(state, drift, allow):
    """Refuse any drift in model code or data processing; allow only explicit evaluation-only edits."""
    if not drift:
        return
    if set(drift) & set(MODEL_SOURCE_MODULES):
        raise ValueError(f'Model or data-processing code differs from the checkpoint: {drift}')
    if not allow or any(not n.startswith(EVALUATION_MODULES) for n in drift):
        raise ValueError(f'Source differs from checkpoint provenance: {drift}, and --allow-source-drift was not given '
                         'for an evaluation-only change')
    emit(f'警告：以下评估代码与权重记录不同，结果需一并披露 {drift}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--manifest', required=True)
    p.add_argument('--output', required=True, help='Run directory; JSON is created with mode x')
    p.add_argument('--device', default='cuda')
    p.add_argument('--allow-source-drift', action='store_true')
    p.add_argument('--window', type=int, default=None,
                   help='native-resolution sliding window (inference-side addition)')
    p.add_argument('--stride', type=int, default=None)
    p.add_argument('--upsample', choices=['nearest', 'bilinear'], default='nearest')
    p.add_argument('--spacing-by-case', help='Segmentation JSON mapping every test case ID to Z, Y, X spacing in mm')
    p.add_argument('--tta', action='store_true',
                   help='Score with the eight-fold symmetry ensemble; the paper does not state it, so the '
                        'result is reported as an unstated inference variant next to the plain reading')
    args = p.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    with FileLock(out / '.evaluation.lock', timeout=0):
        run(args, out)


def run(args, out):
    if (out / 'metrics_test.json').exists():
        raise FileExistsError(f'Evaluation already finished in {out}')
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if file_sha256(args.manifest) != state['manifest_sha256']:
        raise ValueError('Manifest differs from the training declaration; refuse to score official data')
    drift = source_drift(state)
    guard(state, drift, args.allow_source_drift)
    manifest = read_manifest(args.manifest)
    if not any(r['split'] == 'test' for r in manifest['records']):
        raise ValueError('Manifest declares no test split')
    cases = sum(1 for r in manifest['records'] if r['split'] == 'test')
    emit(f'审计官方数据字节（{cases} 例）...')
    if audit_manifest(manifest) != state['data_hashes']:
        raise ValueError('Data bytes changed after training')
    config = state['config']
    spacings = None
    if args.spacing_by_case:
        import hashlib
        from .metrics import case_spacings
        if config['task'] != 'segmentation':
            raise ValueError('--spacing-by-case is for segmentation only')
        data = Path(args.spacing_by_case).read_bytes()
        spacings = case_spacings([r for r in manifest['records'] if r['split'] == 'test'], json.loads(data))
        spacing_sha = hashlib.sha256(data).hexdigest()
    model = build_model(config).to(args.device).eval()
    model.load_state_dict(state['model'], strict=True)
    image_size = config['model'].get('image_size', 224)
    probabilities = {} if config['task'] == 'segmentation' and spacings is None else None
    native_masks = {} if spacings is not None else None
    with torch.inference_mode():
        result = evaluate(model, manifest, 'test', args.device, image_size, probabilities, tta=args.tta,
                          upsample=args.upsample, window=args.window, stride=args.stride,
                          spacing_by_case=spacings, segmentation_sink=native_masks)
    payload = {'split': 'test', 'case_count': result['case_count'], 'summary': result['summary'],
               'cases': result['cases'], 'checkpoint_sha256': file_sha256(args.checkpoint),
               'epoch': state['epoch'], 'config': config, 'source_drift': drift,
               'training_amp': bool(state.get('amp', False)), 'tta': bool(args.tta),
               'upsample': args.upsample, 'window': args.window, 'stride': args.stride}
    if native_masks is not None:
        staged = out / 'native_masks.tmp.npz'
        np.savez_compressed(staged, **native_masks)
        archive = out / 'native_masks.npz'
        staged.replace(archive)
        code = Path(__file__).resolve().parent
        payload.update({'native_masks_sha256': file_sha256(archive),
                        'spacing_spec_sha256': spacing_sha, 'manifest_sha256': state['manifest_sha256'],
                        'evaluation_source_sha256': {name: file_sha256(code / name) for name in
                                                     ('metrics.py', 'evaluate.py', 'evaluate_official.py')},
                        'test_target_sha256': {row['case_id']: state['data_hashes'][row['target']]
                                               for row in manifest['records'] if row['split'] == 'test'}})
    # Cache artifacts are committed before the final metrics marker.
    if probabilities:
        staged = out / 'probabilities.tmp.npz'
        np.savez_compressed(staged, **{k: np.stack(v) for k, v in probabilities.items()})
        staged.replace(out / 'probabilities.npz')
    staged_metrics = out / 'metrics_test.tmp.json'
    with staged_metrics.open('w', encoding='utf-8') as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
    staged_metrics.replace(out / 'metrics_test.json')
    emit(json.dumps(result['summary'], ensure_ascii=False))
    emit(f'已写入 {out / "metrics_test.json"}')


if __name__ == '__main__':
    main()
