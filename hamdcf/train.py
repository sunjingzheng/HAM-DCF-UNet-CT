"""Fresh fixed-horizon training. Internal validation only; official test never used here."""
import argparse
from datetime import datetime
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
import torch
from torch.utils.data import DataLoader
from .data import TrainingData, read_manifest, audit_manifest, file_sha256, load_pair
from .evaluate import evaluate
from .runtime import (seed_all, learning_rate, segmentation_loss, scaled_step, rng_state, restore_rng, atomic_save,
                      ema_pairs, ema_update_pairs, class_weighted_segmentation_loss, median_frequency_weights,
                    tversky_segmentation_loss)


def class_voxel_counts(manifest, classes=9):
    """Voxel count per class over the training split, read once from the audited files.

    Only used by --class-weights median_frequency; the counts themselves are deterministic and are
    recorded with the run so a reader can recompute the weights without the data.
    """
    import numpy as np

    counts = np.zeros(classes, dtype=np.int64)
    for record in manifest['records']:
        if record['split'] != 'train':
            continue
        _, label = load_pair(manifest['root'], record)
        values = np.asarray(label).astype(np.int64, copy=False).ravel()
        counts += np.bincount(values, minlength=classes)[:classes]
    return counts


def source_hashes():
    """Model code only: editing the evaluation or reporting tools must not block a resume or a replay."""
    root = Path(__file__).parent
    names = MODEL_SOURCE_FILES
    files = [root / name for name in names] if names else sorted(root.rglob('*.py'))
    return {str(p.relative_to(root)).replace('\\', '/'): file_sha256(p) for p in files if p.is_file()}


MODEL_SOURCE_FILES = ('__init__.py', 'blocks.py', 'segmentation.py', 'data.py',
                      'vendor/resnet.py', 'vendor/__init__.py')


def ema_decay_change_allowed(saved_decay, requested_decay):
    """A continuation may ENABLE the moving average; it may never change a live decay or switch it off.

    Enabling mid-run is well defined because the average is initialised from the resumed weights, so
    the stored history is still exactly what produced the checkpoint. The other two transitions are
    refused: a different non-zero decay cannot be reconciled with the weights already averaged, and
    turning EMA off would silently change what the checkpoint's `ema` tensor means.
    """
    saved_decay = float(saved_decay)
    requested_decay = float(requested_decay)
    if saved_decay == requested_decay:
        return True
    return saved_decay == 0.0 and requested_decay > 0.0


def build_model(config):
    if config['task'] == 'segmentation':
        options = dict(config['model'])
        options.pop('dcf_gate_no_decay', None)  # optimizer-side switch, not a module argument
        gate_bias = options.pop('dcf_gate_bias', None)
        if gate_bias is None:
            from .segmentation import HAMDCFSegmentation
            return HAMDCFSegmentation(**options)
        from .segmentation_gate import HAMDCFSegmentationGate
        return HAMDCFSegmentationGate(gate_bias=gate_bias, **options)
    raise ValueError('Unknown task')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--manifest', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--pretrained', help='Required R50+ViT npz for a fresh segmentation run')
    p.add_argument('--init-from',
                   help='Warm start from a checkpoint of this architecture (e.g. to continue training on a larger '
                        'canvas). Not a resume: new run directory, fresh budget, provenance recorded')
    p.add_argument('--stop-after', type=int, required=True, help='Fixed stop budget; horizon remains150/50')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--device', default='cuda')
    p.add_argument('--backup-every', type=int, default=25,
                   help='Checkpoint backup interval in epochs (0 disables); the supervisor uses it to survive an AutoDL instance release')
    p.add_argument('--backup-dir', default='')
    p.add_argument('--amp', action='store_true',
                   help='Mixed precision for this run only')
    p.add_argument('--cudnn-benchmark', action='store_true',
                   help='Allow cuDNN autotuning, which can affect reproducibility')
    p.add_argument('--pilot', action='store_true',
                   help='Internal-split pilot: the schedule may be shorter than the paper horizon and the '
                        'run is refused if the manifest declares an official test split')
    p.add_argument('--lr-scale', type=float, default=1.0,
                   help='Multiplier on the scheduled learning rate (default 1.0 = paper schedule). Warm starts '
                        'use < 1 so the pretrained solution is refined rather than restarted; recorded in config')
    p.add_argument('--declare-test', action='store_true',
                   help='Allow a pilot-style manifest that also declares the official test split. TrainingData '
                        'only reads split=="train" (plus validation when declared), so no test record is loaded; '
                        'the declaration exists so the official evaluator can verify the same manifest hash')
    p.add_argument('--ema-decay', type=float, default=0.0,
                   help='Decay for an exponential moving average of the weights kept alongside training '
                        '(0 disables it; the average is stored in the checkpoint as ema)')
    p.add_argument('--class-weights', choices=['none', 'median_frequency'], default='none',
                   help='Optional per-class CE weighting (median-frequency, mean 1) computed from the '
                        'training split. Deviates from the paper loss, so it is recorded and never default')
    p.add_argument('--slice-sampling', choices=['all', 'organ'], default='all',
                   help="'organ' drops training slices whose label is entirely background, raising the share "
                        "of organ-bearing supervision per epoch. Deviates from the declared dataset order, "
                        "so it is recorded in the checkpoint and is never the default")
    p.add_argument('--loss', choices=['paper', 'tversky'], default='paper',
                   help='Overlap term of the segmentation loss. tversky shifts penalty towards missed '
                        'voxels (alpha<beta) to attack under-segmentation of small organs; the paper '
                        'loss is the default and the deviation is recorded in the checkpoint')
    p.add_argument('--tversky-alpha', type=float, default=0.3, help='false-positive weight (tversky only)')
    p.add_argument('--tversky-beta', type=float, default=0.7, help='false-negative weight (tversky only)')
    p.add_argument('--extend', type=int, default=0,
                   help='Continue an existing run past the paper horizon to this total budget. '
                        'Requires --resume and is recorded as an extension, never as the paper schedule')
    args = p.parse_args()
    config = json.loads(Path(args.config).read_text(encoding='utf-8'))
    horizon = 150
    if args.pilot:
        # A pilot shortens the schedule deliberately; it may only ever see the internal split.
        horizon = int(config['epochs'])
    elif config['epochs'] != horizon:
        raise ValueError('Stop budget must respect the paper horizon')
    if args.extend:
        # A warm continuation beyond the documented horizon; it must say so and must resume.
        if not args.resume:
            raise ValueError('--extend continues an existing run and requires --resume')
        if args.extend <= horizon:
            raise ValueError('--extend must target a budget beyond the paper horizon')
        if args.extend != args.stop_after:
            raise ValueError('--stop-after must equal --extend for a continuation')
        horizon = args.extend
    if not 1 <= args.stop_after <= horizon:
        raise ValueError('Stop budget must respect the paper horizon')
    if config['model'].get('backend', 'cuda') != 'cuda' or not args.device.startswith('cuda'):
        raise ValueError('This entry is for real CUDA training; use tests for CPU reference verification')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no production run started')
    manifest = read_manifest(args.manifest)
    if manifest['task'] != config['task']:
        raise ValueError('Task mismatch')
    dataset = TrainingData(manifest, config['seed'], config['model'].get('image_size', 224),
                           organ_only=args.slice_sampling == 'organ')
    has_validation = any(r['split'] == 'validation' for r in manifest['records'])
    if args.pilot and any(r['split'] == 'test' for r in manifest['records']) and not args.declare_test:
        raise ValueError('Pilot runs never see the official test split; pass --declare-test when the manifest '
                         'carries test records only so the official evaluator can verify the same manifest hash')
    if args.stop_after < horizon and not has_validation and not args.declare_test:
        raise ValueError('Bounded pilot requires a declared internal validation set, or --declare-test when '
                         'the run is a declared refinement on the paper protocol manifest')
    hashes = audit_manifest(manifest)
    if args.loss == 'tversky':
        if config['task'] != 'segmentation':
            raise ValueError('--loss tversky is defined for segmentation only')
        if args.class_weights != 'none':
            raise ValueError('--loss tversky and --class-weights cannot be combined')
        if not (0 <= args.tversky_alpha < args.tversky_beta):
            raise ValueError('tversky needs 0 <= alpha < beta so that under-segmentation is penalised more')
    code = source_hashes()
    manifest_hash = file_sha256(args.manifest)
    seed_all(config['seed'])
    class_weights = None
    if args.class_weights == 'median_frequency':
        if config['task'] != 'segmentation':
            raise ValueError('--class-weights median_frequency is defined for segmentation only')
        counts = class_voxel_counts(manifest)
        class_weights = median_frequency_weights(counts)
        print('class weights (median_frequency, mean 1):',
              ' '.join(f'{w:.3f}' for w in class_weights), flush=True)
    if args.cudnn_benchmark:
        # Kernel selection only: the model, the data order and the schedule are untouched, but two
        # repetitions of the same run may differ in the last bits. Recorded in every artefact.
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
    out = Path(args.output)
    saved = None
    if args.resume:
        saved = torch.load(out / 'last.pth', map_location='cpu', weights_only=False)
        if saved['config'] != config or saved['manifest_sha256'] != manifest_hash or saved['data_hashes'] != hashes or saved['source_hashes'] != code:
            raise ValueError('Resume configuration, source or data provenance changed')
        if bool(saved.get('amp', False)) != args.amp:
            raise ValueError('Resume precision differs from the checkpoint; --amp cannot be toggled mid-run')
        if bool(saved.get('cudnn_benchmark', False)) != args.cudnn_benchmark:
            raise ValueError('Resume kernel mode differs from the checkpoint; --cudnn-benchmark cannot be toggled mid-run')
        if (saved.get('class_weights') or None) != (class_weights or None):
            raise ValueError('Resume class weights differ from the checkpoint; --class-weights cannot change mid-run')
        if str(saved.get('slice_sampling', 'all')) != args.slice_sampling:
            raise ValueError('Resume slice sampling differs from the checkpoint; --slice-sampling cannot change mid-run')
        saved_decay = float(saved.get('ema_decay', 0.0))
        if not ema_decay_change_allowed(saved_decay, args.ema_decay):
            raise ValueError('Resume EMA decay differs from the checkpoint; only enabling EMA on a '
                             'continuation (0 -> d) is allowed')
        if args.stop_after <= saved['epoch']:
            raise ValueError('Requested budget already completed')
    elif out.exists():
        raise FileExistsError('Use a new output directory or explicit --resume')
    model = build_model(config)
    pretrained = None
    if args.init_from:
        # Warm start from another checkpoint of the same architecture, typically at a different canvas.
        # This is NOT a resume: the run directory, the budget and the schedule all start from zero, and the
        # provenance records the source checkpoint so the two runs can never be confused.
        source = torch.load(args.init_from, map_location='cpu', weights_only=False)
        import numpy as _np
        from scipy.ndimage import zoom as _zoom
        state = dict(source['model'])
        old = state.pop('position', None)
        current = getattr(model, 'position', None)
        if current is not None:
            current = current.detach().cpu()
        if old is not None and current is not None and tuple(old.shape) != tuple(current.shape):
            old_side, new_side = int(round(float(old.shape[1]) ** .5)), int(round(float(current.shape[1]) ** .5))
            old = torch.from_numpy(_zoom(old.numpy().reshape(old_side, old_side, -1),
                                         (new_side / old_side, new_side / old_side, 1), order=1).reshape(current.shape))
        missing = [name for name in state if name not in model.state_dict()]
        if missing:
            raise ValueError(f'init-from checkpoint carries unknown tensors: {missing[:3]}')
        model.load_state_dict(state, strict=False)
        if old is not None:
            model.position.data.copy_(old.float())
        pretrained = {'init_from': str(args.init_from),
                      'init_from_sha256': file_sha256(args.init_from),
                      'init_from_position_resized': bool(old is not None and tuple(old.shape) != tuple(current.shape))}
    elif not saved and config['task'] == 'segmentation':
        if not args.pretrained:
            raise ValueError('Fresh segmentation requires audited pretrained weights')
        pretrained = model.load_r50_vit_npz(args.pretrained)
    model.to(args.device)
    if config['model'].get('dcf_gate_no_decay'):
        # The channel gates of Eqs.21-25 are the only place where a constant output collapses the
        # branch; keeping them out of weight decay is an explicit, recorded choice. It changes the
        # optimizer param groups, so it is opt-in through the model config (never implicit).
        decay, no_decay = [], []
        for name, parameter in model.named_parameters():
            (no_decay if '.fc.' in name else decay).append(parameter)
        optimizer = torch.optim.SGD([{'params': decay, 'weight_decay': 1e-4},
                                     {'params': no_decay, 'weight_decay': 0.0}],
                                    lr=.01, momentum=.9)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=.01, momentum=.9, weight_decay=1e-4)
    # Autocast only changes kernel precision; the model, loss, schedule and evaluation stay identical.
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)
    first_epoch, updates, best = 0, 0, None
    ema_state, ema = None, None
    if args.ema_decay:
        if not 0 < args.ema_decay < 1:
            raise ValueError('EMA decay must lie strictly between 0 and 1')
        ema_state = {name: tensor.detach().clone().float() for name, tensor in model.state_dict().items()
                     if tensor.is_floating_point()}
    if saved:
        model.load_state_dict(saved['model'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        scaler.load_state_dict(saved['scaler'])
        first_epoch, updates, best = saved['epoch'], saved['updates'], saved['best']
        pretrained = saved['pretrained']
        if ema_state is not None:
            if saved.get('ema') is None:
                raise ValueError('Checkpoint carries no EMA state but --ema-decay was requested')
            # The checkpoint stores the average in half precision on CPU; bring it back to the device and
            # dtype of the live parameters, otherwise the in-place foreach update mixes devices.
            ema_state = {name: tensor.float().to(model.state_dict()[name].device)
                         for name, tensor in saved['ema'].items()}
        restore_rng(saved['rng'])
        del saved
    else:
        out.mkdir(parents=True)
        (out / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
        (out / 'environment.json').write_text(json.dumps({'python': sys.version, 'platform': platform.platform(),
            'torch': torch.__version__, 'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(),
            'amp': args.amp, 'cudnn_benchmark': args.cudnn_benchmark,
            'class_weights': class_weights, 'slice_sampling': args.slice_sampling,
            'started': datetime.now().astimezone().isoformat()}, indent=2), encoding='utf-8')
        (out / 'pip.freeze.txt').write_text('\n'.join(sorted(
            f"{dist.metadata['Name']}=={dist.version}" for dist in importlib.metadata.distributions())), encoding='utf-8')
    ema = ema_pairs(ema_state, model) if ema_state is not None else None
    steps = (len(dataset) + config['batch_size'] - 1) // config['batch_size']
    for epoch in range(first_epoch, args.stop_after):
        dataset.epoch = epoch
        generator = torch.Generator().manual_seed(config['seed'] + epoch)
        loader = DataLoader(dataset, batch_size=config['batch_size'], shuffle=True, generator=generator,
                            num_workers=args.workers, pin_memory=True, drop_last=False)
        model.train()
        total_loss, count, started, skipped = 0., 0, time.monotonic(), 0
        for x, y in loader:
            lr = learning_rate(config['task'], updates, horizon * steps, epoch) * args.lr_scale
            for group in optimizer.param_groups:
                group['lr'] = lr
            optimizer.zero_grad(set_to_none=True)
            x, y = x.to(args.device), y.to(args.device)
            with torch.autocast('cuda', dtype=torch.float16, enabled=args.amp):
                prediction = model(x)
                if args.loss == 'tversky':
                    loss = tversky_segmentation_loss(prediction, y, alpha=args.tversky_alpha,
                                                     beta=args.tversky_beta)
                else:
                    loss = class_weighted_segmentation_loss(prediction, y, class_weights)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite loss; stop and preserve previous epoch')
            scaler.scale(loss).backward()
            applied = scaled_step(scaler, optimizer, model)
            updates += 1
            skipped += 0 if applied else 1
            if applied and ema is not None:
                ema_update_pairs(ema, args.ema_decay)
            total_loss += float(loss.detach()) * x.shape[0]
            count += x.shape[0]
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            raise FloatingPointError('Non-finite parameters after optimizer update')
        validation = evaluate(model, manifest, 'validation', args.device, config['model'].get('image_size', 224)) if has_validation else None
        record = {'epoch': epoch + 1, 'updates': updates, 'lr': lr,
                  'loss': total_loss / count, 'seconds': time.monotonic() - started, 'validation': validation,
                  'amp_skipped_updates': skipped}
        # Epoch records commit before last.pth; resume discards no previous evidence.
        if (out / f'epoch{epoch + 1}.json').exists():
            raise FileExistsError('Uncommitted epoch evidence exists; inspect it before continuing')
        (out / f'epoch{epoch + 1}.json').write_text(json.dumps(record, indent=2, allow_nan=False), encoding='utf-8')
        score = validation['summary']['dice_percent'] if validation else None
        improved = score is not None and (best is None or score > best['score'])
        if improved:
            best = {'epoch': epoch + 1, 'score': score, 'split': 'validation'}
        state = {'epoch': epoch + 1, 'updates': updates, 'config': config, 'manifest_sha256': manifest_hash,
                 'data_hashes': hashes, 'source_hashes': code, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                 'scaler': scaler.state_dict(), 'amp': args.amp, 'cudnn_benchmark': args.cudnn_benchmark,
                 'ema': {k: v.half() for k, v in ema_state.items()} if ema_state is not None else None,
                 'ema_decay': args.ema_decay, 'class_weights': class_weights, 'slice_sampling': args.slice_sampling,
                 'rng': rng_state(), 'best': best, 'pretrained': pretrained}
        atomic_save(state, out / 'last.pth')
        if improved:
            atomic_save(state, out / 'selected.pth')
        if args.backup_every and (epoch + 1) % args.backup_every == 0:
            # Backup lives outside the run directory so a resumed run still rejects an existing output.
            backup = Path(args.backup_dir) if args.backup_dir else out.parent / 'checkpoint_backups' / out.name
            backup.mkdir(parents=True, exist_ok=True)
            atomic_save(state, backup / 'last.pth')
            for old in backup.glob('last_epoch*.pth'):
                old.unlink()
            atomic_save(state, backup / f'last_epoch{epoch + 1}.pth')
        print(json.dumps({k: v for k, v in record.items() if k != 'validation'}), flush=True)
    if audit_manifest(manifest) != hashes or source_hashes() != code:
        raise RuntimeError('Source/data changed during training')
    (out / 'completed.json').write_text(json.dumps({'epochs': args.stop_after, 'updates': updates, 'amp': args.amp,
        'cudnn_benchmark': args.cudnn_benchmark, 'extended_to': args.extend or None,
        'paper_horizon': 150,
        'class_weights': class_weights, 'slice_sampling': args.slice_sampling,
        'best_internal': best, 'formal_test_evaluated': False, 'paper_reproduction_verified': False,
        'final_checkpoint_sha256': file_sha256(out / 'last.pth')}, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
