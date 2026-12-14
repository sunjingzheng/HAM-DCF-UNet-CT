import json
import numpy as np
import pytest
torch = pytest.importorskip("torch")

from hamdcf.segmentation import HAMDCFSegmentation
from hamdcf.metrics import segmentation_metrics, summarize_segmentation
from hamdcf.data import read_manifest, audit_manifest
from hamdcf.runtime import seed_all, segmentation_loss, atomic_save
torch.set_num_threads(4)


def test_segmentation_full_topology_backward_small_tokens():
    model = HAMDCFSegmentation(image_size=32, dim=24, depth=2, heads=4, mlp_dim=48, backend='reference')
    x = torch.randn(2, 1, 32, 32)
    prediction = model(x)
    assert prediction.shape == (2, 9, 32, 32)
    segmentation_loss(prediction, torch.randint(0, 9, (2, 32, 32))).backward()
    for block in model.blocks:
        assert block.fusion.alpha.grad.abs() > 0
        assert block.mamba.core.A_log.grad.abs().sum() > 0
        assert block.attention.query.weight.grad.abs().sum() > 0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_empty_reference_false_positive_and_missing_surface_not_rewarded():
    gt = np.zeros((12, 12, 12), np.int16)
    for label in range(1, 9):
        gt[label, 2:5, 2:5] = label
    pred = gt.copy()
    pred[gt == 2] = 0
    summary = summarize_segmentation(segmentation_metrics(pred, gt))
    assert summary['missed_present_organs'] == 1 and summary['hd95'] is None
    gt[gt == 2] = 0
    pred[1, 8:10, 8:10] = 2
    row = segmentation_metrics(pred, gt)[1]
    assert row['dice'] == 0 and row['hd95'] is None


def test_surface_metric_identical_and_translation_units():
    gt = np.zeros((10, 10, 10), np.uint8)
    gt[2:5, 2:5, 2:5] = 1
    assert segmentation_metrics(gt, gt)[0]['hd95'] == 0
    pred = np.roll(gt, 1, axis=0)
    assert segmentation_metrics(pred, gt)[0]['hd95'] == 1
    assert segmentation_metrics(pred, gt, spacing=(2, 1, 1))[0]['hd95'] == 2


def test_real_standalone_evaluator_checkpoint_roundtrip(tmp_path, monkeypatch):
    from hamdcf.evaluate import evaluate, main
    from hamdcf.train import build_model, source_hashes
    from hamdcf.data import file_sha256
    import sys
    config = {'task': 'segmentation', 'model': {'image_size': 32, 'dim': 24, 'depth': 1,
        'heads': 4, 'mlp_dim': 48, 'backend': 'reference'}}
    seed_all(12)
    model = build_model(config).eval()
    np.savez(tmp_path / 'volume.npz', image=np.random.rand(2, 32, 32).astype(np.float32),
             label=(np.arange(2 * 32 * 32).reshape(2, 32, 32) % 9).astype(np.uint8))
    manifest_path = tmp_path / 'manifest.json'
    manifest_path.write_text(json.dumps({'task': 'segmentation', 'root': '.', 'records': [
        {'case_id': 'internal', 'split': 'validation', 'input': 'volume.npz', 'target': 'volume.npz'}]}))
    manifest = read_manifest(manifest_path)
    expected = evaluate(model, manifest, 'validation', 'cpu', image_size=32)
    state = {'model': model.state_dict(), 'config': config, 'epoch': 0,
        'manifest_sha256': file_sha256(manifest_path), 'data_hashes': audit_manifest(manifest), 'source_hashes': source_hashes()}
    checkpoint = tmp_path / 'checkpoint.pth'
    output = tmp_path / 'metrics.json'
    atomic_save(state, checkpoint)
    monkeypatch.setattr(sys, 'argv', ['evaluate', '--checkpoint', str(checkpoint), '--manifest', str(manifest_path),
        '--split', 'validation', '--output', str(output), '--device', 'cpu'])
    main()
    actual = json.loads(output.read_text())
    assert actual['cases'] == expected['cases']
    assert actual['summary'] == expected['summary']
    assert not actual['paper_reproduction_verified']
