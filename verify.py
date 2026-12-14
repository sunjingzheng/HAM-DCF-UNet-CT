"""Check package integrity and recompute aggregate results using Python 3.10+."""
from collections import defaultdict
import csv
import json
import hashlib
from math import isclose
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'


def records(name):
    with (RESULTS / (name + '.csv')).open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def close(x, y):
    return isclose(float(x), float(y), abs_tol=1e-9, rel_tol=0)


def group(name, key):
    groups = defaultdict(list)
    for r in records(name):
        groups[r[key], r['arm']].append(r)
    return groups


def main():
    for line in (RESULTS/'SHA256SUMS').read_text().splitlines():
        sha, file = line.split('  ', 1)
        check(hashlib.sha256((ROOT/file).read_bytes()).hexdigest() == sha, file)
    replay = json.loads((RESULTS/'replay.json').read_bytes())
    check((replay['verified_cases'], replay['verified_npz'], replay['labels_read']) == (12,36,0), 'Replay scope')
    check(replay['matched_3d_checkpoint'] and len(replay['exports']) == 3, 'Replay inputs')
    fusion = ROOT/'experiments/best_results/segmentation.py'
    check(hashlib.sha256(fusion.read_bytes()).hexdigest() == replay['source_sha256'], 'Fusion code')
    organs = group('organs', 'experiment')
    names = set('aorta gallbladder kidney_left kidney_right liver pancreas spleen stomach'.split())
    summary = records('summary')
    check(len(summary) == len(organs) == 17, 'Study arms')
    for r in summary:
        key = r['experiment'], r['arm']
        values = organs.pop(key)
        check(len(values) == 8 and {v['organ'] for v in values} == names, key)
        check(sum(int(v['present']) for v in values) == int(r['present_pairs']), key)
        check(sum(int(v['missed']) for v in values) == int(r['misses']), key)
        check(close(mean(float(v['dice_pct']) for v in values), r['dice_pct']), key)
        for v in values:
            check(0 <= int(v['missed']) <= int(v['present']) <= int(r['cases']), key)
            check((v['strict_hd95_mm'] == '') == (int(v['missed']) > 0), key)
        if int(r['misses']):
            check(r['strict_hd95_mm'] == '', key)
        else:
            check(close(mean(float(v['strict_hd95_mm']) for v in values), r['strict_hd95_mm']), key)
        print(*key, round(float(r['dice_pct']), 2), round(float(r['strict_hd95_mm']), 2) if r['strict_hd95_mm'] else 'undefined')
    curves = group('learning_curves', 'seed')
    target = max(float(e['validation_dice_pct']) for e in curves['1234', 'base'])
    check(len(curves) == 8, 'Internal arms')
    for r in records('convergence'):
        key = r['seed'], r['arm']
        curve = curves.pop(key)
        check([int(e['epoch']) for e in curve] == list(range(1,151)), key)
        check(close(r['target_pct'], target), key)
        scores = [float(e['validation_dice_pct']) for e in curve]
        check(next(i for i,v in enumerate(scores,1) if v >= target) == int(r['first_epoch']), key)
        check(scores.index(max(scores))+1 == int(r['peak_epoch']), key)
        check(close(mean(float(e['training_seconds']) for e in curve), r['mean_seconds']), key)
    check(not curves and not organs, 'Incomplete summary')
    print('Verified 17 rows, 136 organ aggregates and 1,200 epoch records.')


if __name__ == '__main__':
    main()
