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


def verify_paper():
    """Compare the displayed values with the underlying study measurements."""
    organ_names = 'aorta gallbladder kidney_left kidney_right liver pancreas spleen stomach'.split()
    organs = {(v['experiment'], v['arm'], v['organ']): v for v in records('organs')}
    summary = {(v['experiment'], v['arm']): v for v in records('summary')}
    timing = {v['arm']: v for v in records('convergence') if v['seed'] == '1234'}

    def spatial(arm, group='fusion_ablation'):
        v = summary[group, arm]
        vals = [v['dice_pct'], v['strict_hd95_mm']]
        vals.extend(organs[group, arm, name]['dice_pct'] for name in organ_names)
        return [f'{float(x):.2f}' for x in vals]

    def time_row(arm):
        v = timing[arm]
        check(f"{float(v['target_pct']):.3f}" == '72.774', 'Table 4 threshold')
        return [v['first_epoch'], v['peak_epoch'], f"{float(v['mean_seconds']):.2f}"]

    final = spatial('final', 'pipeline')
    expected = {
        1: [final],
        2: [spatial('base'), spatial('ham'), spatial('dcf'), final],
        3: [spatial('base'), spatial('mamba'), spatial('mamba_dcf')],
        4: [time_row(x) for x in ('base', 'ham', 'dcf', 'ham_dcf')],
        5: [spatial('corrected_2d', 'pipeline'), spatial('standalone_3d', 'pipeline'),
            spatial('gallbladder_liver', 'pipeline'), final],
    }
    readme = (ROOT/'README.md').read_text(encoding='utf8')
    measured = 0
    for number, values in expected.items():
        table = records(f'paper/table_{number}')
        section = readme.split(f'### Table {number}\n', 1)[1].split('\n##', 1)[0]
        lines = [s for s in section.splitlines() if s.startswith('|')][2:]
        check(len(lines) == len(table), f'Table {number} row count')
        for row, line in zip(table, lines, strict=True):
            cells = [x.strip().replace('**', '') for x in line.strip('|').split('|')]
            cells[0] = cells[0].split(' [〔')[0]
            check(cells == list(row.values()), f'Table {number} Markdown mismatch')
        if number == 5:
            check([r['configuration'] for r in table] == [
                'Corrected 2D ensemble', 'Raw 3D ResEnc-M',
                'After GB and liver projection', 'Final fusion after spleen projection'
            ], 'Fusion stage labels or order')
        if number == 1:
            refs = {r['method'] for r in records('paper/references')}
            check(len(refs) == 15 and refs == {r['method'] for r in table[:-1]}, 'Literature references')
            table = table[15:]
        check([list(r.values())[1:] for r in table] == values, f'Table {number} measurements')
        measured += sum(map(len, values))
    check(measured == 132, 'Measured cell count')
    print('Tables 1–5 match the CSVs. Verified 132 study values. 150 literature values transcribed.')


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
    check(len(summary) == len(organs) == 19, 'Study arms')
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
    verify_paper()
    print('Verified 19 rows, 152 organ aggregates and 1,200 epoch records.')


if __name__ == '__main__':
    main()
