"""Create explicit manifests from existing files and split lists; never chooses test cases."""
import argparse
import json
from pathlib import Path


def lines(path):
    return [line.strip() for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task', choices=['segmentation'], required=True)
    p.add_argument('--root', required=True)
    p.add_argument('--train-list', required=True)
    p.add_argument('--validation-list', required=True)
    p.add_argument('--test-list', required=True)
    p.add_argument('--train-dir', default='train_npz')
    p.add_argument('--volume-dir', default='test_vol_h5')
    p.add_argument('--validation-dir', help='Internal held-out Synapse volumes; defaults to volume-dir')
    p.add_argument('--output', required=True)
    args = p.parse_args()
    root = Path(args.root).resolve()
    records = []
    for split, list_file in [('train', args.train_list), ('validation', args.validation_list), ('test', args.test_list)]:
        for entry in lines(list_file):
            if '/' in entry or '\\' in entry or '..' in entry:
                raise ValueError('Split lists must contain simple case or slice identifiers')
            if args.task == 'segmentation':
                volume_dir = (args.validation_dir or args.volume_dir) if split == 'validation' else args.volume_dir
                path = f'{args.train_dir}/{entry}.npz' if split == 'train' else f'{volume_dir}/{entry}.npy.h5'
                record = dict(case_id=entry.split('_slice')[0], sample_id=entry, split=split,
                              input=path, target=path, input_key='image', target_key='label')
            records.append(record)
    result = {'task': args.task, 'root': str(root), 'records': records,
              'volume_layout': 'ZHW',
              'subject_identity_verified': False}
    with open(args.output, 'x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(f'Wrote {len(records)} explicitly assigned records')


if __name__ == '__main__':
    main()
