"""Audit whether an evaluation split appears in the LAE-1M pretraining mix.

The LAE-1M mixture in mmdetection_lae/configs/_base_/datasets/
lae_1m_detection.py contains a per-dataset subset
(processed_LAE-1M_<DATASET>_train.json). If those images include the images
used for a downstream *validation* split, then any "zero-shot" or
"initialisation" number on that split measures memorisation, and any
fine-tuning comparison on it is confounded.

Image identity is compared by file basename, which is what the annotation
files use.

Usage
-----
    python check_pretrain_overlap.py --root /path/to/LAE-FOD
"""
import argparse
import json
import os

SETS = [
    # dataset dir, pretrain ann, train ann (relative to root/dir), val ann
    ('DOTAv2', 'processed_LAE-1M_DOTAv2_train.json',
     'DOTAv2_train.json', 'DOTAv2_val.json'),
    ('DIOR', 'processed_LAE-1M_DIOR_train.json',
     'processed_DIOR_train.json', 'DIOR_val.json'),
    ('FAIR1M', 'processed_LAE-1M_FAIR1M_train.json',
     'split_20261103/train.json', 'split_20261103/val.json'),
    ('RSOD', 'processed_LAE-1M_RSOD_train.json',
     'split_20261103/train.json', 'split_20261103/val.json'),
    ('Power-Plant', 'processed_LAE-1M_Power-Plant_train.json',
     'split_20261103/train.json', 'split_20261103/val.json'),
]


def image_set(path):
    with open(path) as f:
        d = json.load(f)
    return {os.path.basename(im['file_name']) for im in d['images']}, len(d['images'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True,
                    help='Root containing the LAE-FOD dataset directories')
    args = ap.parse_args()

    print('%-12s %9s %9s %9s %10s %10s %8s'
          % ('dataset', 'pretrain', 'train', 'val',
             'ovl(train)', 'ovl(val)', 'verdict'))
    rows = []
    for ds, pre, tr, va in SETS:
        d = os.path.join(args.root, ds)
        try:
            a, na = image_set(os.path.join(d, pre))
            c, nc = image_set(os.path.join(d, tr))
            b, nb = image_set(os.path.join(d, va))
        except FileNotFoundError as e:
            print('%-12s MISSING %s' % (ds, e.filename))
            continue
        otr, ova = len(a & c), len(a & b)
        verdict = 'CLEAN' if ova == 0 else ('LEAKED' if ova == nb else 'PARTIAL')
        print('%-12s %9d %9d %9d %6d(%4.1f%%) %4d(%4.1f%%) %8s'
              % (ds, na, nc, nb, otr, 100.0 * otr / nc, ova,
                 100.0 * ova / nb, verdict))
        rows.append(dict(dataset=ds, n_pretrain=na, n_train=nc, n_val=nb,
                         overlap_train=otr, overlap_val=ova, verdict=verdict))

    print('\nval overlap > 0 means: no "zero-shot" claim and no fine-tuning '
          'comparison on that split can be read as generalisation.')
    return rows


if __name__ == '__main__':
    main()
