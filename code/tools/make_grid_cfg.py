"""Render a grid evaluation config: patch dataset root, annotation file, image prefix and test short side.

Used for the protocol matrix (family x dataset x S x fill). The base config must contain a
FixScaleResize step in its test pipeline; the script refuses to write a config otherwise.

usage:
    python tools/make_grid_cfg.py --base <cfg.py> --scale 1280 \
        --data-root <synth_dir> --ann-file DIOR_val.json --img-prefix images/ \
        --out <out.py> --tag dior_s1280_gray_d05
"""
import argparse

from mmengine.config import Config


def patch_dataset(ds, scale, data_root, ann_file, img_prefix):
    ds = dict(ds)
    ds['data_root'] = data_root
    ds['ann_file'] = ann_file
    ds['data_prefix'] = dict(img=img_prefix)
    n = 0
    for step in ds.get('pipeline', []):
        if step.get('type') == 'FixScaleResize':
            step['scale'] = (scale, 1600)
            n += 1
    if n == 0:
        raise SystemExit('no FixScaleResize in dataset pipeline -- refusing to write')
    return ds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True)
    ap.add_argument('--scale', type=int, required=True)
    ap.add_argument('--data-root', required=True)
    ap.add_argument('--ann-file', default='DIOR_val.json')
    ap.add_argument('--img-prefix', default='images/')
    ap.add_argument('--out', required=True)
    ap.add_argument('--tag', required=True)
    args = ap.parse_args()

    cfg = Config.fromfile(args.base)

    for key in ('test_dataloader', 'val_dataloader'):
        dl = cfg.get(key)
        if dl is None or 'dataset' not in dl:
            continue
        ds = dl['dataset']
        if 'datasets' in ds:
            ds['datasets'] = [
                patch_dataset(x, args.scale, args.data_root, args.ann_file,
                              args.img_prefix) for x in ds['datasets']
            ]
        else:
            dl['dataset'] = patch_dataset(ds, args.scale, args.data_root,
                                          args.ann_file, args.img_prefix)

    ann_abs = args.data_root.rstrip('/') + '/' + args.ann_file
    for key in ('test_evaluator', 'val_evaluator'):
        ev = cfg.get(key)
        if ev is None:
            continue
        if isinstance(ev, (list, tuple)):
            for e in ev:
                e['ann_file'] = ann_abs
                e['outfile_prefix'] = '/tmp/grid_%s' % args.tag
        else:
            ev['ann_file'] = ann_abs
            ev['outfile_prefix'] = '/tmp/grid_%s' % args.tag

    cfg.dump(args.out)
    print('wrote %s  scale=%d  data_root=%s' % (args.out, args.scale, args.data_root))


if __name__ == '__main__':
    main()
