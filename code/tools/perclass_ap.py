"""Per-class COCO AP from an mmdet prediction dump, grouped by an OV split.

One evaluation over the full 20-class DIOR vocabulary is enough for every
base/novel split: the splits only partition classes, they do not change the
detections. This script runs a single COCOeval and then averages per-class AP
over each split's base and novel sets.

Class mapping uses the dump's own ``label_names`` when present, so it does not
rely on the dataset's label index happening to equal the category id order.

Usage
-----
    python tools/perclass_ap.py --ann /path/DIOR_val.json \
        --pkl dumps/ov_dior_ckpt.pkl --splits /path/ov_splits/splits.json \
        --out analysis/ov_baseline_20261118 --tag _ckpt
"""
import argparse
import contextlib
import io
import json
import os
import pickle

import numpy as np


def _as_np(x):
    if hasattr(x, 'detach'):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def load_dets(pkl):
    with open(pkl, 'rb') as f:
        obj = pickle.load(f)
    if isinstance(obj, dict):
        obj = [obj]
    print('[dbg] dump: list of %d records' % len(obj))

    dets, n_skip = [], 0
    for item in obj:
        if not isinstance(item, dict):
            n_skip += 1
            continue
        pi = item.get('pred_instances')
        if pi is None:
            n_skip += 1
            continue
        boxes = _as_np(pi['bboxes']).reshape(-1, 4)
        scores = _as_np(pi['scores']).reshape(-1)
        labels = _as_np(pi['labels']).reshape(-1).astype(int)
        names = pi.get('label_names')
        img_id = int(item['img_id'])
        for k in range(boxes.shape[0]):
            x1, y1, x2, y2 = [float(v) for v in boxes[k]]
            if x2 <= x1 or y2 <= y1:
                continue
            dets.append(dict(image_id=img_id, label=int(labels[k]),
                             name=(names[k] if names is not None else None),
                             bbox=[x1, y1, x2 - x1, y2 - y1],
                             score=float(scores[k])))
    if n_skip:
        print('[warn] %d records without pred_instances skipped' % n_skip)
    print('[dbg] first det:', {k: v for k, v in dets[0].items() if k != 'bbox'})
    return dets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ann', required=True)
    ap.add_argument('--pkl', required=True)
    ap.add_argument('--splits', default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--tag', default='')
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    dets = load_dets(args.pkl)

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    coco_gt = COCO(args.ann)
    cats = coco_gt.loadCats(coco_gt.getCatIds())
    name2id = {c['name']: c['id'] for c in cats}
    id_order = sorted(name2id.values())
    id2name = {c['id']: c['name'] for c in cats}

    n_named, n_idx = 0, 0
    for d in dets:
        if d.get('name') is not None:
            cid = name2id.get(d['name'])
            if cid is None:                     # detector class not in the ann
                d['category_id'] = -1
                continue
            d['category_id'] = cid
            n_named += 1
        else:
            d['category_id'] = id_order[d['label']]
            n_idx += 1
    dets = [d for d in dets if d['category_id'] > 0]
    print('[ok] %d detections (%d resolved by name, %d by index)'
          % (len(dets), n_named, n_idx))

    with contextlib.redirect_stdout(io.StringIO()):
        dt = coco_gt.loadRes(dets)
        E = COCOeval(coco_gt, dt, 'bbox')
        E.evaluate()
        E.accumulate()

    prec = E.eval['precision']                # (T, R, K, A, M)
    max_det_idx = E.params.maxDets.index(100)
    rows = []
    for k, cid in enumerate(E.params.catIds):
        p = prec[:, :, k, 0, max_det_idx]
        ap_all = -1.0 if (p == -1).all() else float(np.mean(p[p > -1]))
        ap50 = float(np.mean(prec[0, :, k, 0, max_det_idx]))
        ap75 = float(np.mean(prec[5, :, k, 0, max_det_idx]))
        rows.append(dict(cat_id=cid, name=id2name[cid], AP=ap_all,
                         AP50=ap50, AP75=ap75))
    rows.sort(key=lambda r: -r['AP'])

    csv_path = os.path.join(args.out, 'per_class_ap%s.csv' % args.tag)
    with open(csv_path, 'w') as f:
        f.write('cat_id,name,AP,AP50,AP75\n')
        for r in rows:
            f.write('%d,%s,%.4f,%.4f,%.4f\n'
                    % (r['cat_id'], r['name'], r['AP'], r['AP50'], r['AP75']))

    print('\n=== per-class AP ===')
    for r in rows:
        print('  %2d %-28s AP %6.2f  AP50 %6.2f  AP75 %6.2f'
              % (r['cat_id'], r['name'], 100 * r['AP'], 100 * r['AP50'],
                 100 * r['AP75']))
    print('  %-31s AP %6.2f'
          % ('MEAN', 100 * np.mean([r['AP'] for r in rows])))

    if args.splits:
        splits = json.load(open(args.splits))
        by_name = {r['name']: r for r in rows}
        out = {}
        print('\n=== base / novel split summary ===')
        print('%-10s %6s %9s %9s %9s' % ('split', 'n_nov', 'AP_base',
                                         'AP_novel', 'AP_overall'))
        for sname, info in splits.items():
            nov = [n for n in info['novel'] if n in by_name]
            base = [n for n in info['base'] if n in by_name]
            ap_n = float(np.mean([by_name[n]['AP'] for n in nov])) if nov else 0.0
            ap_b = float(np.mean([by_name[n]['AP'] for n in base])) if base else 0.0
            ap_o = float(np.mean([by_name[n]['AP'] for n in nov + base]))
            out[sname] = dict(n_novel=len(nov), n_base=len(base),
                              AP_base=ap_b, AP_novel=ap_n, AP_overall=ap_o,
                              novel={n: by_name[n]['AP'] for n in nov})
            print('%-10s %6d %9.2f %9.2f %9.2f'
                  % (sname, len(nov), 100 * ap_b, 100 * ap_n, 100 * ap_o))
        p = os.path.join(args.out, 'ov_split_summary%s.json' % args.tag)
        with open(p, 'w') as f:
            json.dump(out, f, indent=2)
        print('\n[wrote]', p)

    print('[wrote]', csv_path)


if __name__ == '__main__':
    main()
