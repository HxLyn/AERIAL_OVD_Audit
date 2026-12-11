#!/usr/bin/env python3
"""A4: inject GT boxes for DOTAv2 cross-scale instances and measure recoverable AP.

Replicates the g0 protocol (score>=0.3, IoU>=0.5, maxDets=100, COCO bbox AP)
and extends the injection from the 1,081 one-scale candidates to the 8,294
instances missed at both scales, decomposed into no-box / low-IoU / wrong-class.
"""
import argparse
import csv
import json

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def xyxy_to_xywh(b):
    return [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ax1, ay1, ax2, ay2 = (a[:, i][:, None] for i in range(4))
    bx1, by1, bx2, by2 = (b[:, i][None, :] for i in range(4))
    ih = np.maximum(0, np.minimum(ax2, bx2) - np.maximum(ax1, bx1))
    iw = np.maximum(0, np.minimum(ay2, by2) - np.maximum(ay1, by1))
    inter = ih * iw
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / np.maximum(area_a + area_b - inter, 1e-9)


def evaluate(coco, results):
    if not results:
        return 0.0
    dt = coco.loadRes(results)
    e = COCOeval(coco, dt, 'bbox')
    e.evaluate()
    e.accumulate()
    e.summarize()
    return float(e.stats[0]) * 100.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gt', required=True)
    ap.add_argument('--pkl', required=True)
    ap.add_argument('--instances', required=True)
    ap.add_argument('--score-thr', type=float, default=0.0)
    ap.add_argument('--match-thr', type=float, default=0.3)
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    import mmengine
    coco = COCO(args.gt)
    anns = {a['id']: a for a in coco.dataset['annotations']}
    dump = mmengine.load(args.pkl)

    # per-image predictions (label is 0-based; category = label + 1)
    base_results = []
    dets = {}
    dets_match = {}
    for s in dump:
        iid = int(s['img_id'])
        pi = s['pred_instances']
        boxes = np.asarray(pi['bboxes'].tolist() if hasattr(pi['bboxes'], 'tolist')
                           else pi['bboxes'], dtype=np.float32).reshape(-1, 4)
        scores = np.asarray(pi['scores'].tolist() if hasattr(pi['scores'], 'tolist')
                            else pi['scores'], dtype=np.float32)
        labels = np.asarray(pi['labels'].tolist() if hasattr(pi['labels'], 'tolist')
                            else pi['labels'], dtype=np.int64)
        keep = scores >= args.score_thr
        boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
        dets[iid] = (boxes, scores, labels)
        for b, sc, lab in zip(boxes, scores, labels):
            base_results.append(dict(image_id=iid, category_id=int(lab) + 1,
                                     bbox=xyxy_to_xywh(b), score=float(sc)))
        keep_m = np.asarray(pi['scores'].tolist()
                            if hasattr(pi['scores'], 'tolist')
                            else pi['scores'], dtype=np.float32) >= args.match_thr
        mb = np.asarray(pi['bboxes'].tolist()
                        if hasattr(pi['bboxes'], 'tolist')
                        else pi['bboxes'], dtype=np.float32).reshape(-1, 4)
        ml = np.asarray(pi['labels'].tolist()
                        if hasattr(pi['labels'], 'tolist')
                        else pi['labels'], dtype=np.int64)
        dets_match[iid] = (mb[keep_m], ml[keep_m])

    print('baseline results', len(base_results))
    base_ap = evaluate(coco, base_results)
    print('baseline AP %.2f' % base_ap)

    rows = list(csv.DictReader(open(args.instances)))
    mm = [r for r in rows if r['combo'] == 'miss_miss']
    only_a = [r for r in rows if r['combo'] == 'only_a']
    print('miss_miss', len(mm), 'only_a', len(only_a))

    def inject(subset, score):
        out = list(base_results)
        for r in subset:
            a = anns[int(r['gt_id'])]
            out.append(dict(image_id=int(a['image_id']),
                            category_id=int(a['category_id']),
                            bbox=[float(x) for x in a['bbox']],
                            score=float(score)))
        return out

    # sanity: reproduce the published +1.17 on the 1,081 one-scale candidates
    ap_onlya = evaluate(coco, inject(only_a, 1.0))
    print('only_a injected AP %.2f  delta %+.2f' % (ap_onlya, ap_onlya - base_ap))

    ap_mm = evaluate(coco, inject(mm, 1.0))
    print('miss_miss injected AP %.2f  delta %+.2f' % (ap_mm, ap_mm - base_ap))

    # classify miss_miss on side B
    no_box, low_iou, wrong_cls = [], [], []
    dbg = 0
    for r in mm:
        a = anns[int(r['gt_id'])]
        iid = int(a['image_id'])
        mboxes, mlabels = dets_match[iid]
        gt = np.asarray(a['bbox'], dtype=np.float32)
        gt_xyxy = np.array([gt[0], gt[1], gt[0] + gt[2], gt[1] + gt[3]],
                           dtype=np.float32)[None, :]
        ious = iou_matrix(gt_xyxy, mboxes)[0]
        same = mlabels == (int(a['category_id']) - 1)
        best_same = float(ious[same].max()) if same.any() else 0.0
        best_other = float(ious[~same].max()) if (~same).any() else 0.0
        if dbg < 5:
            print('dbg gt_id=%s csv_iou_b=%s computed=%.3f'
                  % (r['gt_id'], r['iou_b'], best_same))
            dbg += 1
        if best_other >= 0.5:
            wrong_cls.append(r)
        elif best_same <= 0.0:
            no_box.append(r)
        else:
            low_iou.append(r)
    print('decomp: no_box %d low_iou %d wrong_cls %d'
          % (len(no_box), len(low_iou), len(wrong_cls)))
    for name, subset in (('no_box', no_box), ('low_iou', low_iou),
                         ('wrong_cls', wrong_cls)):
        if subset:
            a2 = evaluate(coco, inject(subset, 1.0))
            print('%s injected AP %.2f  delta %+.2f'
                  % (name, a2, a2 - base_ap))

    if args.out:
        with open(args.out, 'w') as f:
            json.dump(dict(baseline=base_ap, only_a=ap_onlya,
                           miss_miss=ap_mm,
                           counts=dict(no_box=len(no_box),
                                       low_iou=len(low_iou),
                                       wrong_cls=len(wrong_cls))), f, indent=1)
        print('wrote', args.out)


if __name__ == '__main__':
    main()
