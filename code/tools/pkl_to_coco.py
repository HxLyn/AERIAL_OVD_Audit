"""Convert an mmdet prediction pkl (list of dicts with pred_instances) to COCO results JSON."""
import argparse
import json

from perclass_ap import load_dets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ann', required=True)
    ap.add_argument('--pkl', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    with open(args.ann) as f:
        gt = json.load(f)
    name2id = {c['name']: int(c['id']) for c in gt['categories']}
    id_order = sorted(name2id.values())

    dets = load_dets(args.pkl)
    out = []
    for d in dets:
        name = d.get('name')
        if name is not None:
            cid = name2id.get(name)
        else:
            cid = id_order[d['label']]
        if cid is None:
            continue
        out.append(dict(image_id=int(d['image_id']), category_id=int(cid),
                        bbox=[float(v) for v in d['bbox']], score=float(d['score'])))
    with open(args.out, 'w') as f:
        json.dump(out, f)
    print('wrote', args.out, 'dets', len(out))


if __name__ == '__main__':
    main()
