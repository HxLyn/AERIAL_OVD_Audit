#!/usr/bin/env python3
"""Fixed-S fixed-e coverage control for DIOR.

For each crop size c, center-crop a c x c window from the 800 x 800 DIOR image,
paste it at the same position on an 800 x 800 gray canvas, and keep only the
annotations whose center falls inside the crop (clipped to the crop). The input
short side S = 800 and the object pixel size are unchanged; only the real-content
coverage eta = (c/800)^2 changes.
"""
import argparse
import json
import os

from PIL import Image

GRAY = (128, 128, 128)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True,
                    help='DIOR root containing DIOR_val.json and JPEGImages-trainval')
    ap.add_argument('--out-root', required=True,
                    help='Output directory for the crop-control sets')
    ap.add_argument('--sizes', type=int, nargs='+', default=[640, 480, 320, 200])
    args = ap.parse_args()

    ann_path = os.path.join(args.root, 'DIOR_val.json')
    img_dir = os.path.join(args.root, 'JPEGImages-trainval')
    with open(ann_path) as f:
        base = json.load(f)
    cats = base['categories']
    by_img = {}
    for a in base['annotations']:
        by_img.setdefault(a['image_id'], []).append(a)

    for c in args.sizes:
        out = os.path.join(args.out_root, 'crop_c%d' % c)
        out_img = os.path.join(out, 'images')
        os.makedirs(out_img, exist_ok=True)
        x0 = (800 - c) // 2
        y0 = (800 - c) // 2
        images, anns = [], []
        kept = 0
        for im in base['images']:
            iid = im['id']
            name = im['file_name']
            src = os.path.join(img_dir, name)
            img = Image.open(src).convert('RGB')
            W, H = img.size
            crop = img.crop((x0, y0, x0 + c, y0 + c))
            canvas = Image.new('RGB', (W, H), GRAY)
            canvas.paste(crop, (x0, y0))
            dst_name = os.path.splitext(name)[0] + '.jpg'
            canvas.save(os.path.join(out_img, dst_name), quality=95)
            images.append(dict(id=iid, file_name=dst_name, width=W, height=H))
            for a in by_img.get(iid, []):
                bx, by, bw, bh = a['bbox']
                cx, cy = bx + bw / 2.0, by + bh / 2.0
                if not (x0 <= cx <= x0 + c and y0 <= cy <= y0 + c):
                    continue
                x1 = max(bx, x0)
                y1 = max(by, y0)
                x2 = min(bx + bw, x0 + c)
                y2 = min(by + bh, y0 + c)
                w, h = x2 - x1, y2 - y1
                if w < 2 or h < 2:
                    continue
                anns.append(dict(id=a['id'], image_id=iid,
                                 category_id=a['category_id'],
                                 bbox=[float(x1), float(y1), float(w), float(h)],
                                 area=float(w * h), iscrowd=0))
                kept += 1
        with open(os.path.join(out, 'DIOR_val.json'), 'w') as f:
            json.dump(dict(images=images, annotations=anns, categories=cats), f)
        print('c=%d eta=%.4f images=%d annotations=%d -> %s'
              % (c, (c / 800.0) ** 2, len(images), kept, out))


if __name__ == '__main__':
    main()
