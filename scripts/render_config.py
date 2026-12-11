#!/usr/bin/env python3
"""Render the FAIR1M zero-shot config template.

Required environment variables:
    AERIAL_OVD_ROOT
    AERIAL_OVD_DATA
    AERIAL_OVD_BASE_CONFIG
"""
import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / 'code' / 'configs' / 'fair_zs_lae1m_800.template.py'
DEFAULT_OUT = ROOT / 'code' / 'configs' / 'fair_zs_lae1m_800.py'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(DEFAULT_OUT))
    args = ap.parse_args()

    root = os.environ.get('AERIAL_OVD_ROOT')
    data = os.environ.get('AERIAL_OVD_DATA')
    base = os.environ.get('AERIAL_OVD_BASE_CONFIG')
    if not root or not data or not base:
        raise SystemExit('Set AERIAL_OVD_ROOT, AERIAL_OVD_DATA and AERIAL_OVD_BASE_CONFIG.')
    if not Path(base).exists():
        raise SystemExit('AERIAL_OVD_BASE_CONFIG does not exist: %s' % base)

    text = TEMPLATE.read_text(encoding='utf-8')
    text = text.replace("'@ROOT@'", repr(os.path.abspath(root)))
    text = text.replace("'@DATA@'", repr(os.path.abspath(data)))
    text = text.replace("'@BASE_CONFIG@'", repr(os.path.abspath(base)))
    Path(args.out).write_text(text, encoding='utf-8')
    print('wrote', args.out)


if __name__ == '__main__':
    main()
