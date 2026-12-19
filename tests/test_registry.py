"""Validate the dump registry shipped with the release."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / 'metadata' / 'DUMP_REGISTRY.csv'
REQUIRED = {
    'dump_id', 'checkpoint', 'dataset', 'split', 'short_side', 'd', 'fill',
    'max_dets', 'pred_cap', 'file', 'status', 'checkpoint_sha256',
    'prompt_mode', 'split_file',
}


def main():
    rows = list(csv.DictReader(REGISTRY.open(encoding='utf-8')))
    assert rows, 'registry is empty'
    assert REQUIRED.issubset(rows[0]), REQUIRED - set(rows[0])
    ids = [r['dump_id'] for r in rows]
    assert len(ids) == len(set(ids)), 'duplicate dump_id'
    by_id = {r['dump_id']: r for r in rows}
    zs = by_id['fair1m_zs_lae1m_800']
    assert zs['status'].startswith('verified'), zs['status']
    assert zs['checkpoint_sha256'].startswith('f7eb68d6'), zs['checkpoint_sha256']
    assert 'archived control' in by_id['fair1m_ctrl_800']['status']
    print('registry OK:', len(rows), 'rows')


if __name__ == '__main__':
    main()


def test_legacy_test_registry():
    main()
