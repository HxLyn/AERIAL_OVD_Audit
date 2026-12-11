"""Template for the true LAE-1M zero-shot run on FAIR1M val.

Render this file with `scripts/render_config.py` before running.  The generated
config inherits the project's generated zero-shot base config, which contains
the LAE-DINO model definition.  The base config is not redistributed because it
contains the full LAE-1M training metadata.

Expected generated AP: 34.39 (dump `fair1m_zs_lae1m_800.pkl`).
"""
ROOT = '@ROOT@'
DATA = '@DATA@'

_base_ = ['@BASE_CONFIG@']

load_from = ROOT + '/weights/lae_dino_swint_lae1m-28ca3a15.pth'
work_dir = ROOT + '/p0_evals/fair_zs_lae1m_800'

test_dataloader = dict(
    batch_size=1,
    dataset=dict(
        ann_file='split_20261103/val.json',
        backend_args=None,
        data_prefix=dict(img='images/'),
        data_root=DATA + '/FAIR1M',
        metainfo=dict(
            classes=(
                'A220', 'A321', 'A330', 'A350', 'ARJ21',
                'Baseball Field', 'Basketball Court', 'Boeing737',
                'Boeing747', 'Boeing777', 'Boeing787', 'Bridge', 'Bus',
                'C919', 'Cargo Truck', 'Dry Cargo Ship', 'Dump Truck',
                'Engineering Ship', 'Excavator', 'Fishing Boat',
                'Football Field', 'Intersection', 'Liquid Cargo Ship',
                'Motorboat', 'Passenger Ship', 'Roundabout', 'Small Car',
                'Tennis Court', 'Tractor', 'Trailer', 'Truck Tractor',
                'Tugboat', 'Van', 'Warship', 'other airplane', 'other ship',
                'other vehicle',
            )),
        pipeline=[
            dict(backend_args=None, type='LoadImageFromFile'),
            dict(keep_ratio=True, scale=(800, 1333), type='FixScaleResize'),
            dict(type='LoadAnnotations', with_bbox=True),
            dict(
                meta_keys=(
                    'img_id', 'img_path', 'ori_shape', 'img_shape',
                    'scale_factor', 'text', 'custom_entities',
                ),
                type='PackDetInputs'),
        ],
        return_classes=True,
        test_mode=True,
        type='CocoDataset'),
    drop_last=False,
    num_workers=2,
    persistent_workers=False,
    sampler=dict(shuffle=False, type='DefaultSampler'))

test_evaluator = dict(
    ann_file=DATA + '/FAIR1M/split_20261103/val.json',
    backend_args=None,
    format_only=True,
    metric='bbox',
    outfile_prefix=ROOT + '/p0_evals/fair_zs_lae1m_800/dump',
    type='CocoMetric')
