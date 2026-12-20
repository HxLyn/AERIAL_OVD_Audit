"""Verify the finite-sum identity using the existing full-query AP arrays.

This is an arithmetic check of a manuscript equation. No new inference,
training, statistical resampling or empirical hypothesis test is performed.
"""
from pathlib import Path
from itertools import combinations
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
data = json.loads((ROOT / 'evidence/balanced_input.json').read_text(encoding='utf-8'))
models = ['lft', 'zs', 'itc', 'ota']
d = data['cells']['padded']
dev, test = [np.array([d[part][model] for model in models]).T for part in ['dev', 'test']]
report = dict(equation='eq:assignment', new_experiment=False, comparisons={})
for name, groups in [('original12', np.array(data['groups'])-1),
                     ('complete15504', np.array(list(combinations(range(20), 5))))]:
    choices = dev[groups].mean(axis=1).argmax(axis=1)
    weights = np.zeros((4, 20))
    for group, choice in zip(groups, choices):
        weights[choice, group] += 1 / (len(groups) * len(group))
    direct = float(test[groups].mean(axis=1)[np.arange(len(groups)), choices].mean())
    expanded = float((weights * test.T).sum())
    error = abs(direct - expanded)
    assert error < 1e-10
    assert np.max(np.abs(weights.sum(axis=0) - .05)) < 1e-12
    report['comparisons'][name] = dict(selected_ap=direct, expanded_ap=expanded,
        absolute_error=error, category_weight_error=float(np.max(np.abs(weights.sum(0)-.05))),
        fixed_means=test.mean(axis=0).tolist(), development_fixed=models[dev.mean(0).argmax()],
        weights=weights.tolist())
assert report['comparisons']['original12']['fixed_means'] == report['comparisons']['complete15504']['fixed_means']
report['status'] = 'PASS'
(ROOT / 'qa').mkdir(exist_ok=True)
(ROOT / 'qa/assignment-check.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
print('PASS. Equation reproduced both existing task means within 1e-10 AP points.')
