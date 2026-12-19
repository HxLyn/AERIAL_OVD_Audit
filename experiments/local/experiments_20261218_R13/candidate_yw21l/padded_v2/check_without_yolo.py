"""Exploratory removal analysis from retained paired AP, without new inference."""
from pathlib import Path
import hashlib
import itertools
import json
import numpy as np

root = Path(__file__).resolve().parent
source = root / 'verified' / 'paired_ap.npz'
data = np.load(source)
names = ['L-ft', 'L-zs', 'World-v2.1-L', 'ITC', 'OTA', 'World-S']
q = np.array(list(itertools.combinations(range(20), 5)))

def choose(x):
    return np.argmax(x >= x.max(axis=-1, keepdims=True) - 1e-10, axis=-1)

def evaluate(side, indices):
    dev = data[f'dev{side}'][0][:, indices]
    test = data[f'test{side}'][:, :, indices]
    selected = choose(dev[q].mean(1))
    default = int(choose(data['dev800'][0][:, indices].mean(0)))
    counts = np.zeros((20, len(indices)))
    np.add.at(counts, (q.ravel(), np.repeat(selected, 5)), 1)
    policy = (test * counts).sum((1, 2)) / q.size
    gain = policy - test[:, :, default].mean(1)
    return selected, {
        'models': [names[i] for i in indices],
        'default': names[indices[default]],
        'selected_counts': np.bincount(selected, minlength=len(indices)).tolist(),
        'fixed_AP': float(test[0, :, default].mean()),
        'policy_AP': float(policy[0]),
        'gain': float(gain[0]),
        'ci95': np.quantile(gain[1:], [.025, .975]).tolist(),
    }

out = {'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
       'scope': 'Post-test exploratory removal analysis, fixed dev selection, existing 2000 paired test draws. No new inference or manuscript edit.',
       'results': {}}
for side in (400, 800):
    for include_ota in (False, True):
        remaining = [0, 1, 3] + ([4] if include_ota else [])
        removed_sel, result = evaluate(side, remaining)
        for label, indices in [('S', [0, 1, 5, 3] + ([4] if include_ota else [])),
                               ('L', [0, 1, 2, 3] + ([4] if include_ota else []))]:
            full_sel, full = evaluate(side, indices)
            changes = int(np.sum(np.array(indices)[full_sel] != np.array(remaining)[removed_sel]))
            result[f'changes_vs_{label}'] = changes
            assert changes == 0
            assert abs(result['policy_AP'] - full['policy_AP']) < 1e-10
            assert result['default'] == full['default']
        out['results'][f'{len(remaining)}_{side}'] = result
(root / 'without_yolo.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
print(json.dumps(out, indent=2))
