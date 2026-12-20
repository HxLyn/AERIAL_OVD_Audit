"""Check existing matched-summary arithmetic, without rerunning bootstrap or AP."""
from pathlib import Path
import json, math
root=Path(__file__).resolve().parents[1]
data=json.loads((root/'evidence/matched_RESULTS.json').read_text(encoding='utf8'))
count=0
for cell in data['cells'].values():
    for group in cell['summaries'].values():
        if 'selected' not in group:
            continue
        selected=group['selected']['point']
        for key,result in group.items():
            if key.startswith('gain_vs_'):
                fixed=group['fixed_'+key.removeprefix('gain_vs_')]['point']
                assert math.isclose(selected-fixed,result['point'],rel_tol=0,abs_tol=1e-9)
                count+=1
assert count>0
print('PASS',count,'matched point-estimate identities. Archived intervals are not regenerated.')
