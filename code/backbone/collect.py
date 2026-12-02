"""Read completed runs; do not count missing runs as zero or fill with literature."""
from pathlib import Path
import json,csv,sys
import numpy as np
from common import atomic_json
root=Path(sys.argv[1]);rows=[]
for p in sorted((root/'runs').glob('*/*/result.json')):
    d=json.loads(p.read_text());cfg=json.loads((p.parent.parent/'config.json').read_text());
    rows.append({'model':cfg['model'],'dataset':cfg['dataset'],'backbone_seed':cfg['seed'],'variant':d['variant'],'gate_seed':d['gate_seed'],'base':d['base'][0],'constant':d['constant'][0],'gate':d['gate'][0],'gate_minus_constant':d['gate'][0]-d['constant'][0],'gamma_gate':d['gamma_gate'],'gamma_constant':d['gamma_constant'],'source':str(p.relative_to(root))})
atomic_json(root/'completed_metrics.json',rows)
if rows:
    with (root/'completed_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(json.dumps({'completed_fusion_runs':len(rows),'expected_core_full_runs':54,'expected_core_ablation_runs':108,'literature_baseline_results':0}))
