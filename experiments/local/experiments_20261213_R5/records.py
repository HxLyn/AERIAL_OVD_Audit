from pathlib import Path
import re,csv,json,datetime,math,hashlib
A=Path(__file__).resolve().parent;E=A/'evidence';L=E/'logs';R=A/'run_records';R.mkdir(exist_ok=True)
def qc_csv():
 n=0
 for p in sorted((A/'tables').glob('*.csv')):
  a=list(csv.reader(p.open()));b=list(csv.reader((E/'tables'/p.name).open()));assert len(a)==len(b) and a[0]==b[0]
  for left,right in zip(a,b):
   assert len(left)==len(right)
   for x,y in zip(left,right):
    if x!=y:assert math.isclose(float(x),float(y),rel_tol=0,abs_tol=1e-9),(p,x,y)
  n+=len(a)-1
 print(n,'rows checked against server tables')
qc_csv();rows=list(csv.DictReader((E/'r5_registry.csv').open()));assert len(rows)==38
jobs={};stamp={};run_id=lambda t:'R5-20261213-'+t
for log in L.iterdir():
 if not re.fullmatch(r'(?:g|p1g|early|overlap)\d',log.name):continue
 for line in log.read_text().splitlines():
  parts=line.split()
  if len(parts)==2:tag=parts[1];gpu=log.name[-1];start=parts[0]
  elif len(parts)==4 and parts[2]=='start':tag=parts[3];gpu=parts[1];start=parts[0]+'+08:00'
  else:continue
  assert tag not in jobs;jobs[tag]=log.name,gpu,start
assert len(jobs)==38
items={'dota_paired':('PRIMARY','d','fixed tile analysis; prefix resampling only'),'dota_strata':('DIAGNOSTIC','d','not an independent split'),'partition':('SECONDARY','vocfull','fixed DIOR predictions'),'vocabulary':('SECONDARY','voc','target-class scoring only'),'canvas':('SECONDARY',('zs','lft'),'combined canvas and padding differences'),'vis':('DIAGNOSTIC','vis','local val conversion only'),'cap':('SECONDARY','d','same export; YOLO and 1152 are archived predictions'),'oracle':('DIAGNOSTIC','never','archived 1024 and 1152; not deployable'),'r4_replay':('DIAGNOSTIC','never','not third-party reproduction')}
ledger=['schema_version: "1.0"','contract_version: "2.0"','ledger_id: R5-20261213','experiment_plan_id: JPRS-R5-jobs','status: DRAFT','entries:']
refs={}
for name,(typ,stem,meaning) in items.items():
 ids=[run_id(r['tag']) for r in rows if r['tag'].startswith(stem)];refs[name]=ids
 if name in ['cap','r4_replay','oracle']:ids=ids+['cpu-'+name]
 ledger.extend([f'  - result_id: {name}',f'    claim_scope: {json.dumps(meaning)}',f'    result_type: {typ}','    source_type: OBSERVED_RUN','    evidence_label: EXECUTED_LOCAL','    plan_id: JPRS-R5-jobs','    run_ids: '+json.dumps(ids),'    source_locators: [evidence/r5_registry.csv, evidence/stats, evidence/prediction_registry.csv]','    output_locators: [tables/'+name+'.csv]','    metric_or_measurement_definition: REPORT_R5.md','    value_locator: tables/'+name+'.csv','    uncertainty_or_variability: REPORT_R5.md','    verification_status: PENDING','    publication_claim_allowed: false','    restriction_reason: internal audit; sources and release review pending'])
ledger.extend(['missing_evidence: [independent scenes, original sampling distances, third-party reproduction]','verified_by_orchestrator: false'])
(A/'integrity.yaml').write_text('\n'.join(ledger)+'\n')
track=[]
for x in rows:
 t=x['tag'];worker,g,start=jobs[t];log='../evidence/logs/'+t+'.log';text=(L/(t+'.log')).read_text(errors='replace');assert x['command'] in text and x['exit']=='0'
 ver=re.search(r'PyTorch: (\S+)',text).group(1);seed=x['trainseed'] or '20261213';end=x['completed'];elapsed=(datetime.datetime.fromisoformat(end)-datetime.datetime.fromisoformat(start)).total_seconds();assert elapsed>0
 track.append([t,worker,g,start,end,round(elapsed,2),x['image_count'],ver,x['exit']]);cfg='../evidence/cfg/'+Path(x['cfg']).name
 outputs=['../evidence/stats/'+t+'.json','../evidence/bootstrap/'+t+'.npz'];assert all((R/k).exists() for k in outputs)
 result=[name for name in refs if run_id(t) in refs[name]]
 record=f'''schema_version: "1.0"
contract_version: "2.0"
run_id: {run_id(t)}
experiment_plan_id: JPRS-R5-jobs
plan_version: R4-supplementary-checklist
experiment_mode: COMPUTATIONAL_AI
run_status: SUCCEEDED
execution_claim: true
started_at: "{start}"
ended_at: "{end}"
responsible_role: authorized SSH execution on project host
inputs:
  input_locators: [../evidence/r5_registry.csv, ../evidence/inputs.sha]
  source_or_protocol_locators: [../REPORT_R5.md, ../evidence/score.py]
  configuration_locators: [{cfg}]
execution:
  actual_command_or_procedure_locator: {log}
  environment_or_instrument_locator: {log}
  software_or_instrument_versions: [torch-{ver}, pycocotools-{x['eval']}]
  seeds: [{seed}]
  nondeterminism_notes: [deterministic GPU kernels not assumed]
hardware_evidence:
  discovery_source: READ_ONLY_SCAN
  evidence_locator: ../scan.txt
  read_only_command: nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv
  command_output_locators: [../scan.txt]
  confirmation_status: PENDING
  confirmation_locator: null
evidence:
  log_locators: [{log}, ../evidence/logs/{worker}, ../evidence/logs/watch]
  output_locators: {json.dumps(outputs)}
  checkpoint_locators: [{x['checkpoint']}]
  checksums_or_stable_ids: [{x['pred_sha']}, {x['gt_sha']}, {x['ck_sha']}, {x['cfg_sha']}]
  warnings: [see original runtime log]
  primary_observation_available: true
simulation:
  usage: NONE
  result_claim_allowed: false
termination_reason: exit zero and checked scoring
integrity_ledger_entry_ids: {json.dumps(result)}
'''
 (R/(t+'.yaml')).write_text(record)
with (A/'timing.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['tag','worker','gpu','start','end','elapsed_s','images','torch','exit']);w.writerows(sorted(track,key=lambda r:r[3]))
print(len(track),'inference records',min(x[3] for x in track),max(x[4] for x in track))

