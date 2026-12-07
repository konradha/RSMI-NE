"""Join actual warm L40S event/cursor data with the exact literal-cap work. No cloud calls."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median
from pts_audit_cost import OUT,WIDTH,summary,write


def main(log,cadence,price,observed_cap_ckpt=None):
    with log.open() as f:raw=[json.loads(line) for line in f if line.strip()]
    tim={(x['b'],x['r']):x for x in raw if x.get('kind')=='timing'}
    assert len(tim)==14
    cadence_rows=[v for v in raw if v.get('kind')=='cadence']
    if not cadence_rows or any(v['target_seconds']!=cadence for v in cadence_rows):raise ValueError('missing/mismatched real checkpoint-cadence measurement')
    old={(row['beta'],int(row['R'])):row for row in csv.DictReader((OUT/'original-kernel-cells.csv').open())}
    sav={(r['beta'],int(r['R'])):int(r['conditional_saved_sweeps']) for r in csv.DictReader((OUT/'stopping/savings.csv').open()) if r['mode']=='strict'}
    res=[]
    for (b,r),x in sorted(tim.items()):
        beta=x['beta'];row=old[beta,r];n=x['n'];cap=int(row['cap']);a=WIDTH*cap*n
        assert x['batch']==WIDTH and x['attempts']==x['sweeps']*n*WIDTH and x['completed_attempt_histogram']=={str(n*x['sweeps']):WIDTH}
        kg=x['attempts']/x['kernel_seconds'];w_short=x['attempts']/x['resident_wall_seconds'];w=w_short;s_measured=x['sweeps'];c=x['checkpoint_write_seconds'];read=x['checkpoint_read_seconds'];v=x['chain_ns_quantiles']
        z=[k for k in cadence_rows if k['beta']==beta and k['r']==r]
        if z:
            w=sum(k['measured_attempts'] for k in z)/sum(k['resident_wall_seconds'] for k in z)
            kg=sum(k['measured_attempts'] for k in z)/sum(k['kernel_seconds'] for k in z)
            c=median(k['durable_write_seconds'] for k in z);read=median(k['read_seconds'] for k in z)
            s_measured=sum(k['end_sweep']-k['start_sweep'] for k in z)
        h=a/w/3600
        record=dict(beta=beta,R=r,N_cav=n,parents=128,centers_per_parent=8,starts=2,cap_sweeps=cap,attempts_per_chain=cap*n,attempts_per_cell=a,attempts_per_chain_observed=n*s_measured,chain_count_observed=WIDTH,measured_sweeps=s_measured,historical_kernel_aps=float(row['measured_card_attempts_per_s']),historical_kernel_hours=float(row['kernel_hours']),audited_short_resident_aps=w_short,audited_kernel_aps=kg,audited_resident_aps=w,audited_per_chain_aps=w/WIDTH,short_run_active_gpu_ms_p05=v[1]/1e6,short_run_active_gpu_ms_p50=v[2]/1e6,short_run_active_gpu_ms_p95=v[3]/1e6,short_run_fraction_accepted=x['accepted']/x['attempts'],kernel_hours=a/kg/3600,resident_hours=h,checkpoint_cadence_s=cadence,checkpoint_write_s=c,checkpoint_read_s=read)
        n_ck=math.ceil(h*3600/cadence);gross=h+n_ck*c/3600
        record.update(checkpoints_est=n_ck,through_cap_hours=gross,cost_usd=gross*price,through_cap_hourly_tariff=price,cell_wall_min=gross*60,redo_on_interrupt_s=cadence,conditional_early_hrs_saved=sav[beta,r]*WIDTH*n/w/3600,late_bank_extra_hours_if_needed=3*gross,source=('continuous width-2048 at operating cadence' if z else 'width-2048 warm per-cell benchmark plus observed forced-checkpoint cost')+'; measured resident wall, same R and beta; no restart assumed')
        if observed_cap_ckpt is not None:record['stress_all_cells_ckpt_hours']=h+n_ck*max(c,observed_cap_ckpt)/3600
        res.append(record)
    write(OUT/'resident-cells.csv',res);write(OUT/'resident-stages.csv',summary(res,'through_cap_hours'))
    print(*[a for a in summary(res,'through_cap_hours') if a['beta']=='both'],sep='\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('log',type=Path);p.add_argument('--cadence',required=True,type=float);p.add_argument('--usd-per-hour',required=True,type=float);p.add_argument('--largest-full-checkpoint',type=float);args=p.parse_args();main(args.log,args.cadence,args.usd_per_hour,args.largest_full_checkpoint)
