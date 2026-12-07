"""Cost the 2048-start grid at its actual width. Censored depths are never imputed."""
import csv
from decimal import Decimal
from pathlib import Path
import json

D=Path(__file__).resolve().parents[1]/'results/direct-pts-pilot'

def main():
    with (D/'pilot.csv').open() as f: pilots=list(csv.DictReader(f))
    with (D/'gpu/throughput.csv').open() as f:
        rates={(row['device'],Decimal(row['beta']),int(row['R']),int(row['batch'])):row for row in csv.DictReader(f) if int(row['batch']) in (32,2048)}
    prices=json.loads((D/'gpu/admission.json').read_text())['all_in_price_usd_per_hour']; rows=[]; summaries=[]
    for device,price in prices.items():
        for p in pilots:
            key=device,Decimal(p['beta']),int(p['R'])
            rate=rates[(*key,2048)]; pilot_rate=rates[(*key,32)]
            eq=int(p['t_eq']) if p['t_eq'] else None; N=int(p['N_cav']);cap=int(p['planned_cap']);price=float(price)
            row=dict(device=device,beta=p['beta'],R=int(p['R']),N=N,start_chains=2048,fixture=rate['fixture'],pilot_decision=p['status'],t_eq=eq,cap=cap,batch2048_kernel_aps=float(rate['attempts_per_s']),batch2048_copy_inclusive_aps=float(rate['e2e_attempts_per_s']))
            row.update(measured_cpu_wall_s_per_start_to_cap=p['mean_cpu_wall_seconds'],measured_cpu_attempts_per_s=p['cpu_attempts_per_s'],batch32_kernel_per_start_aps=float(pilot_rate['per_chain_attempts_per_s']),batch32_copy_per_start_aps=float(pilot_rate['per_chain_e2e_attempts_per_s']))
            for label,metric in [('kernel','per_chain_attempts_per_s'),('copy','per_chain_e2e_attempts_per_s')]:
                row['projected_batch32_s_per_start_to_cap_'+label]=N*cap/float(pilot_rate[metric])
                row['projected_batch2048_s_per_start_to_cap_'+label]=N*cap/float(rate[metric])
            for k,depth in [('cap',cap),('four_cap',4*cap),('four_at_pilot_teq',4*eq if eq else None),('teq_one_million',4_000_000)]:
                for basis,col in [('kernel','batch2048_kernel_aps'),('copies','batch2048_copy_inclusive_aps')]:
                    seconds=2048*N*depth/row[col] if depth else None;row[k+'_'+basis+'_gpu_h']=None if seconds is None else seconds/3600;row[k+'_'+basis+'_usd']=None if seconds is None else seconds/3600*price
            rows.append(row)
        for k,desc,subset in [('cap','admitted reference cells, to diagnostic cap',[r for r in rows if r['device']==device and r['pilot_decision']!='reference not released']),('four_at_pilot_teq','only cells with pilot t_eq, four samples',[r for r in rows if r['device']==device and r['t_eq']]),('cap','all requested cells, diagnostic cap (cold timing fixtures only)',[r for r in rows if r['device']==device]),('four_cap','all requested cells, four snapshots IF t_eq equals cap',[r for r in rows if r['device']==device]),('teq_one_million','sensitivity: all cells IF t_eq=1M, four snapshots',[r for r in rows if r['device']==device])]:
            s=dict(device=device,scenario=desc,cells=len(subset),tariff_per_gpu_hour=price)
            for axis in ['kernel_gpu_h','kernel_usd','copies_gpu_h','copies_usd']:
                s[axis]=sum(r[k+'_'+axis] for r in subset)
            summaries.append(s)
    for path,data in [('cost-by-cell.csv',rows),('cost.csv',summaries)]:
        with (D/path).open('w') as f:w=csv.DictWriter(f,fieldnames=data[0].keys());w.writeheader();w.writerows(data)
    if len(rows)!=56:raise RuntimeError('Missing batch-2048 measurements: partial projection not a 28-cell estimate per device')
    print(*[s for s in summaries if 'all requested cells' in s['scenario']],sep='\n')

if __name__=='__main__':main()
