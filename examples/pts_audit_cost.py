"""Independent arithmetic replay of the warm L40S fixtures; not a job launcher."""
import csv
import json
from pathlib import Path
from statistics import median

ROOT=Path(__file__).resolve().parents[1]/'results'
OUT=ROOT/'direct-pts-audit'
BETAS={'2.711111111111':(11_000_000,5_518_336),'3.05':(60_000_000,29_758_208)}
WIDTH=128*8*2

def write(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def summary(rows, time_col):
    res=[]
    for key in [*BETAS,'both']:
        for label,lo,hi in [('R<=5',1,5),('R6-7',6,7),('R1-7',1,7)]:
            ix=[r for r in rows if (key=='both' or str(r['beta'])==key) and lo<=r['R']<=hi]; h=sum(r[time_col] for r in ix)
            if not ix:continue
            res.append(dict(beta=key,stage=label,cell_count=len(ix),one_card_elapsed_hours=h,compute_usd=sum(r['cost_usd'] for r in ix),longest_cell_hours=max(r[time_col] for r in ix)))
    return res

def original():
    pts=ROOT/'direct-pts-pilot'; ledger=[]
    snapshots=json.loads((pts/'references.json').read_text()); assert set(r['beta'] for r in snapshots)==set(BETAS)
    with (pts/'gpu/throughput.csv').open() as f:
        public={(r['beta'],int(r['R'])):float(r['attempts_per_s']) for r in csv.DictReader(f) if r['device']=='L40S' and r['fixture']=='admitted-ref-and-permutation' and r['batch']=='2048'}
    with (pts/'gpu/L40S.jsonl').open() as f:
        for line in f:
            if 'admitted-ref-and-permutation' not in line:continue
            r=json.loads(line)
            if r['batch']!=WIDTH:continue
            b=r['beta'];R=r['r'];N=sum(x*x+y*y+z*z<=R*R for z in range(-R,R+1) for y in range(-R,R+1) for x in range(-R,R+1)); assert N==r['n']
            cap,prep=BETAS[b]; assert r['attempts_per_rep']==256*WIDTH
            aps=r['attempts_per_rep']/median(r['kernel_seconds']);assert abs(aps/public[b,R]-1)<1e-12
            copied=r['attempts_per_rep']/median(r['e2e_seconds'])
            price=json.loads((OUT/'platform.json').read_text())['comparison_sandbox']['hour_usd']
            h=WIDTH*N*cap/aps/3600
            ledger.append(dict(beta=b,R=R,N_cav=N,chains=WIDTH,cap=cap,bulk_prep=prep,cap_over_bulk=cap/prep,attempts_per_chain=N*cap,attempts_per_cell=WIDTH*N*cap,measured_card_attempts_per_s=aps,nominal_per_chain_aps=aps/WIDTH,measured_fraction_accepted=r['acceptance_fraction'],kernel_hours=h,cost_usd=h*price,copy_every_256_hours=WIDTH*N*cap/copied/3600,exact_2x_prep_hours=WIDTH*N*2*prep/aps/3600,source='ec484a4199 L40S.jsonl warm fixtures: median of 3 x 256 attempts/chain CUDA-event samples at B2048; no production observations'))
    assert len(ledger)==14 and len({(r['beta'],r['R']) for r in ledger})==14
    write(OUT/'original-kernel-cells.csv',ledger);aggreg=summary(ledger,'kernel_hours');write(OUT/'original-kernel-stages.csv',aggreg)
    print(*[r for r in aggreg if r['beta']=='both'],sep='\n')

if __name__=='__main__': original()
