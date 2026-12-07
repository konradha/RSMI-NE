"""Read-only L20 nonlocal age-pair audit, no simulator or RSMI imports.

python3 examples/pts_audit_bulk.py EXPLORATION WARM_MASK_DIR NH2020_SUPP_FIG_PDF
"""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import re
import zlib

import numpy as np


OUTPUT = Path(__file__).resolve().parents[1] / 'results/direct-pts-audit/bulk'
DRAWS = 20_000
# Campaign allowlist, native beta index, train-mask index, fixed cap, expected archive digest.
COHORTS = (
    ('l20-b2711-double-v1', '2.711111111111', 0, 8, 11_000_000, 'd6d8ad2476edae426a48ad94c1a324aa992d7b3a61d505795f324009f61ba87d'),
    ('l20-b305-production-v1', '3.05', 9, 9, 60_000_000, 'f1ec9cb1dc837d58e9be4914dfc0b3cfb5760ece2f4e2ce995a0bc3e03261dca'),
)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load(path):
    return json.loads(path.read_text())


def table(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (OUTPUT/name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n'); w.writeheader(); w.writerows(rows)


def composition(states):
    return all(np.all(np.count_nonzero(states == v, axis=1) == n) for v, n in enumerate((2000, 2400, 3600)))


def aging(exploration, root, protocol, b):
    """Independent numerical re-evaluation from parent means, not from already pooled intervals."""
    beta = protocol['betas'][b]; k = protocol['parents']; cand, old = (protocol[key][b] for key in ('candidate','older'))
    physical = load(root/'physical/plan.json'); assert physical['move'] == 'local' and physical['parent_age_pairs'][b] == [cand,old]
    path = root/'evidence/parent-means.csv'; records = [r for r in table(path) if r['beta'] == beta]
    lags = protocol['lags'][b]; ids = sorted({int(r['parent_id']) for r in records}); assert len(ids) == k and len(records) == 8*k
    data = {(int(r['parent_age']), int(r['sweep']), int(r['parent_id'])): (float(r['mean_Q']),float(r['mean_energy_per_site'])) for r in records}
    cols = [[data[old,t,i][m] - data[cand,t,i][m] for i in ids] for m in (0,1) for t in lags]
    cols += [[data[a,lags[-1],i][0] for i in ids] for a in (cand,old)]
    a = np.stack(cols, axis=1); mean = a.mean(axis=0); se = a.std(ddof=1,axis=0)/np.sqrt(k)
    rng = np.random.default_rng(440100+b); zmax = np.empty(DRAWS)
    for i in range(0,DRAWS,500):
        means = a[rng.integers(k,size=(500,k))].mean(axis=1)
        zmax[i:i+500] = np.abs((means-mean)/se).max(axis=1)
    critical = np.quantile(zmax,.95,method='higher'); lo,hi = mean-critical*se, mean+critical*se
    interval_path = root/'evidence/intervals.csv'
    assert sha(interval_path) == sha(exploration/'runs/l20-final-verification'/root.name/'intervals.csv')
    rows = [r for r in table(interval_path) if r['beta']==beta]; assert len(rows)==10
    for n,r in enumerate(rows):
        margin = .005 if 4<=n<8 else .05
        decision = 'PASS' if -margin<lo[n] and hi[n]<margin else 'FAIL' if hi[n]<-margin or lo[n]>margin else 'INCONCLUSIVE'
        assert np.allclose([mean[n],se[n],critical,lo[n],hi[n]], [float(r[v]) for v in ('mean','parent_se','critical','lo95_simultaneous','hi95_simultaneous')],rtol=0,atol=2e-12)
        assert decision == r['outcome']
    verdict = next(v for v in load(root/'evidence/verdict.json')['by_beta'] if v['beta']==beta)
    return dict(candidate=cand, older=old, physical_lags=lags, gate=verdict['verdict'], parents=k,
                count_pass=sum(r['outcome']=='PASS' for r in rows), exceptions=[r for r in rows if r['outcome']!='PASS'],
                bootstrap_critical=float(critical), parent_means_sha256=sha(path), intervals_sha256=sha(interval_path), verdict_sha256=sha(root/'evidence/verdict.json'))


def reference(pdf, paper, comparisons):
    # Redigitize the relevant warm markers from the original artwork, not a local-time table.
    assert sha(pdf) == 'ae52359d8ff76e33d33e911e046e82ffe2c6954039f0da29d8c900e8a648064d'
    stream = zlib.decompress(pdf.read_bytes().split(b'stream\n',1)[1].split(b'\nendstream',1)[0]).decode('latin1')
    series = stream.split('(Non-local, )Tj',1)[1].split('( = 20)Tj',1)[1].split('q\n10 0 0 10',1)[0]
    # Only use the two in-scope anchors; at 3.05, clearly label extrapolation, not interpolation.
    markers = []
    for x, y in ((2242.5,1115), (2518,1284.5)):
        assert re.search(fr'1 J\n{x:g} {y:g} m\n{x:g} {y:g} l\nS', series)
        markers.append(dict(x=x,y=y,beta=1+(x-888)/850.5,tau=10**((y-375)*8/1475)))
    left,right = markers
    for cell in comparisons:
        beta=float(cell['beta']); frac=(beta-left['beta'])/(right['beta']-left['beta']); v=left['tau']*(right['tau']/left['tau'])**frac
        local=next(r for r in table(paper/'dynamics_tau.csv') if r['beta']==cell['beta'])
        observed_local_figures=[r for r in table(paper/'comparison-tau.csv') if r['beta']==cell['beta']]
        cell['paper_comparison']=dict(s4_nonlocal_log_linear_sweeps=v, supported_interpolation=0<=frac<=1,
            method='interpolation in beta of log(tau)' if 0<=frac<=1 else 'warm-anchor extrapolation only; not a measured or bracketed paper value',
            cap_over_s4_value=cell['cap']/v, archived_local_physical_tau=float(local['tau']),
            archived_local_ci95=[float(local['tau_ci_low']),float(local['tau_ci_high'])], archived_local_comparison_figures=observed_local_figures)
    return dict(source='https://arxiv.org/html/2003.02872v2#S0.F4a',figure='NH 2020 supplemental Fig. S4 (non-local, L=20), not main Fig. 3',
                file=pdf.name,pdf_sha256=sha(pdf),warm_marker_centers_and_calibrated_coordinates=markers,
                calibration='beta = 1 + (x-888)/850.5; log10(tau) = (y-375)*8/1475, native PDF space before 0.1 transform.',
                local_tables_sha256={f:sha(paper/f) for f in ('comparison-tau.csv','dynamics_tau.csv')})


def audit(exploration, masks, record, pairs, parent_rows):
    study,beta,b,g,cap,expected_sha=record; root=exploration/'runs'/study
    protocol=load(root/'design/protocol.json'); assert max(map(float,protocol['betas']))<=3.05 and protocol['betas'][b]==beta
    verdict=load(root/'evidence/verdict.json'); plan_path=root/'probe/plan.json'; plan=load(plan_path)
    assert plan['move']=='nonlocal' and plan['L']==20 and plan['seed']==protocol['prep_seed']
    gate=aging(exploration,root,protocol,b); cand,old,k=gate['candidate'],gate['older'],gate['parents']; assert gate['count_pass']==10 and gate['gate']=='PASS'
    head_path=root/'probe/batch-00000000/head.json'; head=load(head_path)
    assert head['plan_sha256']==sha(plan_path)==verdict['prep_plan_sha256'] and sha(head_path)==verdict['head_sha256']['probe'][head_path.parent.name]
    times=[]; snapshots={}; parent_ids=None; files={}
    for filename in head['snapshots']:
        mark=int(filename[:20]); times.append(mark)
        if mark<cand: continue
        path=head_path.parent/filename; assert sha(path)==path.stem.split('-')[1]; files[mark]=filename
        with np.load(path,allow_pickle=False) as z:
            assert int(z['sweep'])==mark and str(z['plan_sha256'])==sha(plan_path)
            sel=np.flatnonzero(z['betas']==beta); sel=sel[np.argsort(z['ids'][sel])]; ids=z['ids'][sel]
            assert len(np.unique(ids))==k and np.array_equal(ids,z['parent_ids'][sel])
            if parent_ids is None: parent_ids=ids
            assert np.array_equal(ids,parent_ids); state=z['states'][sel]&3; assert state.shape==(k,8000) and composition(state)
            snapshots[mark]=state
    # Production endpoint batches stop at candidate age, hence never supply a postcandidate lag.
    prod=root/f'prod-{b:02}'; pplan=load(prod/'plan.json'); assert pplan['move']=='nonlocal' and pplan['sweeps']==[cand]
    heads=list(sorted(prod.glob('batch-*/head.json'))); assert len(heads)==(pplan['chains']+pplan['width']-1)//pplan['width']
    for h in heads:
        ph=load(h); assert ph['plan_sha256']==sha(prod/'plan.json') and max(int(n[:20]) for n in ph['snapshots'])==cand
    sample_path=root/f'samples/beta-{b:02}.npz'; sample_json=load(sample_path.with_suffix('.json'))
    assert sha(sample_path)==expected_sha==sample_json['endpoint_sha256'] and int(sample_json['validated_diagnostic_parents'])==k
    with np.load(sample_path,allow_pickle=False) as z:
        assert str(z['beta'])==beta and int(z['nonlocal_sweeps'])==cand and str(z['verdict_sha256'])==gate['verdict_sha256']
        ids=np.column_stack((z['chain_seed'],z['chain_id'])); seeds,counts=np.unique(ids[:,0],return_counts=True)
        assert len(np.unique(ids,axis=0))==len(ids)==16384 and dict(zip(seeds.tolist(),counts.tolist()))=={plan['seed']:k,pplan['seed']:16384-k}
        states=z['species'].reshape(16384,8000); assert all(composition(chunk) for chunk in np.array_split(states,64))
        assert np.array_equal(ids[:k,1],parent_ids) and np.array_equal(states[:k],snapshots[cand])
    mask=masks/f'g{g:02}.npy'; groups=np.load(mask,allow_pickle=False); assert len(groups)==len(ids) and (groups<2).sum()==8192
    ages=sorted(snapshots); assert ages[0]==cand and ages[-1]==old
    # Each observable is one matched pair per parent. Identical bootstrap draws across all lags at this beta.
    age_pairs=sorted(itertools.combinations(ages,2),key=lambda p:p[1]-p[0]); columns=[]
    for a,c in age_pairs:
        x,y=snapshots[a],snapshots[c]; same=np.count_nonzero((x!=0)&(x==y),axis=1); q=(same-2340)/3660; columns.append(q)
        for i,s,v in zip(parent_ids,same,q): parent_rows.append(dict(beta=beta,seed=plan['seed'],parent_id=int(i),origin=a,end=c,lag=c-a,same_occupied_species=int(s),Q=v))
    q=np.stack(columns,axis=1); avg=q.mean(axis=0); se=q.std(ddof=1,axis=0)/np.sqrt(k); draws=np.empty((DRAWS,len(avg)))
    rng=np.random.default_rng(890100+g)
    for i in range(0,DRAWS,500): draws[i:i+500]=q[rng.integers(k,size=(500,k))].mean(axis=1)
    intervals=np.quantile(draws,[.025,.975],axis=0); below=draws<=np.exp(-1)
    for j,(a,c) in enumerate(age_pairs):
        pairs.append(dict(beta=beta,origin=a,end=c,nonlocal_lag=c-a,parents=k,mean_Q=avg[j],parent_se=se[j],
                          pointwise_boot_lo95=intervals[0,j],pointwise_boot_hi95=intervals[1,j],bootstrap_draws_below_1_over_e=int(below[:,j].sum())))
    first=age_pairs[0][1]-age_pairs[0][0]; assert np.all(below[:,0]) and avg[0] < np.exp(-1)
    return dict(study=study,beta=beta,gate=gate,cap=cap,exact_twice_candidate=2*cand,cap_minus_exact_double=cap-2*cand,
                cap_over_twice_candidate=cap/(2*cand),composition_vac_A_B=[2000,2400,3600],independent_export_ids=len(ids),
                export_seed_counts={str(s):int(n) for s,n in zip(seeds,counts)},export_sha256=expected_sha,
                train_parents=int((groups<2).sum()),train_mask_sha256=sha(mask),probe_head_sha256=sha(head_path),probe_plan_sha256=sha(plan_path),
                protocol_sha256=sha(root/'design/protocol.json'),probe_committed_sweep_marks=times,eligible_snapshots=files,
                production_batches_checked=len(heads),postcandidate_production_frames=0,nonlocal_parent_boot_seed=890100+g,
                short_lag_limit='Q(0)=1 exactly; first nonzero retained post-admission lag is already below 1/e. Do not interpolate from zero.',
                positive_lags=[c-a for a,c in age_pairs],tau_bracket_sweeps=[0,first],tau_lower_endpoint_open=True,
                bootstrap_draws_with_same_bracket=int(below[:,0].sum()),cap_over_empirical_tau_upper=cap/first)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('exploration','warm_masks','s4_pdf'): ap.add_argument(name,type=Path)
    args=ap.parse_args(); OUTPUT.mkdir(parents=True,exist_ok=True); pairs=[]; parents=[]
    cells=[audit(args.exploration,args.warm_masks,record,pairs,parents) for record in COHORTS]
    root=args.exploration/'runs'/COHORTS[1][0]; original=aging(args.exploration,root,load(root/'design/protocol.json'),8)
    assert original['gate']=='INCONCLUSIVE' and 2*original['candidate']==cells[0]['gate']['candidate'] and 2*original['older']==cells[0]['gate']['older']
    paper=reference(args.s4_pdf,args.exploration/'results/l20-paper',cells)
    save('nonlocal-lags.csv',pairs); save('nonlocal-parent-pairs.csv',parents)
    receipt=dict(scope='Offline warm archive audit. No dynamics, GPU, training or paid work.',
                 nonlocal_Q='[same occupied origin species count - 2340] / [6000 - 2340]. First crossing of mean Q <= exp(-1).',
                 assumption='Aging PASS supports, but cannot prove, stationary nonlocal bulk dynamics for t0 >= candidate. One bulk sweep = 8000 attempted swaps, not one cavity sweep.',
                 bootstrap='20000 PCG64 paired-parent percentile draws per beta, same parent resamples across lags. Intervals pointwise, not shape/cadence uncertainty.',
                 cells=cells,excluded_original_2711=original,paper=paper)
    (OUTPUT/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print([(c['beta'],c['tau_bracket_sweeps'],c['cap_over_empirical_tau_upper']) for c in cells])


if __name__=='__main__': main()
