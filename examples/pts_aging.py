"""Offline enrollment only; replay the published 10-endpoint gate on the pinned cold forks.

Usage: python3 examples/pts_aging.py /path/to/lattice-exploration
No dynamics, model training, export generation, or reserve-state decoding.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np

from opening_inputs import ROOT, ROSTER, dump, require, sha

RESULTS = ROOT / 'results'
STUDY = 'l20-b320-b340-128x2-500m-aging-v1'
PAPER = 'results/l20-paper-intermediate'
BETAS = ('3.20', '3.40')
AGES = (300_000_000, 500_000_000)
LAGS = (1_000_000, 10_000_000, 100_000_000, 1_000_000_000)
GATE_SHA = '1d8afeb5ae5a2fd987ef20baf0e145600c72dc67faacf1f984155f614dbfbb98'
HEAD_SHA = {'prep': 'f57c83b4c1d71ccba492344dbf5b3505bbd894d39e7e113f1548e573e178f8d9',
            'local-all': '21aca0db9fcee9aad8c502589682e0e5a92dd08d3a7645d7b0b1a378c8777bc0'}


def load(path):
    return json.loads(path.read_text())


def table(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def head_files(exploration, stage):
    run = exploration / 'runs' / STUDY
    root = run / ('paper-intermediate/local-all' if stage == 'local-all' else 'prep')
    pinned = exploration / PAPER / 'inputs'
    head = root / 'batch-00000000/head.json'
    require(sha(head) == sha(pinned / f'{stage}-head.json') == HEAD_SHA[stage], f'{stage}: wrong head')
    h = load(head)
    plan_hash = h['plan_sha256']
    require(sha(root / 'plan.json') == sha(pinned / f'{stage}-plan.json') == plan_hash, 'wrong plan')
    return ({int(s[:20]): head.parent / s for s in h['snapshots']}, plan_hash, load(root / 'plan.json'))


def snapshot(path, lag, plan_hash):
    require(sha(path) == path.stem.split('-')[1], f'{path.name}: archive digest')
    with np.load(path, allow_pickle=False) as z:
        require(int(z['sweep']) == lag and str(z['plan_sha256']) == plan_hash, f'{path.name}: lag or plan')
        return {k: z[k] for k in ('ids', 'parent_ids', 'betas', 'parent_age', 'parent_hash', 'states', 'energies')}


def group_status(statuses):
    return 'FAIL' if 'FAIL' in statuses else 'PASS' if all(x == 'PASS' for x in statuses) else 'INCONCLUSIVE'


def endpoints(rows):
    return [dict(observable=r['endpoint'], local_sweeps=int(r['local_sweep']),
                 mean=float(r['mean']), parent_se=float(r['parent_se']),
                 simultaneous_ci95=[float(r['lo95_simultaneous']), float(r['hi95_simultaneous'])],
                 margin=float(r['upper_margin']), decision=r['outcome']) for r in rows]


def decisions(rows):
    require(len(rows) == 10, 'expected exactly ten primary endpoints')
    return dict(paired_lag_Q=group_status([x['decision'] for x in rows[:4]]),
                paired_lag_energy_per_site=group_status([x['decision'] for x in rows[4:8]]),
                time_shape_at_four_lags=group_status([x['decision'] for x in rows[:8]]),
                both_terminal_Q=group_status([x['decision'] for x in rows[8:]]),
                full_gate=group_status([x['decision'] for x in rows]))


def warm(exploration):
    paper = exploration / 'results/l20-paper/campaign-audit.json'
    checks = load(paper)['checks']
    inputs = load(RESULTS / 'opening-mechanism/inputs.json')
    require(sha(ROSTER) == inputs['roster_sha256'], 'warm roster provenance')
    with np.load(ROSTER, allow_pickle=False) as z:
        ids, bidx, grp = z['ids'], z['beta_index'], z['group']
    cohorts = []
    for i in (8, 9):
        row = inputs['rows'][i]
        beta, study = row['beta'], row['source'].split('/')[0]
        root = exploration / 'runs' / study
        evidence = root / 'evidence/verdict.json'
        check = checks[study + '-diagnostics']
        require(check['complete'] and check['reproduced_verdict_sha256'] == sha(evidence), 'warm decision pin')
        archived = next(v for v in load(evidence)['by_beta'] if v['beta'] == beta)
        ints = root / 'evidence/intervals.csv'
        require(sha(ints) == sha(exploration / 'runs/l20-final-verification' / study / 'intervals.csv'), 'warm interval replay')
        rows = endpoints([r for r in table(ints) if r['beta'] == beta])
        summary = decisions(rows)
        require(summary['full_gate'] == archived['verdict'] == check['diagnostics'][beta] == 'PASS', 'warm audit verdict mismatch')
        archive = exploration / 'runs' / row['source']
        require(sha(archive) == row['archive_sha256'], 'warm endpoint archive checksum')
        sel = (bidx == i) & np.isin(grp, [0, 1])
        require(sel.sum() == 8192, 'warm TRAIN count')
        cohorts.append(dict(beta=beta, admitted=True, study=study, archived=archived, verdict_sha256=sha(evidence),
                            intervals_sha256=sha(ints), checks=summary, endpoints=rows, archive=row['source'],
                            archive_sha256=row['archive_sha256'], eligible_ids=dict(count=int(sel.sum()),
                            source='results/buffered-static-gate1/roster.npz', roster_sha256=sha(ROSTER),
                            expression=f'ids[(beta_index == {i}) & (group < 2)]',
                            sha256_little_endian_uint64_pairs_in_roster_order=hashlib.sha256(ids[sel].astype('<u8').tobytes()).hexdigest())))
    return cohorts, dict(campaign_audit_sha256=sha(paper), excluded_original_beta2711=checks['l20-b305-production-v1-diagnostics']['diagnostics']['2.711111111111'])


def cold(exploration, gate, audit):
    prep, prep_hash, prep_plan = head_files(exploration, 'prep')
    local, local_hash, local_plan = head_files(exploration, 'local-all')
    require(prep_plan['move'] == 'nonlocal' and local_plan['move'] == 'local' and local_plan['replicas'] == 1 and
            local_plan['source_plan_sha256'] == prep_hash and local_plan['parent_counts'] == [128, 128] and
            local_plan['betas'] == list(BETAS) and local_plan['parent_ages'] == list(AGES) and len(local) == 83, 'unexpected cold schedule')
    root = RESULTS / 'cold-frozen-transfer-320-340'
    prior = table(root / 'age-energy.csv')
    snapshots = {a: snapshot(prep[a], a, prep_hash) for a in AGES}
    for age, d in snapshots.items():
        require(np.array_equal(audit(20, d['states']), d['energies']), 'native prep energy')
        require(len(np.unique(d['ids'])) == 256 and np.array_equal(d['ids'], d['parent_ids']), 'prep parent identifiers')
    report = exploration / PAPER
    published = {(float(r['beta']), int(r['lag']), r['observable']): r for r in table(report / 'interim-aging.csv')}
    origin = snapshot(local[0], 0, local_hash)
    which = {}
    energy_rows = {}
    for beta in BETAS:
        for age in AGES:
            d = snapshots[age]
            rows = np.flatnonzero((origin['parent_age'] == age) & (origin['betas'] == beta))
            rows = rows[np.argsort(origin['parent_ids'][rows])]
            ix = np.flatnonzero(d['betas'] == beta)
            ix = ix[np.argsort(d['ids'][ix])]
            require(len(rows) == 128 and np.array_equal(origin['parent_ids'][rows], d['ids'][ix]), 'incorrect parent pairing')
            require(np.array_equal(d['states'][ix], origin['states'][rows]) and np.array_equal(d['energies'][ix], origin['energies'][rows]), 'fork zero differs from native preparation')
            hashes = [hashlib.sha256(s).hexdigest() for s in d['states'][ix]]
            require(np.array_equal(hashes, origin['parent_hash'][rows]), 'incorrect source-state hashes')
            which[beta, age] = rows
        energy_rows[beta] = {}
        y, o = (which[beta, a] for a in AGES)
        require(np.array_equal(origin['parent_ids'][y], origin['parent_ids'][o]), 'IDs differ between ages')
        values = (origin['energies'][y], origin['energies'][o], origin['energies'][o] - origin['energies'][y])
        for metric, raw in zip(('300M', '500M', 'paired_500_minus_300'), values):
            rec = next(r for r in prior if float(r['beta']) == float(beta) and r['metric'] == metric)
            mean = raw.mean() / 8000
            require(mean == float(rec['value']) and int(rec['n']) == 128, 'published energy differs from native means')
            energy_rows[beta][metric] = dict(mean=mean, published_pointwise_ci95=[float(rec['lo']), float(rec['hi'])])
    ref = origin['states'] & 3
    primary = {}
    for lag, path in local.items():
        d = origin if not lag else snapshot(path, lag, local_hash)
        require(all(np.array_equal(d[k], origin[k]) for k in ('ids','parent_ids','betas','parent_age','parent_hash')), 'local cohort changed')
        same = np.count_nonzero(((d['states'] & 3) == ref) & (ref != 0), axis=1)
        q = (same - 2340.) / (6000 - 2340.)
        e = d['energies'] / 8000.
        for b, beta in enumerate(BETAS):
            y, o = (which[beta, a] for a in AGES)
            for k, x in [('energy_per_site', e), ('overlap', q)]:
                delta = x[o] - x[y]
                published_row = published[float(beta), lag, k]
                require(np.isclose(delta.mean(), float(published_row['old_minus_young']), atol=1e-14, rtol=0) and
                        np.isclose(delta.std(ddof=1)/np.sqrt(128), float(published_row['paired_se']), atol=1e-14, rtol=0), 'published paired curve drift')
            if lag in LAGS:
                for age, ix in zip(AGES, (y, o)):
                    primary[b, age, lag] = origin['parent_ids'][ix], q[ix], e[ix]
    protocol = dict(betas=BETAS, lags=[list(LAGS)]*2, candidate=[AGES[0]]*2, older=[AGES[1]]*2, parents=128, replicas=[1, 1])
    # Use the actual frozen decision routine, not the paper's descriptive pointwise intervals.
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow('beta_index beta endpoint local_sweep parents children_per_age_per_parent mean parent_se critical lo95_simultaneous hi95_simultaneous lower_margin upper_margin outcome'.split())
    verdicts = gate.verdicts(protocol, primary, writer)
    intervals = list(csv.DictReader(io.StringIO(buffer.getvalue())))
    cohorts = []
    for beta, v in zip(BETAS, verdicts):
        rows = endpoints([r for r in intervals if r['beta'] == beta])
        summary = decisions(rows)
        require(v['verdict'] == summary['full_gate'], 'full verdict disagrees')
        energy_delta = energy_rows[beta]['paired_500_minus_300']['published_pointwise_ci95']
        eligible = v['verdict'] == 'PASS'
        ids = origin['parent_ids'][which[beta, AGES[-1]]].tolist()
        cohorts.append(dict(beta=beta, study=STUDY, admitted=eligible, checks=summary, endpoints=rows,
                            verdict=v, native_prep_energy_per_site=energy_rows[beta],
                            native_energy_paired_interval_inside_005=(-.005 < energy_delta[0] and energy_delta[1] < .005),
                            parent_seed=prep_plan['seed'], paired_parent_chain_ids=ids,
                            eligible_chain_ids=(ids if eligible else []), candidate_reference_age=AGES[-1]))
    provenance = dict(prep_head_sha256=HEAD_SHA['prep'], local_all_head_sha256=HEAD_SHA['local-all'],
                      prep_plan_sha256=prep_hash, local_all_plan_sha256=local_hash,
                      prep_corpus_sha256=local_plan['source_corpus_sha256'],
                      prep_snapshots={a:prep[a].name for a in AGES},
                      primary_snapshots={t:local[t].name for t in (0, *LAGS)},
                      validated_local_snapshots=len(local), matches_published_paired_curves_all_lags=True,
                      local_head_path=f'{PAPER}/inputs/local-all-head.json',
                      published_report=f'{PAPER}/README.md', published_report_sha256=sha(report/'README.md'),
                      published_curves=f'{PAPER}/interim-aging.csv', published_curves_sha256=sha(report/'interim-aging.csv'),
                      native_energy_summary='results/cold-frozen-transfer-320-340/age-energy.csv',
                      native_energy_summary_sha256=sha(root/'age-energy.csv'))
    return cohorts, provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exploration', type=Path, help='lattice-exploration repository with acquisition mirror in runs/')
    parser.add_argument('--out', type=Path, default=RESULTS / 'direct-pts-pilot/aging.json')
    args = parser.parse_args()
    repo = args.exploration.resolve()
    require(sha(repo/'production/gate.py') == GATE_SHA, 'unexpected gate implementation')
    sys.path.insert(0,str(repo))
    from production import gate
    from engine import audit
    warm_rows, warm_source = warm(repo)
    cold_rows, cold_source = cold(repo, gate, audit)
    cohorts = warm_rows + cold_rows
    dump(args.out, dict(scope='Operational age admission only, not proof of equilibrium; no new dynamics or training.',
        cold_prior_assessment='The completed cold publication reports descriptive pointwise paired intervals; neither the unassessed preparation nor diagnostic-only physical plan has a release verdict. Use the complete warm operational rule without dropping its terminal test.',
        rule='Within each beta: simultaneous two-sided 95% max-|z| parent bootstrap, 20,000 draws, fixed observed SEs, higher critical quantile, PCG64(440100 + within-study beta index). Pair older minus younger by parent, against own physical origin. Four Q and four H/site differences, then both absolute terminal Q means. Strict containment in ±.05 (Q) or ±.005 (H/site) passes; disjoint fails; overlap inconclusive. Require all ten PASS. No cross-beta coverage claim.',
        interpretation='Similar curves at two preparation ages can both retain memory. A 1/e crossing is not terminal equivalence to Q=0. The native preparation energy check is separate; its pointwise CI is not substituted for the ten-column family.',
        gate_source='lattice-exploration/production/gate.py:verdicts', gate_sha256=GATE_SHA,
        warm_source=warm_source, cold_source=cold_source, cohorts=cohorts,
        admitted_betas=[r['beta'] for r in cohorts if r['admitted']]))
    print([(r['beta'], r['checks']) for r in cohorts])


if __name__ == '__main__':
    main()
