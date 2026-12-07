"""CPU-only, read-only replay on exactly 14 warm pilot history archives; writes audit tables.
OPENBLAS_NUM_THREADS=1 python3 examples/pts_audit_stop_replay.py
"""
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import norm, t as student
from pts_audit_stop import (CAP, CONTRASTS, MARGIN, REPS, bin_edges, bootstrap, check,
                            check_frames, contrasts, decide, kill_verdict, looks, parent_weights)

ROOT = Path(__file__).resolve().parents[1]
IN = ROOT/'results/direct-pts-pilot/histories'
OUT = ROOT/'results/direct-pts-audit/stopping'
BETA = {8: '2.711111111111', 9: '3.05'}


def write_csv(name, rows):
    with (OUT/name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def interval(end, raw, a, b):
    p, q = np.searchsorted(end, (a, b))
    if end[p] != a or end[q] != b:
        raise ValueError(f'not an observed bin edge: {a},{b}')
    return np.average(raw[..., p+1:q+1], axis=-1, weights=np.diff(end[p:q+1]))


def frame_core(x, times):
    # Read actual fields, not time-bin means. Match spatial indices on the periodic torus.
    grid = x['sample_times']; idx = np.searchsorted(grid, times)
    if not np.array_equal(grid[idx], times):
        raise ValueError('Missing actual saved snapshot')
    sites = x['indices']; center = x['centers']; n = sites.shape[-1]
    delta = (np.array(np.unravel_index(sites, (20,)*3)) -
             np.array(np.unravel_index(center, (20,)*3))[..., None] + 10) % 20 - 10
    core = (delta**2).sum(axis=0) <= 1
    if not (core.sum(axis=-1) == 7).all():
        raise ValueError('Invalid seven-site periodic core')
    bits = np.unpackbits(np.take(x['fields'], idx, axis=3), count=n, axis=-1, bitorder='little')
    return (bits*core[:, :, None, None, :]).sum(axis=-1)/7


def suffix_eq(times, passing):
    return next((t for i, t in enumerate(times[1:], 1) if all(passing[u] for u in times[i-1:])), None)


def first_pair(times, passing):
    return next((t for t in times if passing.get(t//2) and passing[t]), None)


def precision(vals, weights):
    # vals[p,c] are terminal-half normalized overlaps (or same-center paired differences).
    # The balanced design has no undefined normalizations in the 14 actual archives.
    n, m = vals.shape
    if not np.isfinite(vals).all() or (n, m) != (8, 2):
        raise ValueError('Unbalanced/undefined pilot: prespecified balanced projection unavailable')
    by_parent = vals.mean(axis=1)
    point, (lo, hi), boot_se = bootstrap(by_parent, weights)
    within = vals.var(axis=1, ddof=1).mean()
    v = by_parent.var(ddof=1); raw_between = v-within/m
    # Truncate negative estimated parent variance, not measured center scatter.
    between = max(0., raw_between)
    model_se = np.sqrt((between+within/8)/128)
    grouped_se = np.sqrt(v/n)
    factor = model_se/grouped_se if grouped_se else 0.
    proj = boot_se*factor  # scale empirical cluster bootstrap SE; n=8 plug-in variance is noisy.
    z = norm.ppf(.975)+norm.ppf(.8)
    return dict(mean=point, measured_cluster_boot_se=boot_se, measured_cluster_boot_lo95=lo,
                measured_cluster_boot_hi95=hi, measured_group_se=grouped_se,
                raw_between_variance=raw_between, raw_within_variance=within,
                fitted_between=between,
                projected_anova_se_128x8=model_se, projected_boot_se_128x8=proj,
                projected_boot_lo95=point-(point-lo)*factor,
                projected_boot_hi95=point+(hi-point)*factor,
                projected_boot_se_no_center_gain=boot_se/4,
                projected_group_se_no_center_gain=grouped_se/4,
                mde80_projected_anova=z*model_se, mde80_projected_no_center_gain=z*grouped_se/4)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    diagnostic, cells, qtable, paired, frame_rows, savings = [], [], [], [], [], []
    quals = {}; source = {}; data = {}; ids = {}; observed = {}
    for b in CAP:
        weights = parent_weights(b, 8)
        for r in range(1, 8):
            base = dict(beta=BETA[b], R=r)
            path = IN/f'b{b:02}-R{r}.npz'
            source[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            with np.load(path, allow_pickle=False) as x:
                cap = int(x['sweeps']); end = x['bin_end']; raw = x['means'][..., 0]
                assert str(x['beta']) == BETA[b] and raw.shape == (8, 2, 2, len(end))
                assert np.all(np.diff(end)>0) and end[-1] == cap
                key = (x['ids'].tobytes(), x['centers'].tobytes())
                assert ids.setdefault(b, key) == key and np.unique(x['ids'], axis=0).shape[0] == 8
                n = x['indices'].shape[-1]; times = looks(cap); checks = {}; old = {}; bs = {}
                seen_frames = {}; strict = None; by_cap = None
                def frames(target):
                    if target not in seen_frames:
                        seen_frames[target] = check_frames(frame_core(x, target), weights)
                        frame_rows.append(dict(**base, t_eq=target[0], validated_at=target[-1],
                                               four_frame_contrasts_pass=seen_frames[target].passed))
                    return seen_frames[target]
                for t in times:
                    third = interval(end, raw, t//2, 3*t//4)
                    fourth = interval(end, raw, 3*t//4, t)
                    v, arms = contrasts(third, fourth); mu, ci, _ = bootstrap(v, weights)
                    arm_mu, arm_ci, _ = bootstrap(arms, weights)
                    h = student.ppf(.975, 7)*v.std(axis=0, ddof=1)/np.sqrt(8)
                    t_ci = np.stack((mu-h, mu+h)); old[t] = check(t_ci).passed
                    checks[t] = check(ci); bs[t] = checks[t].passed
                    for j, k in enumerate(CONTRASTS):
                        diagnostic.append(dict(**base, sweep=t, contrast=k, mean=mu[j],
                            bootstrap_lo95=ci[0,j], bootstrap_hi95=ci[1,j],
                            original_t_lo95=t_ci[0,j], original_t_hi95=t_ci[1,j],
                            reference_half=arm_mu[0], reference_lo95=arm_ci[0,0], reference_hi95=arm_ci[1,0],
                            permuted_half=arm_mu[1], permuted_lo95=arm_ci[0,1], permuted_hi95=arm_ci[1,1],
                            original_look_pass=old[t], bootstrap_look_pass=bs[t]))
                    if strict is None or strict.status in ('continue', 'provisional_continue'):
                        strict = decide(b, r, cap, t, checks, frames, bank=strict.teq if strict else None)
                    if by_cap is None or by_cap.status == 'continue':
                        by_cap = decide(b, r, cap, t, checks, frames, strict_kill=False)
                original = suffix_eq(times, old); sub = suffix_eq(times, bs)
                naive = first_pair(times, bs)
                reversal = lambda at, passing: bool(at and any(not passing[u] for u in times if u>at))
                quals[b,r] = bool(original); observed[b,r] = strict
                cells.append(dict(**base, observed_cap=cap, original_t_eq=original, bootstrap_suffix_eq=sub,
                    bootstrap_naive_first_two=naive, naive_later_boot_fail=reversal(naive, bs),
                    naive_later_t_fail=reversal(naive, old),
                    bootstrap_only_pass_looks=sum(bs[t] and not old[t] for t in times),
                    t_only_pass_looks=sum(old[t] and not bs[t] for t in times),
                    looks=len(times), early_with_frames=by_cap.teq if by_cap.status=='early_validated' else None,
                    validated_later_boot_fail=reversal(by_cap.at, bs), validated_later_t_fail=reversal(by_cap.at, old),
                    strict_status=strict.status, strict_end=strict.at, strict_t_eq=strict.teq,
                    strict_reason=strict.reason, optional_status=by_cap.status, optional_end=by_cap.at))
                for mode, decision in [('strict',strict),('optional_by_cap',by_cap)]:
                    early = decision.status == 'early_validated'
                    # No speculative speed-up for an unknown/late-only cell or a substituted/reversed early pass.
                    credit = bool(early and original and not reversal(decision.at, old) and not reversal(decision.at, bs))
                    sweeps_saved = cap-decision.at
                    savings.append(dict(**base, mode=mode, sites=n, short_pilot_cap=cap,
                        actual_stop=decision.at, actual_saved_sweeps=sweeps_saved,
                        actual_saved_attempts=32*n*sweeps_saved, budget_cap=CAP[b],
                        conditional_eligible=credit, conditional_end=decision.at if credit else CAP[b],
                        conditional_saved_sweeps=CAP[b]-decision.at if credit else 0,
                        conditional_saved_attempts=2048*n*(CAP[b]-decision.at) if credit else 0,
                        collection_extra_if_qualified_no_bank=3*CAP[b]))
                rand = x['q_rand']; assert np.all(rand<1)
                vals = (interval(end, raw, cap//2, cap).mean(axis=-1)-rand)/(1-rand)
                data[b,r] = vals
                qtable.append(dict(**base, original_pilot_equilibrium=bool(original),
                                   measured_terminal_cap=cap, **precision(vals,weights)))
        if b == 9:
            for i, j in itertools.combinations(range(1,6),2):
                rec = precision(data[b,i]-data[b,j], weights)
                bonf = (norm.ppf(1-.05/20)+norm.ppf(.8))*rec['projected_anova_se_128x8']
                paired.append(dict(beta=BETA[b], lower_R=i, upper_R=j,
                    original_pilot_both_equilibrium=quals[b,i] and quals[b,j], **rec,
                    mde80_projected_fwer10=bonf))
    for name, rows in [('checkpoint-contrasts.csv', diagnostic), ('replay.csv', cells),
                       ('savings.csv', savings), ('four-frame-validation.csv', frame_rows),
                       ('qhat-precision.csv', qtable), ('paired-decay.csv', paired)]:
        write_csv(name, rows)
    t_only = boot_only = 0
    for row in diagnostic:
        old = row['original_t_lo95'] >= -MARGIN and row['original_t_hi95'] <= MARGIN
        sub = row['bootstrap_lo95'] >= -MARGIN and row['bootstrap_hi95'] <= MARGIN
        t_only += bool(old and not sub)
        boot_only += bool(sub and not old)
    s = dict(original_parent_t_all_future_pass_cells=sum(quals.values()),
        bootstrap_all_future_pass_cells=sum(row['bootstrap_suffix_eq'] is not None for row in cells),
        naive_two_look_pass_cells=sum(row['bootstrap_naive_first_two'] is not None for row in cells),
        naive_later_boot_fail_cells=sum(row['naive_later_boot_fail'] for row in cells),
        naive_later_t_fail_cells=sum(row['naive_later_t_fail'] for row in cells),
        validated_early_cells=sum(row['early_with_frames'] is not None for row in cells),
        validated_later_boot_fail_cells=sum(row['validated_later_boot_fail'] for row in cells),
        validated_later_t_fail_cells=sum(row['validated_later_t_fail'] for row in cells),
        total_looks=sum(row['looks'] for row in cells),
        total_contrasts=len(diagnostic), bootstrap_only_pass_contrasts=boot_only, t_only_pass_contrasts=t_only,
        bootstrap_only_pass_looks=sum(row['bootstrap_only_pass_looks'] for row in cells),
        t_only_pass_looks=sum(row['t_only_pass_looks'] for row in cells),
        production_kill_verdict=kill_verdict(observed), seed='90731 + warm beta index', replicates=REPS,
        independent_unit='parent; paired center/start/time/radius, separate draws across beta',
        source_sha256=source, looks={BETA[b]:looks(c) for b,c in CAP.items()},
        bin_edges={BETA[b]:bin_edges(c) for b,c in CAP.items()})
    for mode in ('strict','optional_by_cap'):
        rows = [v for v in savings if v['mode']==mode]
        short = sum(v['short_pilot_cap']*32*v['sites'] for v in rows)
        long = sum(v['budget_cap']*2048*v['sites'] for v in rows)
        observed_saving = sum(v['actual_saved_attempts'] for v in rows)
        conditional_saving = sum(v['conditional_saved_attempts'] for v in rows)
        s[mode] = dict(short_archive_attempts=short, short_replay_saved=observed_saving,
            short_replay_fraction=observed_saving/short, projected_full_cap_attempts=long,
            conditional_saved=conditional_saving, conditional_fraction=conditional_saving/long)
    (OUT/'summary.json').write_text(json.dumps(s, indent=2)+'\n')
    print(json.dumps({k:v for k,v in s.items() if k not in ('source_sha256','looks','bin_edges')}, indent=2))


if __name__ == '__main__':
    main()
