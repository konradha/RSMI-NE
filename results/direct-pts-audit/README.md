# Direct PTS pre-launch audit: use the corrected resident engine, small radii first

**Launch with changes, only under separate production authorization.** Never use `ec484a4` as a campaign runner: its timing loop resets the chain, its RNG has an explicit within-cap cross-start alias, and it does not observe the literal terminal windows. The corrected L40S engine supports the proposed decision within a realistic budget. **One L40S, both β, R≤5: 5.845 active hours / $12.88 to reach the caps; R6–7 only if that gate passes: another 15.206 h / $33.51.** No production campaign launched. Only β=2.711111111111 and 3.05 were investigated. No RSMI or cold cohort experiment.

[Claim-by-claim ledger](claims.md) · [Independent replay of original event arithmetic](original-kernel-cells.csv) · [Measured resident rates, wall time and charge per cell](resident-cells.csv) · [Stage totals](resident-stages.csv) · [GPU receipt](gpu/receipt.json) · [Restart and stopping runbook](runbook.md).

### At the literal caps (not an equilibrium guarantee)

Each cell has 2,048 starts; each sweep attempts exactly N site pairs per start. Rates are **aggregate completed attempts per second**, including no-ops. On one card, GPU-h equals active elapsed hours for a cell. Old rate/cost: separately replayed median of three CUDA-event samples at B2048 and $2.1799/h. Revised rate: all observations in resident memory between outputs, exact width on 128 real parents and 8 real centers, mediate neither acceptance nor output using synthetic states. Revised wall/cost allows measured, durable 60s checkpoints at the audited **$2.2039/h** (3 GiB + 1 physical core); no refund for early stopping. β3.05 R7 rate is from two actual minute-long intervals (250,752 sweeps per chain); others from the per-cell 1,024–16,384 sweep measurement. Both are projections, not full-cap timing runs.

| β | R | N | Old kernel G/s | Old GPU-h | Revised resident G/s | Revised wall / GPU-h | Revised USD |
|---:|---:|---:|---:|---:|---:|---:|---:|
|2.711111|1|7|6.24|0.0070|4.77|0.0094|0.02|
|2.711111|2|33|6.24|0.0331|5.89|0.0356|0.08|
|2.711111|3|123|6.22|0.1237|6.47|0.1201|0.26|
|2.711111|4|257|6.40|0.2512|6.52|0.2492|0.55|
|2.711111|5|515|6.01|0.5366|6.62|0.4922|1.08|
|2.711111|6|925|6.26|0.9246|6.69|0.8739|1.93|
|2.711111|7|1,419|5.89|1.5072|6.06|1.4802|3.26|
|3.05|1|7|6.65|0.0359|4.75|0.0510|0.11|
|3.05|2|33|6.19|0.1819|5.93|0.1916|0.42|
|3.05|3|123|6.31|0.6652|6.48|0.6510|1.43|
|3.05|4|257|5.95|1.4735|6.54|1.3567|2.99|
|3.05|5|515|6.25|2.8132|6.61|2.6882|5.92|
|3.05|6|925|6.20|5.0933|6.72|4.7357|10.44|
|3.05|7|1,419|5.90|8.2036|6.07|8.1161|17.89|

**Old arithmetic:** 3.3834h/$7.38 + 18.4666h/$40.26 = 21.8500h/$47.63. R≤5: 6.1213h/$13.34, not 3h serial. **New full-cap:** 3.2605h/$7.19 + 17.7902h/$39.21 = 21.0508h/$46.39 (unrounded sums). Leading with the decisive β3.05 R≤5 costs 4.9384h/$10.88; the warm R≤5 adds 0.9065h/$2.00. Do not promise chronology beyond measured active resource time: queues, initialization, time for host-only analysis, preemptions, storage and egress are not included. With every cell first passing at its cap and no previously valid four-frame bank, post-cap collection could take an additional three caps (all-cell illustrative total ~84.2h/$185.6 rather than ~$46.4). Do not extend a failed cell to rescue the verdict. The [cost calculator](../../examples/pts_audit_forecast.py) prices $2,048 N T/v$ attempts-to-seconds plus a cell-specific save per started 60s; it does not price the old full-state PCIe roundtrip every 256 proposals.

### What was actually verified

- **Native physics and independent audit:** [long CPU trajectory and collision witnesses](correctness/audit.txt). At β3.05 R7 one actual L40S chain made 851,400,000 proposals / 600,000 sweeps in 229.27s including audits, with zero mismatches across 5,760 periodic full-lattice ΔE trials in 120 windows. Independently another real CPU parent made the same number of proposals in 36.46s, zero mismatches in 3,283 audited trials; these are distinct trajectories, not a byte-equality comparison on different inputs. Also 26,456 audited GPU qualification proposals over all 14 cells with high cursor tests, including 14 crossings of 2³². Distinct Philox input domains for 28,672 fixed stream ranks, known vectors, full exterior terms, exact 64-bit counters; not a claim that every short random variate is unique.
- **Direct per-chain measurement:** all 2,048 counters agreed with exactly `N × completed_sweeps` in every benchmark cell. Batch-finish speeds in the short runs ranged from 2.32 to 3.28M attempts/s per chain. Equal *work* is not equal *execution time*: β3.05 R1 active time p5/p95 was 28.1/42.3 ms; R7 was 444.9/478.6 ms. Device timer excludes waiting before the CTA is scheduled. [Timings and per-chain counters](gpu/resident.csv).
- **Durability:** two actual 60s periods at β3.05 R7, 2,048 chains; atomic v2 commits **1.191 / 0.866s**, restores **0.479 / 0.480s**. A fresh worker context restored a checkpoint and matched uninterrupted states, all counters, all bins and all fields. A separate Volume API read verified publication. Late-layout serialization of 20.97 MB (49 bins, 38 fields) took 0.974s on measured layout with repeated contents; this was not late dynamics. Projecting the worse of each cell's measured save or this stress duration for every save gives 21.14h across all cells; not a universal I/O ceiling. No actual provider preemption was induced. [Actual lifecycle](gpu/lifecycle.json), [current platform limits and rates](platform.json).
- **Audit spending:** one L40S Sandbox `sb-LnkBN6K4RH6OEmDArsDcr3`, terminated. Estimated compute $0.2345, <$0.335 even adding the full storage/traffic reservations to observed-duration compute; not a provider invoice. Admitted worst case $1.5693, below the $3 ceiling. No other paid work.
- **Cap and statistical power:** [actual nonlocal parent pairs](bulk/README.md), [strict stopping, power and savings](stopping/findings.txt), [replay on archived pilot](controller-replay.json), [replay on the independently downloaded real full-width GPU checkpoint](gpu-gate-replay.json), [replay checkpoint](replay/b8r1-durable-checkpoint.npz). The 2× bulk setting is a decision budget, not evidence that either time scale bounds a pinned cavity. With 128 parents, a prespecified β3.05 R1−R5 change of roughly 0.020–0.031 is conditionally detectable at 80% power, depending on center gain. Only R1 was equilibrated at β3.05 in the short pilot. Saving time by stopping only where the pilot supports it amounts to ~0.0092h / $0.02 at scale, and is not booked in the totals. At the real warm R1 benchmark, the new full-width controller also validated the preliminary bank at 512 sweeps (T=128).

**Kill statement:** If at β=3.05 with the 60M cap the two starts do not converge for every R≤5, direct PTS on NH at L=20 is declared dead **under this specified protocol**. Evaluate all five mandatory radii at their literal terminal windows, even if they look flat early. A single valid negative suffices. Missing/invalid technical evidence, absent a valid negative, is incomplete; a finite-width CI failing equivalence kills this feasibility protocol but does not prove a thermodynamic prohibition.
