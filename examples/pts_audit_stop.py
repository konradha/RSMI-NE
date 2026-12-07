"""Pure host-side checkpoint decisions. Times in complete cavity sweeps, not proposals.

A successful decision stops ONE entire (beta, R) ensemble; it never culls chains.
Inputs are complete parent groups, with the same centers and both starts at every look.
See pts_audit_stop_replay.py for the reference consumer of the archived pilot format.
"""
from dataclasses import dataclass
import numpy as np

MARGIN = .05
REPS = 32768
CONTRASTS = ('reference_minus_permuted', 'reference_fourth_minus_third',
             'permuted_fourth_minus_third')
CAP = {8: 11_000_000, 9: 60_000_000}


def looks(cap):
    if cap < 128 or cap % 8:
        raise ValueError('Need exact eighth-cap edge and at least two eligible looks')
    return sorted({2**k for k in range(6, cap.bit_length()) if 2**k <= cap} | {cap//2, cap})


def bin_edges(cap):
    # Includes 3*cap/8 for the exact half-cap look, not just quarters of cap.
    return sorted({u for t in looks(cap) for u in (t//4, t//2, 3*t//4, t)})


def snapshot_times(cap):
    return sorted({s for t in looks(cap) if t >= 128 and t & (t-1) == 0
                   for s in (t, 2*t, 3*t, 4*t) if s <= cap} | {cap})


def parent_weights(b, n):
    if b not in CAP or n < 2:
        raise ValueError('Warm beta index and independent parent groups required')
    # One common set of parent draws across all radii, centers, starts and looks per beta.
    rng = np.random.default_rng(90731+b)
    return rng.multinomial(n, np.full(n, 1/n), size=REPS) / n


def contrasts(third, fourth):
    if third.shape != fourth.shape or third.ndim != 3 or third.shape[2] != 2:
        raise ValueError('Need parent x center x two matched starts')
    if not all(np.isfinite(a).all() and (a >= 0).all() and (a <= 1+1e-10).all()
               for a in (third, fourth)):
        raise ValueError('Invalid raw core overlap')
    half = .5*(third+fourth)
    diff = np.stack((half[..., 0]-half[..., 1], fourth[..., 0]-third[..., 0],
                     fourth[..., 1]-third[..., 1]), axis=-1)
    return diff.mean(axis=1), half.mean(axis=1)


def bootstrap(values, weights):
    draws = weights @ values
    return values.mean(axis=0), np.quantile(draws, [.025, .975], axis=0), draws.std(axis=0, ddof=1)


@dataclass(frozen=True)
class Check:
    passed: bool
    resolved: bool  # at least one CI entirely outside the equivalence band


def check(ci):
    lo, hi = ci
    if np.shape(ci) != (2, 3):
        raise ValueError('All three parent intervals required')
    if not (np.isfinite(ci).all() and (lo <= hi).all()):
        raise ValueError('Invalid parent interval')
    return Check(bool(((lo >= -MARGIN) & (hi <= MARGIN)).all()),
                 bool(((lo > MARGIN) | (hi < -MARGIN)).any()))


def check_frames(raw, weights):
    """Independent-in-time data are NOT assumed. Collapse four actual core frames per group.

    Mimic the contrasts on discrete frame pairs: start difference over all four,
    last two minus first two separately for each start. All must pass too.
    """
    if raw.ndim != 4 or raw.shape[-2:] != (2, 4):
        raise ValueError('Need all four actual spaced frames from both starts')
    if not (np.isfinite(raw).all() and (raw >= 0).all() and (raw <= 1).all()):
        raise ValueError('Invalid raw core frame')
    v, _ = contrasts(raw[..., :2].mean(axis=-1), raw[..., 2:].mean(axis=-1))
    return check(bootstrap(v, weights)[1])


@dataclass(frozen=True)
class Decision:
    status: str
    cap: int
    at: int
    teq: int | None = None
    reason: str = ''


def decide(b, r, cap, t, checks, frame_check, bank=None, strict_kill=True):
    """Called in look order. A caller must persist checks, progress and frames on restart.

    frame_check receives times T,2T,3T,4T; raise on missing/corrupt data, never mark
    lost work as nonconvergence. Input or worker errors are technical failures.
    Carry the returned teq (including None) as bank into the next call. In strict
    mode the five mandatory cells continue past an early pass; any later failure
    discards that bank. Only exact cap and half-cap can deliver their kill verdict.
    """
    expected = [s for s in looks(cap) if s <= t]
    if b not in CAP or not 1 <= r <= 7:
        raise ValueError('Not a warm audit cell')
    if not expected or expected[-1] != t or set(expected) != set(checks):
        raise ValueError('Missing/duplicate/off-schedule convergence evidence')
    strict = strict_kill and b == 9 and r <= 5
    if not checks[t].passed:
        bank = None
    if t >= 512 and t & (t-1) == 0 and all(checks[u].passed for u in expected if u >= t//8):
        eq = t//4
        if bank is None and frame_check((eq, 2*eq, 3*eq, t)).passed:
            bank = eq
            if not strict:
                return Decision('early_validated', cap, t, bank)
    if t != cap:
        return Decision('provisional_continue' if bank else 'continue', cap, t, bank)
    pair = [checks[cap//2], checks[cap]]
    if all(c.passed for c in pair):
        return Decision('cap_converged', cap, t, bank or cap,
                        'validated bank' if bank else 'spaced collection not yet complete')
    reason = ('resolved start separation or drift' if any(c.resolved for c in pair)
              else 'equivalence not demonstrated: insufficient precision and/or residual difference')
    return Decision('cap_nonconverged', cap, t, reason=reason)


def kill_verdict(b305_results):
    """Keys (b, r); a pilot, early stop, missing or technical result cannot kill."""
    required = [b305_results.get((9, r)) for r in range(1, 6)]
    required = [d if d and d.at == d.cap == CAP[9] else None for d in required]
    if any(d and d.status == 'cap_nonconverged' for d in required):
        return 'DEAD under the specified L=20 protocol and 60M cap'
    if all(d and d.status == 'cap_converged' for d in required):
        return 'SURVIVES this kill test (not proof of equilibrium or an identified length)'
    return 'TECHNICAL/INCOMPLETE: no physics verdict'
