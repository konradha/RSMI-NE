"""Prepare private benchmark fixtures and a full-H GPU qualification oracle, not dynamics data."""
import argparse
import hashlib
import json
from decimal import Decimal, localcontext
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

GOLD = 0x9e3779b97f4a7c15
MASK = 2**64 - 1
SEED = 8027363
BETAS = ('2.711111111111', '3.05', '3.20', '3.40')
CHECK = 96
GRID = np.arange(8000).reshape(20, 20, 20)
NN = np.stack([np.roll(GRID, v, ax).ravel() for ax in range(3) for v in (-1, 1)], axis=1)


def native_words(chain, attempt, n):
    index = attempt + (attempt // n) * n
    key = SEED ^ ((chain * GOLD) & MASK) ^ ((index * 0xd1342543de82ef95) & MASK) ^ 0x5678
    for pair in range(2**32):
        x = (key + pair * GOLD) & MASK
        x = ((x ^ (x >> 30)) * 0xbf58476d1ce4e5b9) & MASK
        x = ((x ^ (x >> 27)) * 0x94d049bb133111eb) & MASK
        x ^= x >> 31
        yield x >> 32
        yield x & 0xffffffff


def uniform(words, n):
    for r in words:
        m = n * r
        if m % 2**32 >= 2**32 % n:
            return m // 2**32


def counts(state):
    return (state[NN] != 0).sum(axis=1, dtype='u1')


def full_energy(state):
    # Full-lattice implementation has no shell, changed-set or cached count.
    resid = counts(state).astype('i2') - np.choose(state, [0, 3, 5])
    return np.sum(resid[state != 0] ** 2)


def packed(state, sites):
    return (state + 4 * counts(state))[sites]


def thresholds(beta):
    with localcontext() as ctx:
        ctx.prec = 100
        # <=14 touched sites, each local penalty <=25. Include the whole bound.
        return np.array([0] + [int((-Decimal(beta) * d).exp() * 2**64) for d in range(1, 351)], '<u8')


def oracle(state, sites, n, chain, weights):
    old = full_energy(state)
    trace = []
    for i in range(CHECK):
        words = native_words(chain, i, n)
        a, b = uniform(words, n), uniform(words, n)
        ia, ib = sites[[a, b]]
        unlike = state[ia] != state[ib]
        state[ia], state[ib] = state[ib], state[ia]
        new = full_energy(state)
        delta = int(new - old)
        u = (next(words) << 32) + next(words)
        take = unlike and (delta <= 0 or u < int(weights[delta]))
        if take:
            old = new
        else:
            state[ia], state[ib] = state[ib], state[ia]
        trace.append((a, b, delta, take))
    return np.array(trace, dtype='<i4'), packed(state, sites)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs', type=Path); p.add_argument('output', type=Path)
    args = p.parse_args()
    rng = np.random.default_rng(873142)
    # No cold-reference access. This arbitrary, non-equilibrated array is only
    # a cost control; no configuration generated here is a physical data sample.
    synthetic = rng.permutation(np.repeat(np.arange(3, dtype='u1'), [2000,2400,3600]))
    xyz = np.stack(np.unravel_index(GRID.ravel(), GRID.shape), axis=1)
    dx = (xyz+10)%20-10
    meta = dict(betas=BETAS, seed=SEED, qualification_attempts=CHECK, cases=[], source_sha256={})
    with ZipFile(args.output, 'w', compression=ZIP_DEFLATED) as out:
        for b,beta in enumerate(BETAS):
            if b<2:
                path=args.inputs / f'b{b+8:02}.npz'
                meta['source_sha256'][path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
                with np.load(path) as f:
                    assert str(f['beta'])==beta
                    states=f['states'].reshape(8,8000); centers=f['centers']
            else:
                states=synthetic[None,:]; centers=[[0,2781]]
            weights=thresholds(beta); out.writestr(f'b{b}.th', weights.tobytes())
            for r in range(1,8):
                ball = np.flatnonzero((dx**2).sum(1)<=r*r)
                sites0 = np.r_[ball, np.setdiff1d(NN[ball], ball)]
                n=len(ball); size=len(sites0); lookup=np.full(8000,-1,'i4'); lookup[sites0]=np.arange(size)
                prefix=f'b{b}r{r}'; adjacent=lookup[NN[ball]]
                assert adjacent.min()>=0
                out.writestr(prefix+'.nn', adjacent.astype('<u2').tobytes())
                bank=[]; trace=[]; final=[]
                for lat,rowcenters in zip(states,centers):
                    for c in rowcenters:
                        sites=np.ravel_multi_index(((xyz[sites0]+xyz[c])%20).T,GRID.shape)
                        for permute in (False,True):
                            state=lat.copy()
                            if permute: state[sites[:n]]=rng.permutation(state[sites[:n]])
                            bank.append(packed(state,sites))
                            if len(bank)<=4:
                                t,f=oracle(state,sites,n,len(bank)-1,weights); trace.append(t);final.append(f)
                out.writestr(prefix+'.bank', np.array(bank).tobytes())
                out.writestr(prefix+'.trace', np.array(trace).tobytes())
                out.writestr(prefix+'.final', np.array(final).tobytes())
                meta['cases'].append(dict(prefix=prefix,beta=beta,b=b,r=r,n=n,size=size,templates=len(bank),
                                          fixture='admitted-ref-and-permutation' if b<2 else 'synthetic-cost-control'))
        out.writestr('metadata.json',json.dumps(meta))


if __name__=='__main__': main()
