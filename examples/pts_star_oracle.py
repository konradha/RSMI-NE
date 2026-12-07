"""Exact R=1 fixed-composition reference, independent of swap dynamics. Direct energy terms."""
import argparse
import csv
import itertools
from pathlib import Path
import numpy as np

D = np.vstack([np.eye(3,dtype=int),-np.eye(3,dtype=int)])

def neighbors(s):
    x=np.array(np.unravel_index(s,(20,20,20)))
    return np.ravel_multi_index(((x.T[:,None,:]+D)%20).transpose(2,0,1),(20,20,20))

def oracle(state, center, beta):
    raw=state.ravel()
    stars=np.sort(np.r_[center,neighbors([center]).ravel()]); touch=np.unique(np.r_[stars,neighbors(stars).ravel()]); nbs=neighbors(touch)
    terms=raw[touch].copy(); m0=(raw[nbs]!=0).sum(axis=1)
    # A and B multisets only, each arrangement once irrespective of multiplicities.
    configs=np.array(sorted(set(itertools.permutations(map(int,raw[stars])))),dtype=np.int16)
    spec=np.tile(terms,(len(configs),1)).astype(int); m=np.tile(m0,(len(configs),1))
    for i,site in enumerate(stars):
        spec[:,touch==site]=configs[:,i,None]
        m+=((configs[:,i]!=0).astype(int)-int(raw[site]!=0))[:,None]*(nbs==site).sum(axis=1)
    energy=((spec!=0)*(m-np.choose(spec,[0,3,5]))**2).sum(axis=1)
    weight=np.exp(-beta*(energy-energy.min())); weight/=weight.sum()
    match=(configs==raw[stars]).mean(axis=1); occ=((configs!=0)==(raw[stars]!=0)).mean(axis=1)
    q=float(weight@match); rand=float(np.sum((np.bincount(raw[stars],minlength=3)/7)**2))
    return len(configs),q,(q-rand)/(1-rand) if rand<1 else None,float(weight@occ)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('inputs',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    with a.out.open('w') as f:
        w=csv.writer(f); w.writerow(['beta','parent','center','permutations','q','qhat','q_occupation'])
        for path in sorted(a.inputs.glob('b*.npz')):
            with np.load(path) as x:
                for i,(lattice,centers) in enumerate(zip(x['states'],x['centers'])):
                    for c in centers:w.writerow([str(x['beta']),i,int(c),*oracle(lattice,c,float(x['beta']))])
