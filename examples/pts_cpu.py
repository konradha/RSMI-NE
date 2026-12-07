"""Direct PTS pilot: fixed caps, exact NH nonlocal cavity chains; no production mode.

python3 examples/pts_cpu.py run                # builds, qualifies, runs the two admitted packets
python3 examples/pts_cpu.py extend b08 3 16384 # ONLY after an explicit qualifying t_eq decision

Global C-flat site order, little-bit-order fields. Time bins are (previous end, end],
averaging every single end-of-sweep measurement, not endpoint-only probes.
"""
import argparse
import ctypes as ct
import hashlib
import itertools
import json
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, localcontext
from pathlib import Path
import subprocess
import time

import numpy as np

EX = Path(__file__).resolve().parent
ROOT = Path('/home/fritz/rsmi-work/direct-pts-pilot')
WORK = ROOT / 'cpu'
RECEIPTS = EX.parent / 'results/direct-pts-pilot/cpu'
CAPS = [65536, 65536, 32768, 32768, 16384, 16384, 8192]
ADMITTED = ('b08', 'b09')
GRID = np.indices((20, 20, 20)).reshape(3, -1)
P, I, U = ct.c_void_p, ct.c_int, ct.c_uint64

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def json_out(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')

def build():
    WORK.mkdir(exist_ok=True, parents=True)
    RECEIPTS.mkdir(exist_ok=True, parents=True)
    cmd = ['g++', '-std=c++17', '-O3', '-march=native', '-Wall', '-Wextra', '-Werror', '-fPIC', '-shared', str(EX/'pts_cpu.cpp'), '-o', str(WORK/'kernel.so')]
    subprocess.run(cmd, check=True)
    lib = ct.CDLL(str(WORK/'kernel.so'))
    lib.pts_run.argtypes = [P,P,P,I,P,U,I,I,P,I,P,I,P,P,P,I]
    lib.pts_run.restype = I
    lib.pts_deltas.argtypes = [P,P,I,P]
    lib.pts_deltas.restype = None
    return lib

def table(beta):
    # decimal CLI beta, not beta rounded through a binary float
    with localcontext() as ctx:
        ctx.prec = 100
        b = Decimal(str(beta))
        return np.array([0] + [int(Decimal(2**64)*(-b*d).exp()) for d in range(1,256)], dtype='uint64')

def layout(center, radius):
    relative = (GRID - GRID[:, int(center), None] + 10) % 20 - 10
    idx = np.flatnonzero((relative**2).sum(axis=0) <= radius**2).astype('uint16')
    canonical = np.ravel_multi_index(relative[:, idx]+10, (20,)*3).astype('uint16')
    return idx, canonical

def translate(state, center):
    return np.ascontiguousarray(np.roll(state, tuple(10-GRID[:,center]), axis=(0,1,2))).ravel()

def schedule(first,last):
    ends, fields = [], {0}
    for k in range(last.bit_length()):
        t = 2**k
        prev = t//2
        ends.extend(range(prev+max(1,(t-prev)//64), t+1, max(1,(t-prev)//64)))
        fields.update((t, 3*t))
    return (np.array([t for t in ends if first<t<=last], dtype='int32'),
            np.array(sorted(t for t in fields if (t>first or first==t==0) and t<=last), dtype='int32'))

def key_for(ids, center, radius, start, beta, domain):
    text = f'direct-pts-v1/{ids[0]}/{ids[1]}/{center}/{radius}/{start}/{beta}/{domain}'
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], 'little')

def chain_run(lib,ref,state,sites,threshold,key,first,last,ends,times,audit):
    fields = np.empty((len(times),(len(sites)+7)//8), np.uint8)
    means = np.empty((len(ends),3), np.float64)
    receipt = np.empty(7,np.uint64)
    wall, cpu = time.perf_counter(), time.thread_time()
    err=lib.pts_run(ref.ctypes.data,state.ctypes.data,sites.ctypes.data,len(sites),threshold.ctypes.data,
                    key,first,last,ends.ctypes.data,len(ends),times.ctypes.data,len(times),
                    fields.ctypes.data,means.ctypes.data,receipt.ctypes.data,audit)
    elapsed, cpu_seconds = time.perf_counter()-wall, time.thread_time()-cpu
    if err: raise RuntimeError(f'Native chain invariant failure {err}')
    return fields,means,receipt,elapsed,cpu_seconds

def full_h(types):
    arr=types.reshape(20,20,20)
    m=sum(np.roll((arr!=0).astype(np.int16),step,ax) for ax in range(3) for step in (-1,1))
    return int(((arr!=0)*(m-np.where(arr==1,3,5))**2).sum())

def qualify(lib):
    # Enumerate independently of the cached kernel: every state energy is a
    # full-lattice numpy recomputation. Check every ordered proposal, including
    # no-ops; compare the exact native-floor transition law to Boltzmann masses.
    raw=np.random.default_rng(349251).permutation(np.repeat(np.arange(3,dtype=np.uint8),[2000,2400,3600])).reshape(20,20,20)
    center=173
    ref=translate(raw,center); _,sites=layout(center,1)
    # Deliberately test all three species and many distinct arrangements.
    ref[sites]=[0,1,2,0,1,2,2]
    perms=np.unique(np.array(list(itertools.permutations(ref[sites])),dtype=np.uint8),axis=0)
    lookup={tuple(p):i for i,p in enumerate(perms)}
    h=np.empty(len(perms),int); trans=np.empty((len(perms),49),int); de=np.empty((len(perms),49),np.int32)
    state=ref.copy()
    for i,p in enumerate(perms):
        state[sites]=p; h[i]=full_h(state)
        lib.pts_deltas(state.ctypes.data,sites.ctypes.data,7,de[i].ctypes.data)
        for k,(a,b) in enumerate(itertools.product(range(7),repeat=2)):
            y=p.copy(); y[a],y[b]=p[b],p[a]; trans[i,k]=lookup[tuple(y)]
    np.testing.assert_array_equal(de,h[trans]-h[:,None]); residuals={}
    for beta in ('0.35','2.711111111111','3.05'):
        th=table(beta)
        w=np.exp(-float(beta)*(h-h.min())); w/=w.sum()
        acc=np.where(de<=0,1.,th[np.maximum(de,0)].astype(float)*2.**-64)
        transition=np.zeros((len(w),len(w)))
        for i in range(len(w)):
            np.add.at(transition[i],trans[i],acc[i]/49)
            transition[i,i]+=(1-acc[i]).sum()/49
        flux=w[:,None]*transition
        residuals[beta]=float(abs(flux-flux.T).max())
        assert residuals[beta]<1e-14
    beta='0.35'; w=np.exp(-float(beta)*(h-h.min())); w/=w.sum()
    truth=float(w @ (perms==ref[sites]).mean(axis=1)); state=ref.copy()
    # Discard first 1024 sweeps, compare 64 long-block averages to exact q.
    ends=np.arange(1024,65*1024+1,1024,dtype=np.int32); times=np.empty(0,np.int32)
    _,m,rec,*_=chain_run(lib,ref,state,sites,table(beta),952831,0,int(ends[-1]),ends,times,65536)
    obs=float(m[1:,0].mean()); se=float(m[1:,0].std(ddof=1)/8)
    assert abs(obs-truth)<5*se and min(rec[4:])>0
    return dict(cavity='R1, 7 sites, composition [2,2,3], nontrivial frozen random exterior',states=len(h),
                ordered_proposals=len(h)*49,incremental_delta_mismatches=0,
                max_abs_detailed_balance_flux_residual=residuals,mc_beta=beta,mc_exact_core_q=truth,
                mc_observed_q=obs,mc_block_se=se,mc_blocks=64,mc_block_sweeps=1024,mc_discard=1024,
                every_997_full_H_checks_noop_reject_accept=rec[4:].tolist(),
                threshold='floor(2^64 exp(-decimal_beta*dE)), strict uint64 comparison, accept all dE<=0',
                source_sha256=digest(EX/'pts_cpu.cpp'))

def run_cell(lib, pool, cohort, radius, eq=None):
    packet=ROOT/'inputs'/f'{cohort}.npz'
    with np.load(packet) as f: states,centers,ids,beta=[f[k] for k in ('states','centers','ids','beta')]
    beta=str(beta); cap=CAPS[radius-1]; stem=f'{cohort}-R{radius}'
    base=WORK/f'{stem}.npz'; prefix={}
    first,last=0,cap
    if eq is not None:
        if eq<=0 or eq>cap or eq&(eq-1): raise ValueError('t_eq must be a positive pilot checkpoint at/below cap')
        if 4*eq<=cap: return
        first,last=cap,4*eq
        with np.load(base) as f: prefix={k:f[k] for k in f.files}
        stem+='-extended'
    ends,times=schedule(first,last); threshold=table(beta)
    idx=np.array([[layout(x,radius)[0] for x in row] for row in centers]); n=idx.shape[-1]
    counts=np.empty((8,2,3),np.int32)
    for i,j in itertools.product(range(8),range(2)):
        counts[i,j]=np.bincount(states[i].ravel()[idx[i,j]],minlength=3)
    q_rand=(counts.astype(np.int64)**2).sum(axis=-1)/float(n*n)
    def one(spec):
        i,j,start=spec; center=int(centers[i,j]); si,sites=layout(center,radius)
        ref=translate(states[i],center); state=ref.copy()
        np.testing.assert_array_equal(ref[sites],states[i].ravel()[si]); key=key_for(ids[i],center,radius,start,beta,'chain')
        if first: state[sites]=prefix['terminal'][i,j,start]
        elif start:
            seed=key_for(ids[i],center,radius,start,beta,'shuffle')
            state[sites]=np.random.Generator(np.random.PCG64(seed)).permutation(ref[sites])
        exterior=np.ones(8000,bool); exterior[sites]=False
        out=chain_run(lib,ref,state,sites,threshold,key,first,last,ends,times,131072 if i==0 and j==0 else 0)
        np.testing.assert_array_equal(state[exterior],ref[exterior]); term=state[sites]
        np.testing.assert_array_equal(np.bincount(term,minlength=3),counts[i,j]); assert full_h(state)==out[2][3]
        return out+(term,np.uint64(key))
    wall=time.perf_counter()
    rows=list(pool.map(one,itertools.product(range(8),range(2),range(2))))
    dt=time.perf_counter()-wall
    field,means,rec,elapsed,cpu_seconds,terminal,keys=[np.asarray(z).reshape(8,2,2,*np.asarray(z[0]).shape) for z in zip(*rows)]
    if eq is not None:
        ends=np.concatenate((prefix['bin_end'],ends));times=np.concatenate((prefix['sample_times'],times));
        means=np.concatenate((prefix['means'],means),axis=3);field=np.concatenate((prefix['fields'],field),axis=3)
        elapsed+=prefix['elapsed'];cpu_seconds+=prefix['cpu_seconds'];rec[...,:3]+=prefix['counters'][...,:3];rec[...,4:]+=prefix['counters'][...,4:]
    dest=WORK/f'{stem}.npz'; tmp=WORK/f'{stem}.partial.npz'
    np.savez_compressed(tmp,bin_end=ends,means=means,sample_times=times,fields=field,elapsed=elapsed,
                        cpu_seconds=cpu_seconds,counters=rec,terminal=terminal,keys=keys,q_rand=q_rand,counts=counts,
                        indices=idx,ids=ids,centers=centers,beta=beta,sweeps=last)
    tmp.replace(dest)
    receipt=dict(beta=beta,radius=radius,N_cav=n,parents=8,centers_per_parent=2,starts=2,first=first,last=last,
                 cap=cap,approved_t_eq=eq,attempts_per_chain=n*last,attempts_total=32*n*last,
                 collected_interval_wall_s=dt,elapsed_chain_s=elapsed.tolist(),cpu_chain_s=cpu_seconds.tolist(),
                 mean_elapsed_chain_s=float(elapsed.mean()),attempts_per_elapsed_chain_second=float(32*n*last/elapsed.sum()),
                 accepted_changes=int(rec[...,0].sum()),equal_type_including_same=int(rec[...,1].sum()),
                 same_site=int(rec[...,2].sum()),audited_every_997_within_first_131072_attempts='parent 0 center 0 both starts',
                 checked_noop_reject_accept=rec[...,4:].sum(axis=(0,1,2)).tolist(),
                 full_H_delta_mismatches=0,checked_all_final_H_and_exteriors_and_inventories=True,
                 q_rand_equals_1_cavities=np.argwhere(q_rand==1).tolist(),degenerate_policy='retain raw overlaps; normalized q undefined, exclude from normalized analyses',
                 sha256=digest(dest),input_sha256=digest(packet),source_sha256=digest(EX/'pts_cpu.cpp'))
    json_out(RECEIPTS/f'{stem}.json',receipt)
    print(stem, 'sweeps',last, 'wall',round(dt,2),'attempts/s',round(receipt['attempts_per_elapsed_chain_second']),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); sub=parser.add_subparsers(dest='mode',required=True)
    sub.add_parser('qualify'); sub.add_parser('run'); ext=sub.add_parser('extend')
    ext.add_argument('cohort',choices=ADMITTED); ext.add_argument('radius',type=int,choices=range(1,8)); ext.add_argument('t_eq',type=int)
    args=parser.parse_args(); lib=build()
    if args.mode in ('run','qualify'):
        json_out(RECEIPTS/'qualification.json',qualify(lib))
    with ThreadPoolExecutor(max_workers=6) as pool:
        if args.mode=='run':
            for r in range(1,8):
                for cohort in ADMITTED: run_cell(lib,pool,cohort,r)
        if args.mode=='extend': run_cell(lib,pool,args.cohort,args.radius,args.t_eq)
