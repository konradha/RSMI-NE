"""Verify explicit frozen-pilot RNG collisions and bound the warm 60M domain."""
import itertools
import json
from pathlib import Path

import numpy as np

from pts_cpu import key_for, schedule

G = 0x9e3779b97f4a7c15
M = 0xd1342543de82ef95
MASK = 2**64-1
SEED = 8027363
N = 1419
SIZES = [7,33,123,257,515,925,1419]
ROOT = Path(__file__).resolve().parents[1]
IN = Path('/home/fritz/rsmi-work/direct-pts-pilot/inputs')


def mix(x):
    x=((x^(x>>30))*0xbf58476d1ce4e5b9)&MASK
    x=((x^(x>>27))*0x94d049bb133111eb)&MASK
    return x^(x>>31)


def pair(chain,t,block,key):
    assert 0<=t<60_000_000*N and 0<=chain<2048 and block in (0,1)
    i=t+t//N*N
    x=((key^(i*M&MASK)^0x5678)+block*G)&MASK
    # Both old implementations draw at least 4 u32 words per attempt (including
    # no-ops). Thus blocks 0 and 1 are actually consumed; no hypothetical tails.
    return dict(chain=chain,t_zero_based=t,sweep_zero_based=t//N,attempt_in_sweep=t%N,
                word_pair=block,index=i,chain_key_before_salt=f'{key:016x}',
                mixed_input=f'{x:016x}',rng_pair=f'{mix(x):016x}')


def main():
    warm_keys={}
    for b in (8,9):
        with np.load(IN/f'b{b:02}.npz') as f:
            for i,j,r,s in itertools.product(range(8),range(2),range(1,8),range(2)):
                for d in (('chain',) if not s else ('chain','shuffle')):
                    warm_keys[b,i,j,r,s,d]=key_for(f['ids'][i],int(f['centers'][i,j]),r,s,str(f['beta']),d)
    def gpu(c,t,w): return pair(c,t,w,SEED ^ ((c*G)&MASK))
    def cpu(c,t,w):
        i,j,s=c//4,c//2%2,c%2
        return pair(c,t,w,warm_keys[9,i,j,7,s,'chain'])
    witnesses={
        'gpu_distinct_chains_and_starts_same_block_and_entire_word_sequence':
            [gpu(0,81_105_687,0),gpu(5,42_543_983_315,0)],
        'gpu_same_chain_distinct_word_pairs':
            [gpu(16,1_067_477,1),gpu(16,51_222_355_245,0)],
        'cpu_actual_b09_R7_keys_distinct_word_pairs':
            [cpu(0,1_549_830,1),cpu(10,43_956_166_659,0)],
    }
    for one,two in witnesses.values():
        assert one['mixed_input']==two['mixed_input'] and one['rng_pair']==two['rng_pair']
    rows=[]
    for cap in (11_000_000,60_000_000):
        ends,times=schedule(0,cap)
        for r,n in enumerate(SIZES,1):
            t=n*cap;idx=2*t-n-1;bs=(n+7)//8;gap=int(max(np.diff(np.r_[0,ends])))
            rows.append(dict(R=r,cap_sweeps=cap,attempts_per_chain=t,attempts_per_cell=2048*t,
                            max_legacy_attempt_index=idx,max_next_cursor_bits=t.bit_length(),
                            max_sum_Q_one_chain=t,max_scientific_field_bytes_per_sample=bs,
                            max_i32_safe_bin_duration_Q=(2**31-1)//n,largest_old_bin_duration=gap,
                            last_old_bin=int(ends[-1]),last_old_bitfield=int(times[-1]),
                            max_i32_safe_bitfield_index=(2**31-1)//bs))
    # Actual resident fixture permutation initializer; reference starts need no RNG.
    # Different odd PCG increments label different LCG sequences. This is a finite
    # enumeration of stream selectors, not a proof that shuffled arrays all differ.
    salts=[np.random.PCG64(np.random.SeedSequence([0x4e482d4155444954,s,0x5045524d])).state['state']
           for s in range(1,28672,2)]
    selectors={x['inc'] for x in salts};pairs={(x['state'],x['inc']) for x in salts}
    assert len(selectors)==len(pairs)==14336 and all(v%2 for v in selectors)
    rec=dict(frozen_revision='ec484a4',gpu_fixture_qualification_seed=SEED,
             warm_chain_and_used_shuffle_keys=len(warm_keys),distinct_warm_keys=len(set(warm_keys.values())),
             resident_permutation_initializers=len(salts),distinct_pcg64_odd_stream_selectors=len(selectors),
             distinct_pcg64_initial_state_stream_pairs=len(pairs),
             collision_witnesses=witnesses,domain_bounds=rows)
    out=ROOT/'results/direct-pts-audit/correctness';out.mkdir(parents=True,exist_ok=True)
    (out/'indices.json').write_text(json.dumps(rec,indent=2)+'\n')
    for name,p in witnesses.items():print(name,p[0]['mixed_input'],p[0]['rng_pair'])


if __name__=='__main__':main()
