"""Run exactly one 600,000-sweep warm chain plus two short high-offset replay tests.

python3 examples/pts_audit_long.py  # no GPU, no cold or remote I/O
"""
import ctypes as C
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np

import pts_cpu as pilot  # only pure layout/threshold/full-H/key helpers; never pilot CLI
import pts_audit_long_rng as rng

EX = Path(__file__).resolve().parent
OUT = EX.parent/'results/direct-pts-audit/correctness'
INPUT = Path('/home/fritz/rsmi-work/direct-pts-pilot/inputs/b09.npz')
N = 1419
END = N*60_000_000
P,U,Q = C.c_void_p,C.c_uint32,C.c_uint64


def digest(x):
    return hashlib.sha256(x).hexdigest()


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp); so = work/'audit.so'
        flags = ['-std=c++17','-O3','-march=native','-Wall','-Wextra','-Werror','-shared','-fPIC']
        subprocess.run(['g++',*flags,str(EX/'pts_audit_long.cpp'),'-o',str(so)],check=True)
        lib=C.CDLL(str(so)); lib.pts_audit_block.argtypes=[P,Q];lib.pts_audit_block.restype=None
        lib.pts_audit_long.argtypes=[P,P,P,U,P,P,Q,U,Q,P,P];lib.pts_audit_long.restype=C.c_int
        with np.load(INPUT) as f:
            assert str(f['beta'])=='3.05';center=int(f['centers'][0,0]);ids=f['ids'][0].tolist()
            ref=pilot.translate(f['states'][0],center)
        # GPU ordering: global site order of the ball centered at zero, then a periodic
        # translation to each physical center, not a fresh sort after translation.
        offsets=(pilot.GRID+10)%20-10
        xyz=10+offsets[:,(offsets**2).sum(axis=0)<=49]
        sites=np.ravel_multi_index(tuple(xyz),(20,)*3).astype('uint16');assert len(sites)==N
        th=pilot.table('3.05');stream=rng.stream_id(9,7,0,0,0)
        streams=[rng.stream_id(*t) for t in itertools.product((8,9),range(1,8),range(128),range(8),range(2))]
        assert streams==list(range(28672))
        kats=0
        for ctr,key,expected in rng.KAT:
            got=np.array(ctr,'uint32');lib.pts_audit_block(got.ctypes.data,key)
            assert tuple(got)==expected==rng.philox(ctr,key);kats+=1
        corner=0
        for t,s,block in itertools.product((0,1,(1<<32)-1,1<<32,(1<<32)+1,END-1),
                                            (0,1,stream,28671),(0,1,0xffffffff)):
            ctr=(t&rng.U32,t>>32,s,block);buf=np.array(ctr,'uint32');lib.pts_audit_block(buf.ctypes.data,rng.SEED)
            assert tuple(buf)==rng.philox(ctr,rng.SEED);corner+=1
        def run(state,stats,last,trace=False):
            first=int(stats[0]); nr=(last-first+50_000*N-1)//(50_000*N)
            checks=np.zeros((nr,5),'uint64');log=np.empty((last-first,4),'int32') if trace else None
            c,w=time.process_time(),time.perf_counter()
            rc=lib.pts_audit_long(ref.ctypes.data,state.ctypes.data,sites.ctypes.data,N,th.ctypes.data,
                    stats.ctypes.data,last,stream,rng.SEED,checks.ctypes.data,log.ctypes.data if trace else None)
            cpu,wall=time.process_time()-c,time.perf_counter()-w
            if rc:raise RuntimeError(f'Native fail-closed check {rc}, initial cursor {first}')
            assert stats[0]==last and stats[4]==pilot.full_h(state)
            return dict(first=first,next_attempt=last,wall_seconds=wall,process_cpu_seconds=cpu,
                        per_50000_sweeps_noop_reject_accept_first_last=checks.tolist()),log
        state=ref.copy();stats=np.zeros(9,'uint64');stats[4]=pilot.full_h(state)
        long,_=run(state,stats,600000*N)
        not_cavity=np.ones(8000,bool);not_cavity[sites]=False
        assert np.array_equal(state[not_cavity],ref[not_cavity]);assert np.array_equal(np.bincount(state[sites]),np.bincount(ref[sites]))
        checks=np.asarray(long['per_50000_sweeps_noop_reject_accept_first_last']);assert np.all(checks[:,:3]>0)
        long.update(sweeps=600000,attempts=int(stats[0]),accepted=int(stats[1]),equal_type=int(stats[2]),
                    same_site=int(stats[3]),terminal_full_H=int(stats[4]),extra_rng_blocks=int(stats[5]),
                    sums_qcore_ocore_Q=stats[6:].tolist(),terminal_species_sha256=digest(state.tobytes()),
                    independent_full_H_proposal_checks=int(checks[:,:3].sum()),full_H_or_delta_mismatches=0,
                    exterior_inventory_checks='exact match to input')
        replays=[];ref_sha=digest(ref.tobytes());sites_sha=digest(sites.tobytes());th_sha=digest(th.tobytes());inp_sha=digest(INPUT.read_bytes())
        for name,begin,split,last in [('2^32 carry',(1<<32)-3211,(1<<32)-1,(1<<32)+5003),
                                      ('literal cap end',END-8192,END-4093,END)]:
            # Synthetic cursor on the measured terminal lattice, not a claim about a
            # chain run for 60M sweeps. Seed cumulative totals to exercise high bits.
            init=stats.copy();init[0]=begin;init[1:4]=begin//5;init[6:]=begin
            uninterrupted,fullstats=state.copy(),init.copy();rr,whole=run(uninterrupted,fullstats,last,True)
            recovered,partial=state.copy(),init.copy();r1,left=run(recovered,partial,split,True)
            metadata=dict(schema=1,stream=stream,key=rng.SEED,n=N,beta='3.05',radius=7,input_sha256=inp_sha,
                          parent_ids=ids,center=center,start=0,threshold_sha256=th_sha,sites_sha256=sites_sha,
                          reference_sha256=ref_sha,rng='philox4x32-10/lo-hi-stream-block/v1')
            chk=work/'checkpoint.npz';tmp_chk=work/'incomplete.npz'
            np.savez(tmp_chk,species=recovered,stats=partial,metadata=json.dumps(metadata,sort_keys=True));tmp_chk.replace(chk)
            chk_sha=digest(chk.read_bytes());del recovered,partial
            with np.load(chk,allow_pickle=False) as ck:
                assert json.loads(str(ck['metadata']))==metadata
                recovered=ck['species'];partial=ck['stats']
            assert int(partial[0])==split
            r2,right=run(recovered,partial,last,True)
            np.testing.assert_array_equal(whole,np.concatenate([left,right]));np.testing.assert_array_equal(fullstats,partial)
            np.testing.assert_array_equal(uninterrupted,recovered)
            # Independent Python proposal/accept oracle also guards a consistently
            # truncated C++ cursor that split-only equivalence would NOT discover.
            checkstate=state.copy()
            for i,(a,b,de,take) in enumerate(whole):
                x,y,u=rng.proposal(begin+i,stream,N);assert (x,y)==(a,b)
                ia,ib=sites[x],sites[y];expected=checkstate[ia]!=checkstate[ib] and (de<=0 or u<int(th[de]))
                assert bool(take)==expected
                if expected:checkstate[ia],checkstate[ib]=checkstate[ib],checkstate[ia]
            np.testing.assert_array_equal(checkstate,recovered)
            replays.append(dict(case=name,begin=begin,split_next_attempt=split,end_exclusive=last,
                        count=last-begin,checkpoint_sha256=chk_sha,terminal_species_sha256=digest(recovered.tobytes()),
                        proposals_accepts_checked_with_independent_python=last-begin,trace_state_stats_mismatches=0,
                        final_stats=partial.tolist(),native_cpu_seconds=[i['process_cpu_seconds'] for i in (rr,r1,r2)],
                        trace_sha256=digest(whole.tobytes())))
        rec=dict(sources={f:digest((EX/f).read_bytes()) for f in ('pts_cpu.cpp','pts_cpu.py','pts_audit_long.cpp','pts_audit_long_rng.py','pts_audit_long.py')},
                 build_flags=flags,compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],
                 input_sha256=inp_sha,beta='3.05',R=7,N=N,parent_ids=ids,center=center,start='reference',
                 key=hex(rng.SEED),stable_stream_id=stream,initial_H=pilot.full_h(ref),rng_kats_passed_both=kats,
                 corner_blocks_tested_cpp_vs_python=corner,distinct_campaign_ids=len(set(streams)),
                 long_chain=long,high_cursor_replay_tests=replays,
                 scope='One continuous physical 1%-cap chain; two short synthetic cursor windows, not a 60M chain. CPU, not GPU. No cold inputs.')
        (OUT/'long-chain.json').write_text(json.dumps(rec,indent=2)+'\n')
        print(json.dumps(long),flush=True)


if __name__=='__main__':main()
