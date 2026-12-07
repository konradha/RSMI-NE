"""Serialize real warm payloads at full late checkpoint geometry; expressly NOT Monte Carlo data or a runnable checkpoint."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def stress():
    import numpy as np
    import pts_audit_stop as stop
    vol=Path('/checkpoints');src=vol/'b9r7.npz';dest=vol/'serialization-stress-only.npz';tmp=dest.with_suffix('.partial')
    # The primary job is the only resource owner. Wait without computation for its measured R7 payload.
    deadline=time.monotonic()+180
    while not src.exists():
        if time.monotonic()>=deadline:raise RuntimeError('primary R7 snapshot unavailable')
        time.sleep(1)
    cap=60_000_000;frames=stop.snapshot_times(cap);ends=sorted(set(stop.bin_edges(cap))|set(frames))
    with np.load(src) as z:
        m=json.loads(str(z['meta']));assert (m['b'],m['r'])==(9,7)
        bins=m['bin_ends'];fs=m['field_times'];data={s:z[s] for s in ('state','stat','active_ns','slots','parent_ids','centers','stream_ids')}
        X=[z[f'bin{t}'] for t in bins];P=[z[f'parent{t}'] for t in bins];F=[z[f'field{t}'] for t in fs]
    m.update(version=-1,mode='NON-RESUMABLE SYNTHETIC SLOT MULTIPLICITY; no additional science samples',bin_ends=ends,field_times=frames)
    m['plan'].update(cap=cap,bin_ends=ends,field_times=frames);data['meta']=np.array(json.dumps(m,sort_keys=True))
    for i,t in enumerate(ends):data[f'bin{t}']=X[i%len(X)];data[f'parent{t}']=P[i%len(P)]
    for i,t in enumerate(frames):data[f'field{t}']=F[i%len(F)]
    assert sum(a.nbytes for a in data.values())<64*2**20
    begin=time.perf_counter()
    with tmp.open('wb') as out:np.savez(out,**data);out.flush();os.fsync(out.fileno())
    os.replace(tmp,dest);subprocess.run(['sync',str(vol)],check=True);sec=time.perf_counter()-begin
    start=time.perf_counter()
    with np.load(dest) as z:
        for k,v in data.items():np.testing.assert_array_equal(z[k],v)
    read=time.perf_counter()-start
    rec=dict(kind='late_layout_serialization_stress',b=9,r=7,n=1419,batch=2048,nominal_layout_cap=cap,bin_slots=len(ends),field_slots=len(frames),
             source_checkpoint=src.name,source_sha256=sha(src),bytes=dest.stat().st_size,artifact_sha256=sha(dest),durable_write_seconds=sec,
             read_and_compare_seconds=read,layout_sha256=sha(Path(stop.__file__)),stress_source_sha256=sha(Path(__file__)),no_device_compute=True,
             caveat='Standalone volume-v2 serialization/commit/verified read of replicated real early-array slots. Not late dynamics, not resumable, not measured D2H or cold-cache read. No additional GPU or host allocation; shared existing paid sandbox.')
    dest.unlink();subprocess.run(['sync',str(vol)],check=True);return rec

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['worker','attach']);mode=p.parse_args().mode
    if mode=='worker':print(json.dumps(stress()))
    else:
        import modal
        from pts_audit_gpu_launch import OUT,SRC,STUDY,save
        sb=modal.Sandbox.from_name(STUDY,STUDY);remote='/tmp/resident'
        for name in ('pts_audit_gpu_late.py','pts_audit_stop.py'):sb.filesystem.copy_from_local(SRC/name,remote+'/'+name)
        cmd=sb.exec('/opt/conda/bin/python','pts_audit_gpu_late.py','worker',workdir=remote,timeout=200,
                    env={'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
        raw=cmd.stdout.read();err=cmd.stderr.read();assert cmd.wait()==0,err
        rec=json.loads(raw);rec['sandbox']=sb.object_id;save(OUT/'late-layout-stress.json',rec);print(json.dumps(rec))
