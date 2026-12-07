"""Host-only, no dispatch. Consume verified resident snapshots; replay decisions on restart.

Each record is an exact absolute integer cumulative count of seven-site matches, from
sweep 1 through its named sweep, for [parent,center,start]. Saved frame hits are in
[0,7] at that instant. Never substitute averaged qhat or sparse frames for these sums.
"""
from dataclasses import asdict
import numpy as np
import pts_audit_stop as stop

class CellDecider:
    def __init__(self,b,r,parent_ids,centers,cap=None):
        if b not in (8,9) or r not in range(1,8): raise ValueError('only admitted beta/radius')
        ids=np.asarray(parent_ids);xy=np.asarray(centers)
        if ids.ndim!=2 or ids.shape[1]!=2 or xy.ndim!=2 or len(xy)!=len(ids) or len(np.unique(ids,axis=0))!=len(ids) or np.any(xy<0) or np.any(xy>=8000) or any(len(set(c))!=len(c) for c in xy): raise ValueError('bad lineage or centers')
        self.b,self.r,self.shape=b,r,(*xy.shape,2);self.cap=stop.CAP[b] if cap is None else cap
        self.looks=set(stop.looks(self.cap));self.bins=set(stop.bin_edges(self.cap));self.frames=set(stop.snapshot_times(self.cap));self.events=sorted(self.bins|self.frames)
        self.weights=stop.parent_weights(b,len(ids));self.hist={};self.inst={};self.checks={};self.bank=None;self.cursor=0;self.terminal=False;self.last=None

    def ingest(self,t,cumulative_hits,frame_hits=None):
        if self.terminal or self.cursor>=len(self.events) or self.events[self.cursor]!=t: raise ValueError('missing/out-of-order edge or cell already stopped')
        a=np.asarray(cumulative_hits)
        if a.shape!=self.shape or a.dtype.kind not in 'ui' or np.any(a<0) or np.any(a>7*t):raise ValueError('invalid per-chain cumulative core hits')
        # Signed subtraction only after bounding 7*t. This also rejects decreasing counters on resume.
        previous=self.events[self.cursor-1] if self.cursor else 0; a=a.astype(np.int64,copy=True)
        if self.last is not None and (np.any(a<self.last) or np.any(a-self.last>7*(t-previous))):raise ValueError('counter reset or skipped data')
        if t in self.frames:
            h=np.asarray(frame_hits)
            if h.shape!=self.shape or h.dtype.kind not in 'ui' or np.any(h<0) or np.any(h>7):raise ValueError('missing or invalid seven-site observation')
            self.inst[t]=h.astype(np.uint8,copy=True)
        if t in self.bins:self.hist[t]=a
        self.cursor+=1;self.last=a
        if t not in self.looks:return None
        def interval(left,right):return (self.hist[right]-self.hist[left])/(7*(right-left))
        vals,_=stop.contrasts(interval(t//2,3*t//4),interval(3*t//4,t))
        mean,ci,_=stop.bootstrap(vals,self.weights);self.checks[t]=stop.check(ci)
        def frames(times):return stop.check_frames(np.stack([self.inst[u] for u in times],axis=-1)/7,self.weights)
        d=stop.decide(self.b,self.r,self.cap,t,self.checks,frames,self.bank,strict_kill=True)
        self.bank=d.teq;self.terminal=d.status in ('early_validated','cap_converged','cap_nonconverged')
        return dict(**asdict(d),contrasts=mean.tolist(),ci95=ci.tolist())


def frame_core_hits(words,ranks):
    """Rank positions of the seven core sites in each chain's ordered field."""
    w=np.asarray(words)
    if w.dtype!=np.dtype('<u4') or w.ndim!=2 or ranks.shape!=(len(w),7):raise ValueError('bad bitfield geometry')
    return ((np.take_along_axis(w,ranks//32,axis=1)>>(ranks%32))&1).sum(axis=1).reshape(128,8,2)


def policy(b,r):
    import hashlib
    from pathlib import Path
    files=(Path(__file__),Path(stop.__file__))
    return dict(b=b,R=r,cap=stop.CAP[b],strict_kill=True,semantics='end-of-sweep seven-site species match; paired parent-bootstrap/v1',
                policy_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files})


def drive_cell(x,publish,seconds_between_saves,*,chunk_attempts=1<<20):
    """For an already allocated resident engine; never allocates a GPU or dispatches a job.

    publish(resident, latest_decision) must atomically publish a durable checkpoint and
    verify its visibility before returning. Caller has exclusive cell ownership. No
    reliance on exit callbacks. Exact bins/frames already in a checkpoint are consumed
    in order on fresh-process restart; decision history is deterministic from them.
    """
    import time
    f=x.f; target=policy(f.b,f.r)
    if x.plan.get('stopping_policy')!=target or seconds_between_saves<=0 or chunk_attempts<f.n:raise ValueError('missing/mismatched stopping policy or invalid cadence')
    if f.width!=2048 or not np.array_equal(f.slots,np.arange(2048)):raise ValueError('production controller requires complete ordered 128x8x2 roster')
    pid=f.parents.reshape(128,8,2,2);c=f.centers.reshape(128,8,2)
    if not (pid==pid[:,:1,:1,:]).all() or not (c==c[:,:,:1]).all():raise ValueError('parent/start ordering mismatch')
    ctl=CellDecider(f.b,f.r,pid[:,0,0],c[...,0])
    ranks=np.nonzero(f.core[f.order])[1].reshape(f.width,7)
    last=time.monotonic();latest=None
    for t in ctl.events:
        if t<=x.sweep:
            if t not in x.hist or (t in ctl.frames and t not in x.fields):raise ValueError('checkpoint missing a required bin/frame')
        else:
            while t>x.sweep:
                dt=min(t-x.sweep,chunk_attempts//f.n)
                x.advance(dt,field=(dt==t-x.sweep and t in ctl.frames))
                if x.sweep==t:x.bin(t)
                elif time.monotonic()-last>=seconds_between_saves:
                    publish(x,latest);last=time.monotonic()
        cnt=x.hist[t][0][:,0].reshape(128,8,2)
        h=frame_core_hits(x.fields[t],ranks) if t in ctl.frames else None
        dec=ctl.ingest(t,cnt,h)
        if dec is not None:latest=dec
        if ctl.terminal or (t==x.sweep and time.monotonic()-last>=seconds_between_saves):
            publish(x,latest);last=time.monotonic()
        if ctl.terminal:return latest
    raise RuntimeError('missing terminal decision')


class CellFiles:
    """Single writer per cell on a v2 Volume. Only completed immutable artifacts are resumable."""
    def __init__(self,mount,b,r):
        self.b,self.r=b,r
        self.path=mount/f'b{b:02d}-r{r}';self.path.mkdir(parents=True,exist_ok=True)

    def saved(self):
        return sorted((p for p in self.path.glob('*.npz') if len(p.stem)==12 and p.stem.isascii() and p.stem.isdigit()),reverse=True)

    def publish(self,resident,decision):
        if (resident.f.b,resident.f.r)!=(self.b,self.r):raise ValueError('wrong cell directory')
        # Resident.checkpoint writes a .partial, fsyncs, atomically renames and syncs the v2 mount.
        path=self.path/f'{resident.sweep:012d}.npz'
        resident.checkpoint(path)
        # Decisions (including terminal) are recomputed from bins and frames after a restart.
        # Keep last known good generation in case an object/zip is corrupted.
        for stale in self.saved()[2:]:stale.unlink()
        return path

    def resume(self,driver,expected_plan):
        from zipfile import BadZipFile
        from pts_audit_gpu_worker import Resident
        files=self.saved();damaged=[]
        for p in files:
            try: x,_=Resident.restore(p,driver)
            except (BadZipFile,EOFError) as err:
                damaged.append((str(p),str(err)));continue
            if x.sweep!=int(p.stem) or (x.f.b,x.f.r)!=(self.b,self.r) or x.plan!=expected_plan:
                x.close();raise ValueError('wrong generation, lineage or policy: refuse resume')
            return x,damaged
        if damaged:raise ValueError(f'no valid committed checkpoint: {damaged}')
        return None,[]


def release_large_radii(decisions):
    """Verified CellDecider outputs keyed by (beta_index,radius); no implicit dispatch."""
    for b in (8,9):
        for r in range(1,6):
            d=decisions.get((b,r))
            if not d or d['cap']!=stop.CAP[b]:return False
            terminal=d['status']=='cap_converged' and d['at']==stop.CAP[b]
            early=b==8 and d['status']=='early_validated' and d['teq'] is not None and d['at']==4*d['teq']<=stop.CAP[b]
            if not (terminal or early):return False
    return True
