"""One fixed warm audit plan. No production entry point. Run only inside the admitted sandbox."""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zlib
import numpy as np
from pts_audit_gpu_driver import Driver,U,Q
from pts_audit_gpu_fixture import Fixture,KEY,full,philox_words,sha

CLOCK=time.perf_counter
VOL=Path('/checkpoints')
CHECKPOINT_SECONDS=60
SOURCE=['pts_audit_gpu.cu','pts_audit_gpu_driver.py','pts_audit_gpu_fixture.py','pts_audit_gpu_worker.py','sm89.cubin']

def emit(**fields):print(json.dumps(fields,separators=(',',':'),allow_nan=False),flush=True)

def protocol():return {s:sha(s) for s in SOURCE}

def edges(cap):
    if cap<64 or cap%8:raise ValueError('invalid cap')
    ts={cap,cap//2};t=64
    while t<=cap:ts.add(t);t*=2
    return sorted({u for t in ts for u in (t//4,t//2,3*t//4,t) if 0<u<=cap})

def digest_arrays(*xs):
    h=hashlib.sha256()
    for x in xs:
        a=np.ascontiguousarray(x);h.update(str((a.shape,a.dtype.str)).encode());h.update(a.data)
    return h.hexdigest()

def signed(x):return int(np.asarray(x,'<u8').view('<i8'))

class Resident:
    def __init__(self,d,f,plan,*,state=None,stat=None,active=None):
        self.d=d;self.f=f;self.plan=plan;self.buffers={};self.hist={};self.fields={};self.sweep=0
        self.last_checkpoint=CLOCK();self.parent=(f.width==2048 and np.array_equal(f.slots,np.arange(2048)))
        arrays=dict(state=f.initial if state is None else state,ref=f.refs,order=f.order,nn=f.nn,core=f.core,
                    th=f.th,ids=f.ids,stat=np.zeros((f.width,7),'<u8') if stat is None else stat,
                    active=np.zeros(f.width,'<u8') if active is None else active,
                    field=np.zeros((f.width,(f.n+31)//32),'<u4'),parent=np.zeros((128,2,3),'<u8'))
        for name,a in arrays.items():self.buffers[name]=(d.upload(a),a.shape,a.dtype)
        if stat is not None:
            self.sweep=int(stat[0,2]);assert np.all(stat[:,2]==self.sweep) and np.all(stat[:,0]==self.sweep*f.n)

    def ptr(self,name):return self.buffers[name][0]

    def get(self,name):
        ptr,shape,dtype=self.buffers[name];return self.d.download(ptr,np.empty(shape,dtype))

    def close(self):
        for ptr,_,_ in self.buffers.values():self.d.cuMemFree_v2(ptr)
        self.buffers.clear()

    def advance(self,sweeps,*,field=False,trace=0):
        f=self.f;d=self.d
        if not (0<sweeps<=2**32-1 and (self.sweep+sweeps)*f.n<2**64-32 and 0<=trace<=min(sweeps*f.n,2**32-1)):
            raise ValueError('out-of-domain launch')
        log=np.empty((f.width,trace,4),'<i4') if trace else None
        t=d.upload(log) if trace else Q(0)
        try:
            args=[self.ptr(n) for n in ('state','ref','order','nn','core','th','ids','stat','active')]
            args += [self.ptr('field') if field else Q(0),t,U(f.n),U(f.size),U(sweeps),U(trace),Q(KEY)]
            sec=d.launch('advance',f.width,32,f.size,args);self.sweep+=sweeps
            if field:self.fields[self.sweep]=self.get('field')
            self.trace=d.download(t,log) if trace else None
            return sec
        finally:
            if trace:d.cuMemFree_v2(t)

    def bin(self,end):
        if end!=self.sweep or end in self.hist:raise ValueError('non-boundary observation')
        x=self.get('stat')[:,3:6].copy()
        p=np.empty(0,'<u8')
        if self.parent:
            self.d.launch('parent_bins',128,6,0,[self.ptr('stat'),self.ptr('parent')]);p=self.get('parent')
            np.testing.assert_array_equal(x.reshape(128,8,2,3).sum(1),p)
        self.hist[end]=(x,p)
        return x.reshape(128,8,2,3) if self.parent else x,p

    def fingerprint(self):
        # Active hardware times deliberately excluded: new execution is NOT bitwise deterministic in wall time.
        xs=[self.get('state'),self.get('stat')]
        for t in sorted(self.hist):xs.extend(self.hist[t]);xs.append(np.uint64(t))
        for t in sorted(self.fields):xs.extend((np.uint64(t),self.fields[t]))
        return digest_arrays(*xs)

    def checkpoint(self,path):
        start=CLOCK();f=self.f
        meta=dict(version=1,campaign_key=KEY,b=f.b,r=f.r,sweep=self.sweep,protocol=protocol(),packet=f.packet_hash,
                  plan=self.plan,bin_ends=sorted(self.hist),field_times=sorted(self.fields),stat_columns=['attempts','accepted','sweeps','core_species_sum','core_occ_sum','whole_species_sum','energy_delta_twos_complement'],
                  field_format='little uint32 bits; ascending global C-flat interior rank; zero tail')
        a=dict(meta=np.array(json.dumps(meta,sort_keys=True)),state=self.get('state'),stat=self.get('stat'),active_ns=self.get('active'),slots=f.slots,
               parent_ids=f.parents,centers=f.centers,stream_ids=f.ids)
        for t,(x,p) in self.hist.items():a[f'bin{t}']=x;a[f'parent{t}']=p
        for t,x in self.fields.items():a[f'field{t}']=x
        tmp=path.with_suffix('.partial')
        with tmp.open('wb') as out:np.savez(out,**a);out.flush();os.fsync(out.fileno())
        os.replace(tmp,path);subprocess.run(['sync',str(VOL)],check=True)
        elapsed=CLOCK()-start;self.last_checkpoint=CLOCK();return elapsed,path.stat().st_size

    @classmethod
    def restore(cls,path,d):
        start=CLOCK()
        with np.load(path,allow_pickle=False) as a:
            meta=json.loads(str(a['meta']));assert meta['version']==1 and meta['protocol']==protocol() and meta['campaign_key']==KEY
            f=Fixture(meta['b'],meta['r'],a['slots']);assert meta['packet']==f.packet_hash
            for name,val in [('parent_ids',f.parents),('centers',f.centers),('stream_ids',f.ids)]:np.testing.assert_array_equal(a[name],val)
            b=cls(d,f,meta['plan'],state=a['state'],stat=a['stat'],active=a['active_ns']);assert b.sweep==meta['sweep']
            b.hist={t:(a[f'bin{t}'],a[f'parent{t}']) for t in meta['bin_ends']};b.fields={t:a[f'field{t}'] for t in meta['field_times']}
        return b,CLOCK()-start

def qualify(d):
    assert tuple(nexts:=list(__import__('itertools').islice(philox_words(0,0,0),4)))==(0x6627e8d5,0xe169c58d,0xbc57ac4c,0x9b00dbd8)
    trials=0;observations=0;cross=0;largest=0;classes=np.zeros(3,'<i8')
    for b in (8,9):
        for r in range(1,8):
            f=Fixture(b,r,[0,2037]);n=f.n;ns=max(2,(64+n-1)//n)
            # b08 crosses the cursor's low-word wrap INSIDE an update; b09 starts beyond the largest nominal cap attempt.
            start=2**32//n if b==8 else (60_000_000*1419+37)//n
            s=np.zeros((2,7),'<u8');s[:,0]=start*n;s[:,2]=start
            x=Resident(d,f,{},stat=s);x.advance(ns,field=True,trace=ns*n)
            packed=x.get('state');stat=x.get('stat');field=x.fields[x.sweep].view('u1')
            for i in range(f.width):
                trace,state,obs,acc,delta,bits=f.oracle(i,f.initial[i],start*n,ns*n)
                np.testing.assert_array_equal(x.trace[i],trace);np.testing.assert_array_equal(packed[i],state)
                np.testing.assert_array_equal(stat[i,:6],[(start+ns)*n,acc,start+ns,*obs]);assert signed(stat[i,6])==delta
                np.testing.assert_array_equal(field[i,:len(bits)],bits);assert not field[i,len(bits):].any()
                t=trace[:,3];classes += [(trace[:,2]==0).sum(),((trace[:,2]>0)&(t==0)).sum(),t.sum()]
                trials+=len(trace);observations+=ns;cross+=start*n<2**32<=(start+ns)*n;largest=max(largest,(start+ns)*n)
            x.close()
    emit(kind='qualified',cases=14,chains_each=2,full_H_trials=trials,end_sweeps_compared=observations,
         zero_delta_trials=int(classes[0]),positive_delta_rejects=int(classes[1]),accepted_unlike=int(classes[2]),low_word_boundary_crossings=cross,
         largest_attempt_cursor=largest,zero_key_known_vector=nexts,matched='every ranked proposal, full-H delta, accept; final full interior+halo packed bytes; direct cumulative counters/energy ledger; all three integrated observables and global-order bit field')

def measure(d,b,r):
    f=Fixture(b,r,range(2048));total={1:16384,2:8192,3:4096,4:2048,5:1024,6:1024,7:1024}[r];bounds=edges(total)
    fields=[128,256,384,512] if (b,r)==(8,1) else [total*k//4 for k in (1,2,3,4)];cp=3*total//4+1
    plan=dict(cap=total,bin_ends=bounds,field_times=fields,checkpoint_interval_seconds=CHECKPOINT_SECONDS,decision_state={'mode':'audit-fixed-horizon'})
    x=Resident(d,f,plan);kernel=resident=read=write=0.;chunk=[];path=VOL/f'b{b}r{r}.npz'
    for end in sorted(set(bounds+fields+[cp])):
        old=x.sweep;t=CLOCK();sec=x.advance(end-old,field=end in fields)
        if end in bounds:x.bin(end)
        span=CLOCK()-t;kernel+=sec;resident+=span;chunk.append([old,end,sec,span])
        if end==cp or CLOCK()-x.last_checkpoint>=CHECKPOINT_SECONDS:
            write,nb=x.checkpoint(path);mark=x.fingerprint();fresh,read=Resident.restore(path,d);assert mark==fresh.fingerprint()
            fresh.close()   # Keep the original evolution genuinely uninterrupted for the replay comparator.
            emit(kind='checkpoint',beta=f.beta,r=r,n=f.n,batch=f.width,sweep=end,bytes=nb,write_seconds=write,durable_write_seconds=write,
                 read_seconds=read,bin_count=len(x.hist),field_times=sorted(x.fields),sha256=sha(path),artifact=path.name,exact=True)
    st=x.get('stat');active=x.get('active');attempts=st[:,0];np.testing.assert_array_equal(attempts,np.full(2048,total*f.n));assert np.all(st[:,2]==total)
    w=attempts.sum().item();v,c=np.unique(attempts,return_counts=True);quant=[0,.05,.5,.95,1]
    emit(kind='timing',b=b,beta=f.beta,r=r,n=f.n,batch=f.width,sweeps=total,attempts=w,completed_attempt_histogram={str(int(a)):int(z) for a,z in zip(v,c)},
         kernel_seconds=kernel,resident_wall_seconds=resident,kernel_card_aps=w/kernel,resident_card_aps=w/resident,
         chain_ns_quantiles=np.quantile(active,quant).tolist(),active_timer='sum of per-block globaltimer ns across advance launches, excludes scheduling before dispatch',
         active_ns_u64le_zlib_b64=base64.b64encode(zlib.compress(active.tobytes())).decode(),accepted=int(st[:,1].sum()),stream_id_first=int(f.ids[0]),stream_id_last=int(f.ids[-1]),
         chunks_start_end_cuda_seconds_host_seconds=chunk,checkpoint_sweep=cp,checkpoint_write_seconds=write,checkpoint_read_seconds=read,field_times=fields,
         end_to_end_definition='resident includes all advance launches/sync, on-device parent bins/host cumulative bin reads and optional field copies; allocations/packing and deliberate checkpoint/restart timed separately')
    if (b,r)==(9,7):
        # Child uses a fresh Python process, CUDA context/buffers and the published volume file. Replay continuation across a bin/field edge.
        expected=x.fingerprint();cmd=subprocess.run([sys.executable,__file__,'replay',str(path)],check=True,text=True,capture_output=True)
        result=json.loads(cmd.stdout.strip());assert result['digest']==expected
        emit(kind='replay',**result,uninterrupted_sha256=expected,matched=True)
    x.close()

def replay(d,path):
    x,t=Resident.restore(path,d);start=x.sweep
    for end in sorted(set(x.plan['bin_ends']+x.plan['field_times'])):
        if end<=start:continue
        x.advance(end-x.sweep,field=end in x.plan['field_times'])
        if end in x.plan['bin_ends']:x.bin(end)
    print(json.dumps(dict(digest=x.fingerprint(),fresh_process=True,restored_sweep=start,end_sweep=x.sweep,elapsed_read_restore_seconds=t,
                          matched_members='full interior+halo state; all seven counters, partial/cumulative sums, every per-start/parent bin and saved mask')))
    x.close()

def cadence(d):
    f=Fixture(9,7,range(2048));bounds=edges(60_000_000);fields=[256,512,768,1024]
    plan=dict(cap=60_000_000,bin_ends=bounds,field_times=fields,checkpoint_interval_seconds=CHECKPOINT_SECONDS,
              decision_state={'mode':'bounded wall-cadence benchmark; never continue toward the cap'})
    x=Resident(d,f,plan);landmarks=sorted(set(bounds+fields));path=VOL/'cadence.npz'
    for period in (1,2):
        begin=CLOCK();initial=x.sweep;kernel=0.;launches=0
        while CLOCK()-begin<CHECKPOINT_SECONDS:
            if x.sweep>=512_000:raise RuntimeError('bounded cadence benchmark reached its safety cutoff')
            end=min(x.sweep+128,next(y for y in landmarks if y>x.sweep))
            kernel+=x.advance(end-x.sweep,field=end in fields)
            if end in bounds:x.bin(end)
            launches+=1
        elapsed=CLOCK()-begin;sec,size=x.checkpoint(path);fp=x.fingerprint();fresh,read=Resident.restore(path,d)
        assert fp==fresh.fingerprint();x.close();x=fresh
        st=x.get('stat');assert np.all(st[:,0]==x.sweep*f.n)
        emit(kind='cadence',period=period,beta=f.beta,r=7,n=f.n,batch=f.width,start_sweep=initial,end_sweep=x.sweep,
             measured_attempts=int(st[:,0].sum())-initial*f.n*f.width,target_seconds=CHECKPOINT_SECONDS,
             resident_wall_seconds=elapsed,kernel_seconds=kernel,launches=launches,max_chunk_sweeps=128,durable_write_seconds=sec,
             read_seconds=read,bytes=size,sha256=sha(path),artifact=path.name,exact=True)
    x.close()

def long_chain(d):
    f=Fixture(9,7,[0]);target=600_000;stride=5_000;n=f.n;x=Resident(d,f,dict(cap=target,decision_state={'mode':'single-chain-overflow-audit'}))
    h0=full(f.unpack(0,f.initial[0]));start=CLOCK();cuda=0.;rows=[];classes=[0,0,0];tested=0
    for stop in range(stride,target+1,stride):
        row=x.get('state')[0];stat=x.get('stat')[0];state=f.unpack(0,row);h=full(state);assert h==h0+signed(stat[6])
        # Include the actual accept/reject path of a stratified sequence of trial windows, not just accepted energy telescoping.
        limit=48;trace,*_=f.oracle(0,row,int(stat[0]),limit);before=x.sweep
        cuda+=x.advance(stop-before,trace=limit);np.testing.assert_array_equal(x.trace[0],trace)
        idx=np.sort(f.sites(0)[:n]);same=reject=accept=0
        for a,b,de,take in trace:
            a,b=idx[a],idx[b];eq=state[a]==state[b];same+=int(eq);reject+=int(not eq and not take);accept+=int(take)
            if take:state[a],state[b]=state[b],state[a]
        classes[0]+=same;classes[1]+=reject;classes[2]+=accept;tested+=limit;rows.append([int(stat[0]),limit,h,same,reject,accept])
    stat=x.get('stat')[0];h=full(f.unpack(0,x.get('state')[0]));assert h==h0+signed(stat[6]) and int(stat[0])==851400000 and int(stat[2])==target
    emit(kind='long_chain',beta=f.beta,r=7,n=n,batch=1,sweeps=int(stat[2]),completed_attempts=int(stat[0]),accepted=int(stat[1]),kernel_seconds=cuda,
         wall_seconds_including_cpu_checks=CLOCK()-start,active_ns=int(x.get('active')[0]),initial_H=h0,final_H=h,end_of_sweep_overlap_sums=stat[3:6].tolist(),
         full_H_trial_deltas=tested,noop_reject_accept=classes,full_H_windows_first_attempt_count_H_noop_reject_accept=rows,
         parent_id=f.parents[0].tolist(),center=int(f.centers[0]),stream_id=int(f.ids[0]),matched=True);x.close()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['audit','replay']);p.add_argument('path',nargs='?');a=p.parse_args();d=Driver()
    if a.mode=='replay':replay(d,Path(a.path))
    else:
        emit(kind='device',**d.info);qualify(d)
        for b in (8,9):
            for r in range(1,8):measure(d,b,r)
        long_chain(d);cadence(d);emit(kind='complete')
