"""Bounded private-fixture CUDA driver timing worker (stdlib only; no simulation output)."""
import argparse
import ctypes as C
import json
from pathlib import Path
import statistics
import struct
import time
from zipfile import ZipFile

I,U,Q,P,Z=C.c_int,C.c_uint,C.c_uint64,C.c_void_p,C.c_size_t
ALL_BATCHES=(1,32,128,256,512,1024,2048,4096,8192,16384,32768)
STEPS=256


def emit(**fields): print(json.dumps(fields, allow_nan=False, separators=(',',':')),flush=True)


class Driver:
    def __init__(self):
        lib=C.CDLL('libcuda.so.1')
        sig={'cuInit':[U], 'cuDeviceGetCount':[C.POINTER(I)], 'cuDeviceGet':[C.POINTER(I),I],
             'cuDeviceGetName':[P,I,I], 'cuDeviceGetUuid':[P,I], 'cuDriverGetVersion':[C.POINTER(I)],
             'cuDeviceGetAttribute':[C.POINTER(I),I,I], 'cuCtxCreate_v2':[C.POINTER(P),U,I],
             'cuModuleLoad':[C.POINTER(P),C.c_char_p], 'cuModuleGetFunction':[C.POINTER(P),P,C.c_char_p],
             'cuMemAlloc_v2':[C.POINTER(Q),Z], 'cuMemFree_v2':[Q],
             'cuMemcpyHtoD_v2':[Q,P,Z], 'cuMemcpyDtoH_v2':[P,Q,Z],
             'cuEventCreate':[C.POINTER(P),U], 'cuEventRecord':[P,P], 'cuEventSynchronize':[P],
             'cuEventElapsedTime':[C.POINTER(C.c_float),P,P],
             'cuLaunchKernel':[P,U,U,U,U,U,U,U,P,C.POINTER(P),C.POINTER(P)],
             'cuGetErrorString':[I,C.POINTER(C.c_char_p)]}
        for name,types in sig.items():
            fn=getattr(lib,name); fn.argtypes=types; fn.restype=I
            def call(*args, f=fn, label=name):
                rc=f(*args)
                if rc:
                    msg=C.c_char_p(); lib.cuGetErrorString(rc,C.byref(msg))
                    raise RuntimeError(f'{label}: {rc}: {msg.value!r}')
            setattr(self,name,call)
        self.cuInit(0); count=I(); self.cuDeviceGetCount(C.byref(count)); assert count.value==1
        dev=I(); self.cuDeviceGet(C.byref(dev),0); name=C.create_string_buffer(128)
        self.cuDeviceGetName(name,len(name),dev); self.name=name.value.decode()
        self.ctx=P(); self.cuCtxCreate_v2(C.byref(self.ctx),0,dev)
        def attr(i):
            x=I(); self.cuDeviceGetAttribute(C.byref(x),i,dev); return x.value
        ver=I(); self.cuDriverGetVersion(C.byref(ver)); uuid=C.create_string_buffer(16); self.cuDeviceGetUuid(uuid,dev)
        self.arch=10*attr(75)+attr(76)
        emit(kind='device',name=self.name,compute_capability=self.arch,driver_version=ver.value,
             sm_count=attr(16),device_uuid=uuid.raw.hex(),warp=attr(10))
        self.module=P(); self.fn=P();self.begin=P();self.end=P()
        self.cuModuleLoad(C.byref(self.module),f'sm{self.arch}.cubin'.encode())
        self.cuModuleGetFunction(C.byref(self.fn),self.module,b'advance')
        self.cuEventCreate(C.byref(self.begin),0);self.cuEventCreate(C.byref(self.end),0)

    def allocate(self,n):
        buf=Q(); self.cuMemAlloc_v2(C.byref(buf),n); return buf

    def upload(self,buf,raw): self.cuMemcpyHtoD_v2(buf,raw,len(raw))

    def loaded(self,raw):
        buf=self.allocate(len(raw));self.upload(buf,raw);return buf

    def run(self,case,batch,steps,seed,bank,neighbors,th,check=False):
        size=case['size']; length=size*batch
        host=(bank*((batch+case['templates']-1)//case['templates']))[:length]
        dest=C.create_string_buffer(length); acc=(U*batch)()
        states=self.allocate(length); cn=self.allocate(4*batch); trace=self.allocate(16*steps*batch) if check else Q(0)
        try:
            args=[states,neighbors,th,cn,trace,U(case['n']),U(size),U(steps),Q(0),Q(seed)]
            argv=(P*len(args))(*(C.cast(C.pointer(x),P) for x in args))
            t=time.perf_counter();self.upload(states,host)
            self.cuEventRecord(self.begin,None)
            self.cuLaunchKernel(self.fn,batch,1,1,32,1,1,size,None,argv,None)
            self.cuEventRecord(self.end,None);self.cuEventSynchronize(self.end)
            self.cuMemcpyDtoH_v2(dest,states,length);self.cuMemcpyDtoH_v2(acc,cn,4*batch)
            e2e=time.perf_counter()-t
            ms=C.c_float();self.cuEventElapsedTime(C.byref(ms),self.begin,self.end)
            if check:
                log=C.create_string_buffer(16*steps*batch);self.cuMemcpyDtoH_v2(log,trace,len(log))
                return log.raw,dest.raw,list(acc)
            return ms.value/1000.,e2e,sum(acc)
        finally:
            self.cuMemFree_v2(states); self.cuMemFree_v2(cn)
            if check:self.cuMemFree_v2(trace)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('gpu',choices=['H100','L40S']);args=p.parse_args()
    d=Driver();assert args.gpu in d.name and d.arch=={'H100':90,'L40S':89}[args.gpu]
    with ZipFile('fixtures.zip') as z:
        m=json.loads(z.read('metadata.json')); cases=m['cases'];seed=m['seed'];checks=m['qualification_attempts']
        def get(c):
            prefix=c['prefix'];return (z.read(prefix+'.bank'),d.loaded(z.read(prefix+'.nn')),d.loaded(z.read(f"b{c['b']}.th")))
        for c in cases:  # Fail closed: verify every beta and radius before reporting ANY timing.
            bank,nn,th=get(c);pr=c['prefix']
            trace,state,count=d.run(c,4,checks,seed,bank,nn,th,True)
            expected=z.read(pr+'.trace');final=z.read(pr+'.final')
            if trace!=expected or state!=final: raise ValueError(f'full-torus oracle mismatch: {pr}')
            assert count==[sum(v[3] for v in struct.iter_unpack('<4i',expected[i*16*checks:(i+1)*16*checks])) for i in range(4)]
            d.cuMemFree_v2(nn);d.cuMemFree_v2(th)
        emit(kind='qualified',cases=len(cases),chains_per_case=4,full_H_attempts_per_chain=checks,
             matched='all (a,b,integer delta,accept) traces, per-chain accept counts and all final packed interior/halo bytes')
        for c in cases:
            bank,nn,th=get(c); seen=[]
            d.run(c,32,STEPS,seed+7,bank,nn,th)  # untimed warmup; input is reset in each repetition
            for batch in ALL_BATCHES:
                raw=[d.run(c,batch,STEPS,seed+q,bank,nn,th) for q in (11,12,13)]
                work=batch*STEPS
                card=work/statistics.median(x[0] for x in raw)
                e2e=work/statistics.median(x[1] for x in raw)
                emit(kind='timing',beta=c['beta'],fixture=c['fixture'],r=c['r'],n=c['n'],batch=batch,
                     attempts_per_rep=work,kernel_seconds=[x[0] for x in raw],e2e_seconds=[x[1] for x in raw],
                     accepted_per_rep=[x[2] for x in raw],acceptance_fraction=sum(x[2] for x in raw)/(3*work),
                     kernel_card_aps=card,kernel_chain_aps=card/batch,e2e_card_aps=e2e,e2e_chain_aps=e2e/batch)
                seen.append(card)
                # Probe beyond 2048; require three adjacent high-width points to call a plateau.
                if batch>=8192 and min(seen[-3:])>=.9*max(seen):break
            d.cuMemFree_v2(nn);d.cuMemFree_v2(th)
    emit(kind='complete')


if __name__=='__main__':main()
