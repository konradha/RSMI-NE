"""Small CUDA driver binding; synchronous control points, no simulator or timing fallback."""
import ctypes as C
import numpy as np

I,U,Q,P,Z=C.c_int,C.c_uint,C.c_uint64,C.c_void_p,C.c_size_t

def pointer(x): return C.byref(x)

class Driver:
    def __init__(self):
        lib=C.CDLL('libcuda.so.1')
        signatures={'cuInit':[U], 'cuDeviceGetCount':[C.POINTER(I)], 'cuDeviceGet':[C.POINTER(I),I],
            'cuDeviceGetName':[P,I,I], 'cuDeviceGetUuid':[P,I], 'cuDriverGetVersion':[C.POINTER(I)],
            'cuDeviceGetAttribute':[C.POINTER(I),I,I], 'cuCtxCreate_v2':[C.POINTER(P),U,I],
            'cuModuleLoad':[C.POINTER(P),C.c_char_p], 'cuModuleGetFunction':[C.POINTER(P),P,C.c_char_p],
            'cuMemAlloc_v2':[C.POINTER(Q),Z], 'cuMemFree_v2':[Q], 'cuMemcpyHtoD_v2':[Q,P,Z],
            'cuMemcpyDtoH_v2':[P,Q,Z], 'cuEventCreate':[C.POINTER(P),U], 'cuEventRecord':[P,P],
            'cuEventSynchronize':[P], 'cuEventElapsedTime':[C.POINTER(C.c_float),P,P],
            'cuLaunchKernel':[P,U,U,U,U,U,U,U,P,C.POINTER(P),C.POINTER(P)],
            'cuGetErrorString':[I,C.POINTER(C.c_char_p)]}
        for name,types in signatures.items():
            fn=getattr(lib,name);fn.argtypes=types;fn.restype=I
            def call(*args, f=fn, label=name):
                rc=f(*args)
                if rc:
                    msg=C.c_char_p();lib.cuGetErrorString(rc,pointer(msg));raise RuntimeError(f'{label}: {rc}: {msg.value!r}')
            setattr(self,name,call)
        self.cuInit(0);count=I();self.cuDeviceGetCount(pointer(count));assert count.value==1
        dev=I();self.cuDeviceGet(pointer(dev),0);name=C.create_string_buffer(128);self.cuDeviceGetName(name,len(name),dev)
        ctx=P();self.cuCtxCreate_v2(pointer(ctx),0,dev)
        def attr(i):
            x=I();self.cuDeviceGetAttribute(pointer(x),i,dev);return x.value
        ver=I();self.cuDriverGetVersion(pointer(ver));uuid=C.create_string_buffer(16);self.cuDeviceGetUuid(uuid,dev)
        self.info=dict(name=name.value.decode(),compute_capability=10*attr(75)+attr(76),driver_version=ver.value,
                       sm_count=attr(16),device_uuid=uuid.raw.hex(),warp=attr(10))
        assert 'L40S' in self.info['name'] and self.info['compute_capability']==89 and attr(10)==32
        mod=P();self.cuModuleLoad(pointer(mod),b'sm89.cubin');self.fn={}
        for fname in ('advance','parent_bins'):
            func=P();self.cuModuleGetFunction(pointer(func),mod,fname.encode());self.fn[fname]=func
        self.begin=P();self.end=P();self.cuEventCreate(pointer(self.begin),0);self.cuEventCreate(pointer(self.end),0)

    def upload(self,arr):
        assert arr.flags.c_contiguous
        ptr=Q();self.cuMemAlloc_v2(pointer(ptr),arr.nbytes);self.cuMemcpyHtoD_v2(ptr,arr.ctypes.data,arr.nbytes);return ptr

    def download(self,ptr,arr): self.cuMemcpyDtoH_v2(arr.ctypes.data,ptr,arr.nbytes);return arr

    def launch(self,name,blocks,threads,shared,args):
        argv=(P*len(args))(*(C.cast(C.pointer(x),P) for x in args));self.cuEventRecord(self.begin,None)
        self.cuLaunchKernel(self.fn[name],blocks,1,1,threads,1,1,shared,None,argv,None)
        self.cuEventRecord(self.end,None);self.cuEventSynchronize(self.end);ms=C.c_float();self.cuEventElapsedTime(pointer(ms),self.begin,self.end)
        return ms.value/1000
