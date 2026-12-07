"""Warm-only actual parents, independent full-periodic-H CPU oracle, fixed campaign identities."""
from decimal import Decimal,localcontext
from pathlib import Path
import hashlib
import numpy as np

KEY=0x4e482d4155444954
M32=2**32-1
XYZ=np.indices((20,)*3).reshape(3,-1).T
GRID=np.arange(8000).reshape((20,)*3)
NN=np.stack([np.roll(GRID,s,ax).ravel() for ax in range(3) for s in (-1,1)],axis=1)

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def tables(beta):
    with localcontext() as c:
        c.prec=100;return np.array([0]+[int((-Decimal(beta)*i).exp()*2**64) for i in range(1,351)],'<u8')

def full(t):
    # No cached counts, first-shell approximation, or changed-site calculations.
    a=t.reshape(20,20,20);occ=(a!=0).astype(np.int16)
    m=sum(np.roll(occ,d,axis=k) for k in range(3) for d in (-1,1))
    return int(np.sum(occ*(m-np.where(a==1,3,5))**2))

def philox_words(attempt,sid,key=KEY):
    for block in range(2**32):
        x,y,z,w=attempt&M32,attempt>>32,sid,block;k0,k1=key&M32,key>>32
        for _ in range(10):
            m0=0xd2511f53*x;m1=0xcd9e8d57*z
            x,y,z,w=(m1>>32)^y^k0,m1&M32,(m0>>32)^w^k1,m0&M32
            k0=(k0+0x9e3779b9)&M32;k1=(k1+0xbb67ae85)&M32
        yield from (x,y,z,w)
    raise OverflowError('Philox attempt exhausted')

def rank(words,n):
    for w in words:
        m=w*n
        if m&M32>=2**32%n:return m>>32
    raise OverflowError

def packed(t,sites):return (t[sites]+4*(t[NN[sites]]!=0).sum(axis=1,dtype='u1')).astype('u1')

class Fixture:
    def __init__(self,b,r,slots):
        assert b in (8,9) and 1<=r<=7
        self.b=b;self.r=r;self.slots=np.array(slots,'<u4');self.width=len(slots)
        assert len(np.unique(self.slots))==self.width and self.slots.max()<2048
        path=Path(f'b{b:02}.npz');self.packet_hash=sha(path)
        with np.load(path) as f:
            self.allrefs=f['states'].reshape(128,8000);self.beta=str(f['beta']);centers=f['centers'];ids=f['ids']
        assert self.beta=={8:'2.711111111111',9:'3.05'}[b] and centers.shape==(128,8)
        self.ids=(np.uint32(((b-8)*7+r-1)*2048)+self.slots).astype('<u4')
        self.parents=ids[self.slots//16];self.centers=centers[self.slots//16,self.slots//2%8]
        mid=4210;disp=XYZ-XYZ[mid];sq=(disp**2).sum(axis=1)
        ball=np.flatnonzero(sq<=r*r);shell=np.setdiff1d(NN[ball],ball);sites=np.r_[ball,shell]
        self.size=len(sites);self.n=len(ball);self.core=(sq[ball]<=1).astype('u1');lookup=np.full(8000,-1,'i4');lookup[sites]=np.arange(self.size)
        self.nn=lookup[NN[ball]].astype('<u2');assert self.core.sum()==7 and self.nn.max()<self.size
        self.offset=disp[sites];self.th=tables(self.beta);self.refs=np.empty((self.width,self.n),'u1')
        self.initial=np.empty((self.width,self.size),'u1');self.order=np.empty((self.width,self.n),'<u2')
        for j,slot in enumerate(self.slots):
            p=int(slot)//16;s=self.sites(j);inside=s[:self.n];self.order[j]=np.argsort(inside)
            ref=self.allrefs[p];self.refs[j]=ref[inside];t=ref
            if slot%2:
                t=ref.copy();order=inside[self.order[j]]
                init=np.random.Generator(np.random.PCG64(np.random.SeedSequence([KEY,int(self.ids[j]),0x5045524d])))
                t[order]=init.permutation(t[order]);
            self.initial[j]=packed(t,s)

    def sites(self,j):return np.ravel_multi_index(((self.offset+XYZ[self.centers[j]])%20).T,(20,20,20))

    def unpack(self,j,row):
        t=self.allrefs[int(self.slots[j])//16].copy();sites=self.sites(j);t[sites[:self.n]]=row[:self.n]&3
        np.testing.assert_array_equal(packed(t,sites),row)
        np.testing.assert_array_equal(np.bincount(t,minlength=3),[2000,2400,3600]);return t

    def oracle(self,j,row,first,steps):
        t=self.unpack(j,row);sites=self.sites(j);ball=sites[:self.n];idx=np.sort(ball);h=full(t);h0=h
        log=[];obs=np.zeros(3,'<u8');accept=0
        for k in range(steps):
            words=philox_words(first+k,int(self.ids[j]));a=rank(words,self.n);b=rank(words,self.n);u=(next(words)<<32)|next(words)
            ia,ib=idx[a],idx[b];unlike=t[ia]!=t[ib];t[ia],t[ib]=t[ib],t[ia];trial=full(t);de=trial-h
            take=bool(unlike and (de<=0 or u<int(self.th[de])))
            if take:h=trial;accept+=1
            else:t[ia],t[ib]=t[ib],t[ia]
            log.append((a,b,de,int(take)))
            if (first+k+1)%self.n==0:
                cur=t[ball];ref=self.refs[j];c=self.core!=0
                obs+=np.array([(cur[c]==ref[c]).sum(),((cur[c]!=0)==(ref[c]!=0)).sum(),(cur==ref).sum()],'<u8')
        bits=np.packbits(t[idx]==self.allrefs[int(self.slots[j])//16,idx],bitorder='little')
        return np.array(log,'<i4'),packed(t,sites),obs,accept,h-h0,bits
