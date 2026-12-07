// sm_89. One warp evolves one physically identified cavity, strictly serial moves.
#include <cuda_runtime.h>
#include <stdint.h>
namespace {
using U = unsigned long long;
constexpr unsigned mask = 0xffffffffu;
__device__ U now_ns() { U x; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(x)); return x; }
__device__ uint4 philox(uint4 c, uint2 k) {
    #pragma unroll
    for(int r=0;r<10;++r) {
        constexpr unsigned m=0xd2511f53u,n=0xcd9e8d57u;
        c=make_uint4(__umulhi(n,c.z)^c.y^k.x,n*c.z,__umulhi(m,c.x)^c.w^k.y,m*c.x);
        k.x+=0x9e3779b9u;k.y+=0xbb67ae85u;
    }
    return c;
}
struct Words {
    uint4 c, page; uint2 key; unsigned pos=4;
    __device__ unsigned next() {
        if(pos==4) {
            page=philox(c,key);pos=0;
        }
        unsigned w=pos==0?page.x:pos==1?page.y:pos==2?page.z:page.w;
        if(++pos==4) {
            // Fail closed rather than alias the next attempt's counter dimension.
            if(c.w==0xffffffffu) asm volatile("trap;");
            ++c.w;
        }
        return w;
    }
    __device__ unsigned index(unsigned n,unsigned cut) {
        for(;;) { U v=U(next())*n;if(unsigned(v)>=cut)return v>>32; }
    }
};
__device__ int energy(int t,int c) {int d=c-(t==1?3:5);return t?d*d:0;}
}
extern "C" __global__ void advance(unsigned char* states,const unsigned char* refs,
    const unsigned short* order,const unsigned short* nn,const unsigned char* core,
    const U* th,const unsigned* ids,U* stats,U* active_ns,unsigned* field,int4* trace,
    unsigned n,unsigned size,unsigned sweeps,unsigned trace_limit,U key) {
    extern __shared__ unsigned char st[];
    const int lane=threadIdx.x, id=blockIdx.x;
    const U begin=now_ns();
    auto* row=states+size_t(id)*size;auto* ref=refs+size_t(id)*n;
    auto* rank=order+size_t(id)*n;auto* stat=stats+size_t(id)*7;
    for(unsigned j=lane;j<size;j+=32)st[j]=row[j];
    __syncwarp();
    const U first=stat[0]; const unsigned sid=ids[id],cut=(0u-n)%n;
    U done=0,accepted=0,cs=0,os=0,ws=0; long long dE=0;
    for(unsigned sweep=0;sweep<sweeps;++sweep) {
        for(unsigned g=0;g<n;g+=32) {
            U t=first+done+lane;
            Words words{{unsigned(t),unsigned(t>>32),sid,0},{},{unsigned(key),unsigned(key>>32)}};
            int ar=words.index(n,cut),br=words.index(n,cut);
            unsigned hi=words.next(),lo=words.next();
            int aa=rank[ar],bb=rank[br];
            for(unsigned k=0;k<32 && g+k<n;++k) {
                int a=__shfl_sync(mask,aa,k),b=__shfl_sync(mask,bb,k);
                U u=(U(__shfl_sync(mask,hi,k))<<32)|__shfl_sync(mask,lo,k);
                int ta=st[a]&3,tb=st[b]&3,de=0,take=0;
                if(ta!=tb) {
                    int dn=(tb!=0)-(ta!=0);
                    int s=lane==0?a:lane==1?b:dn && lane<8?int(nn[6*a+lane-2]):
                          dn && lane<14?int(nn[6*b+lane-8]):-1;
                    unsigned peers=__match_any_sync(mask,s);bool own=s>=0 && lane==__ffs(peers)-1;
                    int after=0,change=0;
                    if(own) {
                        int before=st[s],t0=before&3,c0=before>>2;
                        int t1=s==a?tb:s==b?ta:t0;
                        int c1=c0+dn*(int(bool(peers&0xfcu))-int(bool(peers&0x3f00u)));
                        after=t1+4*c1;change=energy(t1,c1)-energy(t0,c0);
                    }
                    de=__reduce_add_sync(mask,change);take=(de<=0 || u<th[de]);
                    if(take && own)st[s]=static_cast<unsigned char>(after);
                    __syncwarp();accepted+=take;if(take)dE+=de;
                }
                if(done<trace_limit) {
                    int x=__shfl_sync(mask,ar,k),y=__shfl_sync(mask,br,k);
                    if(!lane)trace[size_t(id)*trace_limit+done]=make_int4(x,y,de,take);
                }
                ++done;
            }
        }
        int c=0,o=0,w=0;
        for(unsigned j=lane;j<n;j+=32) {
            int t=st[j]&3,r=ref[j];w+=(r==t);if(core[j]) { c+=(r==t);o+=((r!=0)==(t!=0)); }
        }
        cs+=__reduce_add_sync(mask,c);os+=__reduce_add_sync(mask,o);ws+=__reduce_add_sync(mask,w);
    }
    if(field) {
        unsigned stride=(n+31)/32;
        for(unsigned g=0;g<n;g+=32) {
            unsigned j=g+lane;bool match=j<n && (st[rank[j]]&3)==ref[rank[j]];
            unsigned word=__ballot_sync(mask,match);if(!lane)field[size_t(id)*stride+g/32]=word;
        }
    }
    for(unsigned j=lane;j<size;j+=32)row[j]=st[j];
    if(!lane){stat[0]=first+done;stat[1]+=accepted;stat[2]+=sweeps;stat[3]+=cs;stat[4]+=os;stat[5]+=ws;stat[6]+=U(dE);active_ns[id]+=now_ns()-begin;}
}
// Integer numerators for parent mean bins: separate starts, eight centers equally weighted.
extern "C" __global__ void parent_bins(const U* stats,U* out) {
    unsigned p=blockIdx.x,start=threadIdx.x/3,f=threadIdx.x%3; U sum=0;
    for(unsigned center=0;center<8;++center)sum+=stats[((p*8+center)*2+start)*7+3+f];
    out[p*6+start*3+f]=sum;
}
