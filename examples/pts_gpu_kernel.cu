// One warp per independent cavity. State is (type + 4*occupied-neighbor-count)
// on the ball and first shell. Counts are initialized from the entire torus.
// First-shell species never change, but their affected energy terms do change.
#include <cuda_runtime.h>
#include <stdint.h>

namespace {
using U = unsigned long long;
constexpr U golden = 0x9e3779b97f4a7c15ULL;
struct Words {
    U key, cached = 0;
    unsigned cursor = 0;
    __device__ unsigned next() {
        if (cursor++ & 1) return unsigned(cached);
        U x = key + U((cursor-1)>>1)*golden;
        x = (x^(x>>30))*0xbf58476d1ce4e5b9ULL;
        x = (x^(x>>27))*0x94d049bb133111ebULL;
        cached = x^(x>>31);
        return unsigned(cached>>32);
    }
    __device__ int uniform(unsigned n, unsigned cutoff) {
        for (;;) { U m = U(next())*n; if (unsigned(m)>=cutoff) return int(m>>32); }
    }
};
__device__ int energy(int t, int c) {
    int d=c-(t==1 ? 3 : 5);
    return t ? d*d : 0;
}
}

extern "C" __global__ void advance(unsigned char* states, const unsigned short* nn,
    const U* thresholds, unsigned* counts, int4* trace, unsigned n, unsigned size,
    unsigned steps, U first, U seed) {
    extern __shared__ unsigned char st[];
    constexpr unsigned mask=0xffffffffu;
    const int lane=threadIdx.x, id=blockIdx.x;
    auto* row=states+size_t(id)*size;
    for (unsigned j=lane;j<size;j+=32) st[j]=row[j];
    __syncwarp();
    const unsigned cutoff=(0u-n)%n;
    unsigned accepted=0;
    for (unsigned group=0;group<steps;group+=32) {
        U t=first+group+lane;
        // Same word stream as the native nonlocal sub-sweep. No local sub-sweep.
        U index=t+(t/n)*n;
        Words w{seed^(U(id)*golden)^(index*0xd1342543de82ef95ULL)^0x5678ULL};
        int a0=w.uniform(n,cutoff), b0=w.uniform(n,cutoff);
        unsigned hi0=w.next(), lo0=w.next(); // unused words never affect another attempt
        for (unsigned k=0;k<32 && group+k<steps;++k) {
            int a=__shfl_sync(mask,a0,k), b=__shfl_sync(mask,b0,k);
            unsigned hi=__shfl_sync(mask,hi0,k),lo=__shfl_sync(mask,lo0,k);
            U u=(U(hi)<<32)|lo;
            int ta=st[a]&3, tb=st[b]&3;
            int de=0, take=0;
            if (ta!=tb) {
                // Owner lanes 0,1 are the endpoints. 2..7,8..13 are the
                // respective neighbor sets for a vacancy exchange. Match and
                // aggregate before scoring: includes adjacent endpoints, shared
                // neighbors, and frozen neighbors. One writer per unique site.
                int dn=(tb!=0)-(ta!=0);
                int s=lane==0?a:lane==1?b:dn && lane<8?int(nn[6*a+lane-2]):
                      dn && lane<14?int(nn[6*b+lane-8]):-1;
                unsigned peers=__match_any_sync(mask,s);
                bool owner=s>=0 && lane==__ffs(peers)-1;
                int after=0, change=0;
                if (owner) {
                    int before=st[s], t0=before&3, c=before>>2;
                    int t1=s==a?tb:s==b?ta:t0;
                    int c1=c+dn*(int(bool(peers&0xfcu))-int(bool(peers&0x3f00u)));
                    after=t1+4*c1;
                    change=energy(t1,c1)-energy(t0,c);
                }
                de=__reduce_add_sync(mask,change);
                take=de<=0 || u<thresholds[de];
                if (take && owner) st[s]=static_cast<unsigned char>(after);
                __syncwarp();
                accepted+=take;
            }
            if (trace && !lane) trace[id*steps+group+k]=make_int4(a,b,de,take);
        }
    }
    for (unsigned j=lane;j<size;j+=32) row[j]=st[j];
    if (!lane) counts[id]=accepted;
}
