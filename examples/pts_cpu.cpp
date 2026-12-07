// C++17 native NH fixed-inventory cavity chain. See pts_cpu.py for the ABI and build.
#include <algorithm>
#include <array>
#include <cstdint>
#include <utility>

namespace {
constexpr int L=20, V=L*L*L, mid=10*(L*L+L+1);
constexpr uint64_t gold=0x9e3779b97f4a7c15ull, mult=0xd1342543de82ef95ull;
uint64_t mix(uint64_t x) {
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ull;
    x=(x^(x>>27))*0x94d049bb133111ebull;
    return x^(x>>31);
}
struct Words {
    uint64_t key, cache=0;
    unsigned cursor=0;
    uint32_t next() {
        unsigned pos=cursor++;
        if(pos&1) return uint32_t(cache);
        cache=mix(key+(pos/2)*gold); return uint32_t(cache>>32);
    }
    int index(uint32_t n,uint32_t t) {
        for(;;) { uint64_t m=uint64_t(next())*n; if(uint32_t(m)>=t) return int(m>>32); }
    }
};
// Native counter/word law and exact Lemire multiply/reject mapping. The only
// domain change is n=cavity volume instead of 8000, for BOTH draws.
void draw(uint64_t key,uint32_t n,uint32_t t,int &a,int &b,uint64_t &u) {
    uint64_t v=mix(key), x=(v>>32)*n, y=uint64_t(uint32_t(v))*n;
    if(uint32_t(x)>=t && uint32_t(y)>=t) { a=x>>32; b=y>>32; u=mix(key+gold); }
    else { Words w{key}; a=w.index(n,t); b=w.index(n,t); uint64_t hi=w.next(); u=(hi<<32)|w.next(); }
}
struct Near {int16_t m1=0,m2=0; bool adjacent=false;};
struct Geometry {
    std::array<std::array<uint16_t,6>,V> nb{};
    std::array<Near,1601> corrections{};
    Geometry() {
        int step[]={1,L,L*L};
        for(int s=0;s<V;s++) for(int d=0;d<3;d++) {
            int k=step[d], c=(s/k)%L;
            nb[s][2*d]=s+k*(c==L-1 ? 1-L : 1);
            nb[s][2*d+1]=s-k*(c==0 ? 1-L : 1);
        }
        // Both candidate sites lie in [3,17]^3 after translating center to
        // (10,10,10), so offsets of one/two edges never alias a periodic seam.
        int dirs[]={1,-1,L,-L,L*L,-L*L};
        for(int d:dirs) {
            corrections[800+d].adjacent=true;
            for(int e:dirs) if(d+e!=0) {
                auto &entry=corrections[800+d+e];
                if(!entry.m1) entry.m1=d; else entry.m2=d;
            }
        }
    }
};
const Geometry geometry;
inline int ideal(int t) { return t==1?3:5; }
inline bool core(int s) { return s==mid || std::abs(s-mid)==1 || std::abs(s-mid)==L || std::abs(s-mid)==L*L; }
inline int squared(int d) {return d*d;}
struct Cell {uint8_t t=0,m=0; int8_t S=0;};
struct Chain {
    std::array<Cell,V> c{};
    explicit Chain(const uint8_t* types) {
        for(int s=0;s<V;s++) {
            c[s].t=types[s]; for(int v:geometry.nb[s]) c[s].m+=(types[v]!=0);
        }
        for(int s=0;s<V;s++) for(int v:geometry.nb[s]) c[s].S+=residual(v);
    }
    int residual(int s) const {return c[s].t ? int(c[s].m)-ideal(c[s].t):0;}
    int delta(int a,int b) const {
        auto A=c[a], B=c[b];
        if(A.t==B.t) return 0;
        if(A.t && B.t) return 2*(ideal(A.t)-ideal(B.t))*(int(A.m)-B.m);
        if(!A.t) {std::swap(a,b);std::swap(A,B);}
        int e=ideal(A.t);
        // Remove/insert in isolation. S = sum of occupied neighbors' residuals;
        // these include exterior particles. Shared-neighbor terms below undo
        // double counting. Adjacent endpoints each change the other's count.
        int de=squared(B.m-e)-squared(A.m-e)+A.m+B.m+2*(int(B.S)-A.S);
        unsigned off=unsigned(800+b-a);
        if(off<geometry.corrections.size()) {
            auto h=geometry.corrections[off];
            if(h.adjacent) de-=2*(A.m+B.m-2*e);
            if(h.m1) de-=2*(c[a+h.m1].t!=0);
            if(h.m2) de-=2*(c[a+h.m2].t!=0);
        }
        return de;
    }
    void set(int s,int t) {
        int old=c[s].t, diff=(t!=0)-(old!=0), r=residual(s);
        c[s].t=t; int dq=residual(s)-r;
        for(int v:geometry.nb[s]) {
            c[v].S+=dq;
            if(diff) {
                c[v].m+=diff;
                if(c[v].t) for(int w:geometry.nb[v]) c[w].S+=diff;
            }
        }
    }
    // Independent full periodic Hamiltonian from species, ignoring every cache.
    int full(int a=-1,int b=-1) const {
        auto t=[&](int s){return c[s==a?b:(s==b?a:s)].t;};
        int h=0;
        for(int s=0;s<V;s++) if(int ts=t(s)) {
            int m=0; for(int v:geometry.nb[s]) m+=t(v)!=0; h+=squared(m-ideal(ts));
        }
        return h;
    }
};
void record(const Chain &chain,const uint8_t *ref,const uint16_t *sites,int n,uint8_t *out) {
    std::fill_n(out,(n+7)/8,0);
    for(int i=0;i<n;i++) if(chain.c[sites[i]].t==ref[sites[i]]) out[i>>3]|=1u<<(i&7);
}
}

// State in/out is the translated full species lattice. The cavity sites are
// passed in global-flat sort order after the SAME translation. Schedules are
// absolute sweep numbers. Terminal species + immutable key + sweep cursor
// restart the same stream with no burn-in, replay, or hidden mutable RNG state.
extern "C" int pts_run(const uint8_t* ref,uint8_t* state,const uint16_t* sites,int n,
    const uint64_t* threshold,uint64_t key,int first,int last,const int* ends,int bins,
    const int* times,int nt,uint8_t* fields,double* means,uint64_t* receipt,int audit_limit) {
    Chain chain(state);
    int q=0,o=0,Q=0, energy=chain.full(),k=0,j=0;
    int64_t sums[3]={};
    uint64_t accepted=0,same=0,same_site=0,checked[3]={};
    for(int i=0;i<n;i++) {
        int s=sites[i],t=state[s],r=ref[s]; Q+=t==r;
        if(core(s)) {q+=t==r; o+=(t!=0)==(r!=0);}
    }
    int bytes=(n+7)/8, bin_first=first;
    if(nt && times[0]==first) {record(chain,ref,sites,n,fields);++j;}
    const auto cutoff=(0u-uint32_t(n))%uint32_t(n);
    for(int sweep=first+1;sweep<=last;sweep++) {
        uint64_t index=2*uint64_t(sweep-1)*n;
        for(int i=0;i<n;i++) {
            int ai,bi; uint64_t u;
            draw(key^((index+i)*mult)^0x5678ull,n,cutoff,ai,bi,u);
            int a=sites[ai],b=sites[bi],ta=chain.c[a].t,tb=chain.c[b].t;
            int de=chain.delta(a,b);
            if(de>=256) return -1;
            bool take=ta!=tb && (de<=0 || u<threshold[de]);
            uint64_t attempt=uint64_t(sweep-1)*n+i+1;
            if(audit_limit && attempt<=uint64_t(audit_limit) && attempt%997==0) {
                int h=chain.full(); if(h!=energy || chain.full(a,b)-h!=de) return -2;
                ++checked[ta==tb?0:take?2:1];
            }
            same_site+=a==b;
            same+=ta==tb;
            if(!take) continue;
            for(int s:{a,b}) {
                int r=ref[s],old=(s==a?ta:tb),next=(s==a?tb:ta);
                int d=(r==next)-(r==old); Q+=d;
                if(core(s)) {q+=d; o+=((r!=0)==(next!=0))-((r!=0)==(old!=0));}
            }
            chain.set(a,tb); chain.set(b,ta); energy+=de; ++accepted;
        }
        sums[0]+=q; sums[1]+=o; sums[2]+=Q;
        if(k<bins && sweep==ends[k]) {
            for(int f=0;f<3;f++) {means[3*k+f]=double(sums[f])/((f==2?n:7)*(sweep-bin_first));sums[f]=0;}
            bin_first=sweep;++k;
        }
        if(j<nt && sweep==times[j]) {record(chain,ref,sites,n,fields+bytes*j);++j;}
    }
    if(k!=bins || j!=nt || chain.full()!=energy) return -3;
    for(int s=0;s<V;s++) state[s]=chain.c[s].t;
    receipt[0]=accepted;receipt[1]=same;receipt[2]=same_site;receipt[3]=energy;
    for(int i=0;i<3;i++) receipt[4+i]=checked[i];
    return 0;
}

extern "C" void pts_deltas(const uint8_t* types,const uint16_t* sites,int n,int* out) {
    Chain chain(types);
    for(int a=0;a<n;a++) for(int b=0;b<n;b++) out[a*n+b]=chain.delta(sites[a],sites[b]);
}
