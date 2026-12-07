// Audit only, not a second production sampler. Reuse the frozen cached CPU delta and
// updates verbatim; compute the test oracle independently of their neighbor table.
#include "pts_cpu.cpp"
#include <cstring>
#include <limits>

namespace {
using U32=uint32_t;
using U64=uint64_t;
using Block=std::array<U32,4>;
Block philox(Block b,U64 seed) {
    U32 ka=U32(seed),kb=U32(seed>>32);
    for(int round=0;round<10;++round){
        U64 x=U64(b[0])*0xd2511f53u,y=U64(b[2])*0xcd9e8d57u;
        b={U32(y>>32)^b[1]^ka,U32(y),U32(x>>32)^b[3]^kb,U32(x)};
        ka+=0x9e3779b9u;kb+=0xbb67ae85u;
    }
    return b;
}
struct Cursor {
    U64 t,seed;
    U32 stream,block=0,pos=0;
    Block words;
    bool next(U32 &out){
        if(pos==4){
            if(block==UINT32_MAX)return false;
            words=philox({U32(t),U32(t>>32),stream,++block},seed);pos=0;
        }
        out=words[pos++];return true;
    }
    bool site(U32 n,U32 cutoff,U32 &out){
        U32 w;
        while(next(w)){
            U64 m=U64(w)*n;
            if(U32(m)>=cutoff){out=U32(m>>32);return true;}
        }
        return false;
    }
};
// Compute both H values by independently traversing the entire periodic torus.
// Does not use cached m/S/residual, geometry.nb, Chain::full, or a changed set.
int periodic_H(const Chain &ch,int a=-1,int b=-1){
    auto sp=[&](int i){return int(ch.c[i==a?b:i==b?a:i].t);};
    int h=0;
    for(int x=0;x<20;x++)for(int y=0;y<20;y++)for(int z=0;z<20;z++){
        int i=x*400+y*20+z,t=sp(i);
        if(!t)continue;
        int m=(sp(((x+1)%20)*400+y*20+z)!=0)+(sp(((x+19)%20)*400+y*20+z)!=0)
             +(sp(x*400+((y+1)%20)*20+z)!=0)+(sp(x*400+((y+19)%20)*20+z)!=0)
             +(sp(x*400+y*20+(z+1)%20)!=0)+(sp(x*400+y*20+(z+19)%20)!=0);
        int d=m-(t==1?3:5);h+=d*d;
    }
    return h;
}
}
extern "C" void pts_audit_block(U32* ctr,U64 key){
    Block b;std::memcpy(b.data(),ctr,sizeof b);b=philox(b,key);std::memcpy(ctr,b.data(),sizeof b);
}

// stats = [next absolute attempt, accepted, equal-type, equal-site, H,
//          extra Philox blocks, cumulative core type / core occupied / ball type sums].
// On entry stats[4] must agree with the checkpoint species. Any failed audit stops.
extern "C" int pts_audit_long(const uint8_t* ref,uint8_t* state,const uint16_t* sites,U32 n,
    const U64* th,U64* stats,U64 last,U32 stream,U64 seed,U64* checks,int32_t* trace){
    constexpr U64 span=50000ull*1419, period=262139;
    if(n!=1419 || last>60000000ull*n || last<stats[0])return 1;
    Chain ch(state);int h=periodic_H(ch);if(U64(h)!=stats[4])return 2;
    U32 cutoff=(0u-n)%n;U64 begin=stats[0];
    int q=0,o=0,Q=0;
    for(U32 i=0;i<n;++i){int s=sites[i],v=ch.c[s].t,r=ref[s];Q+=v==r;
        if(core(s)){q+=v==r;o+=(v!=0)==(r!=0);}}
    // Use a sweep-end cursor (no relative 32-bit attempt products).
    U64 sweep_end=(begin/n+1)*n;
    U64 next_audit=begin+(period-begin%period)%period;
    U64 stratum=0,next_stratum=begin+span;bool seen[3]={};
    for(U64 t=begin;t<last;t++){
        if(t==next_stratum){++stratum;next_stratum+=span;std::fill_n(seen,3,false);}
        Cursor w{t,seed,stream,0,0,philox({U32(t),U32(t>>32),stream,0},seed)};
        U32 ai,bi,hi,lo;
        if(!w.site(n,cutoff,ai)||!w.site(n,cutoff,bi)||!w.next(hi)||!w.next(lo))return 3;
        int a=sites[ai],b=sites[bi],ta=ch.c[a].t,tb=ch.c[b].t;
        int de=ch.delta(a,b);if(de>=256)return 4;
        bool take=ta!=tb && (de<=0 || ((U64(hi)<<32)|lo)<th[de]);
        int kind=ta==tb?0:take?2:1;
        bool scheduled=t==next_audit;
        if(scheduled)next_audit+=period;
        if(scheduled || !seen[kind]){
            U64* rec=checks+5*stratum;
            if(rec[0]+rec[1]+rec[2]==0)rec[3]=t;
            ++rec[kind];rec[4]=t;seen[kind]=true;
            int before=periodic_H(ch);
            if(before!=h || periodic_H(ch,a,b)-before!=de)return 5;
        }
        if(trace){auto *p=trace+4*(t-begin);p[0]=ai;p[1]=bi;p[2]=de;p[3]=take;}
        stats[5]+=w.block;stats[3]+=a==b;stats[2]+=ta==tb;
        if(take){
            for(int s:{a,b}){int old=s==a?ta:tb,v=s==a?tb:ta,r=ref[s];int d=(v==r)-(old==r);Q+=d;
                if(core(s)){q+=d;o+=((v!=0)==(r!=0))-((old!=0)==(r!=0));}}
            ch.set(a,tb);ch.set(b,ta);h+=de;++stats[1];
        }
        if(t+1==sweep_end){stats[6]+=q;stats[7]+=o;stats[8]+=Q;sweep_end+=n;}
    }
    if(h!=periodic_H(ch))return 6;
    stats[0]=last;stats[4]=h;for(int s=0;s<V;s++)state[s]=ch.c[s].t;
    return 0;
}
