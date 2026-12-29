// SPDX-License-Identifier: MIT
// Copyright (c) 2026 istitov and contributors
// Nano 4B, 16 independent lanes of work on XDNA 2 compute tiles.
#include <aie_api/aie.hpp>
using V = aie::vector<float,16>;
static inline V b(float x){return aie::broadcast<float,16>(x);}
static inline V at(const float* ptr){return aie::load_v<16>(ptr);}
static inline V mul(V x,V y){return aie::mul(x,y).to_vector<float>();}
static inline V add(V x,V y){return aie::add(x,y);}
static inline V sub(V x,V y){return aie::sub(x,y);}
static inline void put(float* ptr,V x){aie::store_v(ptr,x);}
static inline V pos(V x){return aie::max(x,b(0.f));}

static __attribute__((noinline)) V horner(V x, const float *c, int n) {
    V y=b(c[0]);
    #pragma clang loop unroll(disable)
    for (int i=1;i<n;++i) y=add(mul(y,x),b(c[i]));
    return y;
}
// All exponential arguments here are nonpositive. Evaluate on a short interval
// about zero, then construct the normal power-of-two factor by its exponent.
static __attribute__((noinline)) V expneg(V x){
    x=aie::max(x,b(-86.f));
    auto k=aie::to_fixed<int>(mul(x,b(1.44269504089f)),0);
    V a=aie::to_float(k);
    V t=sub(sub(x,mul(a,b(0.693145751953125f))),mul(a,b(1.42860676533e-6f)));
    static const float coefficients[] = {1.f/362880.f, 1.f/40320.f, 1.f/5040.f, 1.f/720.f, 1.f/120.f, 1.f/24.f, 1.f/6.f, 0.5f, 1.f, 1.f};
    V y=horner(t, coefficients, 10);
    auto bits=aie::upshift(aie::add(k,aie::broadcast<int,16>(127)),23);
    return mul(y,bits.cast_to<float>());
}
static __attribute__((noinline)) V reciprocal(V a) {
    // All denominators in the activation path are in [1,3].
    V y=sub(b(1.25f),mul(b(0.3125f),a));
    for(int i=0;i<4;i++) y=mul(y,sub(b(2.f),mul(a,y)));
    return y;
}
static __attribute__((noinline)) V silu(V x) {
    V a=expneg(aie::min(x,mul(x,b(-1.f))));
    V w=reciprocal(add(b(1.f),a));
    return mul(x,aie::select(w,mul(w,a),aie::lt(x,b(0.f))));
}
static __attribute__((noinline)) V softplus(V x) {
    V a=expneg(aie::min(x,mul(x,b(-1.f))));
    V t=mul(a,reciprocal(add(b(2.f),a)));
    V s=mul(t,t);
    static const float coefficients[] = {1.f/15.f, 1.f/13.f, 1.f/11.f, 1.f/9.f, 1.f/7.f, 1.f/5.f, 1.f/3.f, 1.f};
    V p=horner(s, coefficients, 8);
    return add(pos(x),mul(add(t,t),p));
}
static __attribute__((noinline)) void rms(const float* x,const float* w,float* o,int n,float scale) {
    V sq=b(0);
    for(int j=0;j<n;j+=16) {
        V v=at(x+j);
        sq=add(sq,mul(v,v));
    }
    V v=add(mul(b(aie::reduce_add(sq)),b(scale)),b(1.e-5f));
    V r=b(aie::invsqrt(v.get(0)));
    for(int j=0;j<n;j+=16) put(o+j,mul(mul(at(x+j),r),at(w+j)));
}
#ifdef NANO_GROUPED
// A block of 16 keys and values serves one or five queries. Each head keeps
// its own running maximum, denominator and weighted sum across tiles.
static __attribute__((noinline)) void attend(const float* q,const float* keys,const float* values,
        const float* old,float pmax,float denom,float* out,int n) {
#else
// Query, sixteen keys, sixteen values, prior weighted sum. Update in tiles
// of sixteen positions with a running maximum and normalizing denominator.
static __attribute__((noinline)) void attend(const float* p,float* out,int n) {
    auto q=p+16;
    auto keys=q+128;
    auto values=keys+16*128;
    auto old=values+16*128;
#endif
    alignas(64) float scores[16];
    for(int j=0;j<16;++j) {
        V sum=b(0);
        for(int k=0;k<128;k+=16) sum=add(sum,mul(at(q+k),at(keys+j*128+k)));
        scores[j]=j<n ? aie::reduce_add(sum):-1.e20f;
    }
    V logits=mul(at(scores),b(0.08838834764831845f));
#ifdef NANO_GROUPED
    V peak=aie::max(b(aie::reduce_max(logits)),b(pmax));
    V weights=expneg(sub(logits,peak));
    V retain=expneg(sub(b(pmax),peak));
    V den=add(mul(b(denom),retain),b(aie::reduce_add(weights)));
#else
    // Keep the original load order for the reference image.
    V peak=aie::max(b(aie::reduce_max(logits)),b(p[2]));
    V weights=expneg(sub(logits,peak));
    V retain=expneg(sub(b(p[2]),peak));
    V den=add(mul(b(p[3]),retain),b(aie::reduce_add(weights)));
#endif
    V inverse=b(aie::inv(den.get(0)));
    out[0]=peak.get(0);
    out[1]=den.get(0);
    put(scores,weights);
    for(int k=0;k<128;k+=16) {
        V sum=mul(at(old+k),retain);
        for(int j=0;j<16;++j) sum=add(sum,mul(at(values+j*128+k),b(scores[j])));
        put(out+16+k,sum);
        put(out+144+k,mul(sum,inverse));
    }
}
static void vector_op(const float* __restrict packet,float* __restrict output) {
    auto meta=reinterpret_cast<const int*>(packet);
    const int op=meta[0],n=meta[1];
    auto x=packet+16;
    if(op==1) {
        rms(x,x+3136,output,3136,1.f/3136.f);
    } else if(op==2) {
        for(int i=0;i<3136;i+=16) put(output+i,add(at(x+i),at(x+3136+i)));
    } else if(op==3) {
        for(int i=0;i<3136;i+=16) {
            V z=pos(at(x+i));
            put(output+i,mul(z,z));
        }
    } else if(op==4) {
        for(int i=0;i<608;i+=16) {
            V z=b(0);
            for(int j=0;j<4;++j) z=add(z,mul(at(x+608*j+i),at(x+608*(j+4)+i)));
            put(output+i,silu(add(z,at(x+608*8+i))));
        }
    } else if(op==5) {
        for(int i=0;i<96;i+=16) {
            V dt=softplus(add(at(x+i),at(x+96+i)));
            put(output+i,dt);
            put(output+i+96,expneg(mul(dt,at(x+192+i))));
        }
    } else if(op==6) {
        for(int i=0;i<960;i+=16) put(output+i,mul(at(x+i),silu(at(x+960+i))));
        rms(output,x+1920,output,960,1.f/960.f);
    } else if(op==9) {
#ifndef NANO_GROUPED
        attend(packet,output,n);
#else
        rms(output,x,output,3136,1.f/3136.f);
    } else if(op==8) {
        auto keys=x+5*128;
        auto values=keys+16*128;
        auto old=values+16*128;
        for(int i=0;i<5;++i)
            {
            float *block=output+272*i;
            bool reuse=meta[12]==0x514b56;
            attend(x+128*i,keys,values,reuse?block+16:old+128*i,
                   reuse?block[0]:packet[2+i],reuse?block[1]:packet[7+i],block,n);
        }
#endif
    } else {
        put(output,b(0.f));
    }
}
