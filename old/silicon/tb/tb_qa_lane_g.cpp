// exact-match TB for the ganged lane, zero-padding tail beats.
#include VMODEL_H
#include "verilated.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
extern "C" {
#include "qk_gemv.h"
}
#ifndef GW
#define GW 2
#endif
#define NCASES 36
static uint32_t rs;
static uint32_t rnd(void){rs^=rs<<13;rs^=rs>>17;rs^=rs<<5;return rs;}
static void step(VMODEL* t){t->clk=0;t->eval();t->clk=1;t->eval();}
static void setw(VlWide<GW*2>& dst,const uint64_t* src,int n){ // n words valid
    for(int i=0;i<GW;i++){uint64_t v=(i<n)?src[i]:0ull;
        dst[2*i]=(uint32_t)v; dst[2*i+1]=(uint32_t)(v>>32);}
}
int main(){
    VMODEL* u=new VMODEL;
    u->rst=1;u->valid=0;step(u);u->rst=0;
    int fail=0;
    for(int t=0;t<NCASES;t++){
        rs=0x24CE11u+0x9E3779B9u*(uint32_t)(t+1);
        int k=128*(1+(int)(rnd()%32)); int m=5+(int)(rnd()%8);
        int8_t* w=(int8_t*)malloc((size_t)m*k); uint8_t* x=(uint8_t*)malloc(k);
        for(size_t i=0;i<(size_t)m*k;i++) w[i]=(int8_t)((int)(rnd()%3)-1);
        switch(t%6){
        case 0: memset(x,0xFF,k);break; case 1: memset(x,0x00,k);break;
        case 2: memset(x,0x80,k);break;
        case 3: for(int j=0;j<k;j++)x[j]=(uint8_t)(1u<<(j&7));break;
        default: for(int j=0;j<k;j++)x[j]=(uint8_t)(rnd()&0xFF);}
        for(int j=0;j<k;j++)w[0*(size_t)k+j]=1;
        for(int j=0;j<k;j++)w[1*(size_t)k+j]=-1;
        for(int j=0;j<k;j++)w[2*(size_t)k+j]=0;
        for(int j=0;j<k;j++)w[3*(size_t)k+j]=(j&1)?-1:1;
        for(int j=0;j<k;j++)w[4*(size_t)k+j]=0;
        w[4*(size_t)k+0]=1; w[4*(size_t)k+(k-1)]=-1;
        qk_weights qw; qk_pack(w,m,k,&qw);
        uint64_t* planes=(uint64_t*)malloc(8*(size_t)(k/64)*8);
        qk_slice(x,k,planes);
        int32_t* yref=(int32_t*)malloc((size_t)m*4);
        qk_gemv_ref(&qw,planes,yref);
        const int words=k/64;
        const int beats=(words+GW-1)/GW;
        for(int r=0;r<m;r++){
            int32_t got=0;int seen=0;
            for(int b=0;b<8;b++) for(int c=0;c<beats;c++){
                int base=c*GW; int n=(words-base<GW)?(words-base):GW;
                u->valid=1;
                u->row_start=(b==0&&c==0);
                u->row_end=(b==7&&c==beats-1);
                u->plane=b;
                setw(u->pw,&qw.plus [(size_t)r*words+base],n);
                setw(u->mw,&qw.minus[(size_t)r*words+base],n);
                setw(u->xw,&planes[(size_t)b*words+base],n);
                step(u);
                if(u->y_valid){got=(int32_t)u->y;seen=1;}
            }
            u->valid=0;step(u);
            if(!seen||got!=yref[r])fail++;
        }
        qk_weights_free(&qw);free(planes);free(yref);free(w);free(x);
    }
    printf("W=%d: %s (%d row mismatches)\n",GW,fail?"FAIL":"PASS exact",fail);
    return fail?1:0;
}
