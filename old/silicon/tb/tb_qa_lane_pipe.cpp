// exact-match TB for the Horner-traversal lane: plane-major DESCENDING.
#include "Vqa_lane_pipe.h"
#include "verilated.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
extern "C" {
#include "qk_gemv.h"
}
#define NCASES 36
static uint32_t rs;
static uint32_t rnd(void){rs^=rs<<13;rs^=rs>>17;rs^=rs<<5;return rs;}
static void step(Vqa_lane_pipe* t){t->clk=0;t->eval();t->clk=1;t->eval();}
int main(){
    Vqa_lane_pipe* u=new Vqa_lane_pipe;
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
        for(int r=0;r<m;r++){
            int32_t got=0;int seen=0;
            for(int b=0;b<8;b++) for(int i=0;i<words;i++){
                u->valid=1;
                u->row_start=(b==0&&i==0);
                u->row_end=(b==7&&i==words-1);
                u->plane=b;
                u->pw=qw.plus [(size_t)r*words+i];
                u->mw=qw.minus[(size_t)r*words+i];
                u->xw=planes[(size_t)b*words+i];
                step(u);
                if(u->y_valid){got=(int32_t)u->y;seen=1;}
            }
            u->valid=0; for(int dr=0;dr<4;dr++){step(u); if(u->y_valid){got=(int32_t)u->y;seen=1;}}
            if(!seen||got!=yref[r])fail++;
        }
        qk_weights_free(&qw);free(planes);free(yref);free(w);free(x);
    }
    printf("qa_lane_pipe: %s (%d row mismatches) over %d cases\n",fail?"FAIL":"PASS exact",fail,NCASES);
    return fail?1:0;
}
