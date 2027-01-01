#include "Vqa_cluster.h"
#include "verilated.h"
#include <cstdio>
#include <cstdlib>
extern "C" {
#include "qk_gemv.h"
}
static uint32_t rs;
static uint32_t rnd(void){rs^=rs<<13;rs^=rs>>17;rs^=rs<<5;return rs;}
static void set64(VlWide<8>& w,int lane,uint64_t v){ w.at(lane*2)= (uint32_t)v; w.at(lane*2+1)=(uint32_t)(v>>32); }
int main(int argc,char**argv){
    Verilated::commandArgs(argc,argv);
    const int P=4;
    int WBYTES=atoi(argv[1]); int K=atoi(argv[2]); int M=atoi(argv[3]);
    int grants=WBYTES/16; if(grants<1)grants=1;
    rs=0x24CE11u+0x9E3779B9u*7u;
    int8_t* w=(int8_t*)malloc((size_t)M*K); uint8_t* x=(uint8_t*)malloc(K);
    for(size_t i=0;i<(size_t)M*K;i++) w[i]=(int8_t)((int)(rnd()%3)-1);
    for(int j=0;j<K;j++) x[j]=(uint8_t)(rnd()&0xFF);
    qk_weights qw; qk_pack(w,M,K,&qw);
    uint64_t* planes=(uint64_t*)malloc(8*(size_t)(K/64)*8);
    qk_slice(x,K,planes);
    int32_t* yref=(int32_t*)malloc((size_t)M*4);
    qk_gemv_ref(&qw,planes,yref);
    Vqa_cluster* u=new Vqa_cluster;
    auto step=[&](){u->clk=0;u->eval();u->clk=1;u->eval();};
    u->rst=1;u->valid=0;step();u->rst=0;
    const int words=K/64, total=8*words;
    long cycles=0, macs=0; int fails=0;
    for(int r0=0;r0<M;r0+=P){
        int nt=(M-r0<P)?(M-r0):P;
        int done[P]={0,0,0,0}; int fin=0; int rr=0;
        int emitted[P]={0,0,0,0};
        while(fin<nt || true){
            // drive
            u->valid=0; u->row_start=0; u->row_end=0;
            int g2=0;
            for(int probe=0;probe<nt && g2<grants;probe++){
                int t=(rr+probe)%nt;
                if(done[t]>=total) continue;
                int b=done[t]/words, i=done[t]%words;
                int row=r0+t;
                u->valid    |= (1u<<t);
                if(done[t]==0)       u->row_start |= (1u<<t);
                if(done[t]==total-1) u->row_end   |= (1u<<t);
                u->plane_flat = (u->plane_flat & ~(0x7u<<(t*3))) | ((uint32_t)b<<(t*3));
                set64(u->pw_flat,t,qw.plus [(size_t)row*words+i]);
                set64(u->mw_flat,t,qw.minus[(size_t)row*words+i]);
                set64(u->xw_flat,t,planes[(size_t)b*words+i]);
                done[t]++; if(done[t]==total) fin++;
                macs+=64; g2++;
            }
            step(); cycles++;
            for(int t=0;t<nt;t++) if((u->y_valid>>t)&1){
                int32_t yv=(int32_t)u->y_flat.at(t);
                if(yv!=yref[r0+t]) fails++;
                emitted[t]=1;
            }
            rr=(rr+1)%nt;
            if(fin==nt){ int alldone=1; for(int t=0;t<nt;t++) if(!emitted[t]) alldone=0; if(alldone) break; }
        }
    }
    double util=(double)macs/((double)cycles*P*64);
    double roofline=(double)(grants<P?grants:P)/P;
    printf("WBYTES=%3d K=%d M=%d : cycles=%ld  MAC/cyc=%.1f  util=%.4f  roofline=%.4f  eff-vs-roofline=%.4f  %s\n",
        WBYTES,K,M,cycles,(double)macs/cycles,util,roofline,util/roofline,fails?"FAIL":"exact");
    return fails?1:0;
}
