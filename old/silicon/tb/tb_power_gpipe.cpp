// gate-level activity TB: one workload case, VCD trace for toggle analysis.
#include VMODEL_H
#include "verilated.h"
#include "verilated_vcd_c.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
extern "C" {
#include "qk_gemv.h"
}
static uint32_t rs=0x24CE11u+0x9E3779B9u*6u;
static uint32_t rnd(void){rs^=rs<<13;rs^=rs>>17;rs^=rs<<5;return rs;}
int main(int argc,char**argv){
    Verilated::commandArgs(argc,argv);
    Verilated::traceEverOn(true);
    VMODEL* u=new VMODEL;
    VerilatedVcdC* tfp=new VerilatedVcdC;
    u->trace(tfp,3);
    tfp->open(VCDNAME);
    int k=1024,m=4;
    int8_t* w=(int8_t*)malloc((size_t)m*k); uint8_t* x=(uint8_t*)malloc(k);
    for(size_t i=0;i<(size_t)m*k;i++) w[i]=(int8_t)((int)(rnd()%3)-1);
    for(int j=0;j<k;j++) x[j]=(uint8_t)(rnd()&0xFF);
    qk_weights qw; qk_pack(w,m,k,&qw);
    uint64_t* planes=(uint64_t*)malloc(8*(size_t)(k/64)*8);
    qk_slice(x,k,planes);
    int32_t* yref=(int32_t*)malloc((size_t)m*4);
    qk_gemv_ref(&qw,planes,yref);
    uint64_t t=0;
    #define TICK do{u->clk=0;u->eval();tfp->dump(t++);u->clk=1;u->eval();tfp->dump(t++);}while(0)
    u->rst=1;u->valid=0;TICK;u->rst=0;
    const int words=k/64;
    int fails=0;
#ifdef LANE
    for(int r=0;r<m;r++){
        int32_t got=0;int seen=0;
        for(int b=0;b<8;b++) for(int i=0;i<words;i++){
            u->valid=1;u->row_start=(b==0&&i==0);u->row_end=(b==7&&i==words-1);u->plane=b;
            u->pw=qw.plus[(size_t)r*words+i];u->mw=qw.minus[(size_t)r*words+i];
            u->xw=planes[(size_t)b*words+i];
            TICK;
            if(u->y_valid){got=(int32_t)u->y;seen=1;}
        }
        u->valid=0; for(int dr=0;dr<4;dr++){TICK; if(u->y_valid){got=(int32_t)u->y;seen=1;}}
        if(!seen||got!=yref[r])fails++;
    }
#else
    for(int r=0;r<m;r++){
        int32_t got=0;int seen=0;
        for(int j=0;j<k;j+=8){
            u->valid=1;u->row_start=(j==0);u->row_end=(j==k-8);
            uint64_t wf=0,xf=0;
            for(int q=0;q<8;q++){wf|=((uint64_t)(uint8_t)w[(size_t)r*k+j+q])<<(8*q);
                                 xf|=((uint64_t)x[j+q])<<(8*q);}
            u->w_flat=wf;u->x_flat=xf;
            TICK;
            if(u->y_valid){got=(int32_t)u->y;seen=1;}
        }
        u->valid=0; for(int dr=0;dr<4;dr++){TICK; if(u->y_valid){got=(int32_t)u->y;seen=1;}}
        if(!seen||got!=yref[r])fails++;
    }
#endif
    u->valid=0;TICK;TICK;TICK;TICK;
    tfp->close();
    printf("%s gate-level: %s (%d fails), cycles=%llu, MACs=%d\n",VCDNAME,
        fails?"FAIL":"PASS exact",fails,(unsigned long long)t/2,m*k);
    return fails?1:0;
}
