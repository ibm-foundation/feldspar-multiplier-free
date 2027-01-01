#include "feldspar.h"
#include "feldspar_gen.h"
#include "feldspar_gen2.h"
#include <stdio.h>
#include <string.h>

typedef uint8_t v16 __attribute__((vector_size(16)));
void vperm_block16_dbg(v16 A, v16 B, uint8_t out[16]);

/* re-declare from feldspar_algos.c via a small wrapper there? simpler: duplicate
   the call through the row API is indirect; instead we compile feldspar_algos.c
   with -DFS_EXPOSE to expose the block fn */
extern void fs_vperm_block16(v16 A, v16 B, uint8_t out[16]);

int main(void) {
    int bad = 0;
    for (int a = 0; a < 64; a++) {
        if ((a & 3) == 3) continue;
        for (int b = 0; b < 64; b++) {
            if ((b & 3) == 3) continue;
            uint8_t ab[16] = {0}, bb[16] = {0}, out[16];
            ab[0] = (uint8_t)a; bb[0] = (uint8_t)b;
            v16 A, B; memcpy(&A, ab, 16); memcpy(&B, bb, 16);
            fs_vperm_block16(A, B, out);
            uint8_t pr = FS_LMUL[a][b];
            uint8_t rc = FS_RECLASS[pr & 63];
            uint8_t want = (uint8_t)((pr >> 6) | (rc << 1));
            if ((out[0] & 15) != want) {
                if (bad < 6)
                    printf("a=%02x b=%02x got=%x want=%x (prod=%02x k=%d)\n",
                           a, b, out[0] & 15, want, pr & 63, pr >> 6);
                bad++;
            }
        }
    }
    printf("mismatches: %d/2304\n", bad);
    return bad != 0;
}
