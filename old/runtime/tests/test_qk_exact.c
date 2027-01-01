/* test_qk_exact.c — machine-verifies the §7.5 identity for fs_qk_exact
 * (spec §11.4 style): for vectors of grid integers encoded by
 * fs_writeside (ebase_in = grid exponent), the exact two-path score
 * satisfies   acc · 2^(ebase_q + ebase_k + 2)  ==  <q,k> · 2^(eq + ek)
 * exactly, across head dims, grid widths, exponents, and sparsity.
 * Trials where the exponent window clamped or a residual saturated are
 * excluded (those are counted truncation events, not the identity).
 *
 * Build: make test-qk   (links code/core/feldspar.c + feldspar_attn.c) */
#include "feldspar.h"
#include "feldspar_gen.h"          /* label tables for the b=0 reference */
#include "feldspar_attn.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern long fs_sat_count;

int main(void) {
    uint64_t rng = 0xB10C0DEDULL;
    int tried = 0, checked = 0, skipped = 0;
    fs_acts aq, ak;
    fs_acts_alloc(&aq, 16);
    fs_acts_alloc(&ak, 16);
    int64_t q[64], k[64];

    for (int trial = 0; trial < 200000; trial++) {
        int nch  = 1 + (int)(fs_rng(&rng) % 16);
        int n    = nch * 4;
        int bits = 3 + (int)(fs_rng(&rng) % 12);        /* grid width 3..14 */
        int eq   = (int)(fs_rng(&rng) % 33) - 24;        /* [-24, 8] */
        int ek   = (int)(fs_rng(&rng) % 33) - 24;
        long cap = (1L << bits) - 1;
        for (int i = 0; i < n; i++) {
            /* mixed density: some zero chunks, some sparse lanes */
            uint64_t r = fs_rng(&rng);
            if ((r & 15) == 0) { q[i] = 0; } else
                q[i] = (int64_t)(r % (2 * cap + 1)) - cap;
            r = fs_rng(&rng);
            if ((r & 15) == 0) { k[i] = 0; } else
                k[i] = (int64_t)(r % (2 * cap + 1)) - cap;
        }
        if ((fs_rng(&rng) & 31) == 0) memset(q, 0, sizeof(int64_t) * n);
        if ((fs_rng(&rng) & 31) == 0) memset(k, 0, sizeof(int64_t) * n);

        long sat0 = fs_sat_count;
        aq.nc = nch; aq.nw = 1;
        ak.nc = nch; ak.nw = 1;
        double cq = fs_writeside(q, n, eq, &aq, 1);
        double ck = fs_writeside(k, n, ek, &ak, 1);
        tried++;
        if (cq > 0 || ck > 0 || fs_sat_count != sat0) { skipped++; continue; }

        int64_t acc = fs_qk_exact(aq.vlab, aq.texp,
                                  (const int32_t (*)[4])aq.rho,
                                  ak.vlab, ak.texp,
                                  (const int32_t (*)[4])ak.rho, nch);
        int64_t D = 0;
        for (int i = 0; i < n; i++) D += q[i] * k[i];

        /* acc·2^(ebq+ebk+2) == D·2^(eq+ek) */
        long sh = (long)(aq.ebase + ak.ebase + 2) - (long)(eq + ek);
        int64_t lhs, rhs;
        if (sh >= 0) { lhs = acc << sh; rhs = D; }
        else         { lhs = acc;       rhs = D << (-sh); }
        if (lhs != rhs) {
            fprintf(stderr, "FAIL trial %d: nch=%d bits=%d eq=%d ek=%d "
                    "ebq=%lld ebk=%lld acc=%lld D=%lld sh=%ld\n",
                    trial, nch, bits, eq, ek, (long long)aq.ebase,
                    (long long)ak.ebase, (long long)acc, (long long)D, sh);
            return 1;
        }
        checked++;

        /* skeleton degeneracy (b=0): with unit residuals the exact-path
         * circuit must collapse to the pure label formula
         * (ELT[L'][0]<<1)<<(t1+t2+c)  — spec §7.5 / §11.4 check 6 */
        if ((trial & 63) == 0) {
            fs_writeside(q, n, eq, &aq, 0);
            fs_writeside(k, n, ek, &ak, 0);
            int64_t s_skel = fs_qk_exact(aq.vlab, aq.texp,
                                         (const int32_t (*)[4])aq.rho,
                                         ak.vlab, ak.texp,
                                         (const int32_t (*)[4])ak.rho, nch);
            int64_t s_ref = 0;
            for (int c = 0; c < nch; c++) {
                int zq = !aq.rho[c][0] && !aq.rho[c][1] &&
                         !aq.rho[c][2] && !aq.rho[c][3];
                int zk = !ak.rho[c][0] && !ak.rho[c][1] &&
                         !ak.rho[c][2] && !ak.rho[c][3];
                if (zq || zk) continue;               /* zero symbol */
                uint8_t pr = FS_LMUL[aq.vlab[c]][FS_CONJ[ak.vlab[c]]];
                s_ref += ((int64_t)FS_ELT[pr & 63][0] << 1)
                         << (aq.texp[c] + ak.texp[c] + (pr >> 6));
            }
            if (s_skel != s_ref) {
                fprintf(stderr, "FAIL skel reduction trial %d: %lld != "
                        "%lld\n", trial, (long long)s_skel,
                        (long long)s_ref);
                return 1;
            }
        }
    }
    printf("test_qk_exact: %d trials, %d identity-checked, %d skipped "
           "(window/sat events)\n", tried, checked, skipped);
    return checked > 100000 ? 0 : 2;   /* demand real coverage */
}
