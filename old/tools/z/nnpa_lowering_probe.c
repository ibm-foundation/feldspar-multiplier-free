/* NNPA lowering probe — pins the two facts that decide whether fcs
 * containers get an exact execution lane on Telum NNPA.
 * Companion to docs/lowering-hardware-note.md (feldspar-multiplier-free,
 * ledger D-great-3). Written 2026-09-05 for Daniel Weidele's Z line.
 *
 * WHAT IT ANSWERS (each prints PASS/FAIL/measured-value):
 *   P1  Value round-trip: all 42 distinct fcs codebook magnitudes
 *       (max odd part 15 — measured, tools/ptq/lowering_census.py),
 *       across several pow2 row-scale octaves, survive
 *       fp32 -> stickified DLFLOAT16 -> fp32 BIT-EXACTLY.
 *       Expected PASS (dlfloat16 has 9 explicit mantissa bits; our
 *       max odd part needs 4). A FAIL kills the dlfloat16 lane.
 *   P2  Accumulator significand width: dot products of
 *       [2^p, 1, 1, ..., 1] (all inputs dlfloat16-exact) need p+1
 *       significand bits in the accumulator to come out exact. The
 *       largest exact p measures the NNPA matmul accumulator:
 *       p_max ~ 9  => accumulates in dlfloat16 (declared-variant lane
 *                     only; bit-exact GEMM not certifiable),
 *       p_max ~ 23 => fp32 accumulate (bit-exact certifiable per
 *                     tensor by a bounds check — the good outcome),
 *       anything else: tell us the number, it IS the answer.
 *   P3  Order sensitivity: same terms, reversed. Exact-arithmetic
 *       accumulators are order-insensitive; a fixed-precision one
 *       shows differences once p exceeds its width. Corroborates P2.
 *   P4  (Telum II only) int8 lane: 127*127 summed over K=128
 *       (= 2,064,512 > 2^20) through the quantized matmul, scale 1
 *       offset 0. Exact => accumulator >= int32 => the deep-class
 *       bulk of an fcs container (odd parts {1,3}) runs CERTIFIABLY
 *       bit-exact on the NNPA int8 path. Guarded: prints SKIP on
 *       z16 / older zDNN.
 *
 * API NOTE: written against the public zDNN API from documentation
 * recall (zdnn_init / zdnn_init_pre_transformed_desc /
 * zdnn_generate_transformed_desc / zdnn_init_ztensor_with_malloc /
 * zdnn_transform_ztensor / zdnn_matmul_op / zdnn_transform_origtensor).
 * Signatures may need touch-ups against your zdnn.h — the INTENT of
 * each probe is the spec; the arithmetic scaffolding (exact expected
 * values, sweep logic) is the part worth keeping verbatim.
 *
 * Build (roughly):  cc -O2 -o nnpa_probe nnpa_lowering_probe.c -lzdnn
 * Run:              ./nnpa_probe            (prints one line per probe)
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "zdnn.h"

/* The 42 distinct |values| across ALL fcs rate-class codebooks
 * (menu 0), measured 2026-09-05. Every one is odd*2^e with odd<=15. */
static const float FCS_VALUES[] = {
    0.5f, 1.0f, 1.5f, 2.0f, 2.5f, 3.0f, 3.5f, 4.0f, 4.5f, 5.0f,
    5.5f, 6.0f, 6.5f, 7.0f, 7.5f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f,
    13.0f, 14.0f, 15.0f, 16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f,
    28.0f, 30.0f, 32.0f, 36.0f, 40.0f, 44.0f, 48.0f, 52.0f, 56.0f,
    60.0f, 64.0f, 72.0f, 80.0f};
#define N_VALUES (sizeof(FCS_VALUES) / sizeof(FCS_VALUES[0]))

/* Row scales in fcs are pow2; sweep a few octaves either side. */
static const int SCALE_E[] = {-8, -4, -1, 0, 1, 4};
#define N_SCALES (sizeof(SCALE_E) / sizeof(SCALE_E[0]))

static int check(zdnn_status s, const char *what) {
  if (s != ZDNN_OK) {
    printf("  [%s] zdnn status %d — adapt/skip\n", what, (int)s);
    return 0;
  }
  return 1;
}

/* Round-trip a flat fp32 buffer through a stickified 2D ztensor. */
static int roundtrip(const float *in, float *out, uint32_t rows,
                     uint32_t cols) {
  zdnn_tensor_desc pre, tfrmd;
  zdnn_ztensor zt;
  zdnn_init_pre_transformed_desc(ZDNN_2D, FP32, &pre, rows, cols);
  if (!check(zdnn_generate_transformed_desc(&pre, &tfrmd), "desc"))
    return -1;
  if (!check(zdnn_init_ztensor_with_malloc(&pre, &tfrmd, &zt), "malloc"))
    return -1;
  if (!check(zdnn_transform_ztensor(&zt, (void *)in), "stickify"))
    return -1;
  if (!check(zdnn_transform_origtensor(&zt, (void *)out), "unstickify"))
    return -1;
  zdnn_free_ztensor_buffer(&zt);
  return 0;
}

/* One (1xK)*(Kx1)+0 matmul through NNPA; returns the scalar result. */
static double nnpa_dot(const float *a, const float *b, uint32_t K) {
  zdnn_tensor_desc pa, ta, pb, tb, pc, tc, po, to;
  zdnn_ztensor za, zb, zc, zo;
  float bias = 0.0f, out = NAN;
  zdnn_init_pre_transformed_desc(ZDNN_2D, FP32, &pa, 1, K);
  zdnn_init_pre_transformed_desc(ZDNN_2D, FP32, &pb, K, 1);
  zdnn_init_pre_transformed_desc(ZDNN_1D, FP32, &pc, 1);
  zdnn_init_pre_transformed_desc(ZDNN_2D, FP32, &po, 1, 1);
  zdnn_generate_transformed_desc(&pa, &ta);
  zdnn_generate_transformed_desc(&pb, &tb);
  zdnn_generate_transformed_desc(&pc, &tc);
  zdnn_generate_transformed_desc(&po, &to);
  zdnn_init_ztensor_with_malloc(&pa, &ta, &za);
  zdnn_init_ztensor_with_malloc(&pb, &tb, &zb);
  zdnn_init_ztensor_with_malloc(&pc, &tc, &zc);
  zdnn_init_ztensor_with_malloc(&po, &to, &zo);
  zdnn_transform_ztensor(&za, (void *)a);
  zdnn_transform_ztensor(&zb, (void *)b);
  zdnn_transform_ztensor(&zc, (void *)&bias);
  if (!check(zdnn_matmul_op(&za, &zb, &zc, MATMUL_OP_ADDITION, &zo),
             "matmul"))
    return NAN;
  zdnn_transform_origtensor(&zo, (void *)&out);
  zdnn_free_ztensor_buffer(&za);
  zdnn_free_ztensor_buffer(&zb);
  zdnn_free_ztensor_buffer(&zc);
  zdnn_free_ztensor_buffer(&zo);
  return (double)out;
}

int main(void) {
  zdnn_init();
  printf("NNPA lowering probe — fcs exact-lane feasibility "
         "(docs/lowering-hardware-note.md)\n");

  /* ---- P1: value round-trip, bit-exact ---------------------------- */
  {
    enum { N = N_VALUES * N_SCALES * 2 };
    float in[N], out[N];
    int k = 0;
    for (size_t s = 0; s < N_SCALES; s++)
      for (size_t i = 0; i < N_VALUES; i++) {
        float v = FCS_VALUES[i] * ldexpf(1.0f, SCALE_E[s]);
        in[k++] = v;
        in[k++] = -v;
      }
    int bad = -1;
    if (roundtrip(in, out, 1, N) == 0) {
      for (int i = 0; i < N; i++)
        if (memcmp(&in[i], &out[i], sizeof(float)) != 0) { bad = i; break; }
      if (bad < 0)
        printf("P1 PASS: all %d fcs values x pow2 scales bit-exact "
               "through DLFLOAT16 stickify\n", N);
      else
        printf("P1 FAIL at value %g (got %g) — dlfloat16 lane dead\n",
               (double)in[bad], (double)out[bad]);
    }
  }

  /* ---- P2: accumulator significand width -------------------------- */
  {
    enum { K = 512 };
    static float a[K], b[K];
    int p_max = -1;
    for (int p = 4; p <= 26; p++) {
      for (int i = 0; i < K; i++) { a[i] = 1.0f; b[i] = 1.0f; }
      b[0] = ldexpf(1.0f, p);          /* exact in dlfloat16 for any p */
      /* exact sum = 2^p + (K-1); needs ~max(p, log2 K)+1 bits         */
      double want = ldexp(1.0, p) + (double)(K - 1);
      double got = nnpa_dot(a, b, K);
      if (isnan(got)) { p_max = -2; break; }
      if (got == want) p_max = p;
      else break;
    }
    if (p_max >= 0)
      printf("P2 measured: accumulator exact through p=%d "
             "(~%d significand bits). ~9-10 => dlfloat16 accumulate "
             "(declared-variant lane only); ~23-24 => fp32 accumulate "
             "(bit-exact certifiable by bounds)\n", p_max, p_max + 1);
    else
      printf("P2 SKIP/adapt (matmul call failed)\n");
  }

  /* ---- P3: order sensitivity -------------------------------------- */
  {
    enum { K = 512 };
    static float a[K], b[K], br[K];
    for (int i = 0; i < K; i++) { a[i] = 1.0f; b[i] = 1.0f; }
    b[0] = ldexpf(1.0f, 20);
    for (int i = 0; i < K; i++) br[i] = b[K - 1 - i];
    double x = nnpa_dot(a, b, K), y = nnpa_dot(a, br, K);
    if (!isnan(x) && !isnan(y))
      printf("P3 %s: forward %.1f vs reversed %.1f (difference => "
             "fixed-precision, order-dependent accumulate)\n",
             x == y ? "order-insensitive" : "ORDER-SENSITIVE", x, y);
  }

  /* ---- P4: int8 lane (Telum II) ----------------------------------- */
  /* Intent: (1x128)[all 127] . (128x1)[all 127] = 2,064,512 > 2^20.
   * Run through the quantized int8 matmul with scale 1 / offset 0.
   * Exact => accumulator >= int32 => deep fcs classes certifiable
   * exact on NNPA int8. zDNN >= 1.1 exposes quantized matmul (Telum
   * II); on z16 print SKIP. API shape varies enough by version that
   * we leave the call site to you: */
#if defined(ZDNN_VERNUM) && ZDNN_VERNUM >= 0x010100
  printf("P4 TODO(adapt): call zdnn quantized matmul, K=128, all-127 "
         "inputs, scale=1 offset=0; exact 2064512 => int32 accumulate "
         "=> exact int8 lane for deep fcs classes\n");
#else
  printf("P4 SKIP: zDNN too old for quantized matmul (z16 / pre-1.1)\n");
#endif

  return 0;
}
