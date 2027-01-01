/* fc_cpu.c — runtime ISA detection for the coded-GEMV kernel registry.
 *
 * Compile-time guards decide which kernels EXIST in the binary; these
 * probes decide which of them may RUN on this CPU. Both gates are needed:
 * a distro build for x86-64-v2 can still land on a machine with AVX-512,
 * and a build with -mavx512f can land on one without it.
 *
 * A probe returning 0 is never a reason to silently substitute another
 * kernel when the user named one explicitly — fc_kernel_select reports
 * the refusal (see DESIGN.md sec 5).
 */
#include "fc_gemv.h"

#if defined(__linux__)
#include <sys/auxv.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>

static void xgetbv0(uint32_t *lo, uint32_t *hi)
{
    __asm__ __volatile__("xgetbv" : "=a"(*lo), "=d"(*hi) : "c"(0));
}

/* AVX state (XMM+YMM) enabled by the OS: XCR0 bits 1,2. */
static int os_avx_enabled(void)
{
    uint32_t a, b, c, d;
    if (!__get_cpuid(1, &a, &b, &c, &d)) return 0;
    if (!(c & (1u << 27))) return 0;              /* OSXSAVE */
    if (!(c & (1u << 28))) return 0;              /* AVX     */
    uint32_t lo, hi; xgetbv0(&lo, &hi);
    return (lo & 0x6) == 0x6;
}

/* AVX-512 state (opmask + ZMM hi + hi16 ZMM): XCR0 bits 5,6,7. */
static int os_avx512_enabled(void)
{
    if (!os_avx_enabled()) return 0;
    uint32_t lo, hi; xgetbv0(&lo, &hi);
    return (lo & 0xe6) == 0xe6;
}

int fc_cpu_has_avx2(void)
{
    if (!os_avx_enabled()) return 0;
    uint32_t a, b, c, d;
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d)) return 0;
    return (b & (1u << 5)) != 0;                  /* AVX2 */
}

int fc_cpu_has_avx512(void)
{
    if (!os_avx512_enabled()) return 0;
    uint32_t a, b, c, d;
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d)) return 0;
    /* F | BW | VL — the three the kernels use. */
    return (b & (1u << 16)) && (b & (1u << 30)) && (b & (1u << 31));
}
#else
int fc_cpu_has_avx2(void)   { return 0; }
int fc_cpu_has_avx512(void) { return 0; }
#endif

#if defined(__aarch64__) || defined(__ARM_NEON) || defined(_M_ARM64)
/* Advanced SIMD is architecturally mandatory on AArch64. */
int fc_cpu_has_neon(void) { return 1; }
#else
int fc_cpu_has_neon(void) { return 0; }
#endif

#if defined(__powerpc64__) || defined(__PPC64__)
#ifndef PPC_FEATURE_HAS_VSX
#define PPC_FEATURE_HAS_VSX 0x00000080
#endif
int fc_cpu_has_vsx(void)
{
#if defined(__linux__)
    return (getauxval(AT_HWCAP) & PPC_FEATURE_HAS_VSX) != 0;
#else
    return 1;   /* AIX/other: VSX is baseline on every POWER7+ we target */
#endif
}
#else
int fc_cpu_has_vsx(void) { return 0; }
#endif

#if defined(__s390x__)
#ifndef HWCAP_S390_VXRS
#define HWCAP_S390_VXRS 2048
#endif
int fc_cpu_has_zvec(void)
{
#if defined(__linux__)
    return (getauxval(AT_HWCAP) & HWCAP_S390_VXRS) != 0;
#else
    return 1;
#endif
}
#else
int fc_cpu_has_zvec(void) { return 0; }
#endif

const char *fc_cpu_name(void)
{
#if defined(__aarch64__) || defined(_M_ARM64)
    return "aarch64";
#elif defined(__x86_64__) || defined(_M_X64)
    return "x86_64";
#elif defined(__powerpc64__) && defined(__LITTLE_ENDIAN__)
    return "ppc64le";
#elif defined(__powerpc64__)
    return "ppc64";
#elif defined(__s390x__)
    return "s390x";
#elif defined(__arm__)
    return "armv7";
#else
    return "portable";
#endif
}
