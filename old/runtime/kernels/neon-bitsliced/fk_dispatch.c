/* fk_dispatch.c — runtime FEAT_SHA3 detection + the variant table.
 * getauxval(AT_HWCAP) on Linux, sysctlbyname on macOS; QK_NO_SHA3=1 in
 * the environment forces the generic path (useful for exercising both
 * dispatch arms on a SHA3-capable host).
 */
#include "fk_gemv.h"
#include <stdlib.h>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <sys/auxv.h>
#ifndef HWCAP_SHA3
#define HWCAP_SHA3 (1UL << 17)
#endif
#endif

int fk_has_sha3(void) {
    const char *s = getenv("QK_NO_SHA3");
    if (s && *s && *s != '0') return 0;
#if !defined(__aarch64__) && !defined(_M_ARM64)
    return 0;
#elif defined(__APPLE__)
    int v = 0;
    size_t n = sizeof v;
    if (sysctlbyname("hw.optional.arm.FEAT_SHA3", &v, &n, NULL, 0) == 0 && v)
        return 1;
    v = 0; n = sizeof v;
    if (sysctlbyname("hw.optional.armv8_2_sha3", &v, &n, NULL, 0) == 0 && v)
        return 1;
    return 0;
#elif defined(__linux__)
    return (getauxval(AT_HWCAP) & HWCAP_SHA3) != 0;
#else
    return 0;
#endif
}

const fk_variant fk_variants[] = {
    { "ref",      fk_gemv_ref,      0 },
#if defined(__aarch64__) || defined(_M_ARM64)
    { "direct",   fk_gemv_direct,   0 },
    { "csa",      fk_gemv_csa,      0 },
    { "csa_eor3", fk_gemv_csa_eor3, 1 },
#endif
    { NULL, NULL, 0 },
};
