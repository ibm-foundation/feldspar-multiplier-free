/* fc_telemetry.c — CPU sampler, ring buffers, sparklines (design v0.1) */
#define _POSIX_C_SOURCE 200809L
#include "fc_telemetry.h"
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

void fc_ring_push(fc_ring *r, float x) {
    r->v[r->head] = x;
    r->head = (r->head + 1) % FC_RING_N;
    if (r->n < FC_RING_N) r->n++;
}

float fc_ring_last(const fc_ring *r) {
    if (r->n == 0) return 0.f;
    return r->v[(r->head + FC_RING_N - 1) % FC_RING_N];
}

void fc_ring_spark(const fc_ring *r, int width, int utf8, char *out) {
    /* U+2581..U+2588, 3 bytes each in UTF-8 */
    static const char *blocks[8] = {
        "\xe2\x96\x81","\xe2\x96\x82","\xe2\x96\x83","\xe2\x96\x84",
        "\xe2\x96\x85","\xe2\x96\x86","\xe2\x96\x87","\xe2\x96\x88" };
    static const char ascii[8] = { ' ', '.', ':', '-', '=', '+', '*', '#' };
    char *o = out;
    for (int i = 0; i < width; i++) {
        int idx = r->n - width + i;      /* left = oldest of the window */
        float x = 0.f;
        if (idx >= 0) {
            int pos = (r->head + FC_RING_N - r->n + idx) % FC_RING_N;
            x = r->v[pos];
        }
        int lv = (int)(x / 100.f * 7.f + 0.5f);
        if (lv < 0) lv = 0;
        if (lv > 7) lv = 7;
        if (utf8) { memcpy(o, blocks[lv], 3); o += 3; }
        else      { *o++ = ascii[lv]; }
    }
    *o = 0;
}

int fc_utf8_locale(void) {
    const char *s = getenv("LC_ALL");
    if (!s || !*s) s = getenv("LC_CTYPE");
    if (!s || !*s) s = getenv("LANG");
    if (!s) return 0;
    return strstr(s, "UTF-8") != NULL || strstr(s, "utf8") != NULL;
}

#if defined(__APPLE__)
#include <mach/mach.h>
#include <mach/processor_info.h>
#include <mach/mach_host.h>

int fc_cpu_sample(fc_cpusnap *snap, float *pct_out) {
    host_cpu_load_info_data_t info;
    mach_msg_type_number_t cnt = HOST_CPU_LOAD_INFO_COUNT;
    if (host_statistics(mach_host_self(), HOST_CPU_LOAD_INFO,
                        (host_info_t)&info, &cnt) != KERN_SUCCESS)
        return -1;
    unsigned long long busy = (unsigned long long)info.cpu_ticks[CPU_STATE_USER]
                            + info.cpu_ticks[CPU_STATE_SYSTEM]
                            + info.cpu_ticks[CPU_STATE_NICE];
    unsigned long long total = busy + info.cpu_ticks[CPU_STATE_IDLE];
    if (!snap->primed) { snap->busy = busy; snap->total = total;
                         snap->primed = 1; *pct_out = 0.f; return 0; }
    unsigned long long db = busy - snap->busy, dt = total - snap->total;
    snap->busy = busy; snap->total = total;
    *pct_out = dt ? 100.f * (float)db / (float)dt : 0.f;
    return 0;
}

#else /* Linux */

int fc_cpu_sample(fc_cpusnap *snap, float *pct_out) {
    FILE *f = fopen("/proc/stat", "r");
    if (!f) return -1;
    unsigned long long u=0,n=0,s=0,i=0,w=0,irq=0,sirq=0,steal=0;
    int got = fscanf(f, "cpu %llu %llu %llu %llu %llu %llu %llu %llu",
                     &u,&n,&s,&i,&w,&irq,&sirq,&steal);
    fclose(f);
    if (got < 4) return -1;
    unsigned long long busy = u + n + s + irq + sirq + steal;
    unsigned long long total = busy + i + w;
    if (!snap->primed) { snap->busy = busy; snap->total = total;
                         snap->primed = 1; *pct_out = 0.f; return 0; }
    unsigned long long db = busy - snap->busy, dt = total - snap->total;
    snap->busy = busy; snap->total = total;
    *pct_out = dt ? 100.f * (float)db / (float)dt : 0.f;
    return 0;
}

#endif
