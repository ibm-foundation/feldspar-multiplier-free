/* fc_telemetry.h — samplers + ring buffers (design v0.1) */
#ifndef FC_TELEMETRY_H
#define FC_TELEMETRY_H

#define FC_RING_N 60   /* 60 samples @ 500 ms = 30 s of history */

typedef struct { float v[FC_RING_N]; int n, head; } fc_ring;

void  fc_ring_push(fc_ring *r, float x);
float fc_ring_last(const fc_ring *r);

/* Render the most recent `width` samples (left = oldest) into out.
 * utf8 !=0 uses block glyphs U+2581..2588; else ASCII " .:-=+*#".
 * out must hold width*3+1 bytes. */
void  fc_ring_spark(const fc_ring *r, int width, int utf8, char *out);

/* System-wide CPU utilization. Keep one snapshot across calls; first call
 * primes it and reports 0. Returns 0 on success. */
typedef struct { unsigned long long busy, total; int primed; } fc_cpusnap;
int   fc_cpu_sample(fc_cpusnap *snap, float *pct_out);

int   fc_utf8_locale(void);

#endif
