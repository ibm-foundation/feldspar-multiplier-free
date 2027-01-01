/* engines/example/example.c
 * Pipeline-validation candidate. NOT an inference kernel: it exists so
 * `make ENGINE=feldspar FELDSPAR_CANDIDATE=example` builds, links, and runs
 * end-to-end, proving the candidate drop-point before any real feldspar.c
 * arrives. A real candidate is a folder here providing these three hooks
 * around its kernel; the shim (engine_feldspar.c) and the whole harness
 * (TUI, fc_bench, profiling) come for free.
 */
#include "fc_engine.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

const char *fs_hook_name(void) { return "pipeline example (no model)"; }

const fc_conformance *fs_hook_conformance(void) {
    static const fc_conformance c = {
        "none (no weights; pipeline validation only)",
        "example", "-",
        "-", "-",
        "n/a (no inference)",
        "none (no attention; not an inference kernel)",
        "n/a"};
    return &c;
}

void *fs_hook_load(const char *path) {
    (void)path;                       /* real candidate: mmap the .fs here */
    static int token = 1;
    return &token;
}

int fs_hook_decode(void *h, const char *prompt,
                   void (*emit)(const char *, void *), void *ud,
                   volatile int *cancel_flag) {
    (void)h;
    char line[160];
    snprintf(line, sizeof line,
             "[example candidate] pipeline OK; prompt was %zu chars. ",
             strlen(prompt));
    /* emit word-wise so streaming, pacing, and cancel paths all exercise */
    const char *p = line;
    while (*p && !*cancel_flag) {
        char piece[48]; size_t n = 0;
        while (p[n] && p[n] != ' ' && n < sizeof piece - 2) n++;
        while (p[n] == ' ' && n < sizeof piece - 2) n++;
        memcpy(piece, p, n); piece[n] = 0; p += n;
        emit(piece, ud);
        struct timespec ts = {0, 20 * 1000 * 1000};
        nanosleep(&ts, NULL);
    }
    return 0;
}

void fs_hook_free(void *h) { (void)h; }
