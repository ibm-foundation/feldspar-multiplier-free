/* fc_main.c — feldspar-chat ncurses UI (design v0.1)
 * Layout: title bar / chat pane / telemetry strip / input line / menu bar.
 * Generation runs on a worker thread; token pieces cross to the UI thread
 * over a self-pipe so the ncurses loop stays single-threaded.
 * Keys: Enter submit, ^B backend toggle, ^C cancel (2nd ^C exits),
 *       ^L clear, ^X exit, PgUp/PgDn scroll.
 * --selftest runs the engine + telemetry headlessly (no tty needed).
 */
#define _POSIX_C_SOURCE 200809L
#include <ncurses.h>
#include <locale.h>
#include <poll.h>
#include <fcntl.h>
#include <pthread.h>
#include <unistd.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <time.h>
#include <errno.h>
#include "fc_engine.h"
#include "fc_telemetry.h"

/* ---------- pipe protocol: 1-byte type, 2-byte LE len, payload ---------- */
enum { MSG_TOKEN = 'T', MSG_DONE = 'D' };

/* ---------- estimated package power for mJ/token (marked est.) ---------- */
static const double k_watts_est[2] = { 15.0, 18.5 };   /* NEON, GPU */

/* ------------------------------- state --------------------------------- */
typedef struct {
    char **lines; int nlines, cap;
} chatlog;

typedef struct {
    fc_engine *eng;
    chatlog log;
    char input[1024]; int input_len;
    int scroll;                  /* wrapped rows up from bottom */
    int generating;
    pthread_t worker;
    int pipe_r, pipe_w;
    double gen_t0_ms; uint64_t gen_tokens;
    double last_tokps, last_mj;
    fc_ring cpu_ring, gpu_ring;
    fc_cpusnap cpusnap;
    double last_sample_ms;
    char status[128]; double status_until_ms;
    double ctrlc_armed_until_ms;
    int utf8;
    int done;
} app;

static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

/* ------------------------------ chat log ------------------------------- */
static void log_push(chatlog *c, const char *s) {
    if (c->nlines == c->cap) {
        c->cap = c->cap ? c->cap * 2 : 64;
        c->lines = realloc(c->lines, (size_t)c->cap * sizeof *c->lines);
    }
    c->lines[c->nlines++] = strdup(s);
}

static void log_append_last(chatlog *c, const char *piece) {
    if (c->nlines == 0) { log_push(c, piece); return; }
    char **last = &c->lines[c->nlines - 1];
    size_t a = strlen(*last), b = strlen(piece);
    *last = realloc(*last, a + b + 1);
    memcpy(*last + a, piece, b + 1);
}

static void log_clear(chatlog *c) {
    for (int i = 0; i < c->nlines; i++) free(c->lines[i]);
    c->nlines = 0;
}

/* --------------------------- worker thread ----------------------------- */
typedef struct { app *a; char *prompt; } genjob;

static void write_msg(int fd, char type, const char *payload) {
    /* One write per message: 3+len <= 514 bytes, well under PIPE_BUF, so
     * the write is atomic and the reader can never observe a header whose
     * payload has not yet landed (the race a two-write version has). */
    size_t plen = payload ? strlen(payload) : 0;
    if (plen > 511) plen = 511;
    char buf[514];
    buf[0] = type;
    buf[1] = (char)(plen & 0xff);
    buf[2] = (char)(plen >> 8);
    if (plen) memcpy(buf + 3, payload, plen);
    ssize_t r = write(fd, buf, 3 + plen); (void)r;
}

static void on_token(const char *piece, void *ud) {
    app *a = ud;
    write_msg(a->pipe_w, MSG_TOKEN, piece);
}

static void *gen_thread(void *arg) {
    genjob *j = arg;
    fc_generate(j->a->eng, j->prompt, on_token, j->a);
    write_msg(j->a->pipe_w, MSG_DONE, NULL);
    free(j->prompt);
    free(j);
    return NULL;
}

static void start_generation(app *a, const char *prompt) {
    genjob *j = malloc(sizeof *j);
    j->a = a; j->prompt = strdup(prompt);
    a->generating = 1;
    a->gen_t0_ms = now_ms();
    a->gen_tokens = 0;
    log_push(&a->log, "qz>  ");
    pthread_create(&a->worker, NULL, gen_thread, j);
}

/* ------------------------------ status --------------------------------- */
static void set_status(app *a, const char *msg, double ms) {
    snprintf(a->status, sizeof a->status, "%s", msg);
    a->status_until_ms = now_ms() + ms;
}

/* ------------------------------ render --------------------------------- */
static void draw_bar(int row, const char *left, const char *right) {
    attron(A_REVERSE);
    move(row, 0);
    for (int i = 0; i < COLS; i++) addch(' ');
    mvaddnstr(row, 1, left, COLS - 2);
    if (right && *right) {
        int rl = (int)strlen(right);
        if (rl < COLS - 2) mvaddnstr(row, COLS - 1 - rl, right, rl);
    }
    attroff(A_REVERSE);
}

static void render(app *a) {
    erase();
    int chat_h = LINES - 4;
    if (chat_h < 1) chat_h = 1;

    /* title bar */
    char title[256], rate[64] = "";
    double tokps = a->last_tokps;
    if (a->generating && a->gen_tokens > 2) {
        double el = (now_ms() - a->gen_t0_ms) / 1e3;
        if (el > 0.05) tokps = (double)a->gen_tokens / el;
    }
    if (tokps > 0) {
        double mj = k_watts_est[fc_get_backend(a->eng)] / tokps * 1e3;
        snprintf(rate, sizeof rate, "%.0f tok/s  ~%.0f mJ/tok (est.)", tokps, mj);
        a->last_mj = mj;
    }
    snprintf(title, sizeof title, "feldspar-chat  |  %s  |  backend: %s",
             fc_model_name(a->eng),
             fc_get_backend(a->eng) == FC_BACKEND_NEON ? "NEON" : "GPU");
    draw_bar(0, title, rate);

    /* chat pane: wrap lines, fill bottom-up honoring scroll offset */
    int width = COLS > 2 ? COLS : 2;
    int total_rows = 0;
    for (int i = 0; i < a->log.nlines; i++) {
        int len = (int)strlen(a->log.lines[i]);
        total_rows += len ? (len + width - 1) / width : 1;
    }
    int max_scroll = total_rows > chat_h ? total_rows - chat_h : 0;
    if (a->scroll > max_scroll) a->scroll = max_scroll;
    int skip_from_bottom = a->scroll;
    int row = chat_h;  /* first free row + 1, we fill upward */
    for (int i = a->log.nlines - 1; i >= 0 && row > 1; i--) {
        const char *s = a->log.lines[i];
        int len = (int)strlen(s);
        int rows = len ? (len + width - 1) / width : 1;
        for (int r = rows - 1; r >= 0 && row > 1; r--) {
            if (skip_from_bottom > 0) { skip_from_bottom--; continue; }
            row--;
            mvaddnstr(row, 0, s + r * width,
                      len - r * width < width ? len - r * width : width);
        }
    }

    /* telemetry strip */
    int strip = LINES - 3;
    int spark_w = (COLS - 24) / 2;
    if (spark_w < 8) spark_w = 8;
    if (spark_w > FC_RING_N) spark_w = FC_RING_N;
    char sc[FC_RING_N * 3 + 1], sg[FC_RING_N * 3 + 1];
    fc_ring_spark(&a->cpu_ring, spark_w, a->utf8, sc);
    fc_ring_spark(&a->gpu_ring, spark_w, a->utf8, sg);
    mvprintw(strip, 0, "CPU ");
    addstr(sc);
    printw(" %3.0f%%  GPU ", (double)fc_ring_last(&a->cpu_ring));
    addstr(sg);
    printw(" %3.0f%%", (double)fc_ring_last(&a->gpu_ring));

    /* input line */
    mvprintw(LINES - 2, 0, "> ");
    int avail = COLS - 3;
    int off = a->input_len > avail ? a->input_len - avail : 0;
    addnstr(a->input + off, a->input_len - off);

    /* menu bar */
    const char *menu = "^B Backend  ^L Clear  ^C Cancel  ^X Exit";
    const char *right = (now_ms() < a->status_until_ms) ? a->status : "";
    draw_bar(LINES - 1, menu, right);

    move(LINES - 2, 2 + (a->input_len - off));
    refresh();
}

/* ------------------------------ input ---------------------------------- */
static void input_backspace(app *a) {
    if (a->input_len == 0) return;
    /* strip UTF-8 continuation bytes, then the lead byte */
    while (a->input_len > 0 &&
           ((unsigned char)a->input[a->input_len - 1] & 0xC0) == 0x80)
        a->input_len--;
    if (a->input_len > 0) a->input_len--;
    a->input[a->input_len] = 0;
}

static void submit(app *a) {
    if (a->generating || a->input_len == 0) return;
    a->input[a->input_len] = 0;
    char line[1100];
    snprintf(line, sizeof line, "you> %s", a->input);
    log_push(&a->log, line);
    char prompt[1024];
    snprintf(prompt, sizeof prompt, "%s", a->input);
    a->input_len = 0; a->input[0] = 0;
    a->scroll = 0;
    start_generation(a, prompt);
}

static void toggle_backend(app *a) {
    if (a->generating) {
        fc_cancel(a->eng);
        set_status(a, "cancelling for backend switch...", 1500);
        /* switch completes when MSG_DONE arrives; mark intent */
        a->done = -2;  /* sentinel: toggle after done */
        return;
    }
    fc_backend want = fc_get_backend(a->eng) == FC_BACKEND_NEON
                    ? FC_BACKEND_GPU : FC_BACKEND_NEON;
    char err[128] = "";
    int rc = fc_set_backend(a->eng, want, err, sizeof err);
    if (rc == 0)
        set_status(a, want == FC_BACKEND_GPU ? "backend: GPU" : "backend: NEON", 1500);
    else
        set_status(a, err[0] ? err : "backend unavailable", 2500);
}

static void handle_key(app *a, int ch) {
    switch (ch) {
    case 24:  /* ^X */
        a->done = 1;
        break;
    case 3:   /* ^C */
        if (a->generating) {
            fc_cancel(a->eng);
            set_status(a, "generation cancelled", 1500);
        } else if (now_ms() < a->ctrlc_armed_until_ms) {
            a->done = 1;
        } else {
            a->ctrlc_armed_until_ms = now_ms() + 1500;
            set_status(a, "press ^C again to exit", 1500);
        }
        break;
    case 2:   /* ^B */
        toggle_backend(a);
        break;
    case 12:  /* ^L */
        log_clear(&a->log);
        a->scroll = 0;
        break;
    case KEY_PPAGE: a->scroll += (LINES - 4) / 2; break;
    case KEY_NPAGE:
        a->scroll -= (LINES - 4) / 2;
        if (a->scroll < 0) a->scroll = 0;
        break;
    case '\n': case '\r': case KEY_ENTER:
        submit(a);
        break;
    case KEY_BACKSPACE: case 127: case 8:
        input_backspace(a);
        break;
    case KEY_RESIZE:
        break;
    default:
        if (ch >= 32 && ch < 256 && a->input_len < (int)sizeof a->input - 1) {
            a->input[a->input_len++] = (char)ch;
            a->input[a->input_len] = 0;
        }
    }
}

/* --------------------------- pipe draining ----------------------------- */
static void drain_pipe(app *a) {
    for (;;) {
        char hdr[3];
        ssize_t r = read(a->pipe_r, hdr, 3);
        if (r <= 0) return;                 /* EAGAIN: nothing queued */
        while (r < 3) {                     /* partial header cannot happen
                                             * with atomic writes, but read
                                             * to alignment defensively */
            ssize_t k = read(a->pipe_r, hdr + r, (size_t)(3 - r));
            if (k > 0) r += k;
        }
        unsigned short len = (unsigned short)((unsigned char)hdr[1]
                           | ((unsigned char)hdr[2] << 8));
        char buf[512];
        int want = len;
        if (want >= (int)sizeof buf) want = (int)sizeof buf - 1;
        int got = 0;
        while (got < want) {
            ssize_t k = read(a->pipe_r, buf + got, (size_t)(want - got));
            if (k <= 0) break;
            got += (int)k;
        }
        buf[got] = 0;
        if (hdr[0] == MSG_TOKEN) {
            log_append_last(&a->log, buf);
            a->gen_tokens++;
        } else if (hdr[0] == MSG_DONE) {
            pthread_join(a->worker, NULL);
            a->generating = 0;
            fc_stats st = fc_last_stats(a->eng);
            uint64_t toks = st.tokens ? st.tokens : a->gen_tokens;
            double wall = st.wall_ms > 0 ? st.wall_ms
                                         : now_ms() - a->gen_t0_ms;
            if (wall > 0 && toks > 0)
                a->last_tokps = (double)toks / (wall / 1e3);
            if (a->done == -2) {            /* pending backend toggle */
                a->done = 0;
                toggle_backend(a);
            }
        }
    }
}

/* ------------------------------ sampling ------------------------------- */
static void sample_if_due(app *a) {
    double t = now_ms();
    if (t - a->last_sample_ms < 500.0) return;
    a->last_sample_ms = t;
    float cpu = 0.f;
    if (fc_cpu_sample(&a->cpusnap, &cpu) == 0)
        fc_ring_push(&a->cpu_ring, cpu);
    fc_ring_push(&a->gpu_ring, (float)fc_gpu_busy_now(a->eng));
}

/* ------------------------------ selftest ------------------------------- */
static void st_tok(const char *p, void *ud) { (void)ud; fputs(p, stdout); }

static int selftest(fc_engine *eng) {
    printf("engine: %s  model: %s  backend: %s\n",
           fc_engine_name(eng), fc_model_name(eng),
           fc_get_backend(eng) == FC_BACKEND_NEON ? "NEON" : "GPU");
    { /* rule 5: the declaration accompanies every reported run, TUI
       * selftest included, not only fc_bench */
      fc_conformance cf = fc_get_conformance(eng);
      printf("conformance: codec=%s strategy=%s-%s\n  weights=%s\n"
             "  acts=%s\n  bit-exact=%s\n  attn=%s\n  mult-free=%s\n",
             cf.codec_read, cf.strategy, cf.strategy_version,
             cf.weight_path, cf.activation_path, cf.bit_exact, cf.attn,
             cf.multiplier_free);
      printf("residency: %s\n", cf.residency ? cf.residency : "UNDECLARED"); }
    printf("--- generation ---\n");
    int rc = fc_generate(eng, "In one sentence, what is a lattice in mathematics?", st_tok, NULL);
    fc_stats st = fc_last_stats(eng);
    printf("\n--- rc=%d tokens=%llu wall=%.1fms (%.0f tok/s) ---\n",
           rc, (unsigned long long)st.tokens, st.wall_ms,
           st.wall_ms > 0 ? st.tokens / (st.wall_ms / 1e3) : 0.0);
    fc_cpusnap snap = {0};
    float pct = 0.f;
    fc_cpu_sample(&snap, &pct);
    struct timespec ts = {0, 300 * 1000 * 1000};
    nanosleep(&ts, NULL);
    if (fc_cpu_sample(&snap, &pct) == 0)
        printf("cpu sample: %.1f%%\n", pct);
    fc_ring r = {0};
    for (int i = 0; i < 20; i++) fc_ring_push(&r, (float)(i * 5));
    char spark[FC_RING_N * 3 + 1];
    fc_ring_spark(&r, 20, fc_utf8_locale(), spark);
    printf("spark: [%s]\n", spark);
    return rc == 0 ? 0 : 1;
}

/* -------------------------------- main --------------------------------- */
int main(int argc, char **argv) {
    setlocale(LC_ALL, "");
    const char *fs_path = NULL;
    int do_selftest = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--selftest")) do_selftest = 1;
        else fs_path = argv[i];
    }

    char err[256] = "";
    fc_engine *eng = fc_open(fs_path, FC_BACKEND_NEON, err, sizeof err);
    if (!eng) { fprintf(stderr, "feldspar-chat: %s\n", err); return 1; }

    if (do_selftest) {
        int rc = selftest(eng);
        fc_close(eng);
        return rc;
    }

    app a = {0};
    a.eng = eng;
    a.utf8 = fc_utf8_locale();
    int pfd[2];
    if (pipe(pfd) != 0) { perror("pipe"); return 1; }
    a.pipe_r = pfd[0]; a.pipe_w = pfd[1];
    /* nonblocking reads on the UI side */
    {
        int fl = fcntl(a.pipe_r, F_GETFL, 0);
        fcntl(a.pipe_r, F_SETFL, fl | O_NONBLOCK);
    }

    initscr();
    raw();                /* deliver ^C/^X/^B as keys */
    noecho();
    keypad(stdscr, TRUE);
    nodelay(stdscr, TRUE);
    curs_set(1);

    log_push(&a.log, "feldspar-chat ready. Type a prompt and press Enter.");

    while (!a.done || a.done == -2) {
        struct pollfd fds[2] = {
            { .fd = 0,        .events = POLLIN },
            { .fd = a.pipe_r, .events = POLLIN },
        };
        poll(fds, 2, 100);
        if (fds[0].revents & POLLIN) {
            int ch;
            while ((ch = getch()) != ERR) handle_key(&a, ch);
        }
        if (fds[1].revents & POLLIN) drain_pipe(&a);
        sample_if_due(&a);
        render(&a);
        if (a.done == 1) break;
    }

    if (a.generating) { fc_cancel(eng); pthread_join(a.worker, NULL); }
    endwin();
    fc_close(eng);
    log_clear(&a.log);
    free(a.log.lines);
    return 0;
}
