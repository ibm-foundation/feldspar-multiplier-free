# AMX prefill probe. Builds on any x86-64 gcc>=11 / clang>=12 (AMX and
# AVX-512 code paths carry per-function target attributes; the AMX one
# is runtime-gated on cpuid + XSTATE permission).
CC ?= cc
CFLAGS ?= -O3 -Wall -Wextra -std=c11

all: amx_prefill_probe amx_attn_probe

amx_prefill_probe: amx_prefill_probe.c
	$(CC) $(CFLAGS) -o $@ $<

amx_attn_probe: amx_attn_probe.c
	$(CC) $(CFLAGS) -o $@ $<

clean:
	rm -f amx_prefill_probe amx_attn_probe
.PHONY: all clean
