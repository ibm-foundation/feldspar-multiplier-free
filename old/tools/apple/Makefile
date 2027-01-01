# Apple-silicon kernel probes (Hearty line). macOS arm64 only.
CC      = clang
CFLAGS  = -O3 -march=armv8.6-a+i8mm -Wall -Wextra
LDFLAGS = -framework Accelerate

probe_m3: probe_m3.c
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

clean:
	rm -f probe_m3

.PHONY: clean
