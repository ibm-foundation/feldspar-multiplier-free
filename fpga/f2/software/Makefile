# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

# Build the AWS EC2 F2 host driver on an F2 instance (after `source sdk_setup.sh`)
CC      ?= gcc
CFLAGS  ?= -O2 -Wall -Wextra -I$(SDK_DIR)/userspace/include
LDFLAGS ?= -L$(SDK_DIR)/userspace/lib/so -lfpga_mgmt -Wl,-rpath,$(SDK_DIR)/userspace/lib/so

all: twindragon_f2_bench

twindragon_f2_bench: twindragon_f2_bench.c
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

clean:
	rm -f twindragon_f2_bench
