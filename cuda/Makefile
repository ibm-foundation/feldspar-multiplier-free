# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

NVCC ?= nvcc
CXX  ?= g++
ARCH ?= native

.PHONY: all cuda host-verify clean

all: cuda

cuda: verify_htwist
	./verify_htwist

verify_htwist: verify_htwist.cu twindragon_kernels.cu
	$(NVCC) -O3 -std=c++17 -arch=$(ARCH) verify_htwist.cu -o verify_htwist

host-verify: verify_htwist_host
	./verify_htwist_host

verify_htwist_host: verify_htwist.cu twindragon_kernels.cu
	$(CXX) -O3 -std=c++17 -DTWINDRAGON_HOST_VERIFY_ONLY -x c++ verify_htwist.cu -o verify_htwist_host

clean:
	rm -f verify_htwist verify_htwist_host
