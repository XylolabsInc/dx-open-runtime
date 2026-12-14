# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
CXX ?= g++
CXXFLAGS ?= -O3 -std=c++20 -Wall -Wextra -Wpedantic
HEADERS = dx_open_rt.hpp dx_uapi.hpp dxnn_v9.hpp

all: dx_open_rt dx_open_llm dx_open_vlm

dx_open_rt: dx_open_rt_cli.o libdx_open_rt.a
	$(CXX) $(LDFLAGS) $^ $(LDLIBS) -o $@

dx_open_llm: dx_open_llm.o lfm3.o libdx_open_rt.a
	$(CXX) $(LDFLAGS) $^ $(LDLIBS) -o $@

dx_open_vlm: dx_open_vlm.o libdx_open_rt.a
	$(CXX) $(LDFLAGS) -fopenmp $^ $(LDLIBS) -o $@

dx_open_vlm.o: override CXXFLAGS += -fopenmp

libdx_open_rt.a: dx_open_rt.o
	$(AR) rcs $@ $^

lfm3.o: CXXFLAGS += -ffp-contract=off
lfm3.o dx_open_llm.o: lfm3.hpp

%.o: %.cpp $(HEADERS)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

.PHONY: all clean
clean:
	$(RM) dx_open_rt dx_open_llm dx_open_vlm dx_open_rt.o dx_open_rt_cli.o dx_open_llm.o dx_open_vlm.o lfm3.o libdx_open_rt.a
