# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
CXX ?= g++
CXXFLAGS ?= -O3 -std=c++20 -Wall -Wextra -Wpedantic
HEADERS = dx_open_rt.hpp dx_uapi.hpp dxnn_v9.hpp

all: dx_open_rt dx_open_llm

dx_open_rt: dx_open_rt_cli.o libdx_open_rt.a
	$(CXX) $(LDFLAGS) $^ $(LDLIBS) -o $@

dx_open_llm: dx_open_llm.o libdx_open_rt.a
	$(CXX) $(LDFLAGS) $^ $(LDLIBS) -o $@

libdx_open_rt.a: dx_open_rt.o
	$(AR) rcs $@ $^

%.o: %.cpp $(HEADERS)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

.PHONY: all clean
clean:
	$(RM) dx_open_rt dx_open_llm dx_open_rt.o dx_open_rt_cli.o dx_open_llm.o libdx_open_rt.a
