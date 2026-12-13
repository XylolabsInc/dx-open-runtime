# SPDX-License-Identifier: MIT
CXX ?= g++
CXXFLAGS ?= -O3 -std=c++20 -Wall -Wextra -Wpedantic
HEADERS = dx_open_rt.hpp dx_uapi.hpp dxnn_v9.hpp

dx_open_rt: dx_open_rt.cpp $(HEADERS)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(LDFLAGS) -o $@

libdx_open_rt.a: dx_open_rt.o
	$(AR) rcs $@ $<

dx_open_rt.o: dx_open_rt.cpp $(HEADERS)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -DDX_OPEN_RT_NO_MAIN -c $< -o $@

.PHONY: clean
clean:
	$(RM) dx_open_rt dx_open_rt.o libdx_open_rt.a
