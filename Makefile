CXX ?= mpicxx
CXXFLAGS ?= -O3 -std=c++17

.PHONY: all clean

all: engine engine.debug

clean:
	rm -rf engine engine.debug

engine: engine.cpp engine.h common.cpp common.h
	$(CXX) $(CXXFLAGS) engine.cpp common.cpp -o $@

engine.debug: engine.cpp engine.h common.cpp common.h
	$(CXX) $(CXXFLAGS) -DDEBUG engine.cpp common.cpp -o $@
