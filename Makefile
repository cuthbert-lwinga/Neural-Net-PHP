# neuralnet: build with `make`, test with `make test`.
#   make NATIVE=0      portable build (no -march=native), e.g. to copy the binary to another machine
#   make BUILD=debug   debug build with address/undefined-behaviour sanitizers

CXX      ?= g++
BUILD    ?= release
NATIVE   ?= 1
PYTHON   ?= python3

WARN     := -Wall -Wextra -Wshadow -Wpedantic -Wno-unused-parameter
CXXFLAGS := -std=c++17 -pthread $(WARN) -Iinclude -isystem third_party/eigen -isystem third_party/stb -MMD -MP
LDFLAGS  := -pthread

ifeq ($(BUILD),debug)
  CXXFLAGS += -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer
  LDFLAGS  += -fsanitize=address,undefined
  OUT      := build/debug
else
  CXXFLAGS += -O3 -DNDEBUG
  OUT      := build/release
  ifeq ($(NATIVE),1)
    CXXFLAGS += -march=native
  endif
endif

LIB_SRCS := $(wildcard src/*.cpp)
LIB_OBJS := $(LIB_SRCS:src/%.cpp=$(OUT)/obj/src/%.o)
LIB      := $(OUT)/libneuralnet.a
BINS     := $(OUT)/neuralnet $(OUT)/spiral $(OUT)/tests

.PHONY: all test interop clean help eigen-check
all: $(BINS)

$(OUT)/obj/%.o: %.cpp | eigen-check
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(LIB): $(LIB_OBJS)
	ar rcs $@ $^

$(OUT)/neuralnet: $(OUT)/obj/tools/neuralnet.o $(LIB)
	$(CXX) $^ -o $@ $(LDFLAGS)

$(OUT)/spiral: $(OUT)/obj/examples/spiral.o $(LIB)
	$(CXX) $^ -o $@ $(LDFLAGS)

$(OUT)/tests: $(OUT)/obj/tests/tests.o $(LIB)
	$(CXX) $^ -o $@ $(LDFLAGS)

test: $(OUT)/tests $(OUT)/neuralnet
	$(OUT)/tests
	$(PYTHON) -I tests/interop.py $(OUT)/neuralnet

# Python <-> C++ file round trips, using only the Python standard library.
interop: $(OUT)/neuralnet
	$(PYTHON) -I tests/interop.py $(OUT)/neuralnet

eigen-check:
	@test -f third_party/eigen/Eigen/Core || { echo "Eigen is missing: run 'git submodule update --init'"; exit 1; }

clean:
	rm -rf build

help:
	@echo "make              build library, CLI (neuralnet), example (spiral) and tests into $(OUT)"
	@echo "make test         run the C++ tests and the Python interop tests"
	@echo "make NATIVE=0     portable binary"
	@echo "make BUILD=debug  debug build with sanitizers"

-include $(shell find build -name '*.d' 2>/dev/null)
