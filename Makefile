# neuralnet: build with `make`, test with `make test`.
#   make NATIVE=0      portable build (no -march=native), e.g. to copy the binary to another machine
#   make BUILD=debug   debug build with address/undefined-behaviour sanitizers
#   make shared        shared library for PHP FFI (libneuralnet.so / libneuralnet.dylib / neuralnet.dll)
#   make shared NATIVE=0 ARCH="-march=x86-64-v3"   what the release builds use (see .github/workflows)

CXX      ?= g++
BUILD    ?= release
NATIVE   ?= 1
PYTHON   ?= python3
ARCH     ?=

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
CXXFLAGS += $(ARCH)

# Shared library naming per platform.
UNAME := $(shell uname -s 2>/dev/null)
ifeq ($(OS),Windows_NT)
  SHARED := $(OUT)/neuralnet.dll
  SHARED_LDFLAGS := -shared -static -static-libgcc -static-libstdc++
else ifeq ($(UNAME),Darwin)
  SHARED := $(OUT)/libneuralnet.dylib
  SHARED_LDFLAGS := -dynamiclib -install_name @rpath/libneuralnet.dylib
else
  SHARED := $(OUT)/libneuralnet.so
  # -z stack-size: musl (Alpine) gives threads only 128 KB of stack; this raises it to 8 MB when the
  # library loads. glibc ignores it.
  SHARED_LDFLAGS := -shared -static-libstdc++ -static-libgcc -Wl,--no-undefined -Wl,--exclude-libs,ALL -Wl,-z,stack-size=8388608
endif

LIB_SRCS := $(wildcard src/*.cpp)
LIB_OBJS := $(LIB_SRCS:src/%.cpp=$(OUT)/obj/src/%.o)
PIC_OBJS := $(LIB_SRCS:src/%.cpp=$(OUT)/pic/src/%.o)
LIB      := $(OUT)/libneuralnet.a
BINS     := $(OUT)/neuralnet $(OUT)/spiral $(OUT)/tests

.PHONY: all test interop clean help eigen-check shared php-turbo php-test
all: $(BINS)

$(OUT)/obj/%.o: %.cpp | eigen-check
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

# Position-independent objects for the shared library; only the nn_* C functions are exported.
$(OUT)/pic/%.o: %.cpp | eigen-check
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -fPIC -fvisibility=hidden -fvisibility-inlines-hidden -c $< -o $@

shared: $(SHARED)

$(SHARED): $(PIC_OBJS)
	$(CXX) $^ -o $@ $(SHARED_LDFLAGS) $(LDFLAGS)

# Builds the shared library and puts it where the PHP package looks for it (php/lib/<platform>/).
php-turbo: $(SHARED)
	@platform=$$(php -r 'require "php/autoload.php"; echo NeuralNetPHP\Turbo::platform();') && \
	mkdir -p php/lib/$$platform && cp $(SHARED) php/lib/$$platform/ && echo "turbo installed: php/lib/$$platform/$(notdir $(SHARED))"

# PHP tests on both engines (models from NEURALNET_MODELS, downloaded if missing).
php-test: php-turbo
	php -d opcache.enable_cli=1 -d opcache.jit_buffer_size=128M -d opcache.jit=tracing php/tests/run.php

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
	@echo "make shared       shared library for PHP FFI"
	@echo "make php-turbo    build it and install it into php/lib/ for the PHP package"
	@echo "make php-test     PHP tests on both engines"
	@echo "make BUILD=debug  debug build with sanitizers"

-include $(shell find build -name '*.d' 2>/dev/null)
