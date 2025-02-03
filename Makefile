# Compiler and flags
CXX = g++
CXXFLAGS = -std=c++17 -Wall -O3 -pthread

# Include directories
INCLUDES = -I./eigen -I./ThreadManager -I.

# Source files
SRCS = main.cpp \
       matrixwrapper.cpp \
       ThreadManager/ThreadManager.cpp \
       layer_dense.cpp \
       utility.cpp \
       Loss.cpp \
       Activation_Softmax.cpp \
       Activation_ReLU.cpp \
       Loss_CategoricalCrossentropy.cpp \
       Activation_Softmax_Loss_CategoricalCrossentropy.cpp \
       Optimizer.cpp \
       Optimizer_SGD.cpp \
       Optimizer_Adagrad.cpp \
       Optimizer_RMSprop.cpp \
       Optimizer_Adam.cpp \
       Layer.cpp \
       Layer_Dropout.cpp \
       Activation_Sigmoid.cpp \
       Loss_BinaryCrossentropy.cpp \
       Activation_Linear.cpp \
       Loss_MeanSquaredError.cpp \
       Loss_MeanAbsoluteError.cpp \
       Accuracy.cpp \
       Accuracy_Categorical.cpp \
       Accuracy_Regression.cpp \
       Model.cpp

# Object files with directory structure maintained
OBJS = $(SRCS:.cpp=.o)

# Output binary
TARGET = neural_network

# Build type (Debug/Release)
BUILD_TYPE ?= Release

# Debug flags
ifeq ($(BUILD_TYPE),Debug)
    CXXFLAGS += -g -DDEBUG
else
    CXXFLAGS += -O3 -DNDEBUG
endif

# OS detection
ifeq ($(OS),Windows_NT)
    TARGET := $(TARGET).exe
    RM := del /Q /F
else
    RM := rm -f
endif

# Default target
all: $(TARGET)

# Link the program
$(TARGET): $(OBJS)
	@echo "Linking $(TARGET)..."
	@$(CXX) $(OBJS) -o $(TARGET)
	@echo "Build complete!"

# Compile source files
%.o: %.cpp
	@echo "Compiling $<..."
	@$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

# Clean build files
clean:
	@echo "Cleaning build files..."
	@$(RM) $(OBJS) $(TARGET)
	@$(RM) ThreadManager/*.o
	@echo "Clean complete!"

# Show help
help:
	@echo "Available targets:"
	@echo "  all        : Build the project (default)"
	@echo "  clean      : Remove build files"
	@echo "  help       : Show this help message"
	@echo ""
	@echo "Configuration:"
	@echo "  BUILD_TYPE : Debug or Release (current: $(BUILD_TYPE))"
	@echo "  CXX        : Compiler (current: $(CXX))"
	@echo "  CXXFLAGS   : Compiler flags (current: $(CXXFLAGS))"

# Phony targets
.PHONY: all clean help

# Dependencies
-include $(OBJS:.o=.d)

# Generate dependency files
%.d: %.cpp
	@$(CXX) $(CXXFLAGS) $(INCLUDES) -MM -MT $(@:.d=.o) $< > $@