# Compiler and flags
CXX = g++
CXXFLAGS = -std=c++17 -Wall -Wno-deprecated-declarations

# Include directories
INCLUDES = -I./eigen -I./ThreadManager -I.

# Source files
SRCS = main.cpp \
       matrixwrapper.cpp \
       ThreadManager/ThreadManager.cpp \
       layer_dense.cpp \
       utility.cpp \
       Loss.cpp \
       Loss_CategoricalCrossentropy.cpp \
       Optimizer_SGD.cpp \
       Optimizer_Adagrad.cpp \
       Optimizer_RMSprop.cpp \
       Optimizer_Adam.cpp \
       Layer_Dropout.cpp

# Object files
OBJS = $(SRCS:.cpp=.o)

# Output binary
TARGET = neural_network

# Default target
all: $(TARGET)

# Link the program
$(TARGET): $(OBJS)
	$(CXX) $(OBJS) -o $(TARGET)

# Compile source files
%.o: %.cpp
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

# Clean build files
clean:
	rm -f $(OBJS) $(TARGET)
	rm -f ThreadManager/*.o

# Additional dependencies
main.o: Loss.cpp Loss_CategoricalCrossentropy.cpp
Loss_CategoricalCrossentropy.o: Loss.cpp

# Phony targets
.PHONY: all clean