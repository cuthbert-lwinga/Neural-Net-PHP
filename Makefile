# Compiler and flags
CXX = g++
CXXFLAGS = -std=c++17 -Wall -Wno-deprecated-declarations

# Include directories
INCLUDES = -I./eigen -I./ThreadManager -I. -I./gnuplot-iostream -I/opt/homebrew/include

# Boost library paths
BOOST_INCLUDE_PATH = /opt/homebrew/include
BOOST_LIB_PATH = /opt/homebrew/lib

# Linker flags
LDFLAGS = -L$(BOOST_LIB_PATH) -lboost_iostreams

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

# Object files
OBJS = $(SRCS:.cpp=.o)

# Output binary
TARGET = neural_network

# Default target
all: $(TARGET)

# Link the program
$(TARGET): $(OBJS)
	$(CXX) $(OBJS) -o $(TARGET) $(LDFLAGS)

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