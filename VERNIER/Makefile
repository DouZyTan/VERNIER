CXX ?= g++
ARCH ?= -march=haswell
CXXFLAGS ?= -std=c++11 -Ofast -DNDEBUG -DHAVE_CXX0X $(ARCH) -fopenmp -ftree-vectorize -w
LDLIBS ?= -lrt

SRCS := $(wildcard src/*.cpp)
HDRS := $(wildcard src/*.h)
OBJDIR := build
OBJS := $(patsubst src/%.cpp,$(OBJDIR)/%.o,$(SRCS))
TARGET := fg

.PHONY: all clean

all: $(TARGET)

$(OBJDIR)/%.o: src/%.cpp $(HDRS)
	@mkdir -p $(OBJDIR)
	$(CXX) $(CXXFLAGS) -c -o $@ $<

$(TARGET): $(OBJS)
	@mkdir -p results
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LDLIBS)

clean:
	rm -rf $(TARGET) $(OBJDIR)
