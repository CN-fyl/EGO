CXX ?= g++
CXXFLAGS := -O3 -std=c++17 -DNDEBUG -fPIC -Wall -Wextra -fno-fast-math -ffp-contract=off
LDFLAGS_SHARED := -shared -Wl,-z,defs

BUILD_DIR := build
LIB_EGO := $(BUILD_DIR)/libego_core.so
LIB_STREAM := $(BUILD_DIR)/libego_stream_rag.so
TEST_DMRC := $(BUILD_DIR)/test_dmrc_cpu

.PHONY: all clean test

all: $(LIB_EGO) $(LIB_STREAM)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(LIB_EGO): cpp/ego_core.cpp cpp/dmrc_cpu.cpp cpp/dmrc_cpu.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(LDFLAGS_SHARED) -Icpp cpp/ego_core.cpp cpp/dmrc_cpu.cpp -o $@

$(LIB_STREAM): cpp/stream_rag.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(LDFLAGS_SHARED) cpp/stream_rag.cpp -o $@

$(TEST_DMRC): cpp/tests/test_dmrc_cpu.cpp cpp/dmrc_cpu.cpp cpp/dmrc_cpu.hpp | $(BUILD_DIR)
	$(CXX) -O2 -std=c++17 -Wall -Wextra -fno-fast-math -ffp-contract=off -Icpp cpp/tests/test_dmrc_cpu.cpp cpp/dmrc_cpu.cpp -o $@

test: all $(TEST_DMRC)
	./$(TEST_DMRC)

clean:
	rm -rf $(BUILD_DIR)
