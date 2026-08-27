BUILD_DIR := build

.PHONY: all build test benchmark clean

all: build

build:
	cmake -S . -B $(BUILD_DIR)
	cmake --build $(BUILD_DIR) -j

test: build
	./bin/correctness

benchmark: build
	./bin/benchmark
	./bin/tile_size_benchmark

clean:
	rm -rf $(BUILD_DIR) bin
