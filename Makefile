NVCC  ?= /usr/local/cuda/bin/nvcc
CXX   ?= g++
ARCH  ?= native
BUILD := build

.PHONY: all lean_core runtime compile verify clean

all: lean_core runtime compile verify

$(BUILD):
	mkdir -p $(BUILD)

lean_core:
	cd lean && lake build

runtime: $(BUILD)/bean_verify_cuda $(BUILD)/bean_verify_cpu

$(BUILD)/bean_verify_cuda: runtime/bean_verify_cuda.cu | $(BUILD)
	$(NVCC) -O3 -std=c++17 -arch=$(ARCH) $< -o $@ -lnvrtc -lcuda

$(BUILD)/bean_verify_cpu: runtime/bean_verify_cpu.cpp | $(BUILD)
	$(CXX) -O3 -std=c++17 -march=native $< -o $@ -ldl

compile: lean_core
	mkdir -p out
	python3 src/beanc.py expand examples/flce_fwd.gbean -o out/flce_fwd_expanded.bean
	python3 src/beanc.py expand examples/rmsnorm_swiglu.gbean -o out/rmsnorm_swiglu_expanded.bean
	python3 src/beanc.py compile examples/flce_fwd.gbean --targets lean,cuda,cpu --check-lean
	python3 src/beanc.py compile examples/rmsnorm_swiglu.gbean --targets lean,cuda,cpu --check-lean

verify: runtime compile
	./$(BUILD)/bean_verify_cuda --kind flce_fwd --cu out/flce_fwd_cuda.cu --kernel bean_flce_fwd_cuda --block 128 --smem 16384 --bt-tile 32
	./$(BUILD)/bean_verify_cuda --kind rmsnorm_swiglu --cu out/rmsnorm_swiglu_cuda.cu --kernel bean_rmsnorm_swiglu_cuda --block 256
	./$(BUILD)/bean_verify_cpu --kind flce_fwd --cpp out/flce_fwd_cpu.cpp --sym bean_flce_fwd_cpu
	./$(BUILD)/bean_verify_cpu --kind rmsnorm_swiglu --cpp out/rmsnorm_swiglu_cpu.cpp --sym bean_rmsnorm_swiglu_cpu

clean:
	rm -rf $(BUILD) out src/__pycache__
