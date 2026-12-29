# SPDX-License-Identifier: MIT
MODEL_TYPE ?= LIGHTNING_30B
UNIT := router
SOURCE := scan.cc
REPEATS := 8
STEPS := 1
ARGS := --router
# XDNA 2 with eight columns and two direct shim streams per column.
OUT := $(CURDIR)/build/$(MODEL_TYPE)
XCL := $(OUT)/xclbins/$(UNIT).xclbin
.PHONY: bitstream
bitstream: $(XCL)

$(OUT)/scan.o: $(SOURCE) Makefile
	mkdir -p $(@D)
	$(PEANO_INSTALL_DIR)/bin/clang++ -std=c++20 --target=aie2p-none-unknown-elf -DNDEBUG -O2 \
	    -DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16 -I$(MLIR_AIE_INSTALL_DIR)/include \
	    -DSTEPS=$(STEPS) -c $< -o $@

$(OUT)/scan.mlir: ../gen.py Makefile
	mkdir -p $(@D)
	python3 -B $< 8 2 $(REPEATS) $(STEPS) $(ARGS) > $@.tmp
	mv $@.tmp $@

$(XCL): $(OUT)/scan.o $(OUT)/scan.mlir
	mkdir -p $(@D)
	cd $(OUT) && aiecc.py --aie-generate-cdo --no-compile-host --no-xchesscc --no-xbridge \
	    --aie-generate-xclbin --xclbin-name=xclbins/$(UNIT).xclbin \
	    --aie-generate-npu-insts --npu-insts-name=insts.bin scan.mlir
