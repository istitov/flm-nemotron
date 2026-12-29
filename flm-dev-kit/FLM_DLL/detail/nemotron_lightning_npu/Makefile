# SPDX-License-Identifier: MIT
# One engine for the XRT and HRX builds. Keep the two object trees separate.
include ../../flags.mk
CXX := g++-13
KIT := ../..
BUILD_DIR := $(KIT)/build/nemotron_lightning_npu
LIB_DIR := $(BUILD_DIR)/$(if $(filter 1,$(FLM_USE_HRX)),hrx,xrt)
FINAL_LIB_DIR := $(KIT)/build/lib
TARGET = $(LIB_DIR)/libnemotron_lightning_npu.so
Q4_LIB_DIR ?= $(FINAL_LIB_DIR)
AIEBU ?= ../../../../src/lib/xrt/libaiebu.a
# The offline assembler runs on the build host. Only inference needs AVX-512.
ENGINE_ARCH := -march=x86-64-v4 -mavx512bf16
COMMON := -std=c++20 -include climits -fopenmp -fno-fast-math \
    -DNANO_SHARED -ffp-contract=off \
    -I. -I../nemotron_npu/native -I../q4nx -I$(KIT)/include -I$(KIT)/../FLM_Xclbin/Dequant_mix_MM/host
LINK := -lcrypto -lopenblas -L$(Q4_LIB_DIR) -lq4_npu_eXpress
DEPS := $(wildcard lightning/*.hpp ../nemotron_npu/native/*.hpp) ../nemotron_npu/gemv/sequence.inc engines.hpp streams.hpp Makefile
ifeq ($(FLM_USE_HRX),1)
include ../../hrx.mk
COMMON += $(HRX_INC)
LINK += $(HRX_LIBS)
else
COMMON += -I$(XRT_ROOT)/include
LINK += -L$(XRT_ROOT)/lib -lxrt_coreutil $(AIEBU)
COMMON += -DFLM_LIGHTNING_PAIR
DEPS += pair_input.hpp
PAIR_IMAGE ?= $(KIT)/../FLM_Xclbin/NemotronLightning/paired/build/LIGHTNING_30B/xclbins/lm_head.xclbin
CONTROL := $(LIB_DIR)/controls.inc $(LIB_DIR)/pair_image.inc
endif

.PHONY: all clean
all: $(TARGET)
	install -Dm755 $< $(FINAL_LIB_DIR)/libnemotron_lightning_npu.so

$(LIB_DIR):
	mkdir -p $@

$(LIB_DIR)/pair_image.inc: $(PAIR_IMAGE) | $(LIB_DIR)
	sha256sum "$<" | awk '{ print "\"" $$1 "\"" }' > $@.tmp
	test "$$(wc -c < $@.tmp)" -eq 67
	mv $@.tmp $@

$(LIB_DIR)/assemble: controls.cpp $(DEPS) $(AIEBU) | $(LIB_DIR)
	$(CXX) $(CPPFLAGS) $(COMMON) -march=x86-64 -Wno-psabi -O1 $< $(LDFLAGS) -Wl,--as-needed -L$(XRT_ROOT)/lib -lxrt_coreutil $(AIEBU) -o $@

$(LIB_DIR)/controls.inc: $(LIB_DIR)/assemble
	$< $@.tmp
	mv $@.tmp $@

$(TARGET): lightning.cpp cpu_lt.cpp pack_lt.cpp $(DEPS) $(CONTROL) $(Q4_LIB_DIR)/libq4_npu_eXpress.so | $(LIB_DIR)
	$(CXX) $(CPPFLAGS) $(COMMON) $(ENGINE_ARCH) -DNANO_CONTROLS -I$(LIB_DIR) -O3 -fPIC -shared \
	  -fvisibility=hidden -fvisibility-inlines-hidden -Wl,-z,defs -Wl,-Bsymbolic-functions \
	  lightning.cpp cpu_lt.cpp pack_lt.cpp $(LDFLAGS) -Wl,--as-needed $(LINK) \
	  -Wl,-soname,libnemotron_lightning_npu.so -Wl,-rpath,'$$ORIGIN' -o $@

clean:
	$(RM) $(LIB_DIR)/assemble $(LIB_DIR)/controls.inc $(LIB_DIR)/controls.inc.tmp $(LIB_DIR)/pair_image.inc $(LIB_DIR)/pair_image.inc.tmp $(TARGET)
