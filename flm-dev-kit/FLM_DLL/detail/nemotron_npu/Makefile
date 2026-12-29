# SPDX-License-Identifier: MIT
# One engine for the XRT and HRX builds. Keep the two object trees separate.
include ../../flags.mk
CXX := g++-13
KIT := ../..
BUILD_DIR := $(KIT)/build/nemotron_npu
LIB_DIR := $(BUILD_DIR)/$(if $(filter 1,$(FLM_USE_HRX)),hrx,xrt)
FINAL_LIB_DIR := $(KIT)/build/lib
TARGET = $(LIB_DIR)/libnemotron_npu.so
Q4_LIB_DIR ?= $(FINAL_LIB_DIR)
AIEBU ?= ../../../../src/lib/xrt/libaiebu.a
# The offline assembler runs on the build host. Only inference needs AVX-512.
ENGINE_ARCH := -march=x86-64-v4 -mavx512bf16
COMMON := -std=c++20 -include climits -fopenmp -fno-fast-math \
    -DNANO_SHARED -DNANO_PREVIEW -DNANO_RESIDENT -DNANO_ONE_LAYOUT -DNANO_FLOOR_LIMBS -DNANO_ALIGNED \
    -I. -Inative -I../q4nx -I$(KIT)/include -I$(KIT)/../FLM_Xclbin/Dequant_mix_MM/host
# Each engine .so compiles its own copy of the shared runtime (npu_sequence,
# npu_app_manager, weight_desc_t, bytes/buffer, gen_mha_main, simd_*, ...) and
# exports it with default visibility. flm links every engine at once, so ELF
# interposition makes all references -- including calls from inside this .so --
# bind to whichever engine comes first in DT_NEEDED, silently running another
# model's implementation. -Bsymbolic-functions binds our internal function calls
# to our own definitions at link time. Functions only: typeinfo/vtables stay
# interposable so dynamic_cast across the .so boundary keeps working.
LIB_FLAGS += -Wl,-Bsymbolic-functions
LINK := -L$(Q4_LIB_DIR) -lq4_npu_eXpress
DEPS := $(wildcard native/*.hpp) gemv/sequence.inc head/sequence.inc engines.hpp Makefile \
    $(wildcard $(KIT)/../FLM_Xclbin/Dequant_mix_MM/host/*.hpp) ../../flags.mk
ifeq ($(FLM_USE_HRX),1)
include ../../hrx.mk
DEPS += ../../hrx.mk
COMMON += $(HRX_INC)
LINK += $(HRX_LIBS)
else
COMMON += -I$(XRT_ROOT)/include
LINK += -L$(XRT_ROOT)/lib -lxrt_coreutil $(AIEBU)
CONTROL := $(LIB_DIR)/controls.inc
endif

.PHONY: all clean
all: $(TARGET)
	install -Dm755 $< $(FINAL_LIB_DIR)/libnemotron_npu.so

$(LIB_DIR):
	mkdir -p $@

$(LIB_DIR)/assemble: native/controls.cpp $(DEPS) $(AIEBU) | $(LIB_DIR)
	$(CXX) $(CPPFLAGS) $(COMMON) -march=x86-64 -Wno-psabi -O1 $< $(LDFLAGS) -Wl,--as-needed -L$(XRT_ROOT)/lib -lxrt_coreutil $(AIEBU) -o $@

$(LIB_DIR)/controls.inc: $(LIB_DIR)/assemble
	$< $@.tmp
	mv $@.tmp $@

$(TARGET): native/runner.cpp nano.cpp $(DEPS) $(CONTROL) $(Q4_LIB_DIR)/libq4_npu_eXpress.so | $(LIB_DIR)
	$(CXX) $(CPPFLAGS) $(COMMON) $(ENGINE_ARCH) -DNANO_CONTROLS -I$(LIB_DIR) -O3 -fPIC -shared \
	  -fvisibility=hidden -fvisibility-inlines-hidden -Wl,-z,defs $(LIB_FLAGS) \
	  native/runner.cpp nano.cpp $(LDFLAGS) -Wl,--as-needed $(LINK) \
	  -Wl,-soname,libnemotron_npu.so -Wl,-rpath,'$$ORIGIN' -o $@

clean:
	$(RM) $(LIB_DIR)/assemble $(LIB_DIR)/controls.inc $(LIB_DIR)/controls.inc.tmp $(TARGET)
