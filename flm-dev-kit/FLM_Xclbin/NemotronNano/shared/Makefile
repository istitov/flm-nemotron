# SPDX-License-Identifier: MIT
# Keep the original kernels and their model defaults unchanged.
MODEL_TYPE ?= NANO_4B
BASE := $(abspath ../../Qwen3_5/lm_head_npu_bin)
HOME_DIR := $(CURDIR)
include $(BASE)/makefiles/common.mk
KERNEL_ARGS := -DMODEL_TYPE=$(MODEL_TYPE) -I$(BASE)/kernel -Os -fno-unroll-loops -fstack-size-section -I. -I$(CURDIR)/kernel
IRON_ARGS := $(MODEL_TYPE)
export PYTHONPATH := $(BASE)/iron:$(PYTHONPATH)
include $(BASE)/makefiles/kernel.mk
include $(BASE)/makefiles/bitstream.mk
.PHONY: bitstream
bitstream: $(XCLBIN_TARGETS)
$(KERNEL_OBJS): $(KERNEL_O_DIR)/q4_core.h
$(KERNEL_O_DIR)/q4_core.h: ../../generic_decoding_layer/kernels/q4_core.h
	mkdir -p $(@D)
	cp $< $@
