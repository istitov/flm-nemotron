# SPDX-License-Identifier: MIT
# Keep the original kernels and their model defaults unchanged.
MODEL_TYPE ?= NANO_4B
BASE := $(abspath ../../Qwen3_5/lm_head_npu_bin)
HOME_DIR := $(CURDIR)
include $(BASE)/makefiles/common.mk
KERNEL_ARGS := -DMODEL_TYPE=$(MODEL_TYPE) -I$(BASE)/kernel
IRON_ARGS := $(MODEL_TYPE)
export PYTHONPATH := $(BASE)/iron:$(PYTHONPATH)
include $(BASE)/makefiles/kernel.mk
include $(BASE)/makefiles/bitstream.mk
.PHONY: bitstream
bitstream: $(XCLBIN_TARGETS)
