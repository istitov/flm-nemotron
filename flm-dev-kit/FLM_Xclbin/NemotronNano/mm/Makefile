# SPDX-License-Identifier: MIT
# Keep the original kernels and their model defaults unchanged.
MODEL_TYPE ?= NANO_4B
BASE := $(abspath ../../Dequant_mix_MM)
HOME_DIR := $(BASE)
include $(BASE)/makefiles/common.mk
KERNEL_ARGS := -DMODEL_TYPE=$(MODEL_TYPE) -I$(BASE)/kernel -UAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16 -DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16=0 -fstack-size-section
IRON_ARGS := $(MODEL_TYPE)
export PYTHONPATH := $(BASE)/iron:$(PYTHONPATH)
include $(BASE)/makefiles/kernel.mk
include $(BASE)/makefiles/bitstream.mk
.PHONY: bitstream
bitstream: $(XCLBIN_TARGETS)
