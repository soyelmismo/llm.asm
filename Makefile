.DELETE_ON_ERROR:

# --- Cross-platform toolchain detection ---
# Linux  : GNU binutils (ld, objcopy) supports all ELF and linker-script flags natively.
# macOS  : Apple ld/objcopy only targets Mach-O; use LLVM (ld.lld, llvm-objcopy) or mold.
UNAME_S := $(shell uname -s)

ifeq ($(UNAME_S),Darwin)
  LLVM_BIN := $(firstword \
    $(wildcard /opt/homebrew/opt/llvm/bin) \
    $(wildcard /usr/local/opt/llvm/bin) \
    $(wildcard /opt/local/libexec/llvm-devel/bin) \
    $(wildcard /opt/local/libexec/llvm-21/bin) \
    $(wildcard /opt/local/libexec/llvm-19/bin) \
    $(wildcard /opt/local/libexec/llvm-18/bin) \
    $(wildcard /opt/local/libexec/llvm-17/bin) \
    $(patsubst %/,%,$(dir $(shell command -v ld.lld 2>/dev/null))) \
  )
  OS_LD   := $(if $(LLVM_BIN),$(LLVM_BIN)/ld.lld,ld.lld)
  OBJCOPY := $(if $(LLVM_BIN),$(LLVM_BIN)/llvm-objcopy,llvm-objcopy)
  LD      := $(if $(shell command -v mold 2>/dev/null),mold,$(OS_LD))
else
  LD      := ld
  OBJCOPY := objcopy
  OS_LD   := ld
endif

NASM := nasm

LDFLAGS := --gc-sections -s -z noexecstack -z noseparate-code
BUILD   := build

# Portable defaults (override on CLI, e.g. make inference FAST_Q8=0)
FAST_Q8 ?= 1
AVX1    ?= 0
# F16C: hardware vcvtph2ps (Ivy Bridge / Haswell+). Defaults to 1 when AVX1=0, 0 when AVX1=1.
# Pass AVX1=1 F16C=1 for Intel Ivy Bridge (e.g. Core i5-3470).
ifeq ($(AVX1),1)
F16C    ?= 0
else
F16C    ?= 1
endif
# SSE2=1: x86-64 BASELINE build of the bare-metal OS only (`make os`): no AVX/AVX2/FMA/F16C/
# SSSE3 at all, so it runs on any x86-64 CPU (Core 2, Athlon 64/Phenom, ...). Implies
# FAST_Q8=1 and uses shared/matmul_sse2.asm. The Linux phases are not ported:
#   make BUILD=build-sse2 SSE2=1 os
SSE2    ?= 0
ifeq ($(SSE2),1)
FAST_Q8 := 1
MATMUL_SRC := matmul_sse2
ifeq ($(AVX1),1)
$(error SSE2=1 and AVX1=1 are different baselines; pick one)
endif
else
MATMUL_SRC := matmul
endif
MODEL   ?= models/qwen3-0.6b-q8_0.asmbin
DATA    ?= data/tinyshakespeare.txt
SMP     ?= 16
RAM     ?= 2G
CMDLINE ?=

# Stamp file tracks FAST_Q8 / AVX1 / SSE2 compile-time toggles so toggling rebuilds cleanly
FAST_Q8_STAMP := $(BUILD)/.cfg_q8_$(FAST_Q8)_avx1_$(AVX1)_f16c_$(F16C)_sse2_$(SSE2)

# --- Shared x86-64 NASM modules ---
SHARED_DIR := shared
AFLAGS     := -f elf64 -DFAST_Q8=$(FAST_Q8) -DAVX1=$(AVX1) -DF16C=$(F16C) -I$(SHARED_DIR)/

# --- Phase 1: Qwen3-0.6B Linux Inference Engine (12 KB static ELF) ---
P1_DIR  := 01-qwen3-inference
TARGET  := $(BUILD)/asm-llm
TEST    := $(BUILD)/test_math

P1_SHARED_OBJS := \
	$(BUILD)/syscalls.o \
	$(BUILD)/math.o \
	$(BUILD)/matmul.o \
	$(BUILD)/threads.o \
	$(BUILD)/tokenizer.o \
	$(BUILD)/transformer.o

P1_OBJS := $(P1_SHARED_OBJS) $(BUILD)/main.o

TEST_OBJS := \
	$(BUILD)/syscalls.o \
	$(BUILD)/math.o \
	$(BUILD)/matmul.o \
	$(BUILD)/test_math.o

# --- Phase 2: Bare-Metal Bootable LLM OS (22 KB Multiboot 1 kernel) ---
P2_DIR     := 02-baremetal-os
OS_BUILD   := $(BUILD)/os
OS_ELF64   := $(OS_BUILD)/asm-llm-os.elf64
OS_ELF     := $(BUILD)/asm-llm-os.elf
OS_ISO     := $(BUILD)/asm-llm-os.iso
OS_AFLAGS  := -f elf64 -DBARE_METAL -DFAST_Q8=$(FAST_Q8) -DAVX1=$(AVX1) -DF16C=$(F16C) -DSSE2=$(SSE2) -I$(SHARED_DIR)/ -I$(P2_DIR)/
OS_LDFLAGS := -m elf_x86_64 -T $(P2_DIR)/linker.ld --gc-sections -s -z max-page-size=0x1000 -z noexecstack

OS_OBJS := \
	$(OS_BUILD)/boot.o \
	$(OS_BUILD)/drivers.o \
	$(OS_BUILD)/fbcon.o \
	$(OS_BUILD)/runtime.o \
	$(OS_BUILD)/smp.o \
	$(OS_BUILD)/kernel.o \
	$(OS_BUILD)/math.o \
	$(OS_BUILD)/matmul.o \
	$(OS_BUILD)/tokenizer.o \
	$(OS_BUILD)/transformer.o

# --- Phase 3: Pure x86-64 Mini-GPT Training & Inference Engine (32 KB ELF) ---
P3_DIR       := 03-minigpt-train
TRAIN_BUILD  := $(BUILD)/train
TRAIN_TARGET := $(BUILD)/asm-gpt-train
TRAIN_AFLAGS := -f elf64 -DAVX1=$(AVX1) -DF16C=$(F16C) -I$(SHARED_DIR)/ -I$(P3_DIR)/

TRAIN_OBJS := \
	$(BUILD)/syscalls.o \
	$(BUILD)/math.o \
	$(TRAIN_BUILD)/sgemm.o \
	$(TRAIN_BUILD)/kernels.o \
	$(TRAIN_BUILD)/model.o \
	$(TRAIN_BUILD)/tui.o \
	$(TRAIN_BUILD)/main.o

.PHONY: all inference test-math check os os-check os-iso os-run isa-check train train-check check-all export-check clean

all: inference $(TEST) os train

# --- Phase 1 Targets ---
inference: $(TARGET)

test-math: $(TEST)

$(BUILD):
	mkdir -p $(BUILD)

$(FAST_Q8_STAMP): | $(BUILD)
	rm -f $(BUILD)/.cfg_* $(BUILD)/.fast_q8_* && touch $@

$(BUILD)/%.o: $(SHARED_DIR)/%.asm $(SHARED_DIR)/constants.inc $(SHARED_DIR)/isa.inc $(FAST_Q8_STAMP) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/main.o: $(P1_DIR)/main.asm $(SHARED_DIR)/constants.inc $(SHARED_DIR)/isa.inc $(FAST_Q8_STAMP) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/test_math.o: $(P1_DIR)/test_math.asm $(SHARED_DIR)/constants.inc $(FAST_Q8_STAMP) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(TARGET): $(P1_OBJS)
	$(LD) $(LDFLAGS) $(P1_OBJS) -o $@

$(TEST): $(TEST_OBJS)
	$(LD) $(LDFLAGS) $(TEST_OBJS) -o $@

check: $(TARGET)
	ls -la $(TARGET)
	file $(TARGET)
	readelf -d $(TARGET) || true
	wc -l $(SHARED_DIR)/*.asm $(SHARED_DIR)/*.inc $(P1_DIR)/*.asm

# --- Phase 2 Targets ---
$(OS_BUILD):
	mkdir -p $(OS_BUILD)

$(OS_BUILD)/%.o: $(P2_DIR)/%.asm $(P2_DIR)/os_constants.inc $(SHARED_DIR)/constants.inc $(SHARED_DIR)/isa.inc $(SHARED_DIR)/sse2_compat.inc $(FAST_Q8_STAMP) | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/fbcon.o: $(P2_DIR)/font8x8.inc

$(OS_BUILD)/math.o: $(SHARED_DIR)/math.asm $(SHARED_DIR)/isa.inc $(SHARED_DIR)/sse2_compat.inc $(FAST_Q8_STAMP) | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/matmul.o: $(SHARED_DIR)/$(MATMUL_SRC).asm $(SHARED_DIR)/isa.inc $(FAST_Q8_STAMP) | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/tokenizer.o: $(SHARED_DIR)/tokenizer.asm $(SHARED_DIR)/constants.inc | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/transformer.o: $(SHARED_DIR)/transformer.asm $(SHARED_DIR)/constants.inc $(SHARED_DIR)/sse2_compat.inc $(FAST_Q8_STAMP) | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_ELF64): $(OS_OBJS) $(P2_DIR)/linker.ld
	$(OS_LD) $(OS_LDFLAGS) $(OS_OBJS) -o $@

$(OS_ELF): $(OS_ELF64)
	$(OBJCOPY) -O elf32-i386 $< $@

os: $(OS_ELF)

os-check: $(OS_ELF)
	ls -la $(OS_ELF)
	file $(OS_ELF)
	readelf -S $(OS_ELF)
	readelf -l $(OS_ELF)
	readelf -d $(OS_ELF) || true
	wc -l $(P2_DIR)/*.asm $(P2_DIR)/*.inc $(P2_DIR)/linker.ld

os-iso: $(OS_ELF)
	bash scripts/mkiso.sh "$(OS_ELF)" "$(MODEL)" "$(OS_ISO)" '$(CMDLINE)'

# Scan built binaries for instructions outside the selected baseline.
#   AVX1=1: Phase 1 + Phase 2 binaries against the AVX1 (Sandy Bridge) profile
#   SSE2=1: the Phase 2 kernel against the x86-64 SSE2 profile
# need-isa comes first, so a run without AVX1=1 / SSE2=1 stops before it rebuilds anything
ifeq ($(SSE2),1)
isa-check: need-isa $(OS_ELF)
	python3 scripts/check_isa.py --profile sse2 $(OS_ELF)
else ifeq ($(F16C),1)
isa-check: need-isa $(TARGET) $(OS_ELF) $(TRAIN_TARGET)
	python3 scripts/check_isa.py --profile ivybridge $(TARGET) $(OS_ELF) $(TRAIN_TARGET)
else
isa-check: need-isa $(TARGET) $(OS_ELF) $(TRAIN_TARGET)
	python3 scripts/check_isa.py --profile avx1 $(TARGET) $(OS_ELF) $(TRAIN_TARGET)
endif

.PHONY: need-isa
need-isa:
	@test "$(AVX1)" = 1 -o "$(SSE2)" = 1 || { echo "isa-check needs AVX1=1 or SSE2=1 (it scans the AVX1 / SSE2 binaries)" >&2; exit 2; }

os-run: $(OS_ELF)
	qemu-system-x86_64 -enable-kvm -cpu host -m $(RAM) -smp $(SMP) \
		-kernel $(OS_ELF) -initrd "$(MODEL)" \
		-append '$(CMDLINE)' -nographic

# --- Phase 3 Targets ---
$(TRAIN_BUILD):
	mkdir -p $(TRAIN_BUILD)

$(TRAIN_BUILD)/%.o: $(P3_DIR)/%.asm $(P3_DIR)/train_constants.inc $(SHARED_DIR)/constants.inc $(SHARED_DIR)/isa.inc $(FAST_Q8_STAMP) | $(TRAIN_BUILD)
	$(NASM) $(TRAIN_AFLAGS) $< -o $@

$(TRAIN_TARGET): $(TRAIN_OBJS)
	$(LD) $(LDFLAGS) $(TRAIN_OBJS) -o $@

train: $(TRAIN_TARGET)

# Phase 3 supports both AVX2+FMA (AVX1=0) and Ivy/Sandy Bridge (AVX1=1)

train-check: $(TRAIN_TARGET)
	ls -la $(TRAIN_TARGET)
	file $(TRAIN_TARGET)
	readelf -d $(TRAIN_TARGET) || true
	readelf -S $(TRAIN_TARGET)
	wc -l $(P3_DIR)/*.asm $(P3_DIR)/*.inc

check-all: check os-check train-check

# Exporter on fabricated checkpoints (no real weights): single file vs shards,
# tied lm_head.weight, untied lm_head refused, engine loads the result.
export-check: $(TARGET)
	python3 scripts/test_export.py --work $(BUILD)/export-test --engine $(TARGET)

clean:
	rm -rf $(BUILD)

# --- Shared Vulkan 1.3 Runtime ASM & Polaris 10 Shaders (reused across all GPU engines) ---
SPIRV_AS       := spirv-as
SPIRV_VAL      := spirv-val
GLSLC          := glslc
SPIRV_OPT      := spirv-opt
VK_SHADER_SRC  := $(SHARED_DIR)/vk/shaders
VK_SHADER_OUT  := $(BUILD)/vk/shaders
VK_RT_OBJ      := $(BUILD)/vk_runtime.o
VK_LDFLAGS     := --dynamic-linker /lib64/ld-linux-x86-64.so.2 --gc-sections -s -z noexecstack

VK_SHARED_SPVS := \
	$(VK_SHADER_OUT)/vk_q4_gemm_b1.spv \
	$(VK_SHADER_OUT)/vk_q4_gemm_b4.spv \
	$(VK_SHADER_OUT)/vk_q4_gemm_b8.spv \
	$(VK_SHADER_OUT)/vk_lmhead_argmax_b1.spv \
	$(VK_SHADER_OUT)/vk_lmhead_argmax_b4.spv \
	$(VK_SHADER_OUT)/vk_lmhead_argmax_b8.spv \
	$(VK_SHADER_OUT)/vk_argmax_pairs.spv \
	$(VK_SHADER_OUT)/vk_argmax_raw.spv \
	$(VK_SHADER_OUT)/vk_rmsnorm.spv \
	$(VK_SHADER_OUT)/vk_swiglu.spv \
	$(VK_SHADER_OUT)/vk_embed_q4.spv

$(VK_SHADER_OUT):
	mkdir -p $(VK_SHADER_OUT)

$(VK_SHADER_OUT)/%.spv: $(VK_SHADER_SRC)/%.comp | $(VK_SHADER_OUT)
	$(GLSLC) --target-env=vulkan1.3 -O $< -o $@.tmp && $(SPIRV_OPT) -O $@.tmp -o $@.tmp
	$(SPIRV_VAL) --target-env vulkan1.3 $@.tmp || { rm -f $@.tmp; exit 1; }
	mv $@.tmp $@

$(VK_SHADER_OUT)/vk_q4_gemm_b%.spv: $(VK_SHADER_SRC)/vk_q4_gemm.comp | $(VK_SHADER_OUT)
	$(GLSLC) --target-env=vulkan1.3 -O -DBATCH=$* $< -o $@.tmp && $(SPIRV_OPT) -O $@.tmp -o $@.tmp
	$(SPIRV_VAL) --target-env vulkan1.3 $@.tmp || { rm -f $@.tmp; exit 1; }
	mv $@.tmp $@

$(VK_SHADER_OUT)/vk_lmhead_argmax_b%.spv: $(VK_SHADER_SRC)/vk_lmhead_argmax.comp | $(VK_SHADER_OUT)
	$(GLSLC) --target-env=vulkan1.3 -O -DBATCH=$* $< -o $@.tmp && $(SPIRV_OPT) -O $@.tmp -o $@.tmp
	$(SPIRV_VAL) --target-env vulkan1.3 $@.tmp || { rm -f $@.tmp; exit 1; }
	mv $@.tmp $@

$(VK_SHADER_OUT)/vk_argmax_pairs.spv: $(VK_SHADER_SRC)/vk_argmax.comp | $(VK_SHADER_OUT)
	$(GLSLC) --target-env=vulkan1.3 -O -DARGMAX_PAIRS=1 $< -o $@.tmp && $(SPIRV_OPT) -O $@.tmp -o $@.tmp
	$(SPIRV_VAL) --target-env vulkan1.3 $@.tmp || { rm -f $@.tmp; exit 1; }
	mv $@.tmp $@

$(VK_SHADER_OUT)/vk_argmax_raw.spv: $(VK_SHADER_SRC)/vk_argmax.comp | $(VK_SHADER_OUT)
	$(GLSLC) --target-env=vulkan1.3 -O -DARGMAX_PAIRS=0 $< -o $@.tmp && $(SPIRV_OPT) -O $@.tmp -o $@.tmp
	$(SPIRV_VAL) --target-env vulkan1.3 $@.tmp || { rm -f $@.tmp; exit 1; }
	mv $@.tmp $@

$(VK_RT_OBJ): $(SHARED_DIR)/vk_runtime.asm $(SHARED_DIR)/vk_constants.inc $(FAST_Q8_STAMP) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

# --- Phase 1 Vulkan GPU Target (Pure x86-64 NASM + shared vk_runtime & Polaris 10 shaders, zero libc) ---
SHADER_SRC_DIR := $(P1_DIR)/shaders
SHADER_OUT_DIR := $(BUILD)/shaders
VK_SHADERS     := dequant_embed rmsnorm q8_gemv qk_norm_rope_kv gqa_attn
VK_SPVS        := $(patsubst %,$(SHADER_OUT_DIR)/%.spv,$(VK_SHADERS)) $(VK_SHADER_OUT)/vk_swiglu.spv $(VK_SHADER_OUT)/vk_argmax_raw.spv
VK_TARGET      := $(BUILD)/asm-llm-vk
VK_AFLAGS      := -f elf64 -DFAST_Q8=$(FAST_Q8) -DAVX1=$(AVX1) -DF16C=$(F16C) -DVULKAN=1 -I$(SHARED_DIR)/ -I$(P1_DIR)/ -I$(SHADER_OUT_DIR)/ -I$(VK_SHADER_OUT)/

$(SHADER_OUT_DIR):
	mkdir -p $(SHADER_OUT_DIR)

$(SHADER_OUT_DIR)/%.spv: $(SHADER_SRC_DIR)/%.spvasm | $(SHADER_OUT_DIR)
	$(SPIRV_AS) --target-env vulkan1.3 $< -o $@.tmp
	$(SPIRV_VAL) --target-env vulkan1.3 $@.tmp || { rm -f $@.tmp; exit 1; }
	mv $@.tmp $@

$(BUILD)/vulkan.o: $(P1_DIR)/vulkan.asm $(P1_DIR)/vulkan_constants.inc $(SHARED_DIR)/vk_constants.inc $(SHARED_DIR)/constants.inc $(VK_SPVS) $(FAST_Q8_STAMP) | $(BUILD)
	$(NASM) $(VK_AFLAGS) $< -o $@

$(BUILD)/main_vk.o: $(P1_DIR)/main.asm $(SHARED_DIR)/constants.inc $(SHARED_DIR)/isa.inc $(FAST_Q8_STAMP) | $(BUILD)
	$(NASM) $(VK_AFLAGS) $< -o $@

$(VK_TARGET): $(P1_SHARED_OBJS) $(VK_RT_OBJ) $(BUILD)/vulkan.o $(BUILD)/main_vk.o
	$(LD) $(VK_LDFLAGS) $(P1_SHARED_OBJS) $(VK_RT_OBJ) $(BUILD)/vulkan.o $(BUILD)/main_vk.o -lvulkan -o $@

.PHONY: inference-vk vk-check
inference-vk: $(VK_TARGET)

vk-check: $(VK_TARGET)
	ls -la $(VK_TARGET)
	file $(VK_TARGET)
	readelf -d $(VK_TARGET) | grep NEEDED || true
ifeq ($(AVX1),1)
ifeq ($(F16C),1)
	python3 scripts/check_isa.py --profile ivybridge $(VK_TARGET)
else
	python3 scripts/check_isa.py --profile avx1 $(VK_TARGET)
endif
endif

# --- Phase 7: LFM3-1.7B-Looped 256K Vulkan GPU Engine (Pure x86-64 NASM + shared vk_runtime & Polaris 10 shaders, zero libc) ---
P7_DIR           := 07-lfm3-vulkan
LFM3_BUILD       := $(BUILD)/lfm3
LFM3_SHADER_SRC  := $(P7_DIR)/shaders
LFM3_SHADER_OUT  := $(LFM3_BUILD)/shaders
LFM3_SHADERS     := lfm3_embed_q4 lfm3_rmsnorm lfm3_short_conv lfm3_qk_norm_rope_kvq8 lfm3_gqa_attn_q8 lfm3_gqa_attn_splitk lfm3_gqa_reduce lfm3_rmsnorm_batch lfm3_short_conv_batch lfm3_gqa_attn_batch_q8 lfm3_embed_q4_batch lfm3_qk_norm_rope_kvq8_batch
LFM3_SPVS        := $(patsubst %,$(LFM3_SHADER_OUT)/%.spv,$(LFM3_SHADERS)) $(VK_SHADER_OUT)/vk_q4_gemm_b1.spv $(VK_SHADER_OUT)/vk_q4_gemm_b8.spv $(VK_SHADER_OUT)/vk_argmax_raw.spv $(VK_SHADER_OUT)/vk_swiglu.spv
LFM3_TARGET      := $(BUILD)/asm-lfm3-vk
LFM3_AFLAGS      := -f elf64 -DAVX1=$(AVX1) -DF16C=$(F16C) -I$(SHARED_DIR)/ -I$(P7_DIR)/ -I$(LFM3_SHADER_OUT)/ -I$(VK_SHADER_OUT)/

$(LFM3_BUILD):
	mkdir -p $(LFM3_BUILD)

$(LFM3_SHADER_OUT):
	mkdir -p $(LFM3_SHADER_OUT)

$(LFM3_SHADER_OUT)/%.spv: $(LFM3_SHADER_SRC)/%.spvasm | $(LFM3_SHADER_OUT)
	$(SPIRV_AS) --target-env vulkan1.3 $< -o $@.tmp
	$(SPIRV_VAL) --target-env vulkan1.3 $@.tmp || { rm -f $@.tmp; exit 1; }
	mv $@.tmp $@

$(LFM3_BUILD)/lfm3_vulkan.o: $(P7_DIR)/lfm3_vulkan.asm $(P7_DIR)/lfm3_constants.inc $(SHARED_DIR)/vk_constants.inc $(SHARED_DIR)/constants.inc $(LFM3_SPVS) $(FAST_Q8_STAMP) | $(LFM3_BUILD)
	$(NASM) $(LFM3_AFLAGS) $< -o $@

$(LFM3_BUILD)/main.o: $(P7_DIR)/main.asm $(P7_DIR)/lfm3_constants.inc $(SHARED_DIR)/vk_constants.inc $(SHARED_DIR)/constants.inc $(SHARED_DIR)/isa.inc $(FAST_Q8_STAMP) | $(LFM3_BUILD)
	$(NASM) $(LFM3_AFLAGS) $< -o $@

$(LFM3_TARGET): $(BUILD)/syscalls.o $(BUILD)/math.o $(BUILD)/tokenizer.o $(VK_RT_OBJ) $(LFM3_BUILD)/lfm3_vulkan.o $(LFM3_BUILD)/main.o
	$(LD) $(VK_LDFLAGS) $(BUILD)/syscalls.o $(BUILD)/math.o $(BUILD)/tokenizer.o $(VK_RT_OBJ) $(LFM3_BUILD)/lfm3_vulkan.o $(LFM3_BUILD)/main.o -lvulkan -o $@

.PHONY: lfm3-vk lfm3-check
lfm3-vk: $(LFM3_TARGET)

lfm3-check: $(LFM3_TARGET)
	ls -la $(LFM3_TARGET)
	file $(LFM3_TARGET)
	readelf -d $(LFM3_TARGET) | grep NEEDED || true
ifeq ($(AVX1),1)
ifeq ($(F16C),1)
	python3 scripts/check_isa.py --profile ivybridge $(LFM3_TARGET)
else
	python3 scripts/check_isa.py --profile avx1 $(LFM3_TARGET)
endif
endif

# --- Phase 9: Gemma 4 E4B 32K Batched Vulkan GPU Engine (Pure x86-64 NASM + shared vk_runtime & Polaris 10 shaders, zero libc) ---
P9_DIR           := 09-gemma4-vulkan
G4_BUILD         := $(BUILD)/gemma4
G4_SHADER_SRC    := $(P9_DIR)/shaders
G4_SHADER_OUT    := $(G4_BUILD)/shaders
G4_SHADERS       := g4_ple_combine g4_geglu
G4_SPEC_SPVS     := $(G4_SHADER_OUT)/g4_qk_norm_rope_kv_hd256.spv $(G4_SHADER_OUT)/g4_qk_norm_rope_kv_hd512.spv $(G4_SHADER_OUT)/g4_gqa_attn_splitk_hd256.spv $(G4_SHADER_OUT)/g4_gqa_attn_splitk_hd512.spv $(G4_SHADER_OUT)/g4_gqa_reduce_hd256.spv $(G4_SHADER_OUT)/g4_gqa_reduce_hd512.spv $(G4_SHADER_OUT)/g4_ffn_geglu_b1.spv $(G4_SHADER_OUT)/g4_ple_gate_geglu_b1.spv
G4_SHARED_SPVS   := $(VK_SHADER_OUT)/vk_embed_q4.spv $(VK_SHADER_OUT)/vk_rmsnorm.spv $(VK_SHADER_OUT)/vk_q4_gemm_b1.spv $(VK_SHADER_OUT)/vk_q4_gemm_b4.spv $(VK_SHADER_OUT)/vk_q4_gemm_b8.spv $(VK_SHADER_OUT)/vk_lmhead_argmax_b1.spv $(VK_SHADER_OUT)/vk_lmhead_argmax_b4.spv $(VK_SHADER_OUT)/vk_lmhead_argmax_b8.spv $(VK_SHADER_OUT)/vk_argmax_pairs.spv
G4_SPVS          := $(patsubst %,$(G4_SHADER_OUT)/%.spv,$(G4_SHADERS)) $(G4_SPEC_SPVS) $(G4_SHARED_SPVS)
G4_TARGET        := $(BUILD)/asm-gemma4-vk
G4_AFLAGS        := -f elf64 -DAVX1=$(AVX1) -DF16C=$(F16C) -I$(SHARED_DIR)/ -I$(P9_DIR)/ -I$(G4_SHADER_OUT)/ -I$(VK_SHADER_OUT)/

$(G4_BUILD):
	mkdir -p $(G4_BUILD)

$(G4_SHADER_OUT):
	mkdir -p $(G4_SHADER_OUT)

$(G4_SHADER_OUT)/%.spv: $(G4_SHADER_SRC)/%.comp | $(G4_SHADER_OUT)
	$(GLSLC) --target-env=vulkan1.3 -O $< -o $@.tmp && $(SPIRV_OPT) -O $@.tmp -o $@.tmp
	$(SPIRV_VAL) --target-env vulkan1.3 $@.tmp || { rm -f $@.tmp; exit 1; }
	mv $@.tmp $@

$(G4_SHADER_OUT)/g4_qk_norm_rope_kv_hd%.spv: $(G4_SHADER_SRC)/g4_qk_norm_rope_kv.comp | $(G4_SHADER_OUT)
	$(GLSLC) --target-env=vulkan1.3 -O -DHEAD_DIM=$* $< -o $@.tmp && $(SPIRV_OPT) -O $@.tmp -o $@.tmp
	$(SPIRV_VAL) --target-env vulkan1.3 $@.tmp || { rm -f $@.tmp; exit 1; }
	mv $@.tmp $@

$(G4_SHADER_OUT)/g4_gqa_attn_splitk_hd%.spv: $(G4_SHADER_SRC)/g4_gqa_attn_splitk.comp | $(G4_SHADER_OUT)
	$(GLSLC) --target-env=vulkan1.3 -O -DHEAD_DIM=$* $< -o $@.tmp && $(SPIRV_OPT) -O $@.tmp -o $@.tmp
	$(SPIRV_VAL) --target-env vulkan1.3 $@.tmp || { rm -f $@.tmp; exit 1; }
	mv $@.tmp $@

$(G4_SHADER_OUT)/g4_gqa_reduce_hd%.spv: $(G4_SHADER_SRC)/g4_gqa_reduce.comp | $(G4_SHADER_OUT)
	$(GLSLC) --target-env=vulkan1.3 -O -DHEAD_DIM=$* $< -o $@.tmp && $(SPIRV_OPT) -O $@.tmp -o $@.tmp
	$(SPIRV_VAL) --target-env vulkan1.3 $@.tmp || { rm -f $@.tmp; exit 1; }
	mv $@.tmp $@

$(G4_SHADER_OUT)/g4_ffn_geglu_b%.spv: $(G4_SHADER_SRC)/g4_ffn_geglu.comp | $(G4_SHADER_OUT)
	$(GLSLC) --target-env=vulkan1.3 -O -DBATCH=$* $< -o $@.tmp && $(SPIRV_OPT) -O $@.tmp -o $@.tmp
	$(SPIRV_VAL) --target-env vulkan1.3 $@.tmp || { rm -f $@.tmp; exit 1; }
	mv $@.tmp $@

$(G4_SHADER_OUT)/g4_ple_gate_geglu_b%.spv: $(G4_SHADER_SRC)/g4_ple_gate_geglu.comp | $(G4_SHADER_OUT)
	$(GLSLC) --target-env=vulkan1.3 -O -DBATCH=$* $< -o $@.tmp && $(SPIRV_OPT) -O $@.tmp -o $@.tmp
	$(SPIRV_VAL) --target-env vulkan1.3 $@.tmp || { rm -f $@.tmp; exit 1; }
	mv $@.tmp $@

$(G4_BUILD)/g4_vulkan.o: $(P9_DIR)/g4_vulkan.asm $(P9_DIR)/g4_constants.inc $(SHARED_DIR)/vk_constants.inc $(SHARED_DIR)/constants.inc $(G4_SPVS) | $(G4_BUILD)
	$(NASM) $(G4_AFLAGS) $< -o $@

$(G4_BUILD)/main.o: $(P9_DIR)/main.asm $(P9_DIR)/g4_constants.inc $(SHARED_DIR)/vk_constants.inc $(SHARED_DIR)/constants.inc | $(G4_BUILD)
	$(NASM) $(G4_AFLAGS) $< -o $@

$(G4_TARGET): $(BUILD)/syscalls.o $(BUILD)/math.o $(BUILD)/tokenizer.o $(VK_RT_OBJ) $(G4_BUILD)/g4_vulkan.o $(G4_BUILD)/main.o
	$(LD) $(VK_LDFLAGS) $(BUILD)/syscalls.o $(BUILD)/math.o $(BUILD)/tokenizer.o $(VK_RT_OBJ) $(G4_BUILD)/g4_vulkan.o $(G4_BUILD)/main.o -lvulkan -o $@

.PHONY: gemma4-vk gemma4-check vk-all vk-check-all
gemma4-vk: $(G4_TARGET)

gemma4-check: $(G4_TARGET)
	ls -la $(G4_TARGET)
	file $(G4_TARGET)
	readelf -d $(G4_TARGET) | grep NEEDED || true
ifeq ($(AVX1),1)
ifeq ($(F16C),1)
	python3 scripts/check_isa.py --profile ivybridge $(G4_TARGET)
else
	python3 scripts/check_isa.py --profile avx1 $(G4_TARGET)
endif
endif

# --- Phase 10: Inkling-2-Mini 32K Hybrid MoE Vulkan GPU Engine (Pure x86-64 NASM, AVX1, zero libc) ---
P10_DIR           := 10-inkling2-vulkan
IK2_BUILD         := $(BUILD)/inkling2
IK2_SHADER_SRC    := $(P10_DIR)/shaders
IK2_SHADER_OUT    := $(IK2_BUILD)/shaders
IK2_SHADERS       := ik2_attn_res_mix ik2_f32_gemv ik2_loop_ctrl ik2_moe_q2_0 ik2_moe_router ik2_qkv_clip_kv ik2_rel_gqa_attn ik2_shortconv
IK2_SHARED_SPVS   := $(VK_SHADER_OUT)/vk_rmsnorm.spv $(VK_SHADER_OUT)/vk_swiglu.spv $(VK_SHADER_OUT)/vk_q4_gemm_b1.spv $(VK_SHADER_OUT)/vk_q4_gemm_b4.spv $(VK_SHADER_OUT)/vk_q4_gemm_b8.spv $(VK_SHADER_OUT)/vk_lmhead_argmax_b1.spv $(VK_SHADER_OUT)/vk_lmhead_argmax_b4.spv $(VK_SHADER_OUT)/vk_lmhead_argmax_b8.spv $(VK_SHADER_OUT)/vk_argmax_pairs.spv
IK2_SPVS          := $(patsubst %,$(IK2_SHADER_OUT)/%.spv,$(IK2_SHADERS)) $(IK2_SHARED_SPVS)
IK2_TARGET        := $(BUILD)/asm-inkling2-vk
IK2_AFLAGS        := -f elf64 -DAVX1=1 -DF16C=0 -I$(SHARED_DIR)/ -I$(P10_DIR)/ -I$(IK2_SHADER_OUT)/ -I$(VK_SHADER_OUT)/

$(IK2_BUILD):
	mkdir -p $(IK2_BUILD)

$(IK2_SHADER_OUT):
	mkdir -p $(IK2_SHADER_OUT)

$(IK2_SHADER_OUT)/%.spv: $(IK2_SHADER_SRC)/%.comp | $(IK2_SHADER_OUT)
	$(GLSLC) --target-env=vulkan1.3 -O $< -o $@.tmp && $(SPIRV_OPT) -O $@.tmp -o $@.tmp
	$(SPIRV_VAL) --target-env vulkan1.3 $@.tmp || { rm -f $@.tmp; exit 1; }
	mv $@.tmp $@

$(IK2_BUILD)/math.o: $(SHARED_DIR)/math.asm $(SHARED_DIR)/constants.inc $(SHARED_DIR)/isa.inc | $(IK2_BUILD)
	$(NASM) $(IK2_AFLAGS) $< -o $@

$(IK2_BUILD)/ik2_cpu_q2_0.o: $(P10_DIR)/ik2_cpu_q2_0.asm $(P10_DIR)/ik2_constants.inc $(SHARED_DIR)/constants.inc $(SHARED_DIR)/isa.inc | $(IK2_BUILD)
	$(NASM) $(IK2_AFLAGS) $< -o $@

$(IK2_BUILD)/ik2_vulkan.o: $(P10_DIR)/ik2_vulkan.asm $(P10_DIR)/ik2_constants.inc $(SHARED_DIR)/vk_constants.inc $(SHARED_DIR)/constants.inc $(IK2_SPVS) | $(IK2_BUILD)
	$(NASM) $(IK2_AFLAGS) $< -o $@

$(IK2_BUILD)/main.o: $(P10_DIR)/main.asm $(P10_DIR)/ik2_constants.inc $(SHARED_DIR)/vk_constants.inc $(SHARED_DIR)/constants.inc | $(IK2_BUILD)
	$(NASM) $(IK2_AFLAGS) $< -o $@

$(IK2_TARGET): $(BUILD)/syscalls.o $(IK2_BUILD)/math.o $(BUILD)/tokenizer.o $(VK_RT_OBJ) $(IK2_BUILD)/ik2_cpu_q2_0.o $(IK2_BUILD)/ik2_vulkan.o $(IK2_BUILD)/main.o
	$(LD) $(VK_LDFLAGS) $(BUILD)/syscalls.o $(IK2_BUILD)/math.o $(BUILD)/tokenizer.o $(VK_RT_OBJ) $(IK2_BUILD)/ik2_cpu_q2_0.o $(IK2_BUILD)/ik2_vulkan.o $(IK2_BUILD)/main.o -lvulkan -o $@

.PHONY: inkling2-vk inkling2-vk-check
inkling2-vk: $(IK2_TARGET)

inkling2-vk-check: $(IK2_TARGET)
	ls -la $(IK2_TARGET)
	file $(IK2_TARGET)
	readelf -d $(IK2_TARGET) | grep NEEDED
	@test "$$(readelf -d $(IK2_TARGET) | grep -c '(NEEDED)')" -eq 1 && readelf -d $(IK2_TARGET) | grep -q '\[libvulkan\.so\.1\]' || { echo "ERROR: expected ONLY NEEDED: libvulkan.so.1" >&2; exit 1; }
	python3 scripts/check_isa.py --profile avx1 $(IK2_TARGET)

vk-all: inference-vk lfm3-vk gemma4-vk inkling2-vk

vk-check-all: vk-check lfm3-check gemma4-check inkling2-vk-check
