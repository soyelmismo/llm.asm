.DELETE_ON_ERROR:

# ============================================================================
# llm-asm — Unified Pure x86-64 NASM (AVX1, zero libc) + Vulkan 1.3 Makefile
#
# Architecture:
#   engine/core/  — syscalls, math, tokenizer, cli_common, constants, isa
#   engine/cpu/   — thread_pool, bf16_embed, moe_offload, q4_0_avx1, q2_0_avx1
#   engine/vk/    — vk_runtime, vk_dispatch, strata_cache, shared Polaris shaders
#   graphs/       — minicpm5, inkling2, gemma4, lfm3, qwen3
# ============================================================================

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
  LLVM_BIN := $(firstword \
    $(wildcard /opt/homebrew/opt/llvm/bin) \
    $(wildcard /usr/local/opt/llvm/bin) \
    $(patsubst %/,%,$(dir $(shell command -v ld.lld 2>/dev/null))) \
  )
  LD := $(if $(shell command -v mold 2>/dev/null),mold,$(if $(LLVM_BIN),$(LLVM_BIN)/ld.lld,ld.lld))
else
  LD := ld
endif

NASM       := nasm
GLSLC      := glslc
SPIRV_AS   := spirv-as
SPIRV_OPT  := spirv-opt
SPIRV_VAL  := spirv-val

BUILD      := build
VK_LDFLAGS := --dynamic-linker /lib64/ld-linux-x86-64.so.2 --gc-sections -s -z noexecstack

# --- Shared Engine (`engine/`) ---
ENG_DIR        := engine
ENG_BUILD      := $(BUILD)/engine
ENG_CORE_BUILD := $(ENG_BUILD)/core
ENG_CPU_BUILD  := $(ENG_BUILD)/cpu
ENG_VK_BUILD   := $(ENG_BUILD)/vk
ENG_SHADER_SRC := $(ENG_DIR)/vk/shaders
ENG_SHADER_OUT := $(ENG_VK_BUILD)/shaders
ENG_AFLAGS     := -f elf64 -DAVX1=1 -DF16C=0 -I$(ENG_DIR)/core/ -I$(ENG_DIR)/cpu/ -I$(ENG_DIR)/vk/

ENG_SHARED_SPVS := \
	$(ENG_SHADER_OUT)/vk_rmsnorm.spv \
	$(ENG_SHADER_OUT)/vk_swiglu.spv \
	$(ENG_SHADER_OUT)/vk_swiglu_packed.spv \
	$(ENG_SHADER_OUT)/vk_vec_add.spv \
	$(ENG_SHADER_OUT)/vk_embed_q4.spv \
	$(ENG_SHADER_OUT)/vk_q4_gemm_b1.spv \
	$(ENG_SHADER_OUT)/vk_q4_gemm_b4.spv \
	$(ENG_SHADER_OUT)/vk_q4_gemm_b8.spv \
	$(ENG_SHADER_OUT)/vk_lmhead_argmax_b1.spv \
	$(ENG_SHADER_OUT)/vk_lmhead_argmax_b4.spv \
	$(ENG_SHADER_OUT)/vk_lmhead_argmax_b8.spv \
	$(ENG_SHADER_OUT)/vk_argmax_pairs.spv \
	$(ENG_SHADER_OUT)/vk_argmax_raw.spv

ENG_BASE_OBJS := \
	$(ENG_CORE_BUILD)/syscalls.o \
	$(ENG_CORE_BUILD)/math.o \
	$(ENG_CORE_BUILD)/tokenizer.o

ENG_CORE_OBJS := \
	$(ENG_BASE_OBJS) \
	$(ENG_CORE_BUILD)/cli_common.o

ENG_CPU_COMMON_OBJS := \
	$(ENG_CPU_BUILD)/thread_pool.o \
	$(ENG_CPU_BUILD)/bf16_embed.o \
	$(ENG_CPU_BUILD)/moe_offload.o

ENG_VK_OBJS := \
	$(ENG_VK_BUILD)/vk_runtime.o \
	$(ENG_VK_BUILD)/vk_dispatch.o \
	$(ENG_VK_BUILD)/strata_cache.o

# --- Graph Targets ---
G_MC5_TARGET   := $(BUILD)/asm-minicpm5
G_IK2_TARGET   := $(BUILD)/asm-inkling2
G_G4_TARGET    := $(BUILD)/asm-gemma4
G_LFM3_TARGET  := $(BUILD)/asm-lfm3
G_QWEN3_TARGET := $(BUILD)/asm-qwen3

ALL_TARGETS := $(G_MC5_TARGET) $(G_IK2_TARGET) $(G_G4_TARGET) $(G_LFM3_TARGET) $(G_QWEN3_TARGET)

.PHONY: all minicpm5 inkling2 gemma4 lfm3 qwen3 \
        check-all minicpm5-check inkling2-check gemma4-check lfm3-check qwen3-check spirv-check \
        clean

all: minicpm5 inkling2 gemma4 lfm3 qwen3

minicpm5: $(G_MC5_TARGET)
inkling2: $(G_IK2_TARGET)
gemma4:   $(G_G4_TARGET)
lfm3:     $(G_LFM3_TARGET)
qwen3:    $(G_QWEN3_TARGET)

# --- Engine Build Rules ---
$(ENG_CORE_BUILD) $(ENG_CPU_BUILD) $(ENG_VK_BUILD) $(ENG_SHADER_OUT):
	mkdir -p $@

$(ENG_SHADER_OUT)/%.spv: $(ENG_SHADER_SRC)/%.comp | $(ENG_SHADER_OUT)
	$(GLSLC) --target-env=vulkan1.3 -O $< -o $@.tmp && $(SPIRV_OPT) -O $@.tmp -o $@.tmp
	$(SPIRV_VAL) --target-env vulkan1.3 $@.tmp || { rm -f $@.tmp; exit 1; }
	mv $@.tmp $@

$(ENG_SHADER_OUT)/vk_swiglu_packed.spv: $(ENG_SHADER_SRC)/vk_swiglu.comp | $(ENG_SHADER_OUT)
	$(GLSLC) --target-env=vulkan1.3 -O -DSWIGLU_PACKED_GU=1 $< -o $@.tmp && $(SPIRV_OPT) -O $@.tmp -o $@.tmp
	$(SPIRV_VAL) --target-env vulkan1.3 $@.tmp || { rm -f $@.tmp; exit 1; }
	mv $@.tmp $@

$(ENG_SHADER_OUT)/vk_q4_gemm_b%.spv: $(ENG_SHADER_SRC)/vk_q4_gemm.comp | $(ENG_SHADER_OUT)
	$(GLSLC) --target-env=vulkan1.3 -O -DBATCH=$* $< -o $@.tmp && $(SPIRV_OPT) -O $@.tmp -o $@.tmp
	$(SPIRV_VAL) --target-env vulkan1.3 $@.tmp || { rm -f $@.tmp; exit 1; }
	mv $@.tmp $@

$(ENG_SHADER_OUT)/vk_lmhead_argmax_b%.spv: $(ENG_SHADER_SRC)/vk_lmhead_argmax.comp | $(ENG_SHADER_OUT)
	$(GLSLC) --target-env=vulkan1.3 -O -DBATCH=$* $< -o $@.tmp && $(SPIRV_OPT) -O $@.tmp -o $@.tmp
	$(SPIRV_VAL) --target-env vulkan1.3 $@.tmp || { rm -f $@.tmp; exit 1; }
	mv $@.tmp $@

$(ENG_SHADER_OUT)/vk_argmax_pairs.spv: $(ENG_SHADER_SRC)/vk_argmax.comp | $(ENG_SHADER_OUT)
	$(GLSLC) --target-env=vulkan1.3 -O -DARGMAX_PAIRS=1 $< -o $@.tmp && $(SPIRV_OPT) -O $@.tmp -o $@.tmp
	$(SPIRV_VAL) --target-env vulkan1.3 $@.tmp || { rm -f $@.tmp; exit 1; }
	mv $@.tmp $@

$(ENG_SHADER_OUT)/vk_argmax_raw.spv: $(ENG_SHADER_SRC)/vk_argmax.comp | $(ENG_SHADER_OUT)
	$(GLSLC) --target-env=vulkan1.3 -O -DARGMAX_PAIRS=0 $< -o $@.tmp && $(SPIRV_OPT) -O $@.tmp -o $@.tmp
	$(SPIRV_VAL) --target-env vulkan1.3 $@.tmp || { rm -f $@.tmp; exit 1; }
	mv $@.tmp $@

$(ENG_CORE_BUILD)/%.o: $(ENG_DIR)/core/%.asm $(ENG_DIR)/core/constants.inc $(ENG_DIR)/core/isa.inc $(ENG_DIR)/core/cli_common.inc | $(ENG_CORE_BUILD)
	$(NASM) $(ENG_AFLAGS) $< -o $@

$(ENG_CPU_BUILD)/%.o: $(ENG_DIR)/cpu/%.asm $(ENG_DIR)/core/constants.inc $(ENG_DIR)/cpu/cpu_common.inc | $(ENG_CPU_BUILD)
	$(NASM) $(ENG_AFLAGS) $< -o $@

$(ENG_VK_BUILD)/%.o: $(ENG_DIR)/vk/%.asm $(ENG_DIR)/vk/vk_constants.inc $(ENG_DIR)/vk/vk_dispatch.inc $(ENG_DIR)/vk/strata_cache.inc | $(ENG_VK_BUILD)
	$(NASM) $(ENG_AFLAGS) $< -o $@

# ============================================================================
# 1. MiniCPM5-15B-A2.5B (`build/asm-minicpm5`)
# ============================================================================
G_MC5_DIR        := graphs/minicpm5
G_MC5_BUILD      := $(BUILD)/graphs/minicpm5
G_MC5_SHADER_OUT := $(G_MC5_BUILD)/shaders
G_MC5_SHADERS    := mc5_gqa_attn mc5_moe_q2_0 mc5_moe_router mc5_rope_kv
G_MC5_SPVS       := $(patsubst %,$(G_MC5_SHADER_OUT)/%.spv,$(G_MC5_SHADERS)) $(ENG_SHARED_SPVS)
G_MC5_AFLAGS     := $(ENG_AFLAGS) -I$(G_MC5_DIR)/ -I$(G_MC5_SHADER_OUT)/ -I$(ENG_SHADER_OUT)/

$(G_MC5_BUILD) $(G_MC5_SHADER_OUT):
	mkdir -p $@

$(G_MC5_SHADER_OUT)/%.spv: $(G_MC5_DIR)/shaders/%.comp | $(G_MC5_SHADER_OUT)
	$(GLSLC) --target-env=vulkan1.3 -O $< -o $@.tmp && $(SPIRV_OPT) -O $@.tmp -o $@.tmp
	$(SPIRV_VAL) --target-env vulkan1.3 $@.tmp || { rm -f $@.tmp; exit 1; }
	mv $@.tmp $@

$(G_MC5_BUILD)/mc5_graph.o: $(G_MC5_DIR)/mc5_graph.asm $(G_MC5_DIR)/mc5_constants.inc $(ENG_DIR)/vk/vk_constants.inc $(ENG_DIR)/vk/vk_dispatch.inc $(ENG_DIR)/vk/strata_cache.inc $(ENG_DIR)/cpu/cpu_common.inc $(G_MC5_SPVS) | $(G_MC5_BUILD)
	$(NASM) $(G_MC5_AFLAGS) $< -o $@

$(G_MC5_BUILD)/main.o: $(G_MC5_DIR)/main.asm $(G_MC5_DIR)/mc5_constants.inc $(ENG_DIR)/core/cli_common.inc $(ENG_DIR)/core/constants.inc $(ENG_DIR)/vk/vk_constants.inc | $(G_MC5_BUILD)
	$(NASM) $(G_MC5_AFLAGS) $< -o $@

$(G_MC5_TARGET): $(ENG_CORE_OBJS) $(ENG_CPU_COMMON_OBJS) $(ENG_CPU_BUILD)/q4_0_avx1.o $(ENG_VK_OBJS) $(G_MC5_BUILD)/mc5_graph.o $(G_MC5_BUILD)/main.o
	$(LD) $(VK_LDFLAGS) $^ -lvulkan -o $@

# ============================================================================
# 2. Inkling-2-Mini (`build/asm-inkling2`)
# ============================================================================
G_IK2_DIR        := graphs/inkling2
G_IK2_BUILD      := $(BUILD)/graphs/inkling2
G_IK2_SHADER_OUT := $(G_IK2_BUILD)/shaders
G_IK2_SHADERS    := ik2_attn_res_mix ik2_f32_gemv ik2_loop_ctrl ik2_moe_q2_0 ik2_moe_router ik2_qkv_clip_kv ik2_rel_gqa_attn ik2_shortconv
G_IK2_SPVS       := $(patsubst %,$(G_IK2_SHADER_OUT)/%.spv,$(G_IK2_SHADERS)) $(ENG_SHARED_SPVS)
G_IK2_AFLAGS     := $(ENG_AFLAGS) -I$(G_IK2_DIR)/ -I$(G_IK2_SHADER_OUT)/ -I$(ENG_SHADER_OUT)/

$(G_IK2_BUILD) $(G_IK2_SHADER_OUT):
	mkdir -p $@

$(G_IK2_SHADER_OUT)/%.spv: $(G_IK2_DIR)/shaders/%.comp | $(G_IK2_SHADER_OUT)
	$(GLSLC) --target-env=vulkan1.3 -O $< -o $@.tmp && $(SPIRV_OPT) -O $@.tmp -o $@.tmp
	$(SPIRV_VAL) --target-env vulkan1.3 $@.tmp || { rm -f $@.tmp; exit 1; }
	mv $@.tmp $@

$(G_IK2_BUILD)/ik2_graph.o: $(G_IK2_DIR)/ik2_graph.asm $(G_IK2_DIR)/ik2_constants.inc $(ENG_DIR)/vk/vk_constants.inc $(ENG_DIR)/vk/vk_dispatch.inc $(ENG_DIR)/vk/strata_cache.inc $(ENG_DIR)/cpu/cpu_common.inc $(G_IK2_SPVS) | $(G_IK2_BUILD)
	$(NASM) $(G_IK2_AFLAGS) $< -o $@

$(G_IK2_BUILD)/main.o: $(G_IK2_DIR)/main.asm $(G_IK2_DIR)/ik2_constants.inc $(ENG_DIR)/core/cli_common.inc $(ENG_DIR)/core/constants.inc $(ENG_DIR)/vk/vk_constants.inc | $(G_IK2_BUILD)
	$(NASM) $(G_IK2_AFLAGS) $< -o $@

$(G_IK2_TARGET): $(ENG_CORE_OBJS) $(ENG_CPU_COMMON_OBJS) $(ENG_CPU_BUILD)/q2_0_avx1.o $(ENG_VK_OBJS) $(G_IK2_BUILD)/ik2_graph.o $(G_IK2_BUILD)/main.o
	$(LD) $(VK_LDFLAGS) $^ -lvulkan -o $@

# ============================================================================
# 3. Gemma 4 E4B (`build/asm-gemma4`)
# ============================================================================
G_G4_DIR        := graphs/gemma4
G_G4_BUILD      := $(BUILD)/graphs/gemma4
G_G4_SHADER_OUT := $(G_G4_BUILD)/shaders
G_G4_SHADERS    := g4_ple_combine g4_geglu
G_G4_SPEC_SPVS  := \
	$(G_G4_SHADER_OUT)/g4_qk_norm_rope_kv_hd256.spv \
	$(G_G4_SHADER_OUT)/g4_qk_norm_rope_kv_hd512.spv \
	$(G_G4_SHADER_OUT)/g4_gqa_attn_splitk_hd256.spv \
	$(G_G4_SHADER_OUT)/g4_gqa_attn_splitk_hd512.spv \
	$(G_G4_SHADER_OUT)/g4_gqa_reduce_hd256.spv \
	$(G_G4_SHADER_OUT)/g4_gqa_reduce_hd512.spv \
	$(G_G4_SHADER_OUT)/g4_ffn_geglu_b1.spv \
	$(G_G4_SHADER_OUT)/g4_ple_gate_geglu_b1.spv
G_G4_SPVS       := $(patsubst %,$(G_G4_SHADER_OUT)/%.spv,$(G_G4_SHADERS)) $(G_G4_SPEC_SPVS) $(ENG_SHARED_SPVS)
G_G4_AFLAGS     := $(ENG_AFLAGS) -I$(G_G4_DIR)/ -I$(G_G4_SHADER_OUT)/ -I$(ENG_SHADER_OUT)/

$(G_G4_BUILD) $(G_G4_SHADER_OUT):
	mkdir -p $@

$(G_G4_SHADER_OUT)/%.spv: $(G_G4_DIR)/shaders/%.comp | $(G_G4_SHADER_OUT)
	$(GLSLC) --target-env=vulkan1.3 -O $< -o $@.tmp && $(SPIRV_OPT) -O $@.tmp -o $@.tmp
	$(SPIRV_VAL) --target-env vulkan1.3 $@.tmp || { rm -f $@.tmp; exit 1; }
	mv $@.tmp $@

$(G_G4_SHADER_OUT)/g4_qk_norm_rope_kv_hd%.spv: $(G_G4_DIR)/shaders/g4_qk_norm_rope_kv.comp | $(G_G4_SHADER_OUT)
	$(GLSLC) --target-env=vulkan1.3 -O -DHEAD_DIM=$* $< -o $@.tmp && $(SPIRV_OPT) -O $@.tmp -o $@.tmp
	$(SPIRV_VAL) --target-env vulkan1.3 $@.tmp || { rm -f $@.tmp; exit 1; }
	mv $@.tmp $@

$(G_G4_SHADER_OUT)/g4_gqa_attn_splitk_hd%.spv: $(G_G4_DIR)/shaders/g4_gqa_attn_splitk.comp | $(G_G4_SHADER_OUT)
	$(GLSLC) --target-env=vulkan1.3 -O -DHEAD_DIM=$* $< -o $@.tmp && $(SPIRV_OPT) -O $@.tmp -o $@.tmp
	$(SPIRV_VAL) --target-env vulkan1.3 $@.tmp || { rm -f $@.tmp; exit 1; }
	mv $@.tmp $@

$(G_G4_SHADER_OUT)/g4_gqa_reduce_hd%.spv: $(G_G4_DIR)/shaders/g4_gqa_reduce.comp | $(G_G4_SHADER_OUT)
	$(GLSLC) --target-env=vulkan1.3 -O -DHEAD_DIM=$* $< -o $@.tmp && $(SPIRV_OPT) -O $@.tmp -o $@.tmp
	$(SPIRV_VAL) --target-env vulkan1.3 $@.tmp || { rm -f $@.tmp; exit 1; }
	mv $@.tmp $@

$(G_G4_SHADER_OUT)/g4_ffn_geglu_b%.spv: $(G_G4_DIR)/shaders/g4_ffn_geglu.comp | $(G_G4_SHADER_OUT)
	$(GLSLC) --target-env=vulkan1.3 -O -DBATCH=$* $< -o $@.tmp && $(SPIRV_OPT) -O $@.tmp -o $@.tmp
	$(SPIRV_VAL) --target-env vulkan1.3 $@.tmp || { rm -f $@.tmp; exit 1; }
	mv $@.tmp $@

$(G_G4_SHADER_OUT)/g4_ple_gate_geglu_b%.spv: $(G_G4_DIR)/shaders/g4_ple_gate_geglu.comp | $(G_G4_SHADER_OUT)
	$(GLSLC) --target-env=vulkan1.3 -O -DBATCH=$* $< -o $@.tmp && $(SPIRV_OPT) -O $@.tmp -o $@.tmp
	$(SPIRV_VAL) --target-env vulkan1.3 $@.tmp || { rm -f $@.tmp; exit 1; }
	mv $@.tmp $@

$(G_G4_BUILD)/g4_graph.o: $(G_G4_DIR)/g4_graph.asm $(G_G4_DIR)/g4_constants.inc $(ENG_DIR)/vk/vk_constants.inc $(ENG_DIR)/core/constants.inc $(G_G4_SPVS) | $(G_G4_BUILD)
	$(NASM) $(G_G4_AFLAGS) $< -o $@

$(G_G4_BUILD)/main.o: $(G_G4_DIR)/main.asm $(G_G4_DIR)/g4_constants.inc $(ENG_DIR)/vk/vk_constants.inc $(ENG_DIR)/core/constants.inc | $(G_G4_BUILD)
	$(NASM) $(G_G4_AFLAGS) $< -o $@

$(G_G4_TARGET): $(ENG_BASE_OBJS) $(ENG_VK_BUILD)/vk_runtime.o $(G_G4_BUILD)/g4_graph.o $(G_G4_BUILD)/main.o
	$(LD) $(VK_LDFLAGS) $^ -lvulkan -o $@

# ============================================================================
# 4. LFM3-1.7B-Looped (`build/asm-lfm3`)
# ============================================================================
G_LFM3_DIR        := graphs/lfm3
G_LFM3_BUILD      := $(BUILD)/graphs/lfm3
G_LFM3_SHADER_OUT := $(G_LFM3_BUILD)/shaders
G_LFM3_SHADERS    := lfm3_embed_q4 lfm3_rmsnorm lfm3_short_conv lfm3_qk_norm_rope_kvq8 lfm3_gqa_attn_q8 lfm3_gqa_attn_splitk lfm3_gqa_reduce lfm3_rmsnorm_batch lfm3_short_conv_batch lfm3_gqa_attn_batch_q8 lfm3_embed_q4_batch lfm3_qk_norm_rope_kvq8_batch
G_LFM3_SPVS       := $(patsubst %,$(G_LFM3_SHADER_OUT)/%.spv,$(G_LFM3_SHADERS)) $(ENG_SHARED_SPVS)
G_LFM3_AFLAGS     := $(ENG_AFLAGS) -I$(G_LFM3_DIR)/ -I$(G_LFM3_SHADER_OUT)/ -I$(ENG_SHADER_OUT)/

$(G_LFM3_BUILD) $(G_LFM3_SHADER_OUT):
	mkdir -p $@

$(G_LFM3_SHADER_OUT)/%.spv: $(G_LFM3_DIR)/shaders/%.spvasm | $(G_LFM3_SHADER_OUT)
	$(SPIRV_AS) --target-env vulkan1.3 $< -o $@.tmp
	$(SPIRV_VAL) --target-env vulkan1.3 $@.tmp || { rm -f $@.tmp; exit 1; }
	mv $@.tmp $@

$(G_LFM3_BUILD)/lfm3_graph.o: $(G_LFM3_DIR)/lfm3_graph.asm $(G_LFM3_DIR)/lfm3_constants.inc $(ENG_DIR)/vk/vk_constants.inc $(ENG_DIR)/core/constants.inc $(G_LFM3_SPVS) | $(G_LFM3_BUILD)
	$(NASM) $(G_LFM3_AFLAGS) $< -o $@

$(G_LFM3_BUILD)/main.o: $(G_LFM3_DIR)/main.asm $(G_LFM3_DIR)/lfm3_constants.inc $(ENG_DIR)/vk/vk_constants.inc $(ENG_DIR)/core/constants.inc $(ENG_DIR)/core/isa.inc | $(G_LFM3_BUILD)
	$(NASM) $(G_LFM3_AFLAGS) $< -o $@

$(G_LFM3_TARGET): $(ENG_BASE_OBJS) $(ENG_VK_BUILD)/vk_runtime.o $(G_LFM3_BUILD)/lfm3_graph.o $(G_LFM3_BUILD)/main.o
	$(LD) $(VK_LDFLAGS) $^ -lvulkan -o $@

# ============================================================================
# 5. Qwen3-0.6B Q8_0 (`build/asm-qwen3`)
# ============================================================================
G_QWEN3_DIR        := graphs/qwen3
G_QWEN3_BUILD      := $(BUILD)/graphs/qwen3
G_QWEN3_SHADER_OUT := $(G_QWEN3_BUILD)/shaders
G_QWEN3_SHADERS    := dequant_embed rmsnorm q8_gemv qk_norm_rope_kv gqa_attn
G_QWEN3_SPVS       := $(patsubst %,$(G_QWEN3_SHADER_OUT)/%.spv,$(G_QWEN3_SHADERS)) $(ENG_SHARED_SPVS)
G_QWEN3_AFLAGS     := $(ENG_AFLAGS) -I$(G_QWEN3_DIR)/ -I$(G_QWEN3_SHADER_OUT)/ -I$(ENG_SHADER_OUT)/

$(G_QWEN3_BUILD) $(G_QWEN3_SHADER_OUT):
	mkdir -p $@

$(G_QWEN3_SHADER_OUT)/%.spv: $(G_QWEN3_DIR)/shaders/%.spvasm | $(G_QWEN3_SHADER_OUT)
	$(SPIRV_AS) --target-env vulkan1.3 $< -o $@.tmp
	$(SPIRV_VAL) --target-env vulkan1.3 $@.tmp || { rm -f $@.tmp; exit 1; }
	mv $@.tmp $@

$(G_QWEN3_BUILD)/qwen3_loader.o: $(G_QWEN3_DIR)/qwen3_loader.asm $(ENG_DIR)/core/constants.inc | $(G_QWEN3_BUILD)
	$(NASM) $(G_QWEN3_AFLAGS) $< -o $@

$(G_QWEN3_BUILD)/qwen3_graph.o: $(G_QWEN3_DIR)/qwen3_graph.asm $(G_QWEN3_DIR)/qwen3_constants.inc $(ENG_DIR)/vk/vk_constants.inc $(ENG_DIR)/core/constants.inc $(G_QWEN3_SPVS) | $(G_QWEN3_BUILD)
	$(NASM) $(G_QWEN3_AFLAGS) $< -o $@

$(G_QWEN3_BUILD)/main.o: $(G_QWEN3_DIR)/main.asm $(ENG_DIR)/core/constants.inc $(ENG_DIR)/core/isa.inc | $(G_QWEN3_BUILD)
	$(NASM) $(G_QWEN3_AFLAGS) $< -o $@

$(G_QWEN3_TARGET): $(ENG_BASE_OBJS) $(ENG_VK_BUILD)/vk_runtime.o $(G_QWEN3_BUILD)/qwen3_loader.o $(G_QWEN3_BUILD)/qwen3_graph.o $(G_QWEN3_BUILD)/main.o
	$(LD) $(VK_LDFLAGS) $^ -lvulkan -o $@

# ============================================================================
# Verification Gates: SPIR-V 1.3 + AVX1 ISA (0 non-AVX1) + ONLY libvulkan.so.1
# ============================================================================
define CHECK_BIN
	@echo "=== Checking $(1) ==="
	ls -la $(1)
	file $(1)
	readelf -d $(1) | grep NEEDED
	@test "$$(readelf -d $(1) | grep -c '(NEEDED)')" -eq 1 && readelf -d $(1) | grep -q '\[libvulkan\.so\.1\]' || { echo "ERROR: $(1) must have ONLY NEEDED: libvulkan.so.1" >&2; exit 1; }
	python3 scripts/check_isa.py --profile avx1 $(1)
endef

spirv-check: all
	@echo "=== Validating all SPIR-V 1.3 shaders ==="
	@count=0; for spv in $$(find $(BUILD) -name '*.spv' | sort); do \
		$(SPIRV_VAL) --target-env vulkan1.3 "$$spv" || exit 1; \
		count=$$((count + 1)); \
	done; echo "spirv-val OK: $$count shaders passed (vulkan1.3)"

minicpm5-check: $(G_MC5_TARGET)
	$(call CHECK_BIN,$(G_MC5_TARGET))

inkling2-check: $(G_IK2_TARGET)
	$(call CHECK_BIN,$(G_IK2_TARGET))

gemma4-check: $(G_G4_TARGET)
	$(call CHECK_BIN,$(G_G4_TARGET))

lfm3-check: $(G_LFM3_TARGET)
	$(call CHECK_BIN,$(G_LFM3_TARGET))

qwen3-check: $(G_QWEN3_TARGET)
	$(call CHECK_BIN,$(G_QWEN3_TARGET))

check-all: spirv-check minicpm5-check inkling2-check gemma4-check lfm3-check qwen3-check

clean:
	rm -rf $(BUILD)
