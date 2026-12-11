.DELETE_ON_ERROR:

# ============================================================================
# llm-asm — Unified Single-Binary Pure x86-64 NASM (AVX1, zero libc) + Vulkan 1.3
#
# Architecture:
#   engine/core/        — entry, syscalls, math, tokenizer, json_chat, http_server, cli_common
#   engine/cpu/         — thread_pool, bf16_embed, moe_offload, q4_0_avx1, q2_0_avx1
#   engine/vk/          — vk_runtime, vk_dispatch, strata_cache, vk_shaders
#   engine/vk/shaders/  — 19 GLSL 460 shaders (0 .spvasm) -> 43 SPIR-V 1.3 modules
#   models/<model>/     — per-model NASM architecture, scripts & weights (gitignored)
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

NASM        := nasm
GLSLC       := glslc
SPIRV_OPT   := spirv-opt
SPIRV_VAL   := spirv-val

BUILD       := build
TARGET      := $(BUILD)/llm-asm
ISA_PROFILE ?= avx1
LDFLAGS     := --dynamic-linker /lib64/ld-linux-x86-64.so.2 --gc-sections -s -z noexecstack

# --- Reusable GLSL -> SPIR-V 1.3 Macro ---
define COMPILE_GLSL
	$(GLSLC) --target-env=vulkan1.3 -O $(1) $< -o $@.tmp && $(SPIRV_OPT) -O $@.tmp -o $@.tmp
	$(SPIRV_VAL) --target-env vulkan1.3 $@.tmp || { rm -f $@.tmp; exit 1; }
	mv $@.tmp $@
endef

# --- Directories & Flags ---
ENG_DIR        := engine
ENG_BUILD      := $(BUILD)/engine
ENG_CORE_BUILD := $(ENG_BUILD)/core
ENG_CPU_BUILD  := $(ENG_BUILD)/cpu
ENG_VK_BUILD   := $(ENG_BUILD)/vk
ENG_SHADER_SRC := $(ENG_DIR)/vk/shaders
ENG_SHADER_OUT := $(ENG_VK_BUILD)/shaders

MODELS_DIR     := models
MODELS_BUILD   := $(BUILD)/models
MODEL_DIRS     := gemma4-e4b minicpm5-15b inkling2-mini lfm3-1.7b qwen3-0.6b qwen4-35b-a3b qwen35-4b nanbeige4.3
MODEL_BUILD_DIRS := $(patsubst %,$(MODELS_BUILD)/%,$(MODEL_DIRS))

ENG_AFLAGS     := -f elf64 -DAVX1=1 -DF16C=0 -I$(ENG_DIR)/core/ -I$(ENG_DIR)/cpu/ -I$(ENG_DIR)/vk/

# --- Unified Shaders (43 SPIR-V 1.3 modules, 100% GLSL) ---
ENG_SHARED_SPVS := \
	$(ENG_SHADER_OUT)/vk_rmsnorm.spv \
	$(ENG_SHADER_OUT)/vk_swiglu.spv \
	$(ENG_SHADER_OUT)/vk_swiglu_packed.spv \
	$(ENG_SHADER_OUT)/vk_vec_add.spv \
	$(ENG_SHADER_OUT)/vk_embed_q4.spv \
	$(ENG_SHADER_OUT)/vk_q4_gemm_b1.spv \
	$(ENG_SHADER_OUT)/vk_q4_gemm_b4.spv \
	$(ENG_SHADER_OUT)/vk_q4_gemm_b8.spv \
	$(ENG_SHADER_OUT)/vk_q4_gemm_b32.spv \
	$(ENG_SHADER_OUT)/vk_q4_gemm_b64.spv \
	$(ENG_SHADER_OUT)/vk_q4_gemm_b128.spv \
	$(ENG_SHADER_OUT)/vk_lmhead_argmax_b1.spv \
	$(ENG_SHADER_OUT)/vk_lmhead_argmax_b4.spv \
	$(ENG_SHADER_OUT)/vk_lmhead_argmax_b8.spv \
	$(ENG_SHADER_OUT)/vk_argmax_pairs.spv \
	$(ENG_SHADER_OUT)/vk_argmax_raw.spv

MC5_SPVS := $(patsubst %,$(ENG_SHADER_OUT)/%.spv, \
	mc5_gqa_attn mc5_moe_q2_0 mc5_moe_router mc5_rope_kv)

IK2_SPVS := $(patsubst %,$(ENG_SHADER_OUT)/%.spv, \
	ik2_attn_res_mix ik2_f32_gemv ik2_loop_ctrl ik2_moe_q2_0 \
	ik2_moe_router ik2_qkv_clip_kv ik2_rel_gqa_attn ik2_shortconv)

G4_SPVS := $(patsubst %,$(ENG_SHADER_OUT)/%.spv, \
	g4_ple_combine g4_geglu g4_qk_norm_rope_kv \
	g4_gqa_attn_splitk_hd256 g4_gqa_attn_splitk_hd512 \
	g4_gqa_reduce g4_ffn_geglu_b1 g4_ple_gate_geglu_b1)

LFM3_SPVS := $(patsubst %,$(ENG_SHADER_OUT)/%.spv, \
	lfm3_gqa_attn_q8 lfm3_gqa_attn_splitk lfm3_gqa_reduce \
	lfm3_short_conv_batch lfm3_gqa_attn_batch_q8 lfm3_qk_norm_rope_kvq8_batch)

QWEN3_SPVS := $(patsubst %,$(ENG_SHADER_OUT)/%.spv, \
	qwen3_dequant_embed qwen3_q8_gemv qwen3_qk_norm_rope_kv qwen3_gqa_attn)

QW4_SPVS := $(patsubst %,$(ENG_SHADER_OUT)/%.spv, \
	vk_gated_residual vk_deltanet vk_ple_gate vk_qsa_attn vk_moe_router_softmax qw4_moe_q2_0)
Q35_SPVS := $(patsubst %,$(ENG_SHADER_OUT)/%.spv, \
	vk_rmsnorm vk_q4_gemm_b1 vk_q4_gemm_b4 vk_q4_gemm_b8 vk_swiglu vk_vec_add vk_f32_gemv q35_gqa_attn q35_rope_kv q35_deltanet vk_embed_q4 vk_lmhead_argmax_b1 vk_lmhead_argmax_b4 vk_lmhead_argmax_b8 vk_argmax_pairs)

NB4_SPVS := $(patsubst %,$(ENG_SHADER_OUT)/%.spv, nb4_rope_kv nb4_gqa_attn nb4_gqa_prefill nb4_gqa_prefill_fa2 nb4_ffn_swiglu_b1 nb4_ffn_swiglu_b64 nb4_ffn_swiglu_b128)

ALL_SPVS := $(ENG_SHARED_SPVS) $(MC5_SPVS) $(IK2_SPVS) $(G4_SPVS) $(LFM3_SPVS) $(QWEN3_SPVS) $(QW4_SPVS) $(Q35_SPVS) $(NB4_SPVS)

# --- Object Files ---
ENG_CORE_OBJS := $(patsubst %,$(ENG_CORE_BUILD)/%.o, \
	entry syscalls math tokenizer json_chat http_server cli_common)

ENG_CPU_OBJS := $(patsubst %,$(ENG_CPU_BUILD)/%.o, \
	thread_pool bf16_embed moe_offload q4_0_avx1 q2_0_avx1)

ENG_VK_OBJS := $(patsubst %,$(ENG_VK_BUILD)/%.o, \
	vk_runtime vk_dispatch strata_cache vk_shaders)

MODEL_OBJS := \
	$(MODELS_BUILD)/minicpm5-15b/mc5_graph.o \
	$(MODELS_BUILD)/minicpm5-15b/mc5_main.o \
	$(MODELS_BUILD)/inkling2-mini/ik2_graph.o \
	$(MODELS_BUILD)/inkling2-mini/ik2_main.o \
	$(MODELS_BUILD)/gemma4-e4b/g4_graph.o \
	$(MODELS_BUILD)/gemma4-e4b/g4_spec.o \
	$(MODELS_BUILD)/gemma4-e4b/g4_main.o \
	$(MODELS_BUILD)/lfm3-1.7b/lfm3_graph.o \
	$(MODELS_BUILD)/lfm3-1.7b/lfm3_stdio.o \
	$(MODELS_BUILD)/lfm3-1.7b/lfm3_main.o \
	$(MODELS_BUILD)/qwen3-0.6b/qwen3_loader.o \
	$(MODELS_BUILD)/qwen3-0.6b/qwen3_graph.o \
	$(MODELS_BUILD)/qwen3-0.6b/qwen3_main.o \
	$(MODELS_BUILD)/qwen4-35b-a3b/qw4_graph.o \
	$(MODELS_BUILD)/qwen4-35b-a3b/qw4_main.o \
	$(MODELS_BUILD)/qwen35-4b/q35_graph.o \
	$(MODELS_BUILD)/qwen35-4b/q35_main.o \
	$(MODELS_BUILD)/nanbeige4.3/nb4_graph.o \
	$(MODELS_BUILD)/nanbeige4.3/nb4_main.o

CORE_INCS := $(ENG_DIR)/core/constants.inc $(ENG_DIR)/core/isa.inc \
             $(ENG_DIR)/core/cli_common.inc $(ENG_DIR)/core/serve_http.inc
CPU_INCS  := $(ENG_DIR)/cpu/cpu_common.inc
VK_INCS   := $(ENG_DIR)/vk/vk_constants.inc $(ENG_DIR)/vk/vk_dispatch.inc $(ENG_DIR)/vk/strata_cache.inc

.PHONY: all shaders-check spirv-check check check-all clean

all: $(TARGET)

# --- Directories ---
$(ENG_CORE_BUILD) $(ENG_CPU_BUILD) $(ENG_VK_BUILD) $(ENG_SHADER_OUT) $(MODEL_BUILD_DIRS):
	mkdir -p $@

# --- Unified GLSL Shader Rules (`engine/vk/shaders/`) ---
$(ENG_SHADER_OUT)/%.spv: $(ENG_SHADER_SRC)/%.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL)

# 1. Gated activations (vk_gated_act.comp)
$(ENG_SHADER_OUT)/vk_swiglu.spv: $(ENG_SHADER_SRC)/vk_gated_act.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL,-DACT_MODE=0)

$(ENG_SHADER_OUT)/vk_swiglu_packed.spv: $(ENG_SHADER_SRC)/vk_gated_act.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL,-DACT_MODE=1)

$(ENG_SHADER_OUT)/g4_geglu.spv: $(ENG_SHADER_SRC)/vk_gated_act.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL,-DACT_MODE=2)

# 2. Q4 GEMM + fused epilogues (vk_q4_gemm.comp) & Argmax (vk_argmax.comp)
$(ENG_SHADER_OUT)/vk_q4_gemm_b%.spv: $(ENG_SHADER_SRC)/vk_q4_gemm.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL,-DBATCH=$*)

$(ENG_SHADER_OUT)/vk_lmhead_argmax_b%.spv: $(ENG_SHADER_SRC)/vk_q4_gemm.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL,-DBATCH=$* -DGEMM_EPILOGUE=3)

$(ENG_SHADER_OUT)/g4_ffn_geglu_b1.spv: $(ENG_SHADER_SRC)/vk_q4_gemm.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL,-DBATCH=1 -DGEMM_EPILOGUE=1)

$(ENG_SHADER_OUT)/g4_ple_gate_geglu_b1.spv: $(ENG_SHADER_SRC)/vk_q4_gemm.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL,-DBATCH=1 -DGEMM_EPILOGUE=2)

$(ENG_SHADER_OUT)/vk_argmax_pairs.spv: $(ENG_SHADER_SRC)/vk_argmax.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL,-DARGMAX_PAIRS=1)

$(ENG_SHADER_OUT)/vk_argmax_raw.spv: $(ENG_SHADER_SRC)/vk_argmax.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL,-DARGMAX_PAIRS=0)

# 3. F32 / Q8 GEMV (vk_f32_gemv.comp, vk_q8_gemv.comp)
$(ENG_SHADER_OUT)/ik2_f32_gemv.spv: $(ENG_SHADER_SRC)/vk_f32_gemv.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL)

$(ENG_SHADER_OUT)/qwen3_q8_gemv.spv: $(ENG_SHADER_SRC)/vk_q8_gemv.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL)

# 4. MoE Router & FFN (vk_moe_router.comp, vk_moe_ffn.comp)
$(ENG_SHADER_OUT)/mc5_moe_router.spv: $(ENG_SHADER_SRC)/vk_moe_router.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL,-DROUTER_MODE=0)

$(ENG_SHADER_OUT)/ik2_moe_router.spv: $(ENG_SHADER_SRC)/vk_moe_router.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL,-DROUTER_MODE=1)

$(ENG_SHADER_OUT)/vk_moe_router_softmax.spv: $(ENG_SHADER_SRC)/vk_moe_router.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL,-DROUTER_MODE=2)

$(ENG_SHADER_OUT)/mc5_moe_q2_0.spv: $(ENG_SHADER_SRC)/vk_moe_ffn.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL,-DMOE_MODE=0)

$(ENG_SHADER_OUT)/ik2_moe_q2_0.spv: $(ENG_SHADER_SRC)/vk_moe_ffn.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL,-DMOE_MODE=1)

$(ENG_SHADER_OUT)/qw4_moe_q2_0.spv: $(ENG_SHADER_SRC)/vk_moe_ffn.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL,-DMOE_MODE=2)

# 5. Token Embeddings (vk_embed.comp)
$(ENG_SHADER_OUT)/vk_embed_q4.spv: $(ENG_SHADER_SRC)/vk_embed.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL,-DEMBED_QUANT=4)

$(ENG_SHADER_OUT)/q35_deltanet.spv: $(ENG_SHADER_SRC)/vk_deltanet.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL,-DGATE_SILU=1)

$(ENG_SHADER_OUT)/qwen3_dequant_embed.spv: $(ENG_SHADER_SRC)/vk_embed.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL,-DEMBED_QUANT=8)

# 6. ShortConv (vk_shortconv.comp)
$(ENG_SHADER_OUT)/ik2_shortconv.spv: $(ENG_SHADER_SRC)/vk_shortconv.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL,-DSHORTCONV_MODE=0)

$(ENG_SHADER_OUT)/lfm3_short_conv_batch.spv: $(ENG_SHADER_SRC)/vk_shortconv.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL,-DSHORTCONV_MODE=1)

# 7. RoPE + KV write (vk_rope_kv.comp)
$(ENG_SHADER_OUT)/g4_qk_norm_rope_kv.spv: $(ENG_SHADER_SRC)/vk_rope_kv.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL,-DROPE_MODE=0)

$(ENG_SHADER_OUT)/mc5_rope_kv.spv: $(ENG_SHADER_SRC)/vk_rope_kv.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL,-DROPE_MODE=1)

$(ENG_SHADER_OUT)/lfm3_qk_norm_rope_kvq8_batch.spv: $(ENG_SHADER_SRC)/vk_rope_kv.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL,-DROPE_MODE=2)

$(ENG_SHADER_OUT)/qwen3_qk_norm_rope_kv.spv: $(ENG_SHADER_SRC)/vk_rope_kv.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL,-DROPE_MODE=3)

$(ENG_SHADER_OUT)/ik2_qkv_clip_kv.spv: $(ENG_SHADER_SRC)/vk_rope_kv.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL,-DROPE_MODE=4)

$(ENG_SHADER_OUT)/q35_gqa_attn.spv: $(ENG_SHADER_SRC)/vk_gqa_attn.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL,-DGQA_MODE=5)

$(ENG_SHADER_OUT)/q35_rope_kv.spv: $(ENG_SHADER_SRC)/vk_rope_kv.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL,-DROPE_MODE=5)

$(ENG_SHADER_OUT)/nb4_rope_kv.spv: $(ENG_SHADER_SRC)/vk_rope_kv.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL,-DROPE_MODE=6)

$(ENG_SHADER_OUT)/nb4_gqa_attn.spv: $(ENG_SHADER_SRC)/vk_gqa_attn.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL,-DGQA_MODE=7)

$(ENG_SHADER_OUT)/nb4_gqa_prefill.spv: $(ENG_SHADER_SRC)/vk_gqa_attn.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL,-DGQA_MODE=8)

$(ENG_SHADER_OUT)/nb4_gqa_prefill_fa2.spv: $(ENG_SHADER_SRC)/vk_gqa_attn.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL,-DGQA_MODE=9)

$(ENG_SHADER_OUT)/nb4_ffn_swiglu_b1.spv: $(ENG_SHADER_SRC)/vk_q4_gemm.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL,-DBATCH=1 -DGEMM_EPILOGUE=4)

$(ENG_SHADER_OUT)/nb4_ffn_swiglu_b64.spv: $(ENG_SHADER_SRC)/vk_q4_gemm.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL,-DBATCH=64 -DGEMM_EPILOGUE=4)

$(ENG_SHADER_OUT)/nb4_ffn_swiglu_b128.spv: $(ENG_SHADER_SRC)/vk_q4_gemm.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL,-DBATCH=128 -DGEMM_EPILOGUE=4)

# 8. GQA Attention & Split-K Reduce (vk_gqa_attn.comp, vk_gqa_reduce.comp)
$(ENG_SHADER_OUT)/g4_gqa_attn_splitk_hd%.spv: $(ENG_SHADER_SRC)/vk_gqa_attn.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL,-DGQA_MODE=0 -DHEAD_DIM=$*)

$(ENG_SHADER_OUT)/mc5_gqa_attn.spv: $(ENG_SHADER_SRC)/vk_gqa_attn.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL,-DGQA_MODE=1)

$(ENG_SHADER_OUT)/lfm3_gqa_attn_q8.spv: $(ENG_SHADER_SRC)/vk_gqa_attn.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL,-DGQA_MODE=2)

$(ENG_SHADER_OUT)/lfm3_gqa_attn_batch_q8.spv: $(ENG_SHADER_SRC)/vk_gqa_attn.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL,-DGQA_MODE=3)

$(ENG_SHADER_OUT)/lfm3_gqa_attn_splitk.spv: $(ENG_SHADER_SRC)/vk_gqa_attn.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL,-DGQA_MODE=4)

$(ENG_SHADER_OUT)/qwen3_gqa_attn.spv: $(ENG_SHADER_SRC)/vk_gqa_attn.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL,-DGQA_MODE=5)

$(ENG_SHADER_OUT)/ik2_rel_gqa_attn.spv: $(ENG_SHADER_SRC)/vk_gqa_attn.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL,-DGQA_MODE=6)

$(ENG_SHADER_OUT)/g4_gqa_reduce.spv: $(ENG_SHADER_SRC)/vk_gqa_reduce.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL,-DGQA_REDUCE_MODE=0)

$(ENG_SHADER_OUT)/lfm3_gqa_reduce.spv: $(ENG_SHADER_SRC)/vk_gqa_reduce.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL,-DGQA_REDUCE_MODE=1)

# 9. Generic Architectural Primitives (vk_ple_combine.comp, vk_attn_res_mix.comp, vk_loop_ctrl.comp)
$(ENG_SHADER_OUT)/g4_ple_combine.spv: $(ENG_SHADER_SRC)/vk_ple_combine.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL)

$(ENG_SHADER_OUT)/ik2_attn_res_mix.spv: $(ENG_SHADER_SRC)/vk_attn_res_mix.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL)

$(ENG_SHADER_OUT)/ik2_loop_ctrl.spv: $(ENG_SHADER_SRC)/vk_loop_ctrl.comp | $(ENG_SHADER_OUT)
	$(call COMPILE_GLSL)

# --- Engine Object Rules ---
$(ENG_CORE_BUILD)/%.o: $(ENG_DIR)/core/%.asm $(CORE_INCS) | $(ENG_CORE_BUILD)
	$(NASM) $(ENG_AFLAGS) $< -o $@

$(ENG_CPU_BUILD)/%.o: $(ENG_DIR)/cpu/%.asm $(ENG_DIR)/core/constants.inc $(CPU_INCS) | $(ENG_CPU_BUILD)
	$(NASM) $(ENG_AFLAGS) $< -o $@

$(ENG_VK_BUILD)/%.o: $(ENG_DIR)/vk/%.asm $(VK_INCS) | $(ENG_VK_BUILD)
	$(NASM) $(ENG_AFLAGS) $< -o $@

$(ENG_VK_BUILD)/vk_shaders.o: $(ENG_DIR)/vk/vk_shaders.asm $(ENG_SHARED_SPVS) $(ENG_SHADER_OUT)/nb4_gqa_prefill_fa2.spv $(ENG_SHADER_OUT)/nb4_ffn_swiglu_b64.spv $(ENG_SHADER_OUT)/nb4_ffn_swiglu_b128.spv | $(ENG_VK_BUILD)
	$(NASM) $(ENG_AFLAGS) -I$(ENG_SHADER_OUT)/ $< -o $@

# --- Per-Model Architecture Object Rules (`models/<model>/`) ---
define MODEL_RULE
$(MODELS_BUILD)/$(1)/%.o: $(MODELS_DIR)/$(1)/%.asm $$(CORE_INCS) $$(CPU_INCS) $$(VK_INCS) $(wildcard $(MODELS_DIR)/$(1)/*.inc) | $(MODELS_BUILD)/$(1)
	$$(NASM) $$(ENG_AFLAGS) -I$(MODELS_DIR)/$(1)/ -I$$(ENG_SHADER_OUT)/ $$< -o $$@
endef
$(foreach m,$(MODEL_DIRS),$(eval $(call MODEL_RULE,$(m))))

$(MODELS_BUILD)/minicpm5-15b/mc5_graph.o:  $(MC5_SPVS)
$(MODELS_BUILD)/inkling2-mini/ik2_graph.o: $(IK2_SPVS)
$(MODELS_BUILD)/gemma4-e4b/g4_graph.o:     $(G4_SPVS)
$(MODELS_BUILD)/lfm3-1.7b/lfm3_graph.o:    $(LFM3_SPVS)
$(MODELS_BUILD)/qwen3-0.6b/qwen3_graph.o:  $(QWEN3_SPVS)
$(MODELS_BUILD)/qwen4-35b-a3b/qw4_graph.o: $(QW4_SPVS) $(ENG_SHADER_OUT)/ik2_f32_gemv.spv
$(MODELS_BUILD)/qwen35-4b/q35_graph.o: $(Q35_SPVS) $(ENG_SHADER_OUT)/ik2_f32_gemv.spv
$(MODELS_BUILD)/nanbeige4.3/nb4_graph.o: $(NB4_SPVS)

# --- Unified Single Binary (`build/llm-asm`) ---
$(TARGET): $(ENG_CORE_OBJS) $(ENG_CPU_OBJS) $(ENG_VK_OBJS) $(MODEL_OBJS)
	$(LD) $(LDFLAGS) $^ -o $@ -lvulkan

# --- Verification Gates: SPIR-V 1.3 + AVX1 ISA (0 non-AVX1) + ONLY libvulkan.so.1 ---
shaders-check: $(ALL_SPVS)
	@echo "=== Validating all SPIR-V 1.3 shaders ==="
	@count=0; for spv in $$(find $(BUILD) -name '*.spv' | sort); do \
		$(SPIRV_VAL) --target-env vulkan1.3 "$$spv" || exit 1; \
		count=$$((count + 1)); \
	done; echo "spirv-val OK: $$count shaders passed (vulkan1.3)"

spirv-check: shaders-check

check: $(TARGET)
	@echo "=== Checking $(TARGET) ==="
	ls -la $(TARGET)
	file $(TARGET)
	readelf -d $(TARGET) | grep NEEDED
	@test "$$(readelf -d $(TARGET) | grep -c '(NEEDED)')" -eq 1 && readelf -d $(TARGET) | grep -q '\[libvulkan\.so\.1\]' || { echo "ERROR: $(TARGET) must have ONLY NEEDED: libvulkan.so.1" >&2; exit 1; }
	python3 scripts/check_isa.py --profile $(ISA_PROFILE) $(TARGET)

check-all: shaders-check check

clean:
	rm -rf $(BUILD)
