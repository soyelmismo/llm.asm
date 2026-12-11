; ==========
; q35_shaders.inc - SPIR-V table for Qwen3.5-4B local pipelines
; Slots 0..7 = shared engine blobs (vk_shaders.asm), slots 8..14 = model-local.
; ==========

%ifndef Q35_SHADERS_INC
%define Q35_SHADERS_INC

; --- Shared engine SPIR-V (engine/vk/vk_shaders.asm) ---
extern eng_spv_vk_rmsnorm,               eng_spv_vk_rmsnorm_size
extern eng_spv_vk_swiglu,                eng_spv_vk_swiglu_size
extern eng_spv_vk_vec_add,               eng_spv_vk_vec_add_size
extern eng_spv_vk_q4_gemm_b1,            eng_spv_vk_q4_gemm_b1_size
extern eng_spv_vk_q4_gemm_b4,            eng_spv_vk_q4_gemm_b4_size
extern eng_spv_vk_q4_gemm_b8,            eng_spv_vk_q4_gemm_b8_size
extern eng_spv_vk_lmhead_argmax_b1,      eng_spv_vk_lmhead_argmax_b1_size
extern eng_spv_vk_lmhead_argmax_b4,      eng_spv_vk_lmhead_argmax_b4_size
extern eng_spv_vk_lmhead_argmax_b8,      eng_spv_vk_lmhead_argmax_b8_size
extern eng_spv_vk_argmax_pairs,          eng_spv_vk_argmax_pairs_size

; --- Model-local SPIR-V (build/engine/vk/shaders/*.spv, incbin at build time) ---




; Model-local SPIR-V blobs are incbin-ed in q35_graph.asm (needs the build dir).


; ==========
; Model-local SPIR-V blobs (incbin from build/engine/vk/shaders/)
; ==========
%macro Q35_SPV_BLOB 1
align 4
global q35_spv_%1
global q35_spv_%1_size
q35_spv_%1:
    incbin %str(%1.spv)
.end_%1:
q35_spv_%1_size equ .end_%1 - q35_spv_%1
%endmacro

section .rodata
Q35_SPV_BLOB q35_gqa_attn
Q35_SPV_BLOB q35_rope_kv
Q35_SPV_BLOB q35_deltanet
Q35_SPV_BLOB vk_f32_gemv
Q35_SPV_BLOB vk_embed_q4

section .note.GNU-stack noalloc noexec nowrite progbits
%endif ; Q35_SHADERS_INC