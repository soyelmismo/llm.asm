; ============================================================================
; vk_shaders.asm — Centralized Shared Engine SPIR-V 1.3 Shader Blobs (.rodata)
; Single copy of all 14 shared engine/vk/shaders/*.spv binaries for llm-asm.
; ============================================================================

bits 64
default rel

%macro ENG_SPV_BLOB 1
align 4
global eng_spv_%1
global eng_spv_%1_size
eng_spv_%1:
    incbin %str(%1.spv)
.end_%1:
eng_spv_%1_size equ .end_%1 - eng_spv_%1
%endmacro

section .rodata

ENG_SPV_BLOB vk_rmsnorm
ENG_SPV_BLOB vk_swiglu
ENG_SPV_BLOB vk_swiglu_packed
ENG_SPV_BLOB vk_vec_add
ENG_SPV_BLOB vk_embed_q4
ENG_SPV_BLOB vk_q4_gemm_b1
ENG_SPV_BLOB vk_q4_gemm_b4
ENG_SPV_BLOB vk_q4_gemm_b8
ENG_SPV_BLOB vk_q4_gemm_b32
ENG_SPV_BLOB vk_q4_gemm_b64
ENG_SPV_BLOB vk_q4_gemm_b128
ENG_SPV_BLOB vk_lmhead_argmax_b1
ENG_SPV_BLOB vk_lmhead_argmax_b4
ENG_SPV_BLOB vk_lmhead_argmax_b8
ENG_SPV_BLOB vk_argmax_pairs
ENG_SPV_BLOB vk_argmax_raw
ENG_SPV_BLOB nb4_ffn_swiglu_b64
ENG_SPV_BLOB nb4_ffn_swiglu_b128
ENG_SPV_BLOB nb4_gqa_prefill_fa2

section .note.GNU-stack noalloc noexec nowrite progbits
