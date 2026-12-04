; ============================================================================
; graphs/inkling2/main.asm — Thin Entrypoint & EngModelOps for Inkling-2-Mini
; Uses shared engine/core/cli_common.asm (zero C, zero libc, pure AVX1)
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "cli_common.inc"
%include "ik2_constants.inc"

extern eng_cli_run
extern ik2_vk_init
extern ik2_vk_free
extern ik2_vk_reset_kv
extern ik2_vk_forward_batch
extern eng_strata_get_stats
extern eng_strata_prof_reset
extern eng_strata_prof_get

global _start

section .text

_start:
    mov     rsi, [rsp]                  ; argc
    lea     rdx, [rsp + 8]              ; argv
    and     rsp, -16
    lea     rdi, [ik2_model_ops]
    call    eng_cli_run

; int64 ik2_parse_hdr(const void *mmap [rdi], uint64 sz [rsi], EngModelMeta *out [rdx])
ik2_parse_hdr:
    mov     eax, [rdi + IK2_HDR_VOCAB_SIZE]
    test    eax, eax
    jnz     .v_ok
    mov     eax, IK2_VOCAB_SIZE
.v_ok:
    mov     [rdx + EMM_VOCAB_SIZE], rax

    mov     eax, [rdi + IK2_HDR_VOCAB_UNPADDED]
    test    eax, eax
    jnz     .vu_ok
    mov     eax, IK2_VOCAB_UNPADDED
.vu_ok:
    mov     [rdx + EMM_VOCAB_UNPADDED], rax

    mov     eax, [rdi + IK2_HDR_EOS_ID]
    test    eax, eax
    jnz     .e_ok
    mov     eax, IK2_EOS_ID
.e_ok:
    mov     [rdx + EMM_EOS_ID], rax
    mov     [rdx + EMM_EOS_ID2], rax

    mov     rax, [rdi + IK2_HDR_OFF_TOK]
    mov     [rdx + EMM_OFF_TOK], rax
    mov     rax, [rdi + IK2_HDR_TOTAL_FILE_BYTES]
    mov     [rdx + EMM_TOTAL_FILE_BYTES], rax

    xor     eax, eax
    ret

section .rodata
str_ik2_tag:        db "[inkling2-vk]", 0
str_ik2_model:      db "models/inkling2-mini/inkling2-mini-q2_0.ik2bin", 0
str_ik2_ext:        db ".ik2bin", 0

align 8
ik2_model_ops:
    dq str_ik2_tag
    dq str_ik2_model
    dq str_ik2_ext
    dd IK2_MAGIC
    dd IK2_VERSION
    dd IK2_HEADER_BYTES
    dd IK2_HEADER_BYTES + IK2_N_PHYS_LAYERS * IK2_LD_SIZE
    dd IK2_FULL_CAP
    dd IK2_MAX_BATCH
    dd 64                               ; default --prompt
    dd 64                               ; default --gen
    dd 1                                ; default BOS
    dd 0                                ; has_kv_mode = 0
    dq ik2_parse_hdr
    dq ik2_vk_init
    dq ik2_vk_free
    dq ik2_vk_reset_kv
    dq 0                                ; no fill_kv_sat
    dq ik2_vk_forward_batch
    dq eng_strata_get_stats
    dq eng_strata_prof_reset
    dq eng_strata_prof_get

section .note.GNU-stack noalloc noexec nowrite progbits
