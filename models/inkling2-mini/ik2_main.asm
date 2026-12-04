; ============================================================================
; graphs/inkling2/main.asm — Thin Entrypoint & EngModelOps for Inkling-2-Mini
; Uses shared engine/core/cli_common.asm (zero C, zero libc, pure AVX1)
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "cli_common.inc"
%include "serve_http.inc"
%include "ik2_constants.inc"

extern eng_cli_run
extern ik2_vk_init
extern ik2_vk_free
extern ik2_vk_reset_kv
extern ik2_vk_forward_batch
extern ik2_vk_step_batch
extern ik2_vk_reset_slot
extern eng_strata_get_stats
extern eng_strata_prof_reset
extern eng_strata_prof_get

global ik2_main

section .text

; void ik2_main(uint64 argc [rdi], const char **argv [rsi])
ik2_main:
    mov     rdx, rsi                    ; argv
    mov     rsi, rdi                    ; argc
    lea     rdi, [rel ik2_model_ops]
    jmp     eng_cli_run                 ; tail-call (rsp % 16 == 8 expected by eng_cli_run)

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
str_ik2_model_id:   db "inkling2-mini", 0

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
    dd 200028                           ; default BOS (<|bos|>)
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
    dq ik2_vk_step_batch                ; 136: ENG_OPS_FN_STEP_BATCH
    dq ik2_vk_reset_slot                ; 144: ENG_OPS_FN_RESET_SLOT
    dq str_ik2_model_id                 ; 152: ENG_OPS_MODEL_ID
    dd CHAT_FMT_INKLING2                ; 160: ENG_OPS_CHAT_FMT
    dd 199999                           ; 164: ENG_OPS_EOS2_ID
    dd 1                                ; 168: ENG_OPS_SEQ_IS_TOTAL (opt_max_seq is total)
    dd 0                                ; 172: pad to 176
    times (EMO_STRUCT_SIZE - ($ - ik2_model_ops)) db 0  ; 176..271: extended fields = 0 (272B total)

section .note.GNU-stack noalloc noexec nowrite progbits
