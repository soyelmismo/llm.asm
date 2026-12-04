; ============================================================================
; graphs/minicpm5/main.asm — Thin Entrypoint & EngModelOps for MiniCPM5-15B
; Uses shared engine/core/cli_common.asm (zero C, zero libc, pure AVX1)
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "cli_common.inc"
%include "serve_http.inc"
%include "mc5_constants.inc"

%define MC5_MAX_SEQ_CAP     65536

extern eng_cli_run
extern mc5_vk_init
extern mc5_vk_free
extern mc5_vk_reset_kv
extern mc5_vk_fill_kv_sat
extern mc5_vk_forward_batch
extern mc5_vk_step_batch
extern eng_strata_get_stats
extern eng_strata_prof_reset
extern eng_strata_prof_get

global mc5_main

section .text

; void mc5_main(uint64 argc [rdi], const char **argv [rsi])
mc5_main:
    mov     rdx, rsi                    ; argv
    mov     rsi, rdi                    ; argc
    lea     rdi, [rel mc5_model_ops]
    jmp     eng_cli_run                 ; tail-call (rsp % 16 == 8 expected by eng_cli_run)

; int64 mc5_parse_hdr(const void *mmap [rdi], uint64 sz [rsi], EngModelMeta *out [rdx])
mc5_parse_hdr:
    mov     eax, [rdi + MC5_HDR_VOCAB_SIZE]
    test    eax, eax
    jnz     .v_ok
    mov     eax, MC5_VOCAB_SIZE
.v_ok:
    mov     [rdx + EMM_VOCAB_SIZE], rax
    mov     [rdx + EMM_VOCAB_UNPADDED], rax

    mov     eax, [rdi + MC5_HDR_EOS_ID]
    test    eax, eax
    jnz     .e1_ok
    mov     eax, MC5_EOS_ID
.e1_ok:
    mov     [rdx + EMM_EOS_ID], rax

    mov     eax, [rdi + MC5_HDR_EOS_ID2]
    test    eax, eax
    jnz     .e2_ok
    mov     eax, MC5_EOS_ID2
.e2_ok:
    mov     [rdx + EMM_EOS_ID2], rax

    mov     rax, [rdi + MC5_HDR_OFF_TOKENIZER]
    mov     [rdx + EMM_OFF_TOK], rax
    mov     rax, [rdi + MC5_HDR_TOTAL_FILE_BYTES]
    mov     [rdx + EMM_TOTAL_FILE_BYTES], rax

    xor     eax, eax
    ret

section .rodata
str_mc5_tag:        db "[minicpm5-vk]", 0
str_mc5_model:      db "models/minicpm5-15b/minicpm5-15b-q4_0.mc5bin", 0
str_mc5_ext:        db ".mc5bin", 0
str_mc5_model_id:   db "minicpm5-15b-a2.5b", 0

align 8
mc5_model_ops:
    dq str_mc5_tag
    dq str_mc5_model
    dq str_mc5_ext
    dd MC5_MAGIC
    dd MC5_VERSION
    dd MC5_HEADER_BYTES
    dd MC5_HEADER_BYTES + MC5_N_LAYERS * MC5_LD_SIZE
    dd MC5_MAX_SEQ_CAP
    dd MC5_MAX_BATCH
    dd 32                               ; default --prompt
    dd 32                               ; default --gen
    dd MC5_BOS_ID
    dd 1                                ; has_kv_mode = 1
    dq mc5_parse_hdr
    dq mc5_vk_init
    dq mc5_vk_free
    dq mc5_vk_reset_kv
    dq mc5_vk_fill_kv_sat
    dq mc5_vk_forward_batch
    dq eng_strata_get_stats
    dq eng_strata_prof_reset
    dq eng_strata_prof_get
    dq mc5_vk_step_batch                ; 136: ENG_OPS_FN_STEP_BATCH
    dq 0                                ; 144: ENG_OPS_FN_RESET_SLOT
    dq str_mc5_model_id                 ; 152: ENG_OPS_MODEL_ID
    dd CHAT_FMT_CHATML                  ; 160: ENG_OPS_CHAT_FMT
    dd 130073                           ; 164: ENG_OPS_EOS2_ID
    dd 0                                ; 168: ENG_OPS_SEQ_IS_TOTAL (opt_max_seq is per-slot)
    dd 0                                ; 172: pad to 176
    times (EMO_STRUCT_SIZE - ($ - mc5_model_ops)) db 0  ; 176..271: extended fields = 0 (272B total)

section .note.GNU-stack noalloc noexec nowrite progbits
