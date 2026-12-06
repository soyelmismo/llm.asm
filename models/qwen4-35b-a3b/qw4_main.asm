; ============================================================================
; qw4_main.asm — Thin Entrypoint & EngModelOps for Qwen4-35B-A3B (.qw4bin v1)
; Uses shared engine/core/cli_common.asm (zero C, zero libc, pure AVX1)
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "cli_common.inc"
%include "serve_http.inc"
%include "qw4_constants.inc"

%define QW4_EOS_ID2             248046      ; <|im_end|>

extern eng_cli_run
extern qw4_vk_init
extern qw4_vk_free
extern qw4_vk_reset_kv
extern qw4_vk_reset_slot
extern qw4_vk_fill_kv_sat
extern qw4_vk_forward_batch
extern qw4_vk_step_batch
extern qw4_vk_prefill_chunk
extern qw4_vk_kv_page_bytes
extern qw4_vk_export_kv
extern qw4_vk_import_kv
extern qw4_vk_copy_kv_slot
extern eng_strata_get_stats
extern eng_strata_prof_reset
extern eng_strata_prof_get

global qw4_main

section .text

; void qw4_main(uint64 argc [rdi], const char **argv [rsi])
qw4_main:
    mov     rdx, rsi                    ; argv
    mov     rsi, rdi                    ; argc
    lea     rdi, [rel qw4_model_ops]
    jmp     eng_cli_run                 ; tail-call (rsp % 16 == 8 expected)

; int64 qw4_parse_hdr(const void *mmap [rdi], uint64 sz [rsi], EngModelMeta *out [rdx])
qw4_parse_hdr:
    mov     eax, [rdi + QW4_HDR_VOCAB_SIZE]
    test    eax, eax
    jnz     .v_ok
    mov     eax, QW4_VOCAB_SIZE
.v_ok:
    mov     [rdx + EMM_VOCAB_SIZE], rax
    mov     [rdx + EMM_VOCAB_UNPADDED], rax

    mov     eax, [rdi + QW4_HDR_EOS_ID]
    test    eax, eax
    jnz     .e1_ok
    mov     eax, QW4_EOS_ID
.e1_ok:
    mov     [rdx + EMM_EOS_ID], rax
    mov     qword [rdx + EMM_EOS_ID2], QW4_EOS_ID2

    mov     rax, [rdi + QW4_HDR_OFF_TOKENIZER]
    mov     [rdx + EMM_OFF_TOK], rax
    mov     rax, [rdi + QW4_HDR_TOTAL_FILE_BYTES]
    mov     [rdx + EMM_TOTAL_FILE_BYTES], rax

    xor     eax, eax
    ret

section .rodata
str_qw4_tag:        db "[qwen4-vk]", 0
str_qw4_model:      db "models/qwen4-35b-a3b/qwen4-35b-a3b.qw4bin", 0
str_qw4_ext:        db ".qw4bin", 0
str_qw4_model_id:   db "qwen4-35b-a3b", 0

align 8
qw4_model_ops:
    dq str_qw4_tag                      ;   0: EMO_NAME_TAG
    dq str_qw4_model                    ;   8: EMO_DEFAULT_MODEL
    dq str_qw4_ext                      ;  16: EMO_EXT_LABEL
    dd QW4_MAGIC                        ;  24: EMO_MAGIC
    dd QW4_VERSION                      ;  28: EMO_VERSION
    dd QW4_HEADER_BYTES                 ;  32: EMO_HEADER_BYTES
    dd QW4_OFF_TOKENIZER_ALIGN          ;  36: EMO_MIN_FILE_BYTES
    dd QW4_MAX_CTX                      ;  40: EMO_MAX_SEQ_CAP (65536)
    dd QW4_MAX_SLOTS                    ;  44: EMO_MAX_BATCH (4 concurrent 64K slots)
    dd 32                               ;  48: default --prompt
    dd 32                               ;  52: default --gen
    dd 0xFFFFFFFF                       ;  56: EMO_DEF_BOS_ID (none)
    dd 1                                ;  60: has_kv_mode = 1
    dq qw4_parse_hdr                    ;  64: EMO_FN_PARSE_HDR
    dq qw4_vk_init                      ;  72: EMO_FN_INIT
    dq qw4_vk_free                      ;  80: EMO_FN_FREE
    dq qw4_vk_reset_kv                  ;  88: EMO_FN_RESET_KV
    dq qw4_vk_fill_kv_sat               ;  96: EMO_FN_FILL_KV_SAT
    dq qw4_vk_forward_batch             ; 104: EMO_FN_FORWARD_BATCH
    dq eng_strata_get_stats             ; 112: EMO_FN_GET_STATS
    dq eng_strata_prof_reset            ; 120: EMO_FN_PROF_RESET
    dq eng_strata_prof_get              ; 128: EMO_FN_PROF_GET
    dq qw4_vk_step_batch                ; 136: ENG_OPS_FN_STEP_BATCH
    dq qw4_vk_reset_slot                ; 144: ENG_OPS_FN_RESET_SLOT
    dq str_qw4_model_id                 ; 152: ENG_OPS_MODEL_ID
    dd CHAT_FMT_CHATML                  ; 160: ENG_OPS_CHAT_FMT
    dd QW4_EOS_ID2                      ; 164: ENG_OPS_EOS2_ID
    dd 0                                ; 168: ENG_OPS_SEQ_IS_TOTAL (opt_max_seq is per-slot)
    dd 0                                ; 172: pad to 176
    dd EMOF_DEFAULT_KV_Q2               ; 176: EMO_FLAGS (default --kv q2)
    dd EMO_TOK_V2                       ; 180: EMO_TOK_MODE
    dd 44                               ; 184: EMO_HT_SHIFT (64 - 20)
    dd 0                                ; 188: EMO_PAD0
    times (264 - ($ - qw4_model_ops)) db 0 ; 192..263: unused optional callbacks = 0
    dq qw4_vk_prefill_chunk             ; 264: EMO_FN_PREFILL_CHUNK
    dd QW4_MAX_PREFILL_BATCH            ; 272: EMO_PREFILL_MAX_CHUNK (512)
    dd 0                                ; 276: pad to 280
    dq qw4_vk_kv_page_bytes             ; 280: EMO_FN_KV_PAGE_BYTES
    dq qw4_vk_export_kv                 ; 288: EMO_FN_EXPORT_KV
    dq qw4_vk_import_kv                 ; 296: EMO_FN_IMPORT_KV
    dq qw4_vk_copy_kv_slot              ; 304: EMO_FN_COPY_KV_SLOT
    dq 0                                ; 312: EMO_PAD2 (total 320 B)

section .note.GNU-stack noalloc noexec nowrite progbits
