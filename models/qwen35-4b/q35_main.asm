; ==========
; q35_main.asm - Thin Entrypoint & EngModelOps for Qwen3.5-4B (.q35bin v1)
; Pure x86-64 NASM (zero libc) + Vulkan 1.3
; ==========

bits 64
default rel

%include "constants.inc"
%include "cli_common.inc"
%include "serve_http.inc"
%include "q35_constants.inc"

%define Q35_EOS_ID2             248046      ; <|im_end|> (chat)
%define Q35_BOS_ID              0xFFFFFFFF  ; none

extern eng_cli_run
extern q35_vk_init
extern q35_vk_free
extern q35_vk_reset_kv
extern q35_vk_reset_slot
extern q35_vk_forward_batch
extern q35_vk_step_batch
extern q35_vk_prefill_chunk
extern q35_vk_kv_page_bytes
extern q35_vk_export_kv
extern q35_vk_import_kv
extern q35_vk_copy_kv_slot
extern q35_vk_get_vocab
extern q35_vk_get_max_seq

global q35_main

section .text

; void q35_main(uint64 argc [rdi], const char **argv [rsi])
q35_main:
    mov     rdx, rsi
    mov     rsi, rdi
    lea     rdi, [rel q35_model_ops]
    jmp     eng_cli_run

; int64 q35_parse_hdr(const void *mmap [rdi], uint64 sz [rsi], EngModelMeta *out [rdx])
q35_parse_hdr:
    mov     eax, [rdi + Q35_HDR_VOCAB]
    test    eax, eax
    jnz     .v_ok
    mov     eax, Q35_VOCAB_SIZE
.v_ok:
    mov     [rdx + EMM_VOCAB_SIZE], rax
    mov     [rdx + EMM_VOCAB_UNPADDED], rax

    mov     eax, [rdi + Q35_HDR_EOS_ID]
    test    eax, eax
    jnz     .e1_ok
    mov     eax, Q35_EOS_ID
.e1_ok:
    mov     [rdx + EMM_EOS_ID], rax
    mov     qword [rdx + EMM_EOS_ID2], Q35_EOS_ID2

    mov     rax, [rdi + Q35_HDR_OFF_TOKENIZER]
    mov     [rdx + EMM_OFF_TOK], rax
    mov     rax, [rdi + Q35_HDR_TOTAL_FILE_BYTES]
    mov     [rdx + EMM_TOTAL_FILE_BYTES], rax

    xor     eax, eax
    ret

section .rodata
str_q35_tag:        db "[qwen35-vk]", 0
str_q35_model:      db "models/qwen35-4b/qwen35-4b.q35bin", 0
str_q35_ext:        db ".q35bin", 0
str_q35_model_id:   db "qwen35-4b", 0

align 8
q35_model_ops:
    dq str_q35_tag                      ;   0: EMO_NAME_TAG
    dq str_q35_model                    ;   8: EMO_DEFAULT_MODEL
    dq str_q35_ext                      ;  16: EMO_EXT_LABEL
    dd Q35_MAGIC                        ;  24: EMO_MAGIC
    dd Q35_VERSION                      ;  28: EMO_VERSION
    dd Q35_HEADER_BYTES                 ;  32: EMO_HEADER_BYTES
    dd Q35_OFF_TOKENIZER_ALIGN          ;  36: EMO_MIN_FILE_BYTES
    dd Q35_MAX_CTX                      ;  40: EMO_MAX_SEQ_CAP
    dd Q35_MAX_SLOTS                    ;  44: EMO_MAX_BATCH
    dd 32                               ;  48: default --prompt
    dd 32                               ;  52: default --gen
    dd Q35_BOS_ID                       ;  56: EMO_DEF_BOS_ID (none)
    dd 0                                ;  60: has_kv_mode = 0 (FP32 KV only)
    dq q35_parse_hdr                    ;  64: EMO_FN_PARSE_HDR
    dq q35_vk_init                      ;  72: EMO_FN_INIT
    dq q35_vk_free                      ;  80: EMO_FN_FREE
    dq q35_vk_reset_kv                  ;  88: EMO_FN_RESET_KV
    dq 0                                ;  96: EMO_FN_FILL_KV_SAT
    dq q35_vk_forward_batch             ; 104: EMO_FN_FORWARD_BATCH
    dq 0                                ; 112: EMO_FN_GET_STATS
    dq 0                                ; 120: EMO_FN_PROF_RESET
    dq 0                                ; 128: EMO_FN_PROF_GET
    dq q35_vk_step_batch                ; 136: ENG_OPS_FN_STEP_BATCH
    dq q35_vk_reset_slot                ; 144: ENG_OPS_FN_RESET_SLOT
    dq str_q35_model_id                 ; 152: ENG_OPS_MODEL_ID
    dd CHAT_FMT_CHATML                  ; 160: ENG_OPS_CHAT_FMT
    dd Q35_EOS_ID2                      ; 164: ENG_OPS_EOS2_ID
    dd 0                                ; 168: ENG_OPS_SEQ_IS_TOTAL (per-slot)
    dd 0                                ; 172: pad
    dd 0                                ; 176: EMO_FLAGS
    dd EMO_TOK_V2                       ; 180: EMO_TOK_MODE
    dd 44                               ; 184: EMO_HT_SHIFT (64 - 20)
    dd 0                                ; 188: EMO_PAD0
    times (264 - ($ - q35_model_ops)) db 0
    dq q35_vk_prefill_chunk             ; 264: EMO_FN_PREFILL_CHUNK
    dd 8                               ; 272: EMO_PREFILL_MAX_CHUNK
    dd 0                                ; 276: pad to 280
    dq q35_vk_kv_page_bytes             ; 280: EMO_FN_KV_PAGE_BYTES
    dq q35_vk_export_kv                 ; 288: EMO_FN_EXPORT_KV
    dq q35_vk_import_kv                 ; 296: EMO_FN_IMPORT_KV
    dq q35_vk_copy_kv_slot              ; 304: EMO_FN_COPY_KV_SLOT
    dq 0                                ; 312: EMO_PAD2 (total 320 B)

section .note.GNU-stack noalloc noexec nowrite progbits
