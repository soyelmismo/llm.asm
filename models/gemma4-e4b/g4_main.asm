; ============================================================================
; graphs/gemma4/main.asm — Thin Entrypoint & EngModelOps for Gemma 4 E4B
; Uses shared engine/core/cli_common.asm (zero C, zero libc, zero .bss, AVX1)
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "cli_common.inc"
%include "serve_http.inc"
%include "g4_constants.inc"

%define G4_MAX_SEQ_CAP      65536
%define G4_VOCAB_SIZE       262144

extern eng_cli_run
extern g_g4
extern g4_model_init
extern g4_model_free
extern g4_vk_init
extern g4_vk_free
extern g4_vk_step_batch
extern g4_vk_copy_kv_slot
extern g4_run_spec_decode

global g4_main

section .text

; void g4_main(uint64 argc [rdi], const char **argv [rsi])
g4_main:
    mov     rdx, rsi                    ; argv
    mov     rsi, rdi                    ; argc
    lea     rdi, [rel g4_model_ops]
    jmp     eng_cli_run                 ; tail-call (rsp % 16 == 8 expected by eng_cli_run)

; int64 g4_cli_init_path(const char *path [rdi], uint64 ctx [rsi], uint64 conc [rdx])
g4_cli_init_path:
    sub     rsp, 8                      ; 16B stack align
    call    g4_model_init
    test    rax, rax
    js      .err
    call    g4_vk_init
    test    rax, rax
    jns     .ok
    call    g4_model_free
    mov     rax, -1
    add     rsp, 8
    ret
.ok:
    xor     eax, eax
.err:
    add     rsp, 8
    ret

; void g4_cli_free(void)
g4_cli_free:
    sub     rsp, 8                      ; 16B stack align
    call    g4_vk_free
    call    g4_model_free
    add     rsp, 8
    ret

; uint64 g4_get_vocab(void)
g4_get_vocab:
    mov     eax, G4_VOCAB_SIZE
    ret

; uint64 g4_get_max_seq(void)
g4_get_max_seq:
    mov     rax, [rel g_g4 + G4S_CAP_FULL]
    ret

section .rodata
str_g4_tag:         db "[gemma4-vk]", 0
str_g4_model:       db "models/gemma4-e4b/gemma4-e4b-q4_0.g4bin", 0
str_g4_ext:         db ".g4bin", 0
str_g4_model_id:    db "gemma4-e4b", 0

align 8
g4_model_ops:
    dq str_g4_tag                       ; 0:   EMO_NAME_TAG
    dq str_g4_model                     ; 8:   EMO_DEFAULT_MODEL
    dq str_g4_ext                       ; 16:  EMO_EXT_LABEL
    dd G4_MAGIC                         ; 24:  EMO_MAGIC
    dd G4_VERSION                       ; 28:  EMO_VERSION
    dd 0                                ; 32:  EMO_HEADER_BYTES
    dd 0                                ; 36:  EMO_MIN_FILE_BYTES
    dd G4_MAX_SEQ_CAP                   ; 40:  EMO_MAX_SEQ_CAP
    dd G4_MAX_BATCH                     ; 44:  EMO_MAX_BATCH
    dd 64                               ; 48:  EMO_DEF_BENCH_PROMPT
    dd 32                               ; 52:  EMO_DEF_BENCH_GEN
    dd 2                                ; 56:  EMO_DEF_BOS_ID
    dd 0                                ; 60:  EMO_HAS_KV_MODE
    dq 0                                ; 64:  EMO_FN_PARSE_HDR
    dq 0                                ; 72:  EMO_FN_INIT
    dq g4_cli_free                      ; 80:  EMO_FN_FREE
    dq 0                                ; 88:  EMO_FN_RESET_KV
    dq 0                                ; 96:  EMO_FN_FILL_KV_SAT
    dq 0                                ; 104: EMO_FN_FORWARD_BATCH
    dq 0                                ; 112: EMO_FN_GET_STATS
    dq 0                                ; 120: EMO_FN_PROF_RESET
    dq 0                                ; 128: EMO_FN_PROF_GET
    dq g4_vk_step_batch                 ; 136: ENG_OPS_FN_STEP_BATCH
    dq 0                                ; 144: ENG_OPS_FN_RESET_SLOT
    dq str_g4_model_id                  ; 152: ENG_OPS_MODEL_ID
    dd CHAT_FMT_GEMMA4                  ; 160: ENG_OPS_CHAT_FMT
    dd 106                              ; 164: ENG_OPS_EOS2_ID
    dd 1                                ; 168: ENG_OPS_SEQ_IS_TOTAL
    dd 0                                ; 172: pad to 176
    dd EMOF_INIT_BY_PATH | EMOF_PREFILL_CHUNK8 ; 176: EMO_FLAGS
    dd EMO_TOK_V1                       ; 180: EMO_TOK_MODE
    dd 45                               ; 184: EMO_HT_SHIFT
    dd 0                                ; 188: EMO_PAD0
    dq g4_cli_init_path                 ; 192: EMO_FN_INIT_PATH
    dq 0                                ; 200: EMO_FN_FORWARD_SINGLE
    dq 0                                ; 208: EMO_FN_GET_LOGITS
    dq 0                                ; 216: EMO_FN_BUILD_PROMPT
    dq 0                                ; 224: EMO_FN_PREFILL_RANGE
    dq g4_run_spec_decode               ; 232: EMO_FN_RUN_SPEC
    dq 0                                ; 240: EMO_FN_SERVE_STDIO
    dq g4_get_vocab                     ; 248: EMO_FN_GET_VOCAB
    dq g4_get_max_seq                   ; 256: EMO_FN_GET_MAX_SEQ
    dq 0                                ; 264: EMO_FN_PREFILL_CHUNK
    dd 0                                ; 272: EMO_PREFILL_MAX_CHUNK
    dd 0                                ; 276: pad to 280
    dq 0                                ; 280: EMO_FN_KV_PAGE_BYTES
    dq 0                                ; 288: EMO_FN_EXPORT_KV
    dq 0                                ; 296: EMO_FN_IMPORT_KV
    dq g4_vk_copy_kv_slot               ; 304: EMO_FN_COPY_KV_SLOT
    dq 0                                ; 312: EMO_PAD2 (total = 320 bytes)

%if ($ - g4_model_ops) != EMO_STRUCT_SIZE
    %error "g4_model_ops size mismatch with EMO_STRUCT_SIZE"
%endif

section .note.GNU-stack noalloc noexec nowrite progbits
