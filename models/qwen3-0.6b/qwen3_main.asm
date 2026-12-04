; ============================================================================
; graphs/qwen3/main.asm — Thin Entrypoint & EngModelOps for Qwen3-0.6B (Vulkan)
; Delegates CLI, sampling, chat REPL & HTTP server to engine/core/cli_common.asm
; Zero C, zero libc, 0 B .bss, pure AVX1
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "cli_common.inc"
%include "serve_http.inc"

extern g_ctx
extern g_model_err
extern eng_cli_run
extern sys_check_cpu_isa
extern sys_exit_group
extern write_cstr
extern tok_build_chat_prompt
extern model_init
extern model_free
extern vk_engine_init
extern vk_engine_free
extern vk_transformer_forward
extern qwen3_vk_kv_page_bytes
extern qwen3_vk_export_kv
extern qwen3_vk_import_kv

global qwen3_main

section .text

; void qwen3_main(uint64 argc [rdi], const char **argv [rsi])
qwen3_main:
    mov     rdx, rsi                    ; argv
    mov     rsi, rdi                    ; argc
    lea     rdi, [rel qwen3_model_ops]
    jmp     eng_cli_run                 ; tail-call (preserves rsp % 16 == 8)

; int64 qwen3_cli_init_path(const char *path [rdi], uint64 ctx [rsi], uint64 conc [rdx])
; Preserves exact model_check stderr line + exit code 2 for scripts/test_model_check.py.
qwen3_cli_init_path:
    push    rbx
    push    r12
    sub     rsp, 8                      ; 2 pushes (16) + 8 + ret(8) = 32 -> 16B aligned
    mov     rbx, rdi                    ; path
    mov     r12, rsi                    ; ctx

    call    sys_check_cpu_isa
    test    eax, eax
    jnz     .err_cpu

    mov     rdi, rbx
    mov     rsi, r12
    call    model_init
    test    rax, rax
    js      .err_model

    call    vk_engine_init
    test    rax, rax
    js      .err_vk

    xor     eax, eax
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

.err_vk:
    call    model_free
    mov     rax, -1
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

.err_model:
    mov     edi, 2
    lea     rsi, [rel msg_err_model]
    cmp     rax, -5                     ; model_check's own diagnostic line
    jne     .err_model_msg
    mov     rsi, [rel g_model_err]
.err_model_msg:
    call    write_cstr
    mov     edi, 2
    call    sys_exit_group

.err_cpu:
    mov     edi, 2
    lea     rsi, [rel msg_err_cpu]
    call    write_cstr
    mov     edi, 4
    call    sys_exit_group

; void qwen3_cli_free(void)
qwen3_cli_free:
    sub     rsp, 8                      ; 16B aligned before call
    call    vk_engine_free
    add     rsp, 8
    jmp     model_free                  ; tail-call

; float *qwen3_cli_get_logits(void)
qwen3_cli_get_logits:
    lea     rax, [rel g_ctx]
    mov     rax, [rax + CTX_BUF_LOGITS]
    ret

; uint64 qwen3_cli_get_vocab(void)
qwen3_cli_get_vocab:
    lea     rax, [rel g_ctx]
    mov     rax, [rax + CTX_VOCAB_SIZE]
    ret

; uint64 qwen3_cli_get_max_seq(void)
qwen3_cli_get_max_seq:
    lea     rax, [rel g_ctx]
    mov     rax, [rax + CTX_MAX_SEQ]
    ret

section .rodata
str_q3_tag:         db "[qwen3-vk]", 0
str_q3_model:       db "models/qwen3-0.6b-q8.asmbin", 0
str_q3_ext:         db ".asmbin", 0
str_q3_model_id:    db "qwen3-0.6b", 0
msg_err_model:      db "error: failed to load .asmbin model", 10, 0
msg_err_cpu:        db "error: CPU lacks required AVX/SSE4.1/OSXSAVE support", 10, 0

align 16
qwen3_model_ops:
    dq str_q3_tag                                           ;   0: EMO_NAME_TAG
    dq str_q3_model                                         ;   8: EMO_DEFAULT_MODEL
    dq str_q3_ext                                           ;  16: EMO_EXT_LABEL
    dd ASMBIN_MAGIC                                         ;  24: EMO_MAGIC
    dd ASMBIN_VERSION                                       ;  28: EMO_VERSION
    dd ASMBIN_HEADER_BYTES                                  ;  32: EMO_HEADER_BYTES
    dd ASMBIN_HEADER_BYTES                                  ;  36: EMO_MIN_FILE_BYTES
    dd 16384                                                ;  40: EMO_MAX_SEQ_CAP
    dd 1                                                    ;  44: EMO_MAX_BATCH
    dd 64                                                   ;  48: EMO_DEF_BENCH_PROMPT
    dd 128                                                  ;  52: EMO_DEF_BENCH_GEN
    dd 0xFFFFFFFF                                           ;  56: EMO_DEF_BOS_ID (unused)
    dd 0                                                    ;  60: EMO_HAS_KV_MODE
    dq 0                                                    ;  64: EMO_FN_PARSE_HDR
    dq 0                                                    ;  72: EMO_FN_INIT
    dq qwen3_cli_free                                       ;  80: EMO_FN_FREE
    dq 0                                                    ;  88: EMO_FN_RESET_KV
    dq 0                                                    ;  96: EMO_FN_FILL_KV_SAT
    dq 0                                                    ; 104: EMO_FN_FORWARD_BATCH
    dq 0                                                    ; 112: EMO_FN_GET_STATS
    dq 0                                                    ; 120: EMO_FN_PROF_RESET
    dq 0                                                    ; 128: EMO_FN_PROF_GET
    dq 0                                                    ; 136: ENG_OPS_FN_STEP_BATCH
    dq 0                                                    ; 144: ENG_OPS_FN_RESET_SLOT
    dq str_q3_model_id                                      ; 152: ENG_OPS_MODEL_ID
    dd CHAT_FMT_CHATML                                      ; 160: ENG_OPS_CHAT_FMT
    dd TOK_ENDOFTEXT                                        ; 164: ENG_OPS_EOS2_ID (151643)
    dd 0                                                    ; 168: ENG_OPS_SEQ_IS_TOTAL
    dd 0                                                    ; 172: pad
    dd EMOF_INIT_BY_PATH | EMOF_SINGLE_FWD | EMOF_HAS_CHAT | EMOF_HAS_SAMPLING ; 176: EMO_FLAGS
    dd EMO_TOK_V1                                           ; 180: EMO_TOK_MODE
    dd HT_SHIFT                                             ; 184: EMO_HT_SHIFT (45)
    dd 0                                                    ; 188: EMO_PAD0
    dq qwen3_cli_init_path                                  ; 192: EMO_FN_INIT_PATH
    dq vk_transformer_forward                               ; 200: EMO_FN_FORWARD_SINGLE
    dq qwen3_cli_get_logits                                 ; 208: EMO_FN_GET_LOGITS
    dq tok_build_chat_prompt                                ; 216: EMO_FN_BUILD_PROMPT
    dq 0                                                    ; 224: EMO_FN_PREFILL_RANGE
    dq 0                                                    ; 232: EMO_FN_RUN_SPEC
    dq 0                                                    ; 240: EMO_FN_SERVE_STDIO
    dq qwen3_cli_get_vocab                                  ; 248: EMO_FN_GET_VOCAB
    dq qwen3_cli_get_max_seq                                ; 256: EMO_FN_GET_MAX_SEQ
    dq 0                                                    ; 264: EMO_FN_PREFILL_CHUNK
    dd 0                                                    ; 272: EMO_PREFILL_MAX_CHUNK
    dd 0                                                    ; 276: pad to 280
    dq qwen3_vk_kv_page_bytes                               ; 280: EMO_FN_KV_PAGE_BYTES
    dq qwen3_vk_export_kv                                   ; 288: EMO_FN_EXPORT_KV
    dq qwen3_vk_import_kv                                   ; 296: EMO_FN_IMPORT_KV
    dq 0                                                    ; 304: EMO_FN_COPY_KV_SLOT
    dq 0                                                    ; 312: EMO_PAD2 (total = 320 bytes)

%if ($ - qwen3_model_ops) != EMO_STRUCT_SIZE
%error "qwen3_model_ops size mismatch (expected 320 bytes)"
%endif

section .note.GNU-stack noalloc noexec nowrite progbits
