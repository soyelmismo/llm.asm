; ============================================================================
; graphs/lfm3/main.asm — Thin Entrypoint & EngModelOps for LFM3-1.7B-Looped
; Uses shared engine/core/cli_common.asm (zero C, zero libc, pure AVX1, 0B .bss)
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "cli_common.inc"
%include "serve_http.inc"
%include "lfm3_constants.inc"

extern g_ctx
extern eng_cli_run
extern lfm3_model_init
extern lfm3_model_free
extern lfm3_vk_init
extern lfm3_vk_free
extern lfm3_vk_reset_state
extern lfm3_vk_forward
extern lfm3_vk_prefill_chunk
extern lfm3_build_prompt
extern lfm3_prefill_range
extern lfm3_run_serve_stdio

global lfm3_main

section .text

; void lfm3_main(uint64 argc [rdi], const char **argv [rsi])
lfm3_main:
    mov     rdx, rsi                    ; argv
    mov     rsi, rdi                    ; argc
    lea     rdi, [rel lfm3_model_ops]
    jmp     eng_cli_run                 ; tail-call (rsp % 16 == 8 expected by eng_cli_run)

; int64 lfm3_cli_init_path(const char *path [rdi], uint64 ctx [rsi], uint64 conc [rdx])
lfm3_cli_init_path:
    sub     rsp, 8                      ; 16B aligned
    call    lfm3_model_init
    test    rax, rax
    js      .err
    call    lfm3_vk_init
    test    rax, rax
    js      .err_vk
    xor     eax, eax
    add     rsp, 8
    ret
.err_vk:
    call    lfm3_model_free
.err:
    mov     rax, -1
    add     rsp, 8
    ret

; void lfm3_cli_free(void)
lfm3_cli_free:
    sub     rsp, 8                      ; 16B aligned
    call    lfm3_vk_free
    call    lfm3_model_free
    add     rsp, 8
    ret

; void lfm3_serve_reset_slot(uint32 seq_id [edi])
lfm3_serve_reset_slot:
    jmp     lfm3_vk_reset_state

; float *lfm3_cli_get_logits(void)
lfm3_cli_get_logits:
    mov     rax, [rel g_ctx + CTX_BUF_LOGITS]
    ret

; uint64 lfm3_cli_get_vocab(void)
lfm3_cli_get_vocab:
    mov     rax, [rel g_ctx + CTX_VOCAB_SIZE]
    ret

; uint64 lfm3_cli_get_max_seq(void)
lfm3_cli_get_max_seq:
    mov     rax, [rel g_ctx + CTX_MAX_SEQ]
    ret

section .rodata
str_lfm3_tag:       db "[lfm3-vk]", 0
str_lfm3_model:     db "models/lfm3-1.7b-looped-q4_0.lfm3bin", 0
str_lfm3_ext:       db ".lfm3bin", 0
str_lfm3_model_id:  db "lfm3-1.7b-looped", 0

align 8
lfm3_model_ops:
    dq str_lfm3_tag                     ; 0:   EMO_NAME_TAG
    dq str_lfm3_model                   ; 8:   EMO_DEFAULT_MODEL
    dq str_lfm3_ext                     ; 16:  EMO_EXT_LABEL
    dd LFM3_MAGIC                       ; 24:  EMO_MAGIC
    dd LFM3_VERSION                     ; 28:  EMO_VERSION
    dd LFM3_HEADER_BYTES                ; 32:  EMO_HEADER_BYTES
    dd LFM3_HEADER_BYTES                ; 36:  EMO_MIN_FILE_BYTES
    dd 65536                            ; 40:  EMO_MAX_SEQ_CAP
    dd 1                                ; 44:  EMO_MAX_BATCH
    dd 64                               ; 48:  EMO_DEF_BENCH_PROMPT
    dd 32                               ; 52:  EMO_DEF_BENCH_GEN
    dd LFM3_TOK_BOS                     ; 56:  EMO_DEF_BOS_ID
    dd 0                                ; 60:  EMO_HAS_KV_MODE
    dq 0                                ; 64:  EMO_FN_PARSE_HDR
    dq 0                                ; 72:  EMO_FN_INIT
    dq lfm3_cli_free                    ; 80:  EMO_FN_FREE
    dq lfm3_vk_reset_state              ; 88:  EMO_FN_RESET_KV
    dq 0                                ; 96:  EMO_FN_FILL_KV_SAT
    dq 0                                ; 104: EMO_FN_FORWARD_BATCH
    dq 0                                ; 112: EMO_FN_GET_STATS
    dq 0                                ; 120: EMO_FN_PROF_RESET
    dq 0                                ; 128: EMO_FN_PROF_GET
    dq 0                                ; 136: ENG_OPS_FN_STEP_BATCH (uses eng_single_step_batch)
    dq lfm3_serve_reset_slot            ; 144: ENG_OPS_FN_RESET_SLOT
    dq str_lfm3_model_id                ; 152: ENG_OPS_MODEL_ID
    dd CHAT_FMT_CHATML                  ; 160: ENG_OPS_CHAT_FMT
    dd LFM3_TOK_IM_END                  ; 164: ENG_OPS_EOS2_ID
    dd 0                                ; 168: ENG_OPS_SEQ_IS_TOTAL
    dd 0                                ; 172: pad
    ; --- Extended fields (176..319) ---
    dd EMOF_INIT_BY_PATH | EMOF_SINGLE_FWD | EMOF_HAS_CHAT | EMOF_HAS_SAMPLING ; 176: EMO_FLAGS
    dd EMO_TOK_V1                       ; 180: EMO_TOK_MODE
    dd 45                               ; 184: EMO_HT_SHIFT
    dd 0                                ; 188: EMO_PAD0
    dq lfm3_cli_init_path               ; 192: EMO_FN_INIT_PATH
    dq lfm3_vk_forward                  ; 200: EMO_FN_FORWARD_SINGLE
    dq lfm3_cli_get_logits              ; 208: EMO_FN_GET_LOGITS
    dq lfm3_build_prompt                ; 216: EMO_FN_BUILD_PROMPT
    dq lfm3_prefill_range               ; 224: EMO_FN_PREFILL_RANGE
    dq 0                                ; 232: EMO_FN_RUN_SPEC
    dq lfm3_run_serve_stdio             ; 240: EMO_FN_SERVE_STDIO
    dq lfm3_cli_get_vocab               ; 248: EMO_FN_GET_VOCAB
    dq lfm3_cli_get_max_seq             ; 256: EMO_FN_GET_MAX_SEQ
    dq lfm3_vk_prefill_chunk            ; 264: EMO_FN_PREFILL_CHUNK
    dd LFM3_BATCH_MAX                   ; 272: EMO_PREFILL_MAX_CHUNK (64)
    dd 0                                ; 276: pad to 280
    dq 0                                ; 280: EMO_FN_KV_PAGE_BYTES
    dq 0                                ; 288: EMO_FN_EXPORT_KV
    dq 0                                ; 296: EMO_FN_IMPORT_KV
    dq 0                                ; 304: EMO_FN_COPY_KV_SLOT
    dq 0                                ; 312: EMO_PAD2 (total = 320 bytes)

%if ($ - lfm3_model_ops) != EMO_STRUCT_SIZE
%error "lfm3_model_ops size mismatch (expected 320 bytes)"
%endif

section .note.GNU-stack noalloc noexec nowrite progbits
