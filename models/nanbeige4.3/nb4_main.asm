; ============================================================================
; nb4_main.asm — Thin Entrypoint & EngModelOps for Nanbeige4.3-3B (.nb4bin v1)
; Pure x86-64 NASM (zero libc) + Vulkan 1.3
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "cli_common.inc"
%include "serve_http.inc"
%include "nb4_constants.inc"

extern eng_cli_run
extern str_len
extern tok_encode_bpe_v2
extern nb4_vk_init
extern nb4_vk_free
extern nb4_vk_reset_kv
extern nb4_vk_reset_slot
extern nb4_vk_forward_batch
extern nb4_vk_step_batch
extern nb4_vk_prefill_chunk
extern nb4_vk_kv_page_bytes
extern nb4_vk_export_kv
extern nb4_vk_import_kv
extern nb4_vk_copy_kv_slot
extern nb4_vk_get_logits

global nb4_main

section .text

; void nb4_main(uint64 argc [rdi], const char **argv [rsi])
nb4_main:
    mov     rdx, rsi
    mov     rsi, rdi
    lea     rdi, [rel nb4_model_ops]
    jmp     eng_cli_run

; int64 nb4_parse_hdr(const void *mmap [rdi], uint64 sz [rsi], EngModelMeta *out [rdx])
nb4_parse_hdr:
    mov     eax, [rdi + NB4_HDR_VOCAB_SIZE]
    test    eax, eax
    jnz     .v_ok
    mov     eax, NB4_VOCAB_SIZE
.v_ok:
    mov     [rdx + EMM_VOCAB_SIZE], rax
    mov     [rdx + EMM_VOCAB_UNPADDED], rax

    mov     eax, [rdi + NB4_HDR_EOS_ID]
    test    eax, eax
    jnz     .e1_ok
    mov     eax, NB4_EOS_ID
.e1_ok:
    mov     [rdx + EMM_EOS_ID], rax

    mov     eax, [rdi + NB4_HDR_EOS_ID2]
    test    eax, eax
    jnz     .e2_ok
    mov     eax, NB4_EOS_ID2
.e2_ok:
    mov     [rdx + EMM_EOS_ID2], rax

    mov     rax, [rdi + NB4_HDR_OFF_TOKENIZER]
    mov     [rdx + EMM_OFF_TOK], rax
    mov     rax, [rdi + NB4_HDR_TOTAL_FILE_BYTES]
    mov     [rdx + EMM_TOTAL_FILE_BYTES], rax

    xor     eax, eax
    ret

; ============================================================================
; uint64 nb4_build_prompt(const char *prompt [rdi], uint32 *out [rsi],
;                         uint64 max_toks [rdx], uint32 raw [ecx],
;                         uint32 think [r8d])
; If raw != 0: encodes raw UTF-8 prompt via tok_encode_bpe_v2.
; Else: builds Nanbeige4.3 ChatML:
;   <|im_start|> user\n {prompt} <|im_end|>\n <|im_start|> assistant\n
;   + think != 0: <think>\n
;   + think == 0: <think>\n\n</think>\n\n
; ============================================================================
%define NB4_TOK_THINK_OPEN      166103
%define NB4_TOK_THINK_CLOSE     166104

nb4_build_prompt:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                     ; 6 pushes(48) + 24 + ret(8) = 80 (16B aligned)

    mov     r12, rdi                    ; prompt
    mov     r14, rsi                    ; out
    mov     r15, rdx                    ; max_toks
    mov     [rsp + 0], ecx              ; raw
    mov     ebp, r8d                    ; think

    mov     rdi, r12
    call    str_len
    mov     r13, rax                    ; prompt_len

    cmp     dword [rsp + 0], 0
    je      .chat_fmt

    ; --raw: encode prompt directly via BPE v2
    mov     rdi, r12
    mov     rsi, r13
    mov     rdx, r14
    mov     rcx, r15
    mov     r8d, NB4_HT_SHIFT
    call    tok_encode_bpe_v2
    jmp     .ret

.chat_fmt:
    xor     ebx, ebx                    ; n = 0

    ; <|im_start|> (166100)
    cmp     rbx, r15
    jae     .done
    mov     dword [r14 + rbx*4], NB4_BOS_ID
    inc     rbx

    ; "user\n"
    cmp     rbx, r15
    jae     .done
    lea     rdi, [rel s_nb4_user_nl]
    mov     esi, 5
    lea     rdx, [r14 + rbx*4]
    mov     rcx, r15
    sub     rcx, rbx
    mov     r8d, NB4_HT_SHIFT
    call    tok_encode_bpe_v2
    add     rbx, rax

    ; user prompt
    cmp     rbx, r15
    jae     .done
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [r14 + rbx*4]
    mov     rcx, r15
    sub     rcx, rbx
    mov     r8d, NB4_HT_SHIFT
    call    tok_encode_bpe_v2
    add     rbx, rax

    ; <|im_end|> (166101)
    cmp     rbx, r15
    jae     .done
    mov     dword [r14 + rbx*4], NB4_EOS_ID
    inc     rbx

    ; "\n"
    cmp     rbx, r15
    jae     .done
    lea     rdi, [rel s_nb4_nl2]
    mov     esi, 1
    lea     rdx, [r14 + rbx*4]
    mov     rcx, r15
    sub     rcx, rbx
    mov     r8d, NB4_HT_SHIFT
    call    tok_encode_bpe_v2
    add     rbx, rax

    ; <|im_start|> (166100)
    cmp     rbx, r15
    jae     .done
    mov     dword [r14 + rbx*4], NB4_BOS_ID
    inc     rbx

    ; "assistant\n"
    cmp     rbx, r15
    jae     .done
    lea     rdi, [rel s_nb4_asst_nl]
    mov     esi, 10
    lea     rdx, [r14 + rbx*4]
    mov     rcx, r15
    sub     rcx, rbx
    mov     r8d, NB4_HT_SHIFT
    call    tok_encode_bpe_v2
    add     rbx, rax

    ; <think> (166103)
    cmp     rbx, r15
    jae     .done
    mov     dword [r14 + rbx*4], NB4_TOK_THINK_OPEN
    inc     rbx

    test    ebp, ebp
    jz      .no_think

    ; think != 0: "\n"
    cmp     rbx, r15
    jae     .done
    lea     rdi, [rel s_nb4_nl2]
    mov     esi, 1
    lea     rdx, [r14 + rbx*4]
    mov     rcx, r15
    sub     rcx, rbx
    mov     r8d, NB4_HT_SHIFT
    call    tok_encode_bpe_v2
    add     rbx, rax
    jmp     .done

.no_think:
    ; think == 0 (/nothink): "\n\n" + </think> (166104) + "\n\n"
    cmp     rbx, r15
    jae     .done
    lea     rdi, [rel s_nb4_nl2]
    mov     esi, 2
    lea     rdx, [r14 + rbx*4]
    mov     rcx, r15
    sub     rcx, rbx
    mov     r8d, NB4_HT_SHIFT
    call    tok_encode_bpe_v2
    add     rbx, rax

    cmp     rbx, r15
    jae     .done
    mov     dword [r14 + rbx*4], NB4_TOK_THINK_CLOSE
    inc     rbx

    cmp     rbx, r15
    jae     .done
    lea     rdi, [rel s_nb4_nl2]
    mov     esi, 2
    lea     rdx, [r14 + rbx*4]
    mov     rcx, r15
    sub     rcx, rbx
    mov     r8d, NB4_HT_SHIFT
    call    tok_encode_bpe_v2
    add     rbx, rax

.done:
    mov     rax, rbx
.ret:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

section .rodata
s_nb4_user_nl:      db "user", 10
s_nb4_asst_nl:      db "assistant", 10
s_nb4_nl2:          db 10, 10
str_nb4_tag:        db "[nanbeige4.3-vk]", 0
str_nb4_model:      db "models/nanbeige4.3/nanbeige4.3-3b-q4_0.nb4bin", 0
str_nb4_ext:        db ".nb4bin", 0
str_nb4_model_id:   db "nanbeige4.3-3b", 0

align 8
nb4_model_ops:
    dq str_nb4_tag                      ;   0: EMO_NAME_TAG
    dq str_nb4_model                    ;   8: EMO_DEFAULT_MODEL
    dq str_nb4_ext                      ;  16: EMO_EXT_LABEL
    dd NB4_MAGIC                        ;  24: EMO_MAGIC
    dd NB4_VERSION                      ;  28: EMO_VERSION
    dd NB4_HEADER_BYTES                 ;  32: EMO_HEADER_BYTES
    dd NB4_HEADER_BYTES + NB4_N_LAYERS * NB4_LD_SIZE ; 36: EMO_MIN_FILE_BYTES
    dd NB4_MAX_CTX                      ;  40: EMO_MAX_SEQ_CAP (262144)
    dd NB4_MAX_SLOTS                    ;  44: EMO_MAX_BATCH (32)
    dd 64                               ;  48: default --prompt
    dd 64                               ;  52: default --gen
    dd 0xFFFFFFFF                       ;  56: EMO_DEF_BOS_ID (ChatML handles <|im_start|>)
    dd 1                                ;  60: has_kv_mode = 1 (Q2_0 / Q4_0)
    dq nb4_parse_hdr                    ;  64: EMO_FN_PARSE_HDR
    dq nb4_vk_init                      ;  72: EMO_FN_INIT
    dq nb4_vk_free                      ;  80: EMO_FN_FREE
    dq nb4_vk_reset_kv                  ;  88: EMO_FN_RESET_KV
    dq 0                                ;  96: EMO_FN_FILL_KV_SAT
    dq nb4_vk_forward_batch             ; 104: EMO_FN_FORWARD_BATCH
    dq 0                                ; 112: EMO_FN_GET_STATS
    dq 0                                ; 120: EMO_FN_PROF_RESET
    dq 0                                ; 128: EMO_FN_PROF_GET
    dq nb4_vk_step_batch                ; 136: ENG_OPS_FN_STEP_BATCH
    dq nb4_vk_reset_slot                ; 144: ENG_OPS_FN_RESET_SLOT
    dq str_nb4_model_id                 ; 152: ENG_OPS_MODEL_ID
    dd CHAT_FMT_CHATML                  ; 160: ENG_OPS_CHAT_FMT
    dd NB4_EOS_ID2                      ; 164: ENG_OPS_EOS2_ID
    dd 0                                ; 168: ENG_OPS_SEQ_IS_TOTAL (per-slot)
    dd 0                                ; 172: pad
    dd EMOF_DEFAULT_KV_Q2 | EMOF_HAS_CHAT ; 176: EMO_FLAGS (Q2_0 default + --chat)
    dd EMO_TOK_V2                       ; 180: EMO_TOK_MODE
    dd NB4_HT_SHIFT                     ; 184: EMO_HT_SHIFT (44)
    dd 0                                ; 188: EMO_PAD0
    dq 0                                ; 192: EMO_FN_INIT_PATH
    dq 0                                ; 200: EMO_FN_FORWARD_SINGLE
    dq nb4_vk_get_logits                ; 208: EMO_FN_GET_LOGITS
    dq nb4_build_prompt                 ; 216: EMO_FN_BUILD_PROMPT
    times (264 - ($ - nb4_model_ops)) db 0
    dq nb4_vk_prefill_chunk             ; 264: EMO_FN_PREFILL_CHUNK
    dd NB4_MAX_PREFILL_B                ; 272: EMO_PREFILL_MAX_CHUNK (128)
    dd 0                                ; 276: pad to 280
    dq nb4_vk_kv_page_bytes             ; 280: EMO_FN_KV_PAGE_BYTES
    dq nb4_vk_export_kv                 ; 288: EMO_FN_EXPORT_KV
    dq nb4_vk_import_kv                 ; 296: EMO_FN_IMPORT_KV
    dq nb4_vk_copy_kv_slot              ; 304: EMO_FN_COPY_KV_SLOT
    dq 0                                ; 312: EMO_PAD2 (total 320 B)

section .note.GNU-stack noalloc noexec nowrite progbits
