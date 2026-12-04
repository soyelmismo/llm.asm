; ============================================================================
; graphs/lfm3/lfm3_stdio.asm — LFM3 Prompt Builder, Chunked Prefill, LRU RAM
;                              Prefix-Cache Pool, & Binary --serve-stdio v2
; Pure x86-64 NASM assembly (zero C, zero libc, AVX1-safe)
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "lfm3_constants.inc"

extern g_ctx
extern g_lfm3
extern lfm3_vk_reset_state
extern lfm3_vk_save_state
extern lfm3_vk_load_state
extern lfm3_vk_snapshot_size
extern lfm3_vk_export_snapshot
extern lfm3_vk_import_snapshot
extern lfm3_vk_forward
extern lfm3_vk_prefill_batch

extern sys_mmap_anon
extern sys_munmap
extern sys_write_all
extern str_len
extern argmax_f32
extern sample_top_p
extern tok_encode_bpe

global lfm3_build_prompt
global lfm3_prefill_range
global lfm3_run_serve_stdio

%define POOL_MAX_SLOTS      128
%define POOL_SLOT_SIZE      32          ; +0 len, +8 last_used, +16 map_bytes, +24 map_ptr
%define POOL_MAX_BYTES      4294967296  ; 4 GiB RAM cap
%define POOL_MIN_SAVE_TOKS  64          ; ignore tiny pings (<64 tok)

section .text

; ============================================================================
; uint64 lfm3_build_prompt(const char *prompt [rdi], uint32 *out [rsi],
;                          uint64 max_toks [rdx], uint32 raw [ecx],
;                          uint32 think [r8d])
; If raw != 0: encodes raw UTF-8 prompt via tok_encode_bpe.
; Else: builds [BOS] <|im_start|> user\n {prompt} <|im_end|>\n <|im_start|> assistant\n
; Returns number of tokens written in rax.
; ============================================================================
lfm3_build_prompt:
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
    mov     ebp, ecx                    ; raw

    mov     rdi, r12
    call    str_len
    mov     r13, rax                    ; len

    test    ebp, ebp
    jz      .chat_fmt
    mov     rdi, r12
    mov     rsi, r13
    mov     rdx, r14
    mov     rcx, r15
    call    tok_encode_bpe
    jmp     .ret

.chat_fmt:
    xor     ebx, ebx                    ; n = 0

    ; BOS (<|startoftext|> = 124894)
    cmp     rbx, r15
    jae     .done
    mov     eax, [rel g_lfm3 + LFM3_ST_BOS_ID]
    test    eax, eax
    jnz     .bos_ok
    mov     eax, LFM3_TOK_BOS
.bos_ok:
    mov     [r14 + rbx*4], eax
    inc     rbx

    ; <|im_start|>
    cmp     rbx, r15
    jae     .done
    mov     dword [r14 + rbx*4], LFM3_TOK_IM_START
    inc     rbx

    ; "user\n"
    lea     rdi, [rel s_user_nl]
    mov     esi, 5
    lea     rdx, [r14 + rbx*4]
    mov     rcx, r15
    sub     rcx, rbx
    call    tok_encode_bpe
    add     rbx, rax

    ; user prompt text
    mov     rdi, r12
    mov     rsi, r13
    lea     rdx, [r14 + rbx*4]
    mov     rcx, r15
    sub     rcx, rbx
    call    tok_encode_bpe
    add     rbx, rax

    ; <|im_end|>
    cmp     rbx, r15
    jae     .done
    mov     dword [r14 + rbx*4], LFM3_TOK_IM_END
    inc     rbx

    ; "\n"
    lea     rdi, [rel s_nl]
    mov     esi, 1
    lea     rdx, [r14 + rbx*4]
    mov     rcx, r15
    sub     rcx, rbx
    call    tok_encode_bpe
    add     rbx, rax

    ; <|im_start|>
    cmp     rbx, r15
    jae     .done
    mov     dword [r14 + rbx*4], LFM3_TOK_IM_START
    inc     rbx

    ; "assistant\n"
    lea     rdi, [rel s_asst_nl]
    mov     esi, 10
    lea     rdx, [r14 + rbx*4]
    mov     rcx, r15
    sub     rcx, rbx
    call    tok_encode_bpe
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

; ============================================================================
; int64 lfm3_prefill_range(const uint32 *toks [rdi], uint64 start_pos [rsi],
;                          uint64 count [rdx], uint32 compute_last [ecx],
;                          uint32 copy_last [r8d])
; Shared EMO_FN_PREFILL_RANGE callback: prefills toks[0..count-1] at positions
; [start_pos .. start_pos+count-1] in chunks up to LFM3_BATCH_MAX (64).
; Returns last_tok (>= 0) on success, or -1 on error.
; ============================================================================
lfm3_prefill_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                     ; 6 pushes(48) + 24 + ret(8) = 80 (16B aligned)

    mov     r13, rdi                    ; toks
    mov     rbx, rsi                    ; pos
    mov     r12, rdx                    ; count
    mov     [rsp + 0], ecx              ; compute_last
    mov     [rsp + 4], r8d              ; copy_last
    xor     ebp, ebp                    ; idx = 0
    xor     r14d, r14d                  ; last_tok = 0

.lp:
    cmp     rbp, r12
    jae     .ok

    mov     r15, r12
    sub     r15, rbp                    ; remaining
    cmp     r15, LFM3_BATCH_MAX
    jbe     .chk_ok
    mov     r15d, LFM3_BATCH_MAX
.chk_ok:
    xor     ecx, ecx
    xor     r8d, r8d
    lea     rax, [rbp + r15]
    cmp     rax, r12
    jne     .do_chunk
    mov     ecx, [rsp + 0]              ; compute_last
    mov     r8d, [rsp + 4]              ; copy_last
.do_chunk:
    lea     rdi, [r13 + rbp*4]
    mov     rbp, rax
    cmp     r15, 1
    je      .single

    mov     rsi, r15
    mov     rdx, rbx
    call    lfm3_vk_prefill_batch
    cmp     eax, 0xFFFFFFFF
    je      .err
    mov     r14d, eax
    add     rbx, r15
    jmp     .lp

.single:
    mov     edi, [rdi]
    mov     rsi, rbx
    mov     edx, ecx
    mov     ecx, r8d
    call    lfm3_vk_forward
    cmp     eax, 0xFFFFFFFF
    je      .err
    mov     r14d, eax
    inc     rbx
    jmp     .lp

.ok:
    mov     eax, r14d                   ; zero-extended uint32 -> int64 >= 0
    jmp     .ret
.err:
    mov     rax, -1
.ret:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Internal: uint32 stdio_select_next_token(uint32 vk_tok [edi], int cpu_logits [esi])
; ============================================================================
stdio_select_next_token:
    push    rbx                         ; 1 push(8) + ret(8) = 16 (16B aligned)
    vmovss  xmm0, [rel g_stdio_temp]
    vxorps  xmm1, xmm1, xmm1
    vucomiss xmm0, xmm1
    jbe     .greedy

    lea     rbx, [rel g_ctx]
    mov     rdi, [rbx + CTX_BUF_LOGITS]
    mov     rsi, [rbx + CTX_BUF_PROBS]
    mov     rdx, [rbx + CTX_VOCAB_SIZE]
    lea     rcx, [rel g_stdio_rng]
    vmovss  xmm0, [rel g_stdio_temp]
    vmovss  xmm1, [rel g_stdio_topp]
    call    sample_top_p
    pop     rbx
    ret

.greedy:
    test    esi, esi
    jz      .ret_vk
    lea     rbx, [rel g_ctx]
    mov     rdi, [rbx + CTX_BUF_LOGITS]
    mov     rsi, [rbx + CTX_VOCAB_SIZE]
    call    argmax_f32
    pop     rbx
    ret

.ret_vk:
    mov     eax, edi
    pop     rbx
    ret

; ============================================================================
; Internal: int64 read_stdin_exact(void *buf [rdi], uint64 len [rsi])
; Reads exactly len bytes from stdin (fd 0), retrying on EINTR (-4).
; Returns 0 on success, -1 on EOF or read error.
; ============================================================================
read_stdin_exact:
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13, rsi
.lp:
    test    r13, r13
    jz      .ok
    mov     eax, SYS_read
    xor     edi, edi
    mov     rsi, r12
    mov     rdx, r13
    syscall
    cmp     rax, -4                     ; EINTR
    je      .lp
    test    rax, rax
    jle     .err
    add     r12, rax
    sub     r13, rax
    jmp     .lp
.ok:
    xor     eax, eax
    pop     r13
    pop     r12
    ret
.err:
    mov     rax, -1
    pop     r13
    pop     r12
    ret

; ============================================================================
; Internal: (eax=last_tok, rdx=final_pos) stdio_prefill_with_stop(
;     const uint32 *tokens [rdi], uint64 start_idx [rsi], uint64 end_idx [rdx],
;     uint64 start_pos [rcx], uint32 copy_logits [r8d])
; Prefills tokens[start_idx..end_idx) with exact cut at g_serve_pf_stop +
; lfm3_vk_save_state(0) + pool_save_current.
; ============================================================================
stdio_prefill_with_stop:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                     ; 6 pushes(48) + 24 + ret(8) = 80 (16B aligned)

    mov     r13, rdi                    ; tokens
    mov     rbp, rsi                    ; idx
    mov     r12, rdx                    ; end_idx
    mov     rbx, rcx                    ; pos
    mov     [rsp + 0], r8d              ; copy_logits
    xor     r14d, r14d                  ; last_tok = 0

.lp:
    cmp     rbp, r12
    jae     .ok

    mov     r10, r12
    mov     r11, [rel g_serve_pf_stop]
    test    r11, r11
    jz      .end_ok
    cmp     rbp, r11
    jae     .end_ok
    mov     r10, r11
.end_ok:
    mov     r15, r10
    sub     r15, rbp
    cmp     r15, LFM3_BATCH_MAX
    jbe     .chunk_ok
    mov     r15d, LFM3_BATCH_MAX
.chunk_ok:
    xor     ecx, ecx
    xor     r8d, r8d
    lea     rax, [rbp + r15]
    cmp     rax, r12
    jne     .do_chunk
    mov     ecx, 1
    mov     r8d, [rsp + 0]
.do_chunk:
    lea     rdi, [r13 + rbp*4]
    mov     rbp, rax
    cmp     r15, 1
    je      .single

    mov     rsi, r15
    mov     rdx, rbx
    call    lfm3_vk_prefill_batch
    cmp     eax, 0xFFFFFFFF
    je      .err
    mov     r14d, eax
    add     rbx, r15
    jmp     .chk_stop

.single:
    mov     edi, [rdi]
    mov     rsi, rbx
    mov     edx, ecx
    mov     ecx, r8d
    call    lfm3_vk_forward
    cmp     eax, 0xFFFFFFFF
    je      .err
    mov     r14d, eax
    inc     rbx

.chk_stop:
    mov     rax, [rel g_serve_pf_stop]
    test    rax, rax
    jz      .lp
    cmp     rbx, rax
    jne     .lp
    xor     edi, edi
    call    lfm3_vk_save_state
    test    rax, rax
    jnz     .err
    mov     [rel g_ckpt0_len], rbx
    mov     qword [rel g_serve_pf_stop], 0
    mov     rdi, rbx
    call    pool_save_current
    jmp     .lp

.ok:
    mov     eax, r14d
    mov     rdx, rbx
    jmp     .ret
.err:
    mov     eax, 0xFFFFFFFF
    mov     rdx, rbx
.ret:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; 128-Session / 4 GiB LRU RAM Prefix-Cache Pool helpers
; ============================================================================
pool_free_all:
    push    rbx
    push    r12
    sub     rsp, 8                      ; 2 pushes(16) + 8 + ret(8) = 32 (16B aligned)
    lea     rbx, [rel g_pool]
    xor     r12d, r12d
.lp:
    cmp     r12d, POOL_MAX_SLOTS
    jae     .done
    mov     rdi, [rbx + 24]             ; map_ptr
    test    rdi, rdi
    jz      .next
    mov     rsi, [rbx + 16]             ; map_bytes
    call    sys_munmap
    mov     qword [rbx + 0], 0
    mov     qword [rbx + 8], 0
    mov     qword [rbx + 16], 0
    mov     qword [rbx + 24], 0
.next:
    add     rbx, POOL_SLOT_SIZE
    inc     r12d
    jmp     .lp
.done:
    mov     qword [rel g_pool_used_bytes], 0
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

pool_find_best:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    cld
    mov     r12, rdi                    ; prompt
    mov     r13, rsi                    ; max_lcp
    mov     r14, rdx                    ; best_pos = min_pos
    mov     r15, -1                     ; best_idx = -1
    lea     rbx, [rel g_pool]
    xor     r8d, r8d
.lp:
    cmp     r8d, POOL_MAX_SLOTS
    jae     .done
    mov     rcx, [rbx + 0]
    test    rcx, rcx
    jz      .next
    cmp     rcx, r14
    jbe     .next
    cmp     rcx, r13
    ja      .next
    mov     rsi, [rbx + 24]
    test    rsi, rsi
    jz      .next
    mov     rdi, r12
    mov     r9, rcx
    repe    cmpsd
    jne     .next
    mov     r14, r9
    mov     r15, r8
.next:
    add     rbx, POOL_SLOT_SIZE
    inc     r8d
    jmp     .lp
.done:
    mov     rax, r15
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

pool_save_current:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8                      ; 6 pushes(48) + 8 + ret(8) = 64 (16B aligned)
    cld

    mov     r12, rdi                    ; pos
    cmp     r12, POOL_MIN_SAVE_TOKS
    jb      .ret
    cmp     r12, LFM3_MAX_PROMPT_TOKS
    ja      .ret

    ; 1. Dedup: refresh LRU tick if exact same (len, toks) already cached
    lea     rbx, [rel g_pool]
    xor     r8d, r8d
.dedup_lp:
    cmp     r8d, POOL_MAX_SLOTS
    jae     .calc_sz
    cmp     [rbx + 0], r12
    jne     .dedup_next
    mov     rsi, [rbx + 24]
    test    rsi, rsi
    jz      .dedup_next
    lea     rdi, [rel g_cached_toks]
    mov     rcx, r12
    repe    cmpsd
    jne     .dedup_next
    inc     qword [rel g_pool_tick]
    mov     rax, [rel g_pool_tick]
    mov     [rbx + 8], rax
    jmp     .ret
.dedup_next:
    add     rbx, POOL_SLOT_SIZE
    inc     r8d
    jmp     .dedup_lp

.calc_sz:
    mov     rdi, r12
    call    lfm3_vk_snapshot_size
    mov     rcx, r12
    shl     rcx, 2
    add     rax, rcx
    add     rax, 4095
    and     rax, -4096
    mov     r13, rax
    mov     rdx, POOL_MAX_BYTES
    cmp     r13, rdx
    ja      .ret

.evict_check:
    mov     rax, [rel g_pool_used_bytes]
    add     rax, r13
    mov     rdx, POOL_MAX_BYTES
    cmp     rax, rdx
    ja      .do_evict

    lea     rbx, [rel g_pool]
    xor     r14d, r14d
.find_free:
    cmp     r14d, POOL_MAX_SLOTS
    jae     .do_evict
    cmp     qword [rbx + 0], 0
    je      .alloc_slot
    add     rbx, POOL_SLOT_SIZE
    inc     r14d
    jmp     .find_free

.do_evict:
    lea     rbp, [rel g_pool]
    xor     r8d, r8d
    mov     r9, -1
    mov     r10, -1
.evict_scan:
    cmp     r8d, POOL_MAX_SLOTS
    jae     .evict_victim
    cmp     qword [rbp + 0], 0
    je      .evict_next
    mov     rax, [rbp + 8]
    cmp     rax, r10
    jae     .evict_next
    mov     r10, rax
    mov     r9, rbp
.evict_next:
    add     rbp, POOL_SLOT_SIZE
    inc     r8d
    jmp     .evict_scan

.evict_victim:
    cmp     r9, -1
    je      .ret
    mov     rdi, [r9 + 24]
    mov     rsi, [r9 + 16]
    push    r9
    sub     rsp, 8
    call    sys_munmap
    add     rsp, 8
    pop     r9
    mov     rax, [r9 + 16]
    sub     [rel g_pool_used_bytes], rax
    mov     qword [r9 + 0], 0
    mov     qword [r9 + 8], 0
    mov     qword [r9 + 16], 0
    mov     qword [r9 + 24], 0
    jmp     .evict_check

.alloc_slot:
    mov     rdi, r13
    call    sys_mmap_anon
    cmp     rax, -4096
    ja      .ret
    mov     r15, rax

    mov     rdi, r15
    lea     rsi, [rel g_cached_toks]
    mov     rcx, r12
    rep     movsd

    lea     rdi, [r15 + r12*4]
    mov     rsi, r12
    call    lfm3_vk_export_snapshot
    test    rax, rax
    jz      .commit_slot

    mov     rdi, r15
    mov     rsi, r13
    call    sys_munmap
    jmp     .ret

.commit_slot:
    inc     qword [rel g_pool_tick]
    mov     rax, [rel g_pool_tick]
    mov     [rbx + 0], r12
    mov     [rbx + 8], rax
    mov     [rbx + 16], r13
    mov     [rbx + 24], r15
    add     [rel g_pool_used_bytes], r13

.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; int64 lfm3_run_serve_stdio(uint64 ctx_len [rdi])
; Binary framed stdin/stdout daemon protocol v2 with 2 VRAM checkpoint slots +
; 128-session / 4 GiB LRU RAM prefix-cache pool (for scripts/serve_lfm3_vk.py).
; Returns 0 on clean EOF/exit frame, -1 on Vulkan runtime error.
; ============================================================================
lfm3_run_serve_stdio:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8                      ; 6 pushes(48) + 8 + ret(8) = 64 (16B aligned)
    cld

    lea     rbp, [rel g_ctx]
    mov     qword [rel g_cached_len], 0
    mov     qword [rel g_ckpt0_len], 0
    mov     qword [rel g_ckpt1_len], 0

    ; Send ready banner (protocol v2)
    mov     dword [rel g_serve_resp], 0x334D464C
    mov     dword [rel g_serve_resp + 4], 2
    mov     edi, 1
    lea     rsi, [rel g_serve_resp]
    mov     edx, 8
    call    sys_write_all
    test    rax, rax
    js      .exit_ok

.serve_lp:
    lea     rdi, [rel g_serve_hdr]
    mov     esi, 28
    call    read_stdin_exact
    test    rax, rax
    js      .exit_ok

    mov     eax, [rel g_serve_hdr]      ; magic
    test    eax, eax
    jz      .exit_ok
    cmp     eax, 0x334D464C
    jne     .exit_ok

    mov     eax, [rel g_serve_hdr + 4]  ; n_segments
    cmp     eax, 65536
    ja      .exit_ok
    mov     [rel g_serve_nseg], eax

    mov     eax, [rel g_serve_hdr + 8]  ; max_tok
    test    eax, eax
    jnz     .serve_max_ok
    mov     eax, 1
.serve_max_ok:
    mov     [rel g_stdio_max_tok], rax

    ; Sanitize temp_bits: negative, NaN, or Inf -> 0.0f
    mov     eax, [rel g_serve_hdr + 12]
    test    eax, 0x80000000
    jnz     .serve_temp_zero
    mov     ecx, eax
    and     ecx, 0x7FFFFFFF
    cmp     ecx, 0x7F800000
    jb      .serve_temp_ok
.serve_temp_zero:
    xor     eax, eax
.serve_temp_ok:
    mov     [rel g_stdio_temp], eax

    ; Sanitize topp_bits: <= 0.0f, > 1.0f, NaN, or Inf -> 1.0f
    mov     eax, [rel g_serve_hdr + 16]
    test    eax, 0x80000000
    jnz     .serve_topp_one
    test    eax, eax
    jz      .serve_topp_one
    cmp     eax, 0x3F800000
    jbe     .serve_topp_ok
.serve_topp_one:
    mov     eax, 0x3F800000
.serve_topp_ok:
    mov     [rel g_stdio_topp], eax

    mov     eax, [rel g_serve_hdr + 20] ; seed
    test    eax, eax
    jnz     .serve_seed_ok
    mov     rax, 0x9E3779B97F4A7C15
.serve_seed_ok:
    mov     [rel g_stdio_rng], rax

    mov     eax, [rel g_serve_hdr + 24] ; ckpt_hint_segs
    mov     [rel g_serve_hint_segs], eax
    mov     qword [rel g_serve_hint_toks], 0

    mov     rax, [rbp + CTX_MAX_SEQ]
    cmp     rax, LFM3_MAX_PROMPT_TOKS
    jbe     .serve_lim_ok
    mov     rax, LFM3_MAX_PROMPT_TOKS
.serve_lim_ok:
    mov     [rel g_serve_lim], rax

    xor     r12, r12                    ; n_prompt = 0
    xor     r13d, r13d                  ; seg_idx = 0
    xor     r14d, r14d                  ; bad_req = 0

.serve_seg_lp:
    cmp     r13d, [rel g_serve_nseg]
    jae     .serve_seg_done

    lea     rdi, [rel g_serve_seg]
    mov     esi, 8
    call    read_stdin_exact
    test    rax, rax
    js      .exit_ok

    mov     eax, [rel g_serve_seg]
    mov     ebx, [rel g_serve_seg + 4]

    test    eax, eax
    jz      .serve_seg_tok
    cmp     eax, 1
    je      .serve_seg_txt
    jmp     .exit_ok

.serve_seg_tok:
    cmp     rbx, [rbp + CTX_VOCAB_SIZE]
    jae     .serve_seg_bad
    cmp     r12, [rel g_serve_lim]
    jae     .serve_seg_bad
    test    r14d, r14d
    jnz     .serve_seg_next
    mov     rax, [rbp + CTX_BUF_PROMPT]
    mov     [rax + r12*4], ebx
    inc     r12
    jmp     .serve_seg_next

.serve_seg_txt:
    cmp     rbx, 8192
    ja      .exit_ok
    test    rbx, rbx
    jz      .serve_seg_next
    lea     rdi, [rel g_seg_buf]
    mov     rsi, rbx
    call    read_stdin_exact
    test    rax, rax
    js      .exit_ok
    test    r14d, r14d
    jnz     .serve_seg_next
    lea     rdi, [rel g_seg_buf]
    mov     rsi, rbx
    lea     rdx, [rel g_seg_toks]
    mov     ecx, 8192
    call    tok_encode_bpe
    mov     rcx, [rel g_serve_lim]
    sub     rcx, r12
    cmp     rax, rcx
    ja      .serve_seg_bad
    test    rax, rax
    jz      .serve_seg_next
    lea     rsi, [rel g_seg_toks]
    mov     rdi, [rbp + CTX_BUF_PROMPT]
    lea     rdi, [rdi + r12*4]
    mov     rcx, rax
    rep     movsd
    add     r12, rax
    jmp     .serve_seg_next

.serve_seg_bad:
    mov     r14d, 1
.serve_seg_next:
    inc     r13d
    cmp     r13d, [rel g_serve_hint_segs]
    jne     .serve_seg_lp
    test    r14d, r14d
    jnz     .serve_seg_lp
    mov     [rel g_serve_hint_toks], r12
    jmp     .serve_seg_lp

.serve_seg_done:
    test    r14d, r14d
    jnz     .serve_prompt_err
    test    r12, r12
    jz      .serve_prompt_err
    cmp     r12, [rbp + CTX_MAX_SEQ]
    jae     .serve_prompt_err

    ; Longest common prefix with g_cached_toks[0..g_cached_len)
    mov     r8, r12
    dec     r8
    mov     rcx, [rel g_cached_len]
    cmp     rcx, r8
    jbe     .lcp_cap_ok
    mov     rcx, r8
.lcp_cap_ok:
    mov     rsi, [rbp + CTX_BUF_PROMPT]
    lea     rdi, [rel g_cached_toks]
    xor     rax, rax
.lcp_lp:
    cmp     rax, rcx
    jae     .lcp_done
    mov     edx, [rsi + rax*4]
    cmp     edx, [rdi + rax*4]
    jne     .lcp_done
    inc     rax
    jmp     .lcp_lp
.lcp_done:
    xor     rbx, rbx                    ; best_pos = 0
    xor     r13d, r13d                  ; best_mode = 0

    mov     rcx, [rel g_ckpt0_len]
    test    rcx, rcx
    jz      .chk_ckpt1
    cmp     rcx, rax
    ja      .chk_ckpt1
    mov     rbx, rcx
    mov     r13d, 1

.chk_ckpt1:
    mov     rcx, [rel g_ckpt1_len]
    test    rcx, rcx
    jz      .chk_live
    cmp     rcx, rax
    ja      .chk_live
    cmp     rcx, rbx
    jbe     .chk_live
    mov     rbx, rcx
    mov     r13d, 2

.chk_live:
    mov     rcx, [rel g_cached_len]
    test    rcx, rcx
    jz      .chk_pool
    cmp     rcx, rax
    ja      .chk_pool
    cmp     rcx, rbx
    jbe     .chk_pool
    mov     rbx, rcx
    mov     r13d, 3

.chk_pool:
    mov     rdi, [rbp + CTX_BUF_PROMPT]
    mov     rsi, r8
    mov     rdx, rbx
    call    pool_find_best
    test    rax, rax
    js      .apply_cache
    mov     [rel g_serve_pool_hit], rax
    imul    rcx, rax, POOL_SLOT_SIZE
    lea     rdx, [rel g_pool]
    mov     rbx, [rdx + rcx + 0]
    mov     r13d, 4

.apply_cache:
    cmp     r13d, 4
    je      .do_load_pool
    cmp     r13d, 3
    je      .cache_ready
    cmp     r13d, 2
    je      .do_load_1
    cmp     r13d, 1
    je      .do_load_0

    call    lfm3_vk_reset_state
    test    rax, rax
    jnz     .exit_err
    mov     qword [rel g_ckpt0_len], 0
    mov     qword [rel g_ckpt1_len], 0
    mov     qword [rel g_cached_len], 0
    xor     rbx, rbx
    jmp     .cache_ready

.do_load_0:
    xor     edi, edi
    call    lfm3_vk_load_state
    test    rax, rax
    jnz     .exit_err
    jmp     .cache_ready

.do_load_1:
    mov     edi, 1
    call    lfm3_vk_load_state
    test    rax, rax
    jnz     .exit_err
    jmp     .cache_ready

.do_load_pool:
    mov     rax, [rel g_serve_pool_hit]
    imul    rcx, rax, POOL_SLOT_SIZE
    lea     r10, [rel g_pool]
    add     r10, rcx
    mov     r11, [r10 + 24]
    lea     rdi, [r11 + rbx*4]
    mov     rsi, rbx
    push    r10
    push    r11
    call    lfm3_vk_import_snapshot
    pop     r11
    pop     r10
    test    rax, rax
    jnz     .exit_err
    inc     qword [rel g_pool_tick]
    mov     rax, [rel g_pool_tick]
    mov     [r10 + 8], rax
    mov     rsi, r11
    lea     rdi, [rel g_cached_toks]
    mov     rcx, rbx
    rep     movsd
    mov     qword [rel g_ckpt0_len], 0
    mov     qword [rel g_ckpt1_len], 0

.cache_ready:
    cmp     [rel g_ckpt0_len], rbx
    jbe     .inv_ck1
    mov     qword [rel g_ckpt0_len], 0
.inv_ck1:
    cmp     [rel g_ckpt1_len], rbx
    jbe     .copy_cached_toks
    mov     qword [rel g_ckpt1_len], 0

.copy_cached_toks:
    mov     rcx, r12
    sub     rcx, rbx
    mov     rsi, [rbp + CTX_BUF_PROMPT]
    lea     rsi, [rsi + rbx*4]
    lea     rdi, [rel g_cached_toks]
    lea     rdi, [rdi + rbx*4]
    rep     movsd
    mov     [rel g_cached_len], rbx

    ; Send OK response header (12 bytes): [status=0, n_prompt, n_cached=rbx]
    mov     dword [rel g_serve_resp], 0
    mov     [rel g_serve_resp + 4], r12d
    mov     [rel g_serve_resp + 8], ebx
    mov     edi, 1
    lea     rsi, [rel g_serve_resp]
    mov     edx, 12
    call    sys_write_all
    test    rax, rax
    js      .exit_ok

    ; Determine CPU sampling flag (r15d = 1 iff g_stdio_temp > 0.0f)
    xor     r15d, r15d
    vmovss  xmm0, [rel g_stdio_temp]
    vxorps  xmm1, xmm1, xmm1
    vucomiss xmm0, xmm1
    jbe     .serve_pf_plan
    mov     r15d, 1

.serve_pf_plan:
    mov     rax, [rel g_serve_hint_toks]
    cmp     rax, rbx
    jbe     .serve_pf_no_hint
    cmp     rax, r12
    jae     .serve_pf_no_hint
    mov     [rel g_serve_pf_stop], rax
    jmp     .serve_pf_init
.serve_pf_no_hint:
    mov     qword [rel g_serve_pf_stop], 0

.serve_pf_init:
    mov     rdi, [rbp + CTX_BUF_PROMPT]
    mov     rsi, rbx
    mov     rdx, r12
    mov     rcx, rbx
    mov     r8d, r15d
    call    stdio_prefill_with_stop
    cmp     eax, 0xFFFFFFFF
    je      .exit_err
    mov     r14d, eax
    mov     rbx, rdx

.serve_gen_init:
    mov     [rel g_cached_len], rbx
    cmp     rbx, LFM3_MAX_PROMPT_TOKS
    ja      .serve_gen_sel
    cmp     rbx, [rel g_ckpt0_len]
    jbe     .serve_gen_sel
    mov     edi, 1
    call    lfm3_vk_save_state
    test    rax, rax
    jnz     .exit_err
    mov     [rel g_ckpt1_len], rbx
    mov     rdi, rbx
    call    pool_save_current
.serve_gen_sel:
    mov     edi, r14d
    mov     esi, r15d
    call    stdio_select_next_token
    mov     r14d, eax
    xor     r13, r13                    ; gen_count = 0

.serve_gen_lp:
    cmp     r13, [rel g_stdio_max_tok]
    jae     .serve_end_len
    cmp     rbx, [rbp + CTX_MAX_SEQ]
    jae     .serve_end_ctx
    cmp     r14d, [rbp + CTX_EOS_1]
    je      .serve_end_stop
    cmp     r14d, [rbp + CTX_EOS_2]
    je      .serve_end_stop
    cmp     r14d, LFM3_TOK_IM_END
    je      .serve_end_stop

    xor     r8, r8
    xor     r9, r9
    mov     eax, r14d
    cmp     rax, [rbp + CTX_VOCAB_SIZE]
    jae     .serve_tok_hdr
    mov     rcx, [rbp + CTX_TOK_OFFS_PTR]
    mov     edx, [rcx + rax*4]
    mov     r8d, [rcx + rax*4 + 4]
    sub     r8, rdx
    mov     r9, [rbp + CTX_TOK_BYTES_PTR]
    add     r9, rdx

.serve_tok_hdr:
    mov     [rel g_serve_resp], r14d
    mov     [rel g_serve_resp + 4], r8d
    push    r8
    push    r9
    mov     edi, 1
    lea     rsi, [rel g_serve_resp]
    mov     edx, 8
    call    sys_write_all
    pop     r9
    pop     r8
    test    rax, rax
    js      .exit_ok
    test    r8, r8
    jz      .serve_tok_next
    mov     edi, 1
    mov     rsi, r9
    mov     rdx, r8
    call    sys_write_all
    test    rax, rax
    js      .exit_ok

.serve_tok_next:
    cmp     rbx, LFM3_MAX_PROMPT_TOKS
    jae     .serve_tok_fwd
    lea     rax, [rel g_cached_toks]
    mov     [rax + rbx*4], r14d
.serve_tok_fwd:
    inc     r13
    mov     edi, r14d
    mov     rsi, rbx
    mov     edx, 1
    mov     ecx, r15d
    call    lfm3_vk_forward
    cmp     eax, 0xFFFFFFFF
    je      .exit_err
    mov     edi, eax
    mov     esi, r15d
    call    stdio_select_next_token
    mov     r14d, eax
    inc     rbx
    jmp     .serve_gen_lp

.serve_end_stop:
    cmp     rbx, [rbp + CTX_MAX_SEQ]
    jae     .serve_stop_save
    cmp     rbx, LFM3_MAX_PROMPT_TOKS
    jae     .serve_stop_save
    lea     rax, [rel g_cached_toks]
    mov     dword [rax + rbx*4], LFM3_TOK_IM_END
    mov     edi, LFM3_TOK_IM_END
    mov     rsi, rbx
    xor     edx, edx
    xor     ecx, ecx
    call    lfm3_vk_forward
    cmp     eax, 0xFFFFFFFF
    je      .exit_err
    inc     rbx
.serve_stop_save:
    xor     r12d, r12d
    jmp     .serve_save_turn

.serve_end_len:
    mov     r12d, 1
    jmp     .serve_save_turn

.serve_end_ctx:
    mov     r12d, 2

.serve_save_turn:
    mov     [rel g_cached_len], rbx

.serve_send_end:
    mov     dword [rel g_serve_resp], 0xFFFFFFFF
    mov     [rel g_serve_resp + 4], r12d
    mov     edi, 1
    lea     rsi, [rel g_serve_resp]
    mov     edx, 8
    call    sys_write_all
    test    rax, rax
    js      .exit_ok
    jmp     .serve_lp

.serve_prompt_err:
    mov     dword [rel g_serve_resp], 1
    mov     [rel g_serve_resp + 4], r12d
    mov     dword [rel g_serve_resp + 8], 0
    mov     edi, 1
    lea     rsi, [rel g_serve_resp]
    mov     edx, 12
    call    sys_write_all
    test    rax, rax
    js      .exit_ok
    jmp     .serve_lp

.exit_ok:
    call    pool_free_all
    xor     eax, eax
    jmp     .done
.exit_err:
    call    pool_free_all
    mov     rax, -1
.done:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

section .rodata
s_user_nl:          db "user", 10, 0
s_asst_nl:          db "assistant", 10, 0
s_nl:               db 10, 0

section .bss
alignb 8
g_stdio_max_tok:    resq 1
g_stdio_rng:        resq 1
g_serve_lim:        resq 1
g_serve_hint_toks:  resq 1
g_serve_pf_stop:    resq 1
g_cached_len:       resq 1
g_ckpt0_len:        resq 1
g_ckpt1_len:        resq 1
g_pool_tick:        resq 1
g_pool_used_bytes:  resq 1
g_serve_pool_hit:   resq 1
g_stdio_temp:       resd 1
g_stdio_topp:       resd 1
g_serve_nseg:       resd 1
g_serve_hint_segs:  resd 1
g_serve_hdr:        resd 7
g_serve_seg:        resd 2
g_serve_resp:       resd 3

alignb 64
g_seg_buf:          resb 8192
g_seg_toks:         resd 8192
g_cached_toks:      resd LFM3_MAX_PROMPT_TOKS
g_pool:             resb POOL_MAX_SLOTS * POOL_SLOT_SIZE

section .note.GNU-stack noalloc noexec nowrite progbits
