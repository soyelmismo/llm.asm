; ============================================================================
; tokenizer.asm — Pure x86-64 BPE Encoder, UTF-8 Decoder & Qwen3 Chat Template
;
; Uses the pre-built Fibonacci-hashed open-addressing merge table directly
; from the mmap'd .asmbin file (zero heap allocations, zero libc).
; ============================================================================

bits 64
default rel

%include "constants.inc"

extern g_ctx
extern sys_write_all
extern str_len

section .text

global tok_encode_bpe
global tok_encode_bpe_v2
global tok_build_chat_prompt
global tok_write_stdout
global tok_lookup_bytes
global tok_find_exact

; ----------------------------------------------------------------------------
; uint64 tok_encode_bpe(const uint8 *text [rdi], uint64 len [rsi],
;                       uint32 *out_toks [rdx], uint64 max_toks [rcx]) -> rax
; v1 merge table: shift = HT_SHIFT (45), key = (a<<32)|b, empty_rank = 0xFFFFFFFF
; ----------------------------------------------------------------------------
tok_encode_bpe:
    mov     r8d, HT_SHIFT
    mov     r9d, HT_EMPTY_RANK
    jmp     tok_encode_bpe_v2.bpe_common

; ----------------------------------------------------------------------------
; uint64 tok_encode_bpe_v2(const uint8 *text [rdi], uint64 len [rsi],
;                          uint32 *out_toks [rdx], uint64 max_toks [rcx],
;                          uint64 ht_shift [r8]) -> rax
; v2 merge table: variable ht_shift, entry {u32 a, u32 b, u32 merged, u32 rank},
; empty_rank = 0. Falls straight through into shared BPE body.
; ----------------------------------------------------------------------------
tok_encode_bpe_v2:
    xor     r9d, r9d                    ; empty_rank = 0 (v2 mode)
.bpe_common:
    ; Fast O(N) chunking when len > 64: splits before ASCII space (0x20) or
    ; after newline (0x0A) so BPE word-leading-space merges stay intact while
    ; avoiding O(N^2) scans and avoiding pre-BPE truncation on 256K prompts.
    cmp     rsi, 64
    jbe     .bpe_single

    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                     ; 6 pushes(48) + 40 + ret(8) = 96 -> 16B aligned

    mov     r12, rdi                    ; text_base
    mov     r13, rsi                    ; total_len
    mov     r14, rdx                    ; out_toks_base
    mov     r15, rcx                    ; max_toks
    mov     [rsp + 0], r8               ; ht_shift
    mov     [rsp + 8], r9d              ; empty_rank
    xor     ebx, ebx                    ; pos = 0
    xor     ebp, ebp                    ; out_cnt = 0

.chunk_lp:
    cmp     rbx, r13
    jae     .chunk_done
    cmp     rbp, r15
    jae     .chunk_done

    mov     rax, r13
    sub     rax, rbx                    ; rem_bytes
    mov     rcx, r15
    sub     rcx, rbp                    ; rem_toks
    mov     rdx, 64
    cmp     rax, rdx
    jb      .c_use_rem
    mov     rax, rdx
.c_use_rem:
    cmp     rax, rcx
    jbe     .c_cap_ok
    mov     rax, rcx                    ; max_chunk = min(rem_bytes, 64, rem_toks)
.c_cap_ok:
    ; If this chunk reaches end of input, take it whole
    lea     rsi, [rbx + rax]
    cmp     rsi, r13
    jae     .c_do_encode

    ; Scan backward from k = max_chunk - 1 down to 1 for ' ' or '\n'
    lea     rsi, [r12 + rbx]
    mov     rcx, rax
    dec     rcx
.c_scan:
    cmp     rcx, 1
    jb      .c_utf8_back                ; no delimiter -> avoid splitting UTF-8
    movzx   edx, byte [rsi + rcx]
    cmp     dl, 0x20                    ; space -> split BEFORE space
    je      .c_split_before
    cmp     dl, 0x0A                    ; newline -> split AFTER newline
    je      .c_split_after
    dec     rcx
    jmp     .c_scan

.c_split_before:
    mov     rax, rcx
    jmp     .c_do_encode
.c_split_after:
    lea     rax, [rcx + 1]
    jmp     .c_do_encode

.c_utf8_back:
    cmp     rax, 1
    jbe     .c_do_encode
    movzx   edx, byte [rsi + rax]
    and     dl, 0xC0
    cmp     dl, 0x80
    jne     .c_do_encode
    dec     rax
    jmp     .c_utf8_back

.c_do_encode:
    mov     [rsp + 16], rax             ; save chunk_len
    lea     rdi, [r12 + rbx]            ; chunk text ptr
    mov     rsi, rax                    ; chunk_len
    lea     rdx, [r14 + rbp*4]          ; out_toks + out_cnt*4
    mov     rcx, r15
    sub     rcx, rbp                    ; rem_toks
    mov     r8,  [rsp + 0]              ; ht_shift
    mov     r9d, [rsp + 8]              ; empty_rank
    call    .bpe_single
    add     rbp, rax                    ; out_cnt += n_toks
    add     rbx, [rsp + 16]             ; pos += chunk_len
    jmp     .chunk_lp

.chunk_done:
    mov     rax, rbp
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

.bpe_single:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                     ; 6 pushes (48) + 24 + ret(8) = 80 -> 16B aligned

    mov     [rsp + 0], r8               ; ht_shift
    mov     [rsp + 8], r9d              ; empty_rank (0xFFFFFFFF=v1, 0=v2)

    test    rcx, rcx
    jz      .ret_zero
    cmp     rsi, rcx
    jbe     .len_ok
    mov     rsi, rcx
.len_ok:
    test    rsi, rsi
    jz      .ret_zero

    lea     r12, [rel g_ctx]
    mov     r8,  [r12 + CTX_B2T_PTR]    ; uint32 byte_to_tok[256]
    mov     r13, [r12 + CTX_HT_PTR]     ; MergeEntry[ht_size]
    mov     r14, [r12 + CTX_HT_MASK]    ; ht_size - 1
    mov     r15, rdx                    ; out_toks
    mov     rbx, rsi                    ; n = len

    ; Step 1: map each raw UTF-8 byte -> single-byte base token ID
    xor     eax, eax
.map_lp:
    cmp     rax, rbx
    jae     .bpe_loop
    movzx   ecx, byte [rdi + rax]
    mov     ecx, [r8 + rcx*4]
    mov     [r15 + rax*4], ecx
    inc     rax
    jmp     .map_lp

    ; Step 2: Greedy lowest-rank BPE merge loop
.bpe_loop:
    cmp     rbx, 2
    jb      .done

    mov     ebp, HT_EMPTY_RANK          ; best_rank = 0xFFFFFFFF
    mov     r9, -1                      ; best_idx = -1
    xor     r10d, r10d                  ; best_merged = 0

    lea     r11, [rbx - 1]              ; limit = n - 1
    xor     ecx, ecx                    ; i = 0
    mov     rsi, FIB_MULT_64            ; Fibonacci multiplier
.scan_lp:
    cmp     rcx, r11
    jae     .scan_done

    ; key = ((uint64)toks[i] << 32) | toks[i + 1]
    mov     eax, [r15 + rcx*4]
    shl     rax, 32
    mov     edx, [r15 + rcx*4 + 4]
    or      rax, rdx                    ; rax = hash key

    ; slot = ((key * FIB_MULT_64) >> ht_shift) & ht_mask
    mov     rdx, rax
    imul    rdx, rsi
    mov     [rsp + 16], rcx             ; preserve i across cl shift
    mov     cl, byte [rsp + 0]
    shr     rdx, cl
    mov     rcx, [rsp + 16]
    and     rdx, r14                    ; clamp initial slot to ht_mask
    mov     r12, rdx                    ; save start_slot to bound probe

    ; v2 stores {u32 a, u32 b} = (b<<32)|a = rol(key, 32)
    cmp     dword [rsp + 8], 0
    jne     .probe_lp
    rol     rax, 32

.probe_lp:
    mov     rdi, rdx
    shl     rdi, 4                      ; slot * 16 bytes
    mov     r8d, [r13 + rdi + HT_RANK]
    cmp     r8d, [rsp + 8]
    je      .scan_next                  ; empty slot -> pair not in merge table
    cmp     [r13 + rdi + HT_KEY], rax
    je      .found_pair
    inc     rdx
    and     rdx, r14                    ; (slot + 1) & ht_mask
    cmp     rdx, r12
    je      .scan_next                  ; wrapped full table
    jmp     .probe_lp

.found_pair:
    cmp     r8d, ebp                    ; rank < best_rank?
    jae     .scan_next
    mov     ebp, r8d
    mov     r9, rcx
    mov     r10d, [r13 + rdi + HT_MERGED]

.scan_next:
    inc     rcx
    jmp     .scan_lp

.scan_done:
    cmp     r9, 0
    jl      .done                       ; no mergeable pair found!

    ; Apply best merge: toks[best_idx] = best_merged, shift tail left by 1
    mov     [r15 + r9*4], r10d
    lea     rcx, [r9 + 1]
    lea     rdx, [rbx - 1]
.shift_lp:
    cmp     rcx, rdx
    jae     .shift_done
    mov     eax, [r15 + rcx*4 + 4]
    mov     [r15 + rcx*4], eax
    inc     rcx
    jmp     .shift_lp
.shift_done:
    dec     rbx
    jmp     .bpe_loop

.ret_zero:
    xor     eax, eax
    jmp     .exit
.done:
    mov     rax, rbx
.exit:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; uint64 tok_build_chat_prompt(const char *prompt, uint32 *out_toks,
;                              uint64 max_toks, int raw_mode, int think_mode)
; rdi = prompt, rsi = out_toks, rdx = max_toks, rcx = raw_mode, r8 = think_mode
; Returns total number of tokens written to out_toks.
; ----------------------------------------------------------------------------
tok_build_chat_prompt:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15                         ; 5 pushes -> 16B aligned

    mov     r12, rdi                    ; prompt
    mov     r13, rsi                    ; out_toks
    mov     r14, rdx                    ; max_toks
    mov     r15, rcx                    ; raw_mode
    mov     rbx, r8                     ; think_mode

    mov     rdi, r12
    call    str_len                     ; rax = prompt byte length

    test    r15, r15
    jz      .chat_mode

    ; Raw mode: encode prompt directly without chat tags
    mov     rdi, r12
    mov     rsi, rax
    mov     rdx, r13
    mov     rcx, r14
    call    tok_encode_bpe
    jmp     .done

.chat_mode:
    cmp     r14, 16
    jb      .ret_zero
    ; Prefix: <|im_start|> user \n  (3 tokens)
    mov     dword [r13 + 0], TOK_IM_START
    mov     dword [r13 + 4], TOK_USER
    mov     dword [r13 + 8], TOK_NL

    ; Encode user message into out_toks + 3
    mov     rdi, r12
    mov     rsi, rax
    lea     rdx, [r13 + 12]
    lea     rcx, [r14 - 16]
    call    tok_encode_bpe
    lea     rcx, [rax + 3]              ; current count

    ; Suffix: <|im_end|> \n <|im_start|> assistant \n (5 tokens)
    mov     dword [r13 + rcx*4 + 0],  TOK_IM_END
    mov     dword [r13 + rcx*4 + 4],  TOK_NL
    mov     dword [r13 + rcx*4 + 8],  TOK_IM_START
    mov     dword [r13 + rcx*4 + 12], TOK_ASSISTANT
    mov     dword [r13 + rcx*4 + 16], TOK_NL
    add     rcx, 5

    ; If think_mode == 0, append empty think block: <think>\n\n</think>\n\n (4 tokens)
    test    rbx, rbx
    jnz     .ret_cnt
    mov     dword [r13 + rcx*4 + 0],  TOK_THINK_START
    mov     dword [r13 + rcx*4 + 4],  TOK_NL2
    mov     dword [r13 + rcx*4 + 8],  TOK_THINK_END
    mov     dword [r13 + rcx*4 + 12], TOK_NL2
    add     rcx, 4
    jmp     .ret_cnt

.ret_zero:
    xor     eax, eax
    jmp     .done
.ret_cnt:
    mov     rax, rcx
.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void tok_write_stdout(uint32 token_id)
; rdi = token_id -> writes raw UTF-8 token bytes directly to stdout (fd=1).
; ----------------------------------------------------------------------------
tok_write_stdout:
    mov     edi, edi                    ; zero-extend uint32 token_id
    lea     rax, [rel g_ctx]
    cmp     rdi, [rax + CTX_VOCAB_SIZE]
    jae     .ret
    mov     rcx, [rax + CTX_TOK_OFFS_PTR]
    mov     edx, [rcx + rdi*4]          ; start offset
    mov     r8d, [rcx + rdi*4 + 4]      ; end offset
    cmp     r8, rdx
    jbe     .ret
    sub     r8, rdx                     ; byte length
    mov     rsi, [rax + CTX_TOK_BYTES_PTR]
    add     rsi, rdx                    ; buf ptr
    mov     edi, 1                      ; stdout
    mov     rdx, r8                     ; len
    jmp     sys_write_all               ; tail call!
.ret:
    ret

; ----------------------------------------------------------------------------
; (const char *ptr [rax], uint64 len [rdx]) tok_lookup_bytes(uint32 tok_id [edi])
; Validates tok_id < g_ctx.vocab_size and non-NULL table pointers.
; Returns rax=0, rdx=0 if out of range, NULL pointers, or end < start.
; ----------------------------------------------------------------------------
tok_lookup_bytes:
    mov     edi, edi                    ; zero-extend uint32 tok_id
    lea     rcx, [rel g_ctx]
    cmp     rdi, [rcx + CTX_VOCAB_SIZE]
    jae     .invalid
    mov     r8, [rcx + CTX_TOK_OFFS_PTR]
    test    r8, r8
    jz      .invalid
    mov     r9, [rcx + CTX_TOK_BYTES_PTR]
    test    r9, r9
    jz      .invalid
    mov     eax, [r8 + rdi*4]           ; start offset (zero-extended)
    mov     edx, [r8 + rdi*4 + 4]       ; end offset (zero-extended)
    cmp     rdx, rax
    jb      .invalid
    sub     rdx, rax                    ; len = end - start
    add     rax, r9                     ; ptr = bytes_ptr + start
    ret
.invalid:
    xor     eax, eax
    xor     edx, edx
    ret

; ----------------------------------------------------------------------------
; int64 tok_find_exact(const char *str [rdi], uint64 len [rsi]) -> rax
; Linear scan over g_ctx.{CTX_TOK_OFFS_PTR, CTX_TOK_BYTES_PTR, CTX_VOCAB_SIZE}.
; Returns exact matching tok_id (0..vocab-1), or -1 if not found.
; Leaf function, preserves callee-saved registers, 100% AVX1-safe.
; ----------------------------------------------------------------------------
tok_find_exact:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15

    test    rdi, rdi
    jz      .not_found
    test    rsi, rsi
    jz      .not_found

    lea     rax, [rel g_ctx]
    mov     r12, [rax + CTX_VOCAB_SIZE]
    test    r12, r12
    jz      .not_found
    mov     r13, [rax + CTX_TOK_OFFS_PTR]
    test    r13, r13
    jz      .not_found
    mov     r14, [rax + CTX_TOK_BYTES_PTR]
    test    r14, r14
    jz      .not_found

    xor     ebx, ebx                    ; tok_id = 0
.scan_lp:
    cmp     rbx, r12
    jae     .not_found
    mov     eax, [r13 + rbx*4]          ; start offset
    mov     edx, [r13 + rbx*4 + 4]      ; end offset
    cmp     rdx, rax
    jb      .scan_next
    sub     rdx, rax                    ; tok_len
    cmp     rdx, rsi
    jne     .scan_next

    ; Exact byte-by-byte compare: str[0..len-1] vs tok_bytes[start..end-1]
    lea     r8, [r14 + rax]
    xor     r9d, r9d
.cmp_lp:
    cmp     r9, rsi
    jae     .found
    movzx   r10d, byte [rdi + r9]
    movzx   r11d, byte [r8 + r9]
    cmp     r10d, r11d
    jne     .scan_next
    inc     r9
    jmp     .cmp_lp

.scan_next:
    inc     rbx
    jmp     .scan_lp

.found:
    mov     rax, rbx
    jmp     .ret
.not_found:
    mov     rax, -1
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
