; ============================================================================
; main.asm — Pure x86-64 Linux ELF Entrypoint & CLI for LFM3-1.7B-Looped
;            (256K resident VRAM Vulkan 1.3 engine, zero C, zero libc)
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "isa.inc"
%include "lfm3_constants.inc"

extern g_ctx
extern g_lfm3
extern lfm3_model_init
extern lfm3_model_free
extern lfm3_vk_init
extern lfm3_vk_reset_state
extern lfm3_vk_save_state
extern lfm3_vk_load_state
extern lfm3_vk_snapshot_size
extern lfm3_vk_export_snapshot
extern lfm3_vk_import_snapshot
extern sys_mmap_anon
extern sys_munmap
extern lfm3_vk_forward
extern lfm3_vk_prefill_batch
extern lfm3_vk_free

extern sys_openat_wr
extern sys_close
extern sys_write_all
extern sys_clock_ns
extern sys_exit_group
extern str_len
extern str_eq
extern parse_f32
extern write_cstr
extern write_u64
extern write_f64_2dp

extern argmax_f32
extern sample_top_p
extern tok_encode_bpe
extern tok_write_stdout

; CPUID.1:ECX bits required (Ivy Bridge: AVX1=1 F16C=1)
%if AVX1
%if F16C
CPU_NEED_ECX equ 0x38080200             ; SSSE3(9) | SSE4.1(19) | OSXSAVE(27) | AVX(28) | F16C(29)
%else
CPU_NEED_ECX equ 0x18080200             ; SSSE3(9) | SSE4.1(19) | OSXSAVE(27) | AVX(28)
%endif
%else
CPU_NEED_ECX equ 0x38001000             ; FMA(12) | OSXSAVE(27) | AVX(28) | F16C(29)
%endif

section .text

global _start

; ============================================================================
; Internal: uint64 build_lfm3_prompt(const char *text [rdi], uint64 len [rsi],
;                                    uint32 *out [rdx], uint64 max_toks [rcx],
;                                    int add_bos [r8d])
; Builds: [BOS] <|im_start|> user\n {text} <|im_end|> \n <|im_start|> assistant\n
; Returns number of tokens written.
; ============================================================================
build_lfm3_prompt:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                     ; 6 pushes(48) + 24 + ret(8) = 80 (16B aligned)

    mov     r12, rdi                    ; text
    mov     r13, rsi                    ; len
    mov     r14, rdx                    ; out
    mov     r15, rcx                    ; max_toks
    xor     ebx, ebx                    ; n = 0

    ; Optional BOS (<|startoftext|> = 124894)
    test    r8d, r8d
    jz      .add_im_start_u
    cmp     rbx, r15
    jae     .done
    mov     eax, [rel g_lfm3 + LFM3_ST_BOS_ID]
    test    eax, eax
    jnz     .bos_ok
    mov     eax, LFM3_TOK_BOS
.bos_ok:
    mov     [r14 + rbx*4], eax
    inc     rbx

.add_im_start_u:
    cmp     rbx, r15
    jae     .done
    mov     dword [r14 + rbx*4], LFM3_TOK_IM_START
    inc     rbx

    ; Encode "user\n"
    lea     rdi, [rel s_user_nl]
    mov     esi, 5
    lea     rdx, [r14 + rbx*4]
    mov     rcx, r15
    sub     rcx, rbx
    call    tok_encode_bpe
    add     rbx, rax

    ; Encode user prompt text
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

    ; Encode "\n"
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

    ; Encode "assistant\n"
    lea     rdi, [rel s_asst_nl]
    mov     esi, 10
    lea     rdx, [r14 + rbx*4]
    mov     rcx, r15
    sub     rcx, rbx
    call    tok_encode_bpe
    add     rbx, rax

.done:
    mov     rax, rbx
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Internal: uint64 parse_u64_strict(const char *s [rdi]) -> rax, CF=0 ok / CF=1 err
; Requires >= 1 ASCII digit '0'..'9', rejects any non-digit char, checks u64 overflow.
; ============================================================================
parse_u64_strict:
    xor     eax, eax
    mov     r8, rdi
    mov     r10d, 10
    movzx   ecx, byte [r8]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .err
.lp:
    mul     r10                         ; rdx:rax = rax * 10
    test    rdx, rdx
    jnz     .err
    add     rax, rcx
    jc      .err
    inc     r8
    movzx   ecx, byte [r8]
    test    ecx, ecx
    jz      .ok
    sub     ecx, '0'
    cmp     ecx, 9
    jbe     .lp
.err:
    stc
    ret
.ok:
    clc
    ret

; ============================================================================
; Internal: uint64 parse_tokens_csv(const char *csv [rdi], uint32 *out [rsi],
;                                   uint64 max_toks [rdx])
; Parses comma-separated decimal uint32 token IDs into out[]. Returns count.
; ============================================================================
parse_tokens_csv:
    xor     r8, r8                      ; count = 0
    mov     r9, rdi                     ; p
    mov     r11, [rel g_ctx + CTX_VOCAB_SIZE]
.skip_sep:
    movzx   eax, byte [r9]
    test    al, al
    jz      .done
    cmp     al, ','
    je      .adv
    cmp     al, ' '
    je      .adv
    cmp     al, 9
    je      .adv
    cmp     al, 10
    je      .adv
    jmp     .parse_num
.adv:
    inc     r9
    jmp     .skip_sep
.parse_num:
    cmp     r8, rdx
    jae     .done
    xor     ecx, ecx                    ; val = 0
    xor     r10d, r10d                  ; digits = 0
.dig_lp:
    movzx   eax, byte [r9]
    sub     eax, '0'
    cmp     eax, 9
    ja      .dig_done
    imul    rcx, rcx, 10
    add     rcx, rax
    cmp     rcx, r11                    ; reject overflow and any ID >= vocab_size
    jae     .err
    inc     r9
    inc     r10d
    jmp     .dig_lp
.dig_done:
    test    r10d, r10d
    jz      .err
    movzx   eax, byte [r9]
    test    al, al
    jz      .store_tok
    cmp     al, ','
    je      .store_tok
    cmp     al, ' '
    je      .store_tok
    cmp     al, 9
    je      .store_tok
    cmp     al, 10
    jne     .err
.store_tok:
    mov     [rsi + r8*4], ecx
    inc     r8
    jmp     .skip_sep
.err:
    mov     rax, -1
    ret
.done:
    mov     rax, r8
    ret

; ============================================================================
; Internal: uint32 select_next_token(uint32 vk_tok [edi])
; If opt_temp <= 0.0f, returns vk_tok (from GPU argmax).
; Otherwise calls sample_top_p on CPU logits buffer.
; ============================================================================
select_next_token:
    push    rbx                         ; 1 push(8) + ret(8) = 16 (16B aligned)
    movss   xmm0, [rel opt_temp]
    xorps   xmm1, xmm1
    ucomiss xmm0, xmm1
    jbe     .greedy                     ; catches NaN (CF=1,ZF=1) and temp <= 0.0f

    lea     rbx, [rel g_ctx]
    mov     rdi, [rbx + CTX_BUF_LOGITS]
    mov     rsi, [rbx + CTX_BUF_PROBS]
    mov     rdx, [rbx + CTX_VOCAB_SIZE]
    lea     rcx, [rel opt_rng]
    movss   xmm0, [rel opt_temp]
    movss   xmm1, [rel opt_topp]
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
; Internal: int64 dump_logits_file(const char *path [rdi])
; ============================================================================
dump_logits_file:
    push    rbx
    push    r12
    sub     rsp, 8                      ; 2 pushes(16) + 8 + ret(8) = 32 (16B aligned)
    call    sys_openat_wr
    test    rax, rax
    js      .err
    mov     r12, rax                    ; fd
    lea     rbx, [rel g_ctx]
    mov     rdi, r12
    mov     rsi, [rbx + CTX_BUF_LOGITS]
    mov     rdx, [rbx + CTX_VOCAB_SIZE]
    shl     rdx, 2
    call    sys_write_all
    mov     rdi, r12
    call    sys_close
    xor     eax, eax
    jmp     .ret
.err:
    mov     rax, -1
.ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ============================================================================
; Internal: int64 read_stdin_line(char *buf [rdi], uint64 cap [rsi])
; Reads one line from stdin (fd 0) using SYS_read. Returns length, or -1 EOF.
; ============================================================================
read_stdin_line:
    push    r12
    push    r13
    push    r14
    mov     r12, rdi                    ; buf
    mov     r13, rsi                    ; cap
    dec     r13                         ; leave room for NUL
    xor     r14, r14                    ; len = 0
.rd_lp:
    cmp     r14, r13
    jae     .done
    mov     eax, SYS_read
    xor     edi, edi                    ; fd = 0 (stdin)
    lea     rsi, [r12 + r14]
    mov     edx, 1
    syscall
    cmp     rax, 1
    jl      .eof
    movzx   ecx, byte [r12 + r14]
    cmp     cl, 10                      ; '\n'
    je      .done
    cmp     cl, 13                      ; '\r'
    je      .rd_lp
    inc     r14
    jmp     .rd_lp
.eof:
    test    r14, r14
    jnz     .done
    mov     rax, -1
    jmp     .ret
.done:
    mov     byte [r12 + r14], 0
    mov     rax, r14
.ret:
    pop     r14
    pop     r13
    pop     r12
    ret

; ============================================================================
; Internal: int64 read_stdin_exact(void *buf [rdi], uint64 len [rsi])
; Reads exactly len bytes from stdin (fd 0), retrying on EINTR (-4).
; Returns 0 on success, -1 on EOF or read error.
; ============================================================================
read_stdin_exact:
    push    r12
    push    r13
    mov     r12, rdi                    ; ptr
    mov     r13, rsi                    ; remaining
.lp:
    test    r13, r13
    jz      .ok
    mov     eax, SYS_read
    xor     edi, edi                    ; fd = 0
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
; Internal: void print_rate(const char *label [rdi], uint64 toks [rsi], uint64 ns [rdx])
; ============================================================================
print_rate:
    push    rbx
    push    r12
    push    r13
    sub     rsp, 16                     ; 3 pushes(24) + 16 + ret(8) = 48 (16B aligned)

    mov     r12, rsi                    ; toks
    mov     r13, rdx                    ; ns
    mov     rbx, rdi                    ; label

    mov     edi, 2
    mov     rsi, rbx
    call    write_cstr

    mov     edi, 2
    mov     rsi, r12
    call    write_u64

    mov     edi, 2
    lea     rsi, [rel s_tok_in]
    call    write_cstr

    ; ms = ns / 1e6
    cvtsi2sd xmm0, r13
    divsd   xmm0, [rel d_1e6]
    mov     edi, 2
    call    write_f64_2dp

    mov     edi, 2
    lea     rsi, [rel s_ms_open]
    call    write_cstr

    ; tok/s = toks * 1e9 / max(ns, 1)
    mov     rax, r13
    test    rax, rax
    jnz     .ns_ok
    mov     eax, 1
.ns_ok:
    cvtsi2sd xmm0, r12
    mulsd   xmm0, [rel d_1e9]
    cvtsi2sd xmm1, rax
    divsd   xmm0, xmm1
    mov     edi, 2
    call    write_f64_2dp

    mov     edi, 2
    lea     rsi, [rel s_toks_close]
    call    write_cstr

    add     rsp, 16
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; _start — Linux x86-64 ELF entrypoint
; ============================================================================
; ============================================================================
; 128-Session / 4 GiB LRU RAM Prefix-Cache Pool helpers
; ============================================================================
%define POOL_MAX_SLOTS      128
%define POOL_SLOT_SIZE      32          ; +0 len, +8 last_used, +16 map_bytes, +24 map_ptr
%define POOL_MAX_BYTES      4294967296  ; 4 GiB RAM cap
%define POOL_MIN_SAVE_TOKS  64          ; ignore tiny pings (<64 tok)

; void pool_free_all(void)
pool_free_all:
    push    rbx
    push    r12                         ; 2 pushes(16) + ret(8) = 24 -> sub 8
    sub     rsp, 8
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

; int64 pool_find_best(const uint32 *prompt [rdi], uint64 max_lcp [rsi], uint64 min_pos [rdx])
; Returns slot index 0..127 with largest len <= max_lcp and len > min_pos, or -1.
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
    xor     r8d, r8d                    ; idx = 0
.lp:
    cmp     r8d, POOL_MAX_SLOTS
    jae     .done
    mov     rcx, [rbx + 0]              ; slot.len
    test    rcx, rcx
    jz      .next
    cmp     rcx, r14                    ; must beat best_pos
    jbe     .next
    cmp     rcx, r13                    ; must fit <= max_lcp
    ja      .next
    mov     rsi, [rbx + 24]             ; slot.map_ptr (starts with uint32 toks[len])
    test    rsi, rsi
    jz      .next
    mov     rdi, r12
    mov     r9, rcx                     ; save len
    repe    cmpsd
    jne     .next
    mov     r14, r9                     ; new best_pos
    mov     r15, r8                     ; new best_idx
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

; void pool_save_current(uint64 pos [rdi])
; Saves g_cached_toks[0..pos) + GPU snapshot into the 128-slot / 4 GiB LRU RAM pool.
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

    ; 1. Dedup: if exact same (len, toks) already in pool, just refresh LRU tick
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
    call    lfm3_vk_snapshot_size       ; rax = snap_bytes
    mov     rcx, r12
    shl     rcx, 2                      ; toks_bytes = pos * 4
    add     rax, rcx
    add     rax, 4095
    and     rax, -4096                  ; page-aligned map_bytes
    mov     r13, rax                    ; need_bytes
    mov     rdx, POOL_MAX_BYTES
    cmp     r13, rdx
    ja      .ret

.evict_check:
    ; Check if we have budget AND a free slot
    mov     rax, [rel g_pool_used_bytes]
    add     rax, r13
    mov     rdx, POOL_MAX_BYTES
    cmp     rax, rdx
    ja      .do_evict

    ; Find first free slot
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
    ; Find occupied slot with minimum last_used
    lea     rbp, [rel g_pool]
    xor     r8d, r8d
    mov     r9, -1                      ; victim ptr = NULL
    mov     r10, -1                     ; min_tick = UINT64_MAX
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
    je      .ret                        ; nothing to evict (impossible if need <= max)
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
    ; rbx points to free PoolSlot
    mov     rdi, r13
    call    sys_mmap_anon
    cmp     rax, -4096
    ja      .ret                        ; mmap failed -> skip caching cleanly
    mov     r15, rax                    ; map_ptr

    ; Copy token IDs into start of mapped buffer
    mov     rdi, r15
    lea     rsi, [rel g_cached_toks]
    mov     rcx, r12
    rep     movsd

    ; Export GPU snapshot right after token IDs
    lea     rdi, [r15 + r12*4]
    mov     rsi, r12
    call    lfm3_vk_export_snapshot
    test    rax, rax
    jz      .commit_slot

    ; Export failed -> unmap and return
    mov     rdi, r15
    mov     rsi, r13
    call    sys_munmap
    jmp     .ret

.commit_slot:
    inc     qword [rel g_pool_tick]
    mov     rax, [rel g_pool_tick]
    mov     [rbx + 0], r12              ; len
    mov     [rbx + 8], rax              ; last_used
    mov     [rbx + 16], r13             ; map_bytes
    mov     [rbx + 24], r15             ; map_ptr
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

_start:
    mov     r12, [rsp]                  ; argc
    lea     r13, [rsp + 8]              ; argv
    and     rsp, -16                    ; 16-byte align stack

    ; --- 1. CPUID check (Ivy Bridge AVX1+F16C) ---
    xor     eax, eax
    cpuid
%if AVX1
    test    eax, eax
    jz      .err_cpu
%else
    cmp     eax, 7
    jb      .err_cpu
%endif
    mov     eax, 1
    cpuid
    and     ecx, CPU_NEED_ECX
    cmp     ecx, CPU_NEED_ECX
    jne     .err_cpu
    xor     ecx, ecx
    xgetbv
    and     eax, 6
    cmp     eax, 6
    jne     .err_cpu
%if AVX1 == 0
    mov     eax, 7
    xor     ecx, ecx
    cpuid
    test    ebx, 0x20
    jz      .err_cpu
%endif

    ; --- 2. Default CLI options ---
    mov     qword [rel opt_model], 0
    lea     rax, [rel s_def_prompt]
    mov     [rel opt_prompt], rax
    mov     qword [rel opt_max_tok], 128
    mov     qword [rel opt_ctx_len], LFM3_DEFAULT_CTX
    mov     dword [rel opt_chat], 0
    mov     dword [rel opt_serve_stdio], 0
    mov     dword [rel opt_raw], 0
    mov     qword [rel opt_tokens_csv], 0
    mov     qword [rel opt_dump_logits], 0
    mov     dword [rel opt_temp], 0     ; 0.0f = greedy GPU argmax
    mov     dword [rel opt_topp], 0x3F733333 ; 0.95f
    mov     qword [rel opt_rng], 42
    mov     qword [rel opt_prefill_bench], 0
    mov     qword [rel opt_start_pos], 0

    ; --- 3. Parse argv[1..argc-1] ---
    mov     rbx, 1
.arg_lp:
    cmp     rbx, r12
    jae     .args_done
    mov     r14, [r13 + rbx*8]

    mov     rdi, r14
    lea     rsi, [rel flg_m]
    call    str_eq
    test    eax, eax
    jz      .chk_p
    inc     rbx
    cmp     rbx, r12
    jae     .err_usage
    mov     rax, [r13 + rbx*8]
    mov     [rel opt_model], rax
    jmp     .arg_next

.chk_p:
    mov     rdi, r14
    lea     rsi, [rel flg_p]
    call    str_eq
    test    eax, eax
    jz      .chk_n
    inc     rbx
    cmp     rbx, r12
    jae     .err_usage
    mov     rax, [r13 + rbx*8]
    mov     [rel opt_prompt], rax
    jmp     .arg_next

.chk_n:
    mov     rdi, r14
    lea     rsi, [rel flg_n]
    call    str_eq
    test    eax, eax
    jz      .chk_ctx
    inc     rbx
    cmp     rbx, r12
    jae     .err_usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64_strict
    jc      .err_usage
    mov     [rel opt_max_tok], rax
    jmp     .arg_next

.chk_ctx:
    mov     rdi, r14
    lea     rsi, [rel flg_ctx]
    call    str_eq
    test    eax, eax
    jz      .chk_chat
    inc     rbx
    cmp     rbx, r12
    jae     .err_usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64_strict
    jc      .err_usage
    mov     [rel opt_ctx_len], rax
    jmp     .arg_next

.chk_chat:
    mov     rdi, r14
    lea     rsi, [rel flg_chat]
    call    str_eq
    test    eax, eax
    jz      .chk_serve_stdio
    mov     dword [rel opt_chat], 1
    jmp     .arg_next

.chk_serve_stdio:
    mov     rdi, r14
    lea     rsi, [rel flg_serve_stdio]
    call    str_eq
    test    eax, eax
    jz      .chk_raw
    mov     dword [rel opt_serve_stdio], 1
    jmp     .arg_next

.chk_raw:
    mov     rdi, r14
    lea     rsi, [rel flg_raw]
    call    str_eq
    test    eax, eax
    jz      .chk_tokens
    mov     dword [rel opt_raw], 1
    jmp     .arg_next

.chk_tokens:
    mov     rdi, r14
    lea     rsi, [rel flg_tokens]
    call    str_eq
    test    eax, eax
    jz      .chk_dump
    inc     rbx
    cmp     rbx, r12
    jae     .err_usage
    mov     rax, [r13 + rbx*8]
    mov     [rel opt_tokens_csv], rax
    jmp     .arg_next

.chk_dump:
    mov     rdi, r14
    lea     rsi, [rel flg_dump_logits]
    call    str_eq
    test    eax, eax
    jz      .chk_temp
    inc     rbx
    cmp     rbx, r12
    jae     .err_usage
    mov     rax, [r13 + rbx*8]
    mov     [rel opt_dump_logits], rax
    jmp     .arg_next

.chk_temp:
    mov     rdi, r14
    lea     rsi, [rel flg_temp]
    call    str_eq
    test    eax, eax
    jz      .chk_topp
    inc     rbx
    cmp     rbx, r12
    jae     .err_usage
    mov     rdi, [r13 + rbx*8]
    call    parse_f32
    movss   [rel opt_temp], xmm0
    jmp     .arg_next

.chk_topp:
    mov     rdi, r14
    lea     rsi, [rel flg_topp]
    call    str_eq
    test    eax, eax
    jz      .chk_seed
    inc     rbx
    cmp     rbx, r12
    jae     .err_usage
    mov     rdi, [r13 + rbx*8]
    call    parse_f32
    movss   [rel opt_topp], xmm0
    jmp     .arg_next

.chk_seed:
    mov     rdi, r14
    lea     rsi, [rel flg_seed]
    call    str_eq
    test    eax, eax
    jz      .chk_bench
    inc     rbx
    cmp     rbx, r12
    jae     .err_usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64_strict
    jc      .err_usage
    mov     [rel opt_rng], rax
    jmp     .arg_next

.chk_bench:
    mov     rdi, r14
    lea     rsi, [rel flg_prefill_bench]
    call    str_eq
    test    eax, eax
    jz      .chk_start_pos
    inc     rbx
    cmp     rbx, r12
    jae     .err_usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64_strict
    jc      .err_usage
    mov     [rel opt_prefill_bench], rax
    jmp     .arg_next

.chk_start_pos:
    mov     rdi, r14
    lea     rsi, [rel flg_start_pos]
    call    str_eq
    test    eax, eax
    jz      .arg_next
    inc     rbx
    cmp     rbx, r12
    jae     .err_usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64_strict
    jc      .err_usage
    mov     [rel opt_start_pos], rax

.arg_next:
    inc     rbx
    jmp     .arg_lp

.args_done:
    cmp     qword [rel opt_model], 0
    je      .err_usage

    ; --- 4. Load .lfm3bin & initialize Vulkan 1.3 engine ---
    mov     rdi, [rel opt_model]
    mov     rsi, [rel opt_ctx_len]
    call    lfm3_model_init
    test    rax, rax
    jnz     .err_model

    call    lfm3_vk_init
    test    rax, rax
    jnz     .err_vk_init

    lea     rbp, [rel g_ctx]

    ; --- 5. Mode dispatch: --prefill-bench | --chat | single-shot ---
    mov     r12, [rel opt_prefill_bench]
    test    r12, r12
    jnz     .run_prefill_bench

    cmp     dword [rel opt_serve_stdio], 0
    jne     .run_serve_stdio
    cmp     dword [rel opt_chat], 0
    jne     .run_chat

    ; === Single-shot mode ===
    mov     rdi, [rel opt_tokens_csv]
    test    rdi, rdi
    jz      .encode_prompt_text
    mov     rsi, [rbp + CTX_BUF_PROMPT]
    mov     edx, LFM3_MAX_PROMPT_TOKS
    call    parse_tokens_csv
    test    rax, rax
    js      .err_tokens
    mov     r12, rax                    ; n_prompt
    jmp     .do_prefill

.encode_prompt_text:
    mov     rdi, [rel opt_prompt]
    call    str_len
    mov     r13, rax                    ; prompt_len
    cmp     dword [rel opt_raw], 0
    jne     .encode_raw

    mov     rdi, [rel opt_prompt]
    mov     rsi, r13
    mov     rdx, [rbp + CTX_BUF_PROMPT]
    mov     ecx, LFM3_MAX_PROMPT_TOKS
    mov     r8d, 1                      ; add_bos = 1
    call    build_lfm3_prompt
    mov     r12, rax
    jmp     .do_prefill

.encode_raw:
    mov     rdi, [rel opt_prompt]
    mov     rsi, r13
    mov     rdx, [rbp + CTX_BUF_PROMPT]
    mov     ecx, LFM3_MAX_PROMPT_TOKS
    call    tok_encode_bpe
    mov     r12, rax

.do_prefill:
    test    r12, r12
    jz      .clean_exit
    ; Validate start_pos < max_seq and start_pos + prompt_len <= max_seq
    mov     rbx, [rel opt_start_pos]
    mov     rax, [rbp + CTX_MAX_SEQ]
    cmp     rbx, rax
    jae     .err_start_pos
    sub     rax, rbx                    ; remaining = max_seq - start_pos
    cmp     r12, rax
    ja      .err_start_pos

    ; Determine if logits must be copied to CPU (dump_logits != 0 or temp > 0)
    xor     r15d, r15d                  ; copy_logits_to_cpu
    cmp     qword [rel opt_dump_logits], 0
    jne     .pf_need_copy
    xorps   xmm0, xmm0
    ucomiss xmm0, [rel opt_temp]
    jae     .pf_start
.pf_need_copy:
    mov     r15d, 1

.pf_start:
    call    sys_clock_ns
    mov     [rel t_prefill_start], rax

    mov     r13, [rbp + CTX_BUF_PROMPT]
    mov     qword [rel g_chat_i], 0     ; prompt index i = 0
    xor     r14d, r14d                  ; last_tok
.pf_lp:
    mov     rax, [rel g_chat_i]
    cmp     rax, r12
    jae     .pf_done
    mov     r8, r12
    sub     r8, rax                     ; remaining tokens
    cmp     r8, LFM3_BATCH_MAX
    jbe     .pf_chunk_ok
    mov     r8d, LFM3_BATCH_MAX
.pf_chunk_ok:
    ; Last chunk? compute_logits_last = (i + chunk == r12) ? 1 : 0
    xor     ecx, ecx
    xor     r9d, r9d
    lea     rdx, [rax + r8]
    cmp     rdx, r12
    jne     .pf_do_chunk
    mov     ecx, 1
    mov     r9d, r15d
.pf_do_chunk:
    mov     [rel g_chat_i], rdx
    cmp     r8, 1
    je      .pf_single
    lea     rdi, [r13 + rax*4]          ; tokens ptr
    mov     rsi, r8                     ; count (2..64)
    mov     rdx, rbx                    ; start_pos
    ; ecx = compute_logits_last
    mov     r8d, r9d                    ; copy_logits_to_cpu
    push    r8
    push    rcx
    mov     rcx, [rsp]                  ; keep stack 16B aligned (2 pushes = 16B)
    pop     rcx
    pop     r8
    push    rsi                         ; save chunk count (paired with sub rsp, 8)
    sub     rsp, 8
    call    lfm3_vk_prefill_batch
    add     rsp, 8
    pop     rsi
    cmp     eax, 0xFFFFFFFF
    je      .err_vk_fwd
    mov     r14d, eax
    add     rbx, rsi
    jmp     .pf_lp
.pf_single:
    mov     edi, [r13 + rax*4]
    mov     rsi, rbx
    mov     edx, ecx
    mov     ecx, r9d
    call    lfm3_vk_forward
    cmp     eax, 0xFFFFFFFF
    je      .err_vk_fwd
    mov     r14d, eax
    inc     rbx
    jmp     .pf_lp

.pf_done:
    call    sys_clock_ns
    sub     rax, [rel t_prefill_start]
    mov     [rel t_prefill_ns], rax

    ; Optional --dump-logits
    mov     rdi, [rel opt_dump_logits]
    test    rdi, rdi
    jz      .no_dump
    call    dump_logits_file
.no_dump:

    ; Select first generated token
    mov     edi, r14d
    mov     esi, r15d
    call    select_next_token
    mov     r14d, eax                   ; next_tok

    ; Decode loop (up to opt_max_tok, stopping at eos_1 / eos_2 / im_end / max_seq)
    call    sys_clock_ns
    mov     [rel t_decode_start], rax

    xor     r13, r13                    ; gen_count = 0
    ; Determine if decode needs CPU logits (temp > 0)
    xor     r15d, r15d
    xorps   xmm0, xmm0
    ucomiss xmm0, [rel opt_temp]
    jae     .gen_lp
    mov     r15d, 1

.gen_lp:
    cmp     r13, [rel opt_max_tok]
    jae     .gen_done
    cmp     rbx, [rbp + CTX_MAX_SEQ]
    jae     .gen_done
    cmp     r14d, [rbp + CTX_EOS_1]
    je      .gen_done
    cmp     r14d, [rbp + CTX_EOS_2]
    je      .gen_done
    cmp     r14d, LFM3_TOK_IM_END
    je      .gen_done

    mov     edi, r14d
    call    tok_write_stdout
    inc     r13

    cmp     r13, [rel opt_max_tok]
    jae     .gen_done
    cmp     rbx, [rbp + CTX_MAX_SEQ]
    jae     .gen_done

    mov     edi, r14d
    mov     rsi, rbx
    mov     edx, 1
    mov     ecx, r15d
    call    lfm3_vk_forward
    cmp     eax, 0xFFFFFFFF
    je      .err_vk_fwd
    mov     edi, eax
    mov     esi, r15d
    call    select_next_token
    mov     r14d, eax
    inc     rbx
    jmp     .gen_lp

.gen_done:
    call    sys_clock_ns
    sub     rax, [rel t_decode_start]
    mov     [rel t_decode_ns], rax

    mov     edi, 1
    lea     rsi, [rel s_nl]
    call    write_cstr

    lea     rdi, [rel s_stat_pf]
    mov     rsi, r12
    mov     rdx, [rel t_prefill_ns]
    call    print_rate

    test    r13, r13
    jz      .clean_exit
    lea     rdi, [rel s_stat_dec]
    mov     rsi, r13
    mov     rdx, [rel t_decode_ns]
    call    print_rate
    jmp     .clean_exit

; ============================================================================
; --prefill-bench <N>: benchmark N synthetic tokens directly on GPU
; ============================================================================
.run_prefill_bench:
    mov     rbx, [rel opt_start_pos]
    mov     rax, [rbp + CTX_MAX_SEQ]
    cmp     rbx, rax
    jae     .err_start_pos
    sub     rax, rbx                    ; remaining = max_seq - start_pos
    cmp     r12, rax
    ja      .err_start_pos

    call    sys_clock_ns
    mov     [rel t_prefill_start], rax

    ; Fill g_bench_toks[0..63] with deterministic synthetic tokens
    xor     ecx, ecx
    lea     r14, [rel g_bench_toks]
.bench_fill:
    cmp     ecx, LFM3_BATCH_MAX
    jae     .bench_fill_done
    lea     eax, [ecx + 10]
    mov     [r14 + rcx*4], eax
    inc     ecx
    jmp     .bench_fill
.bench_fill_done:
    mov     qword [rel g_chat_i], 0
.bench_lp:
    mov     r13, [rel g_chat_i]
    cmp     r13, r12
    jae     .bench_done
    mov     r8, r12
    sub     r8, r13
    cmp     r8, LFM3_BATCH_MAX
    jbe     .bench_chunk_ok
    mov     r8d, LFM3_BATCH_MAX
.bench_chunk_ok:
    xor     ecx, ecx
    lea     rax, [r13 + r8]
    cmp     rax, r12
    jne     .bench_call_chunk
    mov     ecx, 1                      ; compute logits on final chunk
.bench_call_chunk:
    mov     [rel g_chat_i], rax
    cmp     r8, 1
    je      .bench_single
    mov     rdi, r14                    ; g_bench_toks
    mov     rsi, r8                     ; count (2..64)
    mov     rdx, rbx                    ; start_pos
    xor     r8d, r8d                    ; copy_logits_to_cpu = 0
    push    rsi
    sub     rsp, 8
    call    lfm3_vk_prefill_batch
    add     rsp, 8
    pop     rsi
    cmp     eax, 0xFFFFFFFF
    je      .err_vk_fwd
    add     rbx, rsi
    jmp     .bench_lp
.bench_single:
    mov     edi, [r14]
    mov     rsi, rbx
    mov     edx, ecx
    xor     ecx, ecx
    call    lfm3_vk_forward
    cmp     eax, 0xFFFFFFFF
    je      .err_vk_fwd
    inc     rbx
    jmp     .bench_lp

.bench_done:
    call    sys_clock_ns
    sub     rax, [rel t_prefill_start]
    lea     rdi, [rel s_stat_bench]
    mov     rsi, r12
    mov     rdx, rax
    call    print_rate
    jmp     .clean_exit

; ============================================================================
; --chat: interactive multi-turn loop with /clear and /quit
; ============================================================================
.run_chat:
    xor     rbx, rbx                    ; chat pos = 0
.chat_lp:
    mov     edi, 1
    lea     rsi, [rel s_chat_prompt]
    call    write_cstr

    lea     rdi, [rel g_line_buf]
    mov     esi, 4096
    call    read_stdin_line
    test    rax, rax
    js      .clean_exit                 ; EOF
    jz      .chat_lp                    ; empty line
    mov     r13, rax                    ; line len

    ; Check /quit or /exit
    lea     rdi, [rel g_line_buf]
    lea     rsi, [rel s_cmd_quit]
    call    str_eq
    test    eax, eax
    jnz     .clean_exit

    lea     rdi, [rel g_line_buf]
    lea     rsi, [rel s_cmd_exit]
    call    str_eq
    test    eax, eax
    jnz     .clean_exit

    ; Check /clear -> reset conv_state on GPU + pos = 0
    lea     rdi, [rel g_line_buf]
    lea     rsi, [rel s_cmd_clear]
    call    str_eq
    test    eax, eax
    jz      .chat_turn
    call    lfm3_vk_reset_state
    test    rax, rax
    jnz     .err_vk_fwd
    xor     rbx, rbx
    mov     edi, 2
    lea     rsi, [rel s_cleared]
    call    write_cstr
    jmp     .chat_lp

.chat_turn:
    ; Build LFM3 chat prompt (add_bos = 1 iff pos == 0)
    xor     r8d, r8d
    test    rbx, rbx
    jnz     .chat_no_bos
    mov     r8d, 1
.chat_no_bos:
    lea     rdi, [rel g_line_buf]
    mov     rsi, r13
    mov     rdx, [rbp + CTX_BUF_PROMPT]
    mov     ecx, LFM3_MAX_PROMPT_TOKS
    call    build_lfm3_prompt
    mov     r12, rax                    ; turn prompt tokens

    ; Determine CPU sampling flag
    xor     r15d, r15d
    xorps   xmm0, xmm0
    ucomiss xmm0, [rel opt_temp]
    jae     .chat_pf
    mov     r15d, 1

.chat_pf:
    mov     r13, [rbp + CTX_BUF_PROMPT]
    xor     rcx, rcx                    ; i = 0
    mov     [rel g_chat_i], rcx
    xor     r14d, r14d
.chat_pf_lp:
    mov     rax, [rel g_chat_i]
    cmp     rax, r12
    jae     .chat_gen
    mov     rdx, [rbp + CTX_MAX_SEQ]
    sub     rdx, rbx
    jbe     .chat_ctx_full
    mov     r8, r12
    sub     r8, rax
    cmp     r8, rdx
    ja      .chat_ctx_full
    cmp     r8, LFM3_BATCH_MAX
    jbe     .chat_chunk_ok
    mov     r8d, LFM3_BATCH_MAX
.chat_chunk_ok:
    xor     ecx, ecx
    xor     r9d, r9d
    lea     rdx, [rax + r8]
    cmp     rdx, r12
    jne     .chat_do_chunk
    mov     ecx, 1
    mov     r9d, r15d
.chat_do_chunk:
    mov     [rel g_chat_i], rdx
    cmp     r8, 1
    je      .chat_single
    lea     rdi, [r13 + rax*4]
    mov     rsi, r8
    mov     rdx, rbx
    mov     r8d, r9d
    push    rsi
    sub     rsp, 8
    call    lfm3_vk_prefill_batch
    add     rsp, 8
    pop     rsi
    cmp     eax, 0xFFFFFFFF
    je      .err_vk_fwd
    mov     r14d, eax
    add     rbx, rsi
    jmp     .chat_pf_lp
.chat_single:
    mov     edi, [r13 + rax*4]
    mov     rsi, rbx
    mov     edx, ecx
    mov     ecx, r9d
    call    lfm3_vk_forward
    cmp     eax, 0xFFFFFFFF
    je      .err_vk_fwd
    mov     r14d, eax
    inc     rbx
    jmp     .chat_pf_lp

.chat_gen:
    mov     edi, r14d
    mov     esi, r15d
    call    select_next_token
    mov     r14d, eax
    xor     r13, r13                    ; gen_count = 0
.chat_gen_lp:
    cmp     r13, [rel opt_max_tok]
    jae     .chat_turn_end
    cmp     rbx, [rbp + CTX_MAX_SEQ]
    jae     .chat_ctx_full
    cmp     r14d, [rbp + CTX_EOS_1]
    je      .chat_turn_end
    cmp     r14d, [rbp + CTX_EOS_2]
    je      .chat_turn_end
    cmp     r14d, LFM3_TOK_IM_END
    je      .chat_turn_end

    mov     edi, r14d
    call    tok_write_stdout
    inc     r13

    mov     edi, r14d
    mov     rsi, rbx
    mov     edx, 1
    mov     ecx, r15d
    call    lfm3_vk_forward
    cmp     eax, 0xFFFFFFFF
    je      .err_vk_fwd
    mov     edi, eax
    mov     esi, r15d
    call    select_next_token
    mov     r14d, eax
    inc     rbx
    jmp     .chat_gen_lp

.chat_turn_end:
    ; Feed <|im_end|> + "\n" into KV/conv state to keep multi-turn formatting exact
    cmp     rbx, [rbp + CTX_MAX_SEQ]
    jae     .chat_nl
    mov     edi, LFM3_TOK_IM_END
    mov     rsi, rbx
    xor     edx, edx
    xor     ecx, ecx
    call    lfm3_vk_forward
    cmp     eax, 0xFFFFFFFF
    je      .err_vk_fwd
    inc     rbx
.chat_nl:
    mov     edi, 1
    lea     rsi, [rel s_nl]
    call    write_cstr
    jmp     .chat_lp

.chat_ctx_full:
    mov     edi, 2
    lea     rsi, [rel s_ctx_full]
    call    write_cstr
    jmp     .chat_lp

; ============================================================================
; --serve-stdio: binary framed stdin/stdout daemon protocol v2 with exact
;                KV + SWA + Conv prefix caching (2 VRAM checkpoint slots).
; Frame in (28 bytes):
;   u32 magic (0x334D464C = "LFM3", 0 = exit)
;   u32 n_segments (<= 65536)
;   u32 max_tok
;   u32 temp_bits (IEEE-754 f32, sanitized)
;   u32 topp_bits (IEEE-754 f32, sanitized)
;   u32 seed (0 = default)
;   u32 ckpt_hint_segs (prefix segment boundary for slot 0, 0 = none)
; Followed by n_segments x (u32 seg_type, u32 seg_val):
;   seg_type=0: literal token ID (seg_val < vocab_size)
;   seg_type=1: UTF-8 text chunk (seg_val <= 8192 bytes, followed by seg_val bytes)
; Frame out:
;   Ready banner on startup: u32 0x334D464C, u32 2
;   Per request (12 bytes):
;     u32 status (0=OK, 1=ERR_PROMPT), u32 n_prompt, u32 n_cached
;     If status==0:
;       repeated: u32 tok_id, u32 byte_len, byte[byte_len]
;       end:      u32 0xFFFFFFFF, u32 finish_reason (0=stop, 1=length, 2=ctx_full)
; ============================================================================
.run_serve_stdio:
    ; Initialize prefix-cache tracking state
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
    js      .clean_exit

.serve_lp:
    lea     rdi, [rel g_serve_hdr]
    mov     esi, 28
    call    read_stdin_exact
    test    rax, rax
    js      .clean_exit

    mov     eax, [rel g_serve_hdr]      ; magic
    test    eax, eax
    jz      .clean_exit
    cmp     eax, 0x334D464C
    jne     .clean_exit

    mov     eax, [rel g_serve_hdr + 4]  ; n_segments
    cmp     eax, 65536
    ja      .clean_exit
    mov     [rel g_serve_nseg], eax

    mov     eax, [rel g_serve_hdr + 8]  ; max_tok
    test    eax, eax
    jnz     .serve_max_ok
    mov     eax, 1
.serve_max_ok:
    mov     [rel opt_max_tok], rax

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
    mov     [rel opt_temp], eax

    ; Sanitize topp_bits: <= 0.0f, > 1.0f, NaN, or Inf -> 1.0f (0x3F800000)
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
    mov     [rel opt_topp], eax

    mov     eax, [rel g_serve_hdr + 20] ; seed
    test    eax, eax
    jnz     .serve_seed_ok
    mov     rax, 0x9E3779B97F4A7C15
.serve_seed_ok:
    mov     [rel opt_rng], rax

    mov     eax, [rel g_serve_hdr + 24] ; ckpt_hint_segs
    mov     [rel g_serve_hint_segs], eax
    mov     qword [rel g_serve_hint_toks], 0

    ; Effective max prompt tokens = min(LFM3_MAX_PROMPT_TOKS, CTX_MAX_SEQ)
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
    js      .clean_exit

    mov     eax, [rel g_serve_seg]      ; seg_type
    mov     ebx, [rel g_serve_seg + 4]  ; seg_val

    test    eax, eax
    jz      .serve_seg_tok
    cmp     eax, 1
    je      .serve_seg_txt
    jmp     .clean_exit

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
    ja      .clean_exit
    test    rbx, rbx
    jz      .serve_seg_next
    lea     rdi, [rel g_seg_buf]
    mov     rsi, rbx
    call    read_stdin_exact
    test    rax, rax
    js      .clean_exit
    test    r14d, r14d
    jnz     .serve_seg_next
    ; Encode into g_seg_toks[8192] first so tok_encode_bpe never silently truncates
    lea     rdi, [rel g_seg_buf]
    mov     rsi, rbx
    lea     rdx, [rel g_seg_toks]
    mov     ecx, 8192
    call    tok_encode_bpe
    mov     rcx, [rel g_serve_lim]
    sub     rcx, r12
    cmp     rax, rcx
    ja      .serve_seg_bad
    ; Copy rax dwords from g_seg_toks to CTX_BUF_PROMPT + r12*4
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
    ; Record exact token count at ckpt_hint_segs boundary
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

    ; --- Compute longest common prefix (lcp) with g_cached_toks[0..g_cached_len) ---
    ; Cap lcp to n_prompt - 1 so at least 1 token always runs with compute_logits=1
    mov     r8, r12
    dec     r8                          ; max_lcp = n_prompt - 1
    mov     rcx, [rel g_cached_len]
    cmp     rcx, r8
    jbe     .lcp_cap_ok
    mov     rcx, r8
.lcp_cap_ok:
    mov     rsi, [rbp + CTX_BUF_PROMPT]
    lea     rdi, [rel g_cached_toks]
    xor     rax, rax                    ; lcp = 0
.lcp_lp:
    cmp     rax, rcx
    jae     .lcp_done
    mov     edx, [rsi + rax*4]
    cmp     edx, [rdi + rax*4]
    jne     .lcp_done
    inc     rax
    jmp     .lcp_lp
.lcp_done:
    ; Select highest valid prefix state <= lcp:
    ;   best_mode: 0=reset, 1=load slot 0, 2=load slot 1, 3=live (no copy)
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
    ; Also check 128-session LRU RAM pool (r8 = max_lcp = n_prompt - 1)
    mov     rdi, [rbp + CTX_BUF_PROMPT]
    mov     rsi, r8
    mov     rdx, rbx
    call    pool_find_best
    test    rax, rax
    js      .apply_cache
    mov     [rel g_serve_pool_hit], rax
    imul    rcx, rax, POOL_SLOT_SIZE
    lea     rdx, [rel g_pool]
    mov     rbx, [rdx + rcx + 0]        ; best_pos = slot.len
    mov     r13d, 4                     ; best_mode = 4 (RAM pool import)

.apply_cache:
    cmp     r13d, 4
    je      .do_load_pool
    cmp     r13d, 3
    je      .cache_ready
    cmp     r13d, 2
    je      .do_load_1
    cmp     r13d, 1
    je      .do_load_0

    ; Mode 0: full reset
    call    lfm3_vk_reset_state
    test    rax, rax
    jnz     .err_vk_fwd
    mov     qword [rel g_ckpt0_len], 0
    mov     qword [rel g_ckpt1_len], 0
    mov     qword [rel g_cached_len], 0
    xor     rbx, rbx
    jmp     .cache_ready

.do_load_0:
    xor     edi, edi
    call    lfm3_vk_load_state
    test    rax, rax
    jnz     .err_vk_fwd
    jmp     .cache_ready

.do_load_1:
    mov     edi, 1
    call    lfm3_vk_load_state
    test    rax, rax
    jnz     .err_vk_fwd
    jmp     .cache_ready

.do_load_pool:
    mov     rax, [rel g_serve_pool_hit]
    imul    rcx, rax, POOL_SLOT_SIZE
    lea     r10, [rel g_pool]
    add     r10, rcx                    ; slot ptr
    mov     r11, [r10 + 24]             ; map_ptr
    lea     rdi, [r11 + rbx*4]          ; snapshot data ptr
    mov     rsi, rbx                    ; n_tokens
    push    r10
    push    r11
    call    lfm3_vk_import_snapshot
    pop     r11
    pop     r10
    test    rax, rax
    jnz     .err_vk_fwd
    ; Refresh LRU tick & mirror restored tokens into g_cached_toks[0..rbx)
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
    ; Invalidate any checkpoint strictly beyond start_pos (rbx)
    cmp     [rel g_ckpt0_len], rbx
    jbe     .inv_ck1
    mov     qword [rel g_ckpt0_len], 0
.inv_ck1:
    cmp     [rel g_ckpt1_len], rbx
    jbe     .copy_cached_toks
    mov     qword [rel g_ckpt1_len], 0

.copy_cached_toks:
    ; Mirror new prompt tokens [rbx..r12) into g_cached_toks[rbx..r12)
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
    js      .clean_exit

    ; Determine CPU sampling flag (r15d = 1 iff opt_temp > 0.0f)
    xor     r15d, r15d
    movss   xmm0, [rel opt_temp]
    xorps   xmm1, xmm1
    ucomiss xmm0, xmm1
    jbe     .serve_pf_plan
    mov     r15d, 1

.serve_pf_plan:
    ; Check if we should save Slot 0 at g_serve_hint_toks during prefill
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
    mov     r13, [rbp + CTX_BUF_PROMPT]
    mov     [rel g_chat_i], rbx         ; start from cached position rbx
    xor     r14d, r14d                  ; last_tok

.serve_pf_lp:
    mov     rax, [rel g_chat_i]
    cmp     rax, r12
    jae     .serve_gen_init

    ; Determine target end for this chunk: stop cleanly at g_serve_pf_stop if active
    mov     r10, r12
    mov     r11, [rel g_serve_pf_stop]
    test    r11, r11
    jz      .serve_pf_end_ok
    cmp     rax, r11
    jae     .serve_pf_end_ok
    mov     r10, r11
.serve_pf_end_ok:
    mov     r8, r10
    sub     r8, rax
    cmp     r8, LFM3_BATCH_MAX
    jbe     .serve_pf_chunk_ok
    mov     r8d, LFM3_BATCH_MAX
.serve_pf_chunk_ok:
    xor     ecx, ecx
    xor     r9d, r9d
    lea     rdx, [rax + r8]
    cmp     rdx, r12
    jne     .serve_pf_do
    mov     ecx, 1
    mov     r9d, r15d
.serve_pf_do:
    mov     [rel g_chat_i], rdx
    cmp     r8, 1
    je      .serve_pf_single
    lea     rdi, [r13 + rax*4]
    mov     rsi, r8
    mov     rdx, rbx
    mov     r8d, r9d
    push    rsi
    sub     rsp, 8
    call    lfm3_vk_prefill_batch
    add     rsp, 8
    pop     rsi
    cmp     eax, 0xFFFFFFFF
    je      .err_vk_fwd
    mov     r14d, eax
    add     rbx, rsi
    jmp     .serve_pf_chk_save
.serve_pf_single:
    mov     edi, [r13 + rax*4]
    mov     rsi, rbx
    mov     edx, ecx
    mov     ecx, r9d
    call    lfm3_vk_forward
    cmp     eax, 0xFFFFFFFF
    je      .err_vk_fwd
    mov     r14d, eax
    inc     rbx

.serve_pf_chk_save:
    ; If we just reached g_serve_pf_stop, snapshot Slot 0!
    mov     rax, [rel g_serve_pf_stop]
    test    rax, rax
    jz      .serve_pf_lp
    cmp     rbx, rax
    jne     .serve_pf_lp
    xor     edi, edi
    call    lfm3_vk_save_state
    test    rax, rax
    jnz     .err_vk_fwd
    mov     [rel g_ckpt0_len], rbx
    mov     qword [rel g_serve_pf_stop], 0
    mov     rdi, rbx
    call    pool_save_current
    jmp     .serve_pf_lp

.serve_gen_init:
    mov     [rel g_cached_len], rbx
    ; Save Slot 1 at end-of-prompt (survives assistant re-formatting on next agent turn)
    cmp     rbx, LFM3_MAX_PROMPT_TOKS
    ja      .serve_gen_sel
    cmp     rbx, [rel g_ckpt0_len]
    jbe     .serve_gen_sel
    mov     edi, 1
    call    lfm3_vk_save_state
    test    rax, rax
    jnz     .err_vk_fwd
    mov     [rel g_ckpt1_len], rbx
    mov     rdi, rbx
    call    pool_save_current
.serve_gen_sel:
    mov     edi, r14d
    mov     esi, r15d
    call    select_next_token
    mov     r14d, eax
    xor     r13, r13                    ; gen_count = 0

.serve_gen_lp:
    cmp     r13, [rel opt_max_tok]
    jae     .serve_end_len
    cmp     rbx, [rbp + CTX_MAX_SEQ]
    jae     .serve_end_ctx
    cmp     r14d, [rbp + CTX_EOS_1]
    je      .serve_end_stop
    cmp     r14d, [rbp + CTX_EOS_2]
    je      .serve_end_stop
    cmp     r14d, LFM3_TOK_IM_END
    je      .serve_end_stop

    ; Lookup token bytes in vocab table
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
    js      .clean_exit
    test    r8, r8
    jz      .serve_tok_next
    mov     edi, 1
    mov     rsi, r9
    mov     rdx, r8
    call    sys_write_all
    test    rax, rax
    js      .clean_exit

.serve_tok_next:
    ; Record generated token in g_cached_toks[rbx] before forwarding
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
    je      .err_vk_fwd
    mov     edi, eax
    mov     esi, r15d
    call    select_next_token
    mov     r14d, eax
    inc     rbx
    jmp     .serve_gen_lp

.serve_end_stop:
    ; Feed <|im_end|> so cached KV+SWA+Conv matches exact assistant turn end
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
    je      .err_vk_fwd
    inc     rbx
.serve_stop_save:
    xor     r12d, r12d                  ; finish_reason = 0 (stop)
    jmp     .serve_save_turn

.serve_end_len:
    mov     r12d, 1                     ; finish_reason = 1 (length)
    jmp     .serve_save_turn

.serve_end_ctx:
    mov     r12d, 2                     ; finish_reason = 2 (ctx_full)

.serve_save_turn:
    ; Live GPU state is already at rbx (mode 3 hit if next turn continues verbatim)
    mov     [rel g_cached_len], rbx

.serve_send_end:
    mov     dword [rel g_serve_resp], 0xFFFFFFFF
    mov     [rel g_serve_resp + 4], r12d
    mov     edi, 1
    lea     rsi, [rel g_serve_resp]
    mov     edx, 8
    call    sys_write_all
    test    rax, rax
    js      .clean_exit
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
    js      .clean_exit
    jmp     .serve_lp

; ============================================================================
; Error handlers & clean exit
; ============================================================================
.err_cpu:
    mov     edi, 2
    lea     rsi, [rel s_err_cpu]
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group

.err_usage:
    mov     edi, 2
    lea     rsi, [rel s_usage]
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group

.err_model:
    mov     edi, 2
    lea     rsi, [rel s_err_model]
    call    write_cstr
    mov     edi, 2
    call    sys_exit_group

.err_vk_init:
    mov     edi, 2
    lea     rsi, [rel s_err_vk_init]
    call    write_cstr
    call    lfm3_model_free
    mov     edi, 3
    call    sys_exit_group

.err_tokens:
    mov     edi, 2
    lea     rsi, [rel s_err_tokens]
    call    write_cstr
    call    lfm3_vk_free
    call    lfm3_model_free
    mov     edi, 1
    call    sys_exit_group

.err_start_pos:
    mov     edi, 2
    lea     rsi, [rel s_err_start_pos]
    call    write_cstr
    call    lfm3_vk_free
    call    lfm3_model_free
    mov     edi, 1
    call    sys_exit_group

.err_vk_fwd:
    mov     edi, 2
    lea     rsi, [rel s_err_vk_fwd]
    call    write_cstr
    call    lfm3_vk_free
    call    lfm3_model_free
    mov     edi, 4
    call    sys_exit_group

.clean_exit:
    call    pool_free_all
    call    lfm3_vk_free
    call    lfm3_model_free
    xor     edi, edi
    call    sys_exit_group

; ============================================================================
; Read-only strings & numeric constants
; ============================================================================
section .rodata

align 8
d_1e6:          dq 1000000.0
d_1e9:          dq 1000000000.0

flg_m:              db "-m", 0
flg_p:              db "-p", 0
flg_n:              db "-n", 0
flg_ctx:            db "--ctx", 0
flg_chat:           db "--chat", 0
flg_serve_stdio:    db "--serve-stdio", 0
flg_raw:            db "--raw", 0
flg_tokens:         db "--tokens", 0
flg_dump_logits:    db "--dump-logits", 0
flg_temp:           db "--temp", 0
flg_topp:           db "--topp", 0
flg_seed:           db "--seed", 0
flg_prefill_bench:  db "--prefill-bench", 0
flg_start_pos:      db "--start-pos", 0

s_def_prompt:   db "Hello!", 0
s_user_nl:      db "user", 10, 0
s_asst_nl:      db "assistant", 10, 0
s_nl:           db 10, 0
s_chat_prompt:  db "> ", 0
s_cmd_quit:     db "/quit", 0
s_cmd_exit:     db "/exit", 0
s_cmd_clear:    db "/clear", 0
s_cleared:      db "[state cleared]", 10, 0
s_ctx_full:     db "[context full — use /clear]", 10, 0

s_stat_pf:      db "[prefill] ", 0
s_stat_dec:     db "[decode]  ", 0
s_stat_bench:   db "[bench]   ", 0
s_tok_in:       db " tok in ", 0
s_ms_open:      db " ms (", 0
s_toks_close:   db " tok/s)", 10, 0

s_err_cpu:      db "error: CPU lacks required AVX1/F16C/OSXSAVE support", 10, 0
s_err_model:    db "error: failed to load .lfm3bin model", 10, 0
s_err_vk_init:  db "error: Vulkan 1.3 engine initialization failed", 10, 0
s_err_tokens:   db "error: invalid or out-of-range token ID in --tokens", 10, 0
s_err_start_pos: db "error: --start-pos exceeds context window", 10, 0
s_err_vk_fwd:   db "error: Vulkan forward pass failed", 10, 0
s_usage:        db "usage: asm-lfm3 -m <model.lfm3bin> [-p <prompt>] [-n <max_tok>] [--ctx <len>]", 10
                db "       [--chat] [--raw] [--tokens <csv>] [--dump-logits <path>]", 10
                db "       [--temp <f>] [--topp <f>] [--seed <u>] [--prefill-bench <N>] [--start-pos <N>]", 10, 0

; ============================================================================
; Uninitialized CLI state & line buffer (.bss)
; ============================================================================
section .bss
alignb 8
opt_model:          resq 1
opt_prompt:         resq 1
opt_max_tok:        resq 1
opt_ctx_len:        resq 1
opt_tokens_csv:     resq 1
opt_dump_logits:    resq 1
opt_rng:            resq 1
opt_prefill_bench:  resq 1
opt_start_pos:      resq 1
t_prefill_start:    resq 1
t_prefill_ns:       resq 1
t_decode_start:     resq 1
t_decode_ns:        resq 1
g_chat_i:           resq 1
opt_chat:           resd 1
opt_serve_stdio:    resd 1
g_serve_nseg:       resd 1
g_serve_hint_segs:  resd 1
alignb 8
g_serve_lim:        resq 1
g_serve_hint_toks:  resq 1
g_serve_pf_stop:    resq 1
g_cached_len:       resq 1
g_ckpt0_len:        resq 1
g_ckpt1_len:        resq 1
g_serve_hdr:        resd 7
g_serve_seg:        resd 2
g_serve_resp:       resd 3
opt_raw:            resd 1
opt_temp:           resd 1
opt_topp:           resd 1
alignb 16
g_line_buf:         resb 4096
alignb 16
g_bench_toks:       resd LFM3_BATCH_MAX
alignb 16
g_seg_buf:          resb 8192
alignb 16
g_seg_toks:         resd 8192
alignb 16
g_cached_toks:      resd LFM3_MAX_PROMPT_TOKS
alignb 8
g_pool_tick:        resq 1
g_pool_used_bytes:  resq 1
g_serve_pool_hit:   resq 1
alignb 16
g_pool:             resb POOL_MAX_SLOTS * POOL_SLOT_SIZE
