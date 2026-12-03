; ============================================================================
; main.asm — Pure x86-64 NASM CLI & Benchmark Runner for Inkling-2-Mini Vulkan
; Zero C, zero C++, zero libc — _start entry point, pure AVX1 profile
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "ik2_constants.inc"

extern ik2_vk_init
extern ik2_vk_free
extern ik2_vk_reset_kv
extern ik2_vk_forward_batch
extern ik2_vk_get_stats
extern ik2_vk_prof_reset
extern ik2_vk_prof_get

extern sys_openat_ro
extern sys_openat_wr
extern sys_close
extern sys_fstat
extern sys_mmap_file
extern sys_mmap_anon
extern sys_munmap
extern sys_write_all
extern sys_clock_ns
extern sys_exit_group
extern str_len
extern str_eq
extern parse_u64
extern write_cstr
extern write_u64
extern write_f64_2dp
extern tok_write_stdout

global _start
global g_ctx

section .text

_start:
    mov     r12, [rsp]                  ; argc
    lea     r13, [rsp + 8]              ; argv
    and     rsp, -16                    ; 16-byte stack alignment

    ; Initialize CLI defaults
    lea     rax, [str_default_model]
    mov     [opt_model], rax
    mov     qword [opt_prompt], 0
    mov     qword [opt_n], 32
    mov     qword [opt_max_seq], 4096
    mov     qword [opt_bench], 0
    mov     qword [opt_conc], 1
    mov     qword [opt_bench_prompt], 64
    mov     qword [opt_bench_gen], 64
    mov     qword [opt_dump_logits], 0

    mov     qword [model_fd], -1
    mov     qword [model_mmap_base], 0
    mov     qword [model_mmap_size], 0
    mov     qword [logits_buf_ptr], 0
    mov     qword [logits_buf_bytes], 0
    mov     qword [vk_initialized], 0

    ; Parse argv[1..argc-1]
    mov     rbx, 1
.arg_loop:
    cmp     rbx, r12
    jge     .args_done
    mov     r14, [r13 + rbx * 8]

    mov     rdi, r14
    lea     rsi, [str_opt_m]
    call    str_eq
    test    rax, rax
    jnz     .parse_m

    mov     rdi, r14
    lea     rsi, [str_opt_p]
    call    str_eq
    test    rax, rax
    jnz     .parse_p

    mov     rdi, r14
    lea     rsi, [str_opt_n]
    call    str_eq
    test    rax, rax
    jnz     .parse_n

    mov     rdi, r14
    lea     rsi, [str_opt_max_seq]
    call    str_eq
    test    rax, rax
    jnz     .parse_max_seq

    mov     rdi, r14
    lea     rsi, [str_opt_bench]
    call    str_eq
    test    rax, rax
    jnz     .parse_bench

    mov     rdi, r14
    lea     rsi, [str_opt_conc]
    call    str_eq
    test    rax, rax
    jnz     .parse_conc

    mov     rdi, r14
    lea     rsi, [str_opt_prompt]
    call    str_eq
    test    rax, rax
    jnz     .parse_bench_prompt

    mov     rdi, r14
    lea     rsi, [str_opt_gen]
    call    str_eq
    test    rax, rax
    jnz     .parse_bench_gen

    mov     rdi, r14
    lea     rsi, [str_opt_dump_logits]
    call    str_eq
    test    rax, rax
    jnz     .parse_dump_logits

    inc     rbx
    jmp     .arg_loop

.parse_m:
    inc     rbx
    cmp     rbx, r12
    jge     .args_done
    mov     rax, [r13 + rbx * 8]
    mov     [opt_model], rax
    inc     rbx
    jmp     .arg_loop

.parse_p:
    inc     rbx
    cmp     rbx, r12
    jge     .args_done
    mov     rax, [r13 + rbx * 8]
    mov     [opt_prompt], rax
    inc     rbx
    jmp     .arg_loop

.parse_n:
    inc     rbx
    cmp     rbx, r12
    jge     .args_done
    mov     rdi, [r13 + rbx * 8]
    call    parse_u64
    mov     [opt_n], rax
    inc     rbx
    jmp     .arg_loop

.parse_max_seq:
    inc     rbx
    cmp     rbx, r12
    jge     .args_done
    mov     rdi, [r13 + rbx * 8]
    call    parse_u64
    mov     [opt_max_seq], rax
    inc     rbx
    jmp     .arg_loop

.parse_bench:
    mov     qword [opt_bench], 1
    inc     rbx
    jmp     .arg_loop

.parse_conc:
    inc     rbx
    cmp     rbx, r12
    jge     .args_done
    mov     rdi, [r13 + rbx * 8]
    call    parse_u64
    mov     [opt_conc], rax
    inc     rbx
    jmp     .arg_loop

.parse_bench_prompt:
    inc     rbx
    cmp     rbx, r12
    jge     .args_done
    mov     rdi, [r13 + rbx * 8]
    call    parse_u64
    mov     [opt_bench_prompt], rax
    inc     rbx
    jmp     .arg_loop

.parse_bench_gen:
    inc     rbx
    cmp     rbx, r12
    jge     .args_done
    mov     rdi, [r13 + rbx * 8]
    call    parse_u64
    mov     [opt_bench_gen], rax
    inc     rbx
    jmp     .arg_loop

.parse_dump_logits:
    inc     rbx
    cmp     rbx, r12
    jge     .args_done
    mov     rax, [r13 + rbx * 8]
    mov     [opt_dump_logits], rax
    inc     rbx
    jmp     .arg_loop

.args_done:
    ; Clamp max_seq to 1..IK2_FULL_CAP (32768)
    mov     rax, [opt_max_seq]
    cmp     rax, 1
    jae     .ms_min_ok
    mov     rax, 1
.ms_min_ok:
    cmp     rax, IK2_FULL_CAP
    jbe     .ms_max_ok
    mov     rax, IK2_FULL_CAP
.ms_max_ok:
    mov     [opt_max_seq], rax

    ; Clamp conc to 1..IK2_MAX_BATCH (8)
    mov     rax, [opt_conc]
    cmp     rax, 1
    jae     .c_min_ok
    mov     rax, 1
.c_min_ok:
    cmp     rax, IK2_MAX_BATCH
    jbe     .c_max_ok
    mov     rax, IK2_MAX_BATCH
.c_max_ok:
    mov     [opt_conc], rax

    ; ========================================================================
    ; 1. Open, fstat, and mmap(PROT_READ, MAP_PRIVATE) the .ik2bin model
    ; ========================================================================
    mov     rdi, [opt_model]
    call    sys_openat_ro
    test    rax, rax
    js      .err_open
    mov     [model_fd], rax

    mov     edi, eax
    lea     rsi, [stat_buf]
    call    sys_fstat
    test    rax, rax
    js      .err_stat

    mov     rax, [stat_buf + STAT_ST_SIZE]
    cmp     rax, IK2_HEADER_BYTES
    jb      .err_hdr
    mov     [model_mmap_size], rax

    mov     rdi, rax
    mov     rsi, [model_fd]
    call    sys_mmap_file
    test    rax, rax
    js      .err_mmap
    mov     [model_mmap_base], rax
    mov     r12, rax                    ; r12 = mmap_base

    ; Validate .ik2bin v1 header magic, version, and file bounds
    cmp     dword [r12 + IK2_HDR_MAGIC], IK2_MAGIC
    jne     .err_hdr
    cmp     dword [r12 + IK2_HDR_VERSION], IK2_VERSION
    jne     .err_hdr

    mov     rax, [r12 + IK2_HDR_TOTAL_FILE_BYTES]
    cmp     rax, IK2_HEADER_BYTES + IK2_N_PHYS_LAYERS * IK2_LD_SIZE
    jb      .err_hdr
    cmp     [model_mmap_size], rax
    jb      .err_hdr

    mov     eax, [r12 + IK2_HDR_VOCAB_SIZE]
    test    eax, eax
    jnz     .vocab_ok
    mov     eax, IK2_VOCAB_SIZE
.vocab_ok:
    mov     [model_vocab_size], rax

    mov     eax, [r12 + IK2_HDR_EOS_ID]
    test    eax, eax
    jnz     .eos_ok
    mov     eax, IK2_EOS_ID
.eos_ok:
    mov     [model_eos_id], rax

    ; ========================================================================
    ; 2. Initialize tokenizer in g_ctx from mmap_base + header.off_tok
    ;    .ik2bin tok_header (<8Q>):
    ;      +0: off_tok_offs, +8: off_tok_bytes, +16: off_b2t, +24: off_ht,
    ;      +32: len_tok_bytes, +40: n_merges, +48: ht_size, +56: vocab_unpadded
    ; ========================================================================
    mov     rax, [r12 + IK2_HDR_OFF_TOK]
    mov     r10, [model_mmap_size]
    cmp     rax, r10
    ja      .err_hdr
    sub     r10, rax                    ; r10 = tok_avail = model_mmap_size - off_tok
    cmp     r10, IK2_TOK_HEADER_BYTES
    jb      .err_hdr

    lea     r9, [r12 + rax]             ; r9 = tok_base
    lea     rbp, [g_ctx]
    mov     [rbp + CTX_MMAP_BASE], r12
    mov     rax, [model_mmap_size]
    mov     [rbp + CTX_MMAP_SIZE], rax

    ; Validate ht_size >= 2 and power-of-2: (ht_size & (ht_size - 1)) == 0
    mov     rcx, [r9 + 48]              ; ht_size
    cmp     rcx, 2
    jb      .err_hdr
    lea     rax, [rcx - 1]
    test    rcx, rax
    jnz     .err_hdr
    mov     [rbp + CTX_HT_MASK], rax
    bsr     rdx, rcx
    mov     eax, 64
    sub     eax, edx
    mov     [tok_ht_shift], rax

    ; Validate off_ht + ht_size * 16 <= tok_avail (overflow-free)
    mov     rdx, [r9 + 24]              ; off_ht
    cmp     rdx, r10
    ja      .err_hdr
    mov     r8, r10
    sub     r8, rdx
    shr     r8, 4                       ; floor((tok_avail - off_ht) / 16)
    cmp     rcx, r8
    ja      .err_hdr
    lea     rax, [r9 + rdx]
    mov     [rbp + CTX_HT_PTR], rax

    ; Resolve and validate vocab_unpadded and off_tok_offs + (vocab_unpadded + 1) * 4 <= tok_avail
    mov     rcx, [r9 + 56]              ; vocab_unpadded
    test    rcx, rcx
    jnz     .vunp_ok
    mov     ecx, [r12 + IK2_HDR_VOCAB_UNPADDED]
    test    rcx, rcx
    jz      .err_hdr
.vunp_ok:
    mov     rdx, [r9 + 0]               ; off_tok_offs
    cmp     rdx, r10
    ja      .err_hdr
    mov     r8, r10
    sub     r8, rdx
    shr     r8, 2                       ; floor((tok_avail - off_tok_offs) / 4)
    test    r8, r8
    jz      .err_hdr
    dec     r8                          ; max vocab_unpadded so (vocab_unpadded + 1) * 4 <= rem
    cmp     rcx, r8
    ja      .err_hdr
    lea     rax, [r9 + rdx]
    mov     [rbp + CTX_TOK_OFFS_PTR], rax
    mov     [rbp + CTX_VOCAB_SIZE], rcx

    ; Validate off_tok_bytes + len_tok_bytes <= tok_avail (overflow-free)
    mov     rdx, [r9 + 8]               ; off_tok_bytes
    cmp     rdx, r10
    ja      .err_hdr
    mov     r8, r10
    sub     r8, rdx
    cmp     [r9 + 32], r8               ; len_tok_bytes <= tok_avail - off_tok_bytes
    ja      .err_hdr
    lea     rax, [r9 + rdx]
    mov     [rbp + CTX_TOK_BYTES_PTR], rax

    ; Validate off_b2t + 1024 <= tok_avail (overflow-free)
    mov     rdx, [r9 + 16]              ; off_b2t
    cmp     rdx, r10
    ja      .err_hdr
    mov     r8, r10
    sub     r8, rdx
    cmp     r8, 1024                    ; 256 * sizeof(uint32)
    jb      .err_hdr
    lea     rax, [r9 + rdx]
    mov     [rbp + CTX_B2T_PTR], rax

    mov     rax, [model_eos_id]
    mov     [rbp + CTX_EOS_1], rax
    mov     [rbp + CTX_EOS_2], rax

    ; ========================================================================
    ; 3. Allocate logits dump buffer if --dump-logits was requested
    ;    batch_logits = (opt_bench != 0 ? opt_conc : 1)
    ;    vocab_elems  = max(model_vocab_size, IK2_VOCAB_UNPADDED)
    ;    logits_buf_bytes = batch_logits * vocab_elems * 4
    ; ========================================================================
    cmp     qword [opt_dump_logits], 0
    je      .no_logits_alloc
    mov     rcx, 1
    cmp     qword [opt_bench], 0
    je      .lb_batch_ok
    mov     rcx, [opt_conc]
.lb_batch_ok:
    mov     rax, [model_vocab_size]
    cmp     rax, IK2_VOCAB_UNPADDED
    jae     .lb_vocab_ok
    mov     rax, IK2_VOCAB_UNPADDED
.lb_vocab_ok:
    imul    rax, rcx                    ; batch_logits * vocab_elems
    shl     rax, 2                      ; * sizeof(float)
    mov     [logits_buf_bytes], rax
    mov     rdi, rax
    call    sys_mmap_anon
    test    rax, rax
    js      .err_mmap
    mov     [logits_buf_ptr], rax
.no_logits_alloc:

    ; ========================================================================
    ; 4. Initialize Vulkan engine: ik2_vk_init(mmap_base, mmap_size, max_seq, conc)
    ; ========================================================================
    call    sys_clock_ns
    mov     r14, rax

    mov     rdi, [model_mmap_base]
    mov     rsi, [model_mmap_size]
    mov     rdx, [opt_max_seq]
    mov     rcx, [opt_conc]
    call    ik2_vk_init
    test    rax, rax
    jnz     .err_vk
    mov     qword [vk_initialized], 1

    call    sys_clock_ns
    sub     rax, r14
    mov     [t_init_ns], rax

    ; Print concise startup banner to stderr
    mov     edi, 2
    lea     rsi, [str_banner]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [opt_max_seq]
    call    write_u64
    mov     edi, 2
    lea     rsi, [str_conc_lbl]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [opt_conc]
    call    write_u64
    mov     edi, 2
    lea     rsi, [str_init_lbl]
    call    write_cstr
    vcvtsi2sd xmm0, xmm0, qword [t_init_ns]
    vdivsd  xmm0, xmm0, [rel c_1e6]
    mov     edi, 2
    call    write_f64_2dp
    mov     edi, 2
    lea     rsi, [str_ms_nl]
    call    write_cstr

    ; Dispatch benchmark mode vs normal text generation mode
    cmp     qword [opt_bench], 0
    jne     .run_bench

    ; ========================================================================
    ; 5A. Normal Text Generation Mode (-p / -n)
    ; ========================================================================
    mov     r14, [opt_prompt]
    test    r14, r14
    jnz     .have_prompt
    lea     r14, [str_default_prompt]
.have_prompt:
    mov     rdi, r14
    call    str_len
    mov     rsi, rax                    ; byte len
    mov     rdi, r14                    ; text ptr
    lea     rdx, [g_prompt_toks]        ; out_toks
    mov     rcx, [opt_max_seq]          ; max_toks
    call    ik2_encode_bpe
    mov     r15, rax                    ; n_prompt
    test    r15, r15
    jnz     .prompt_nonempty
    mov     dword [g_prompt_toks], 1
    mov     r15, 1
.prompt_nonempty:
    mov     [n_prompt_saved], r15

    ; Prefill prompt tokens pos = 0 .. n_prompt - 1
    call    sys_clock_ns
    mov     [t_prefill_start], rax

    xor     ebp, ebp                    ; pos = 0
.np_loop:
    mov     eax, [g_prompt_toks + rbp * 4]
    mov     [batch_toks], eax
    mov     [batch_poss], ebp

    xor     r8d, r8d                    ; ptr_out_logits = NULL
    lea     rax, [rbp + 1]
    cmp     rax, r15
    jne     .np_call
    mov     r8, [logits_buf_ptr]        ; capture logits on final prefill step (first decode prediction)
.np_call:
    lea     rdi, [batch_toks]
    lea     rsi, [batch_poss]
    mov     rdx, 1                      ; B = 1
    lea     rcx, [batch_out]
    call    ik2_vk_forward_batch
    test    rax, rax
    jnz     .err_step

    inc     rbp
    cmp     rbp, r15
    jb      .np_loop

    call    sys_clock_ns
    sub     rax, [t_prefill_start]
    mov     [t_prefill_ns], rax

    ; Dump logits binary file if requested
    cmp     qword [logits_buf_ptr], 0
    je      .np_no_dump
    call    dump_logits_file
    test    rax, rax
    js      .err_dump
.np_no_dump:

    ; Decode loop: up to opt_n tokens, stopping on eos_id (200006)
    call    sys_clock_ns
    mov     [t_decode_start], rax

    mov     r12d, [batch_out]           ; first generated token
    xor     r13d, r13d                  ; gen_count = 0
.nd_loop:
    cmp     r13, [opt_n]
    jae     .nd_done
    cmp     r12d, dword [model_eos_id]
    je      .nd_done

    mov     edi, r12d
    call    tok_write_stdout

    inc     r13
    cmp     r13, [opt_n]
    jae     .nd_done
    cmp     rbp, [opt_max_seq]
    jae     .nd_done

    mov     [batch_toks], r12d
    mov     [batch_poss], ebp
    lea     rdi, [batch_toks]
    lea     rsi, [batch_poss]
    mov     rdx, 1
    lea     rcx, [batch_out]
    xor     r8d, r8d
    call    ik2_vk_forward_batch
    test    rax, rax
    jnz     .err_step

    mov     r12d, [batch_out]
    inc     rbp
    jmp     .nd_loop

.nd_done:
    call    sys_clock_ns
    sub     rax, [t_decode_start]
    mov     [t_decode_ns], rax

    mov     edi, 1
    lea     rsi, [str_nl]
    call    write_cstr

    lea     rdi, [strata_stats]
    call    ik2_vk_get_stats
    lea     rdi, [prof_stats]
    call    ik2_vk_prof_get

    mov     rdi, [n_prompt_saved]       ; prefill_toks
    mov     rsi, r13                    ; decode_toks
    mov     rdx, 1                      ; conc = 1
    call    print_metrics
    jmp     .cleanup

    ; ========================================================================
    ; 5B. Synthetic / Reproducible Benchmark Mode (--bench)
    ; ========================================================================
.run_bench:
    mov     r14, [opt_conc]             ; B
    mov     r15, [opt_bench_prompt]     ; P
    mov     rbx, [opt_bench_gen]        ; G

    ; Ensure P >= 1 and P + G <= opt_max_seq
    cmp     r15, 1
    jae     .bp_min_ok
    mov     r15, 1
.bp_min_ok:
    mov     rax, [opt_max_seq]
    cmp     r15, rax
    jbe     .bp_max_ok
    mov     r15, rax
.bp_max_ok:
    sub     rax, r15                    ; remaining slots for decode
    cmp     rbx, rax
    jbe     .bg_max_ok
    mov     rbx, rax
.bg_max_ok:
    mov     [n_prompt_saved], r15
    mov     [n_bench_gen_saved], rbx

    call    ik2_vk_reset_kv

    ; Prefill phase: P steps of batch B
    call    sys_clock_ns
    mov     [t_prefill_start], rax

    xor     ebp, ebp                    ; pos = 0 .. P - 1
.bp_loop:
    cmp     rbp, r15
    jae     .bp_done

    xor     ecx, ecx
.bp_fill:
    mov     eax, ebp
    imul    eax, 31
    add     eax, ecx
    and     eax, 0x3FFF
    add     eax, 100
    mov     [batch_toks + rcx * 4], eax
    mov     [batch_poss + rcx * 4], ebp
    inc     ecx
    cmp     rcx, r14
    jb      .bp_fill

    lea     rdi, [batch_toks]
    lea     rsi, [batch_poss]
    mov     rdx, r14                    ; B
    lea     rcx, [batch_out]
    xor     r8d, r8d
    call    ik2_vk_forward_batch
    test    rax, rax
    jnz     .err_step

    inc     rbp
    jmp     .bp_loop

.bp_done:
    call    sys_clock_ns
    sub     rax, [t_prefill_start]
    mov     [t_prefill_ns], rax

    ; Decode phase: G steps of batch B
    call    ik2_vk_prof_reset
    call    sys_clock_ns
    mov     [t_decode_start], rax

    xor     r13d, r13d                  ; step = 0 .. G - 1
.bd_loop:
    cmp     r13, [n_bench_gen_saved]
    jae     .bd_done

    xor     ecx, ecx
.bd_fill:
    mov     eax, [batch_out + rcx * 4]
    mov     [batch_toks + rcx * 4], eax
    mov     [batch_poss + rcx * 4], ebp
    inc     ecx
    cmp     rcx, r14
    jb      .bd_fill

    xor     r8d, r8d
    test    r13, r13
    jnz     .bd_call
    mov     r8, [logits_buf_ptr]        ; dump logits on first decode step if requested
.bd_call:
    lea     rdi, [batch_toks]
    lea     rsi, [batch_poss]
    mov     rdx, r14                    ; B
    lea     rcx, [batch_out]
    call    ik2_vk_forward_batch
    test    rax, rax
    jnz     .err_step

    test    r13, r13
    jnz     .bd_no_dump
    cmp     qword [logits_buf_ptr], 0
    je      .bd_no_dump
    call    dump_logits_file
    test    rax, rax
    js      .err_dump
.bd_no_dump:

    inc     rbp
    inc     r13
    jmp     .bd_loop

.bd_done:
    call    sys_clock_ns
    sub     rax, [t_decode_start]
    mov     [t_decode_ns], rax

    lea     rdi, [strata_stats]
    call    ik2_vk_get_stats
    lea     rdi, [prof_stats]
    call    ik2_vk_prof_get

    mov     rdi, [n_prompt_saved]
    imul    rdi, r14                    ; total prefill toks = B * P
    mov     rsi, r13
    imul    rsi, r14                    ; total decode toks  = B * G
    mov     rdx, r14                    ; B
    call    print_metrics

    ; ========================================================================
    ; 6. Clean Shutdown: ik2_vk_free, munmap, close, exit(0)
    ; ========================================================================
.cleanup:
    xor     r12d, r12d                  ; exit_code = 0
.cleanup_with_code:
    cmp     qword [vk_initialized], 0
    je      .skip_vk_free
    call    ik2_vk_free
.skip_vk_free:
    mov     rdi, [logits_buf_ptr]
    test    rdi, rdi
    jz      .skip_logits_unmap
    mov     rsi, [logits_buf_bytes]
    call    sys_munmap
.skip_logits_unmap:
    mov     rdi, [model_mmap_base]
    test    rdi, rdi
    jz      .skip_model_unmap
    mov     rsi, [model_mmap_size]
    call    sys_munmap
.skip_model_unmap:
    mov     rdi, [model_fd]
    cmp     rdi, 0
    jl      .skip_close
    call    sys_close
.skip_close:
    mov     edi, r12d
    call    sys_exit_group

.err_open:
    mov     edi, 2
    lea     rsi, [str_err_open]
    call    write_cstr
    mov     r12d, 1
    jmp     .cleanup_with_code
.err_stat:
    mov     edi, 2
    lea     rsi, [str_err_stat]
    call    write_cstr
    mov     r12d, 1
    jmp     .cleanup_with_code
.err_mmap:
    mov     edi, 2
    lea     rsi, [str_err_mmap]
    call    write_cstr
    mov     r12d, 1
    jmp     .cleanup_with_code
.err_hdr:
    mov     edi, 2
    lea     rsi, [str_err_hdr]
    call    write_cstr
    mov     r12d, 1
    jmp     .cleanup_with_code
.err_vk:
    mov     edi, 2
    lea     rsi, [str_err_vk]
    call    write_cstr
    mov     r12d, 2
    jmp     .cleanup_with_code
.err_step:
    mov     edi, 2
    lea     rsi, [str_err_step]
    call    write_cstr
    mov     r12d, 3
    jmp     .cleanup_with_code
.err_dump:
    mov     r12d, 4
    jmp     .cleanup_with_code

; ============================================================================
; uint64 ik2_encode_bpe(const uint8 *text [rdi], uint64 len [rsi],
;                       uint32 *out_toks [rdx], uint64 max_toks [rcx])
; Byte-level BPE encoder matching .ik2bin v1 merge table layout:
;   entry (16B): { uint32 a, uint32 b, uint32 merged_id, uint32 rank_plus_1 }
;   empty slot: rank_plus_1 == 0
;   hash slot:  (((uint64)a << 32 | b) * FIB_MULT_64) >> tok_ht_shift
; ============================================================================
ik2_encode_bpe:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                     ; [rsp+0]=limit, [rsp+8]=shift, [rsp+16]=idx

    cmp     rsi, rcx
    jbe     .len_ok
    mov     rsi, rcx
.len_ok:
    test    rsi, rsi
    jz      .ret_zero

    lea     r12, [g_ctx]
    mov     r8,  [r12 + CTX_B2T_PTR]    ; uint32 byte_to_tok[256]
    mov     r13, [r12 + CTX_HT_PTR]     ; MergeEntry[HT_SIZE]
    mov     r14, [r12 + CTX_HT_MASK]    ; HT_SIZE - 1
    mov     r15, rdx                    ; out_toks
    mov     rbx, rsi                    ; n = len
    mov     rax, [tok_ht_shift]
    mov     [rsp + 8], rax              ; save shift

    ; Step 1: map each raw byte -> single-byte base token ID
    xor     eax, eax
.map_lp:
    cmp     rax, rbx
    jae     .bpe_loop
    movzx   ecx, byte [rdi + rax]
    mov     ecx, [r8 + rcx * 4]
    mov     [r15 + rax * 4], ecx
    inc     rax
    jmp     .map_lp

    ; Step 2: Greedy lowest-rank BPE merge loop
.bpe_loop:
    cmp     rbx, 2
    jb      .done

    mov     ebp, 0xFFFFFFFF             ; best_rank = UINT32_MAX
    mov     r9, -1                      ; best_idx = -1
    xor     r10d, r10d                  ; best_merged = 0

    lea     rax, [rbx - 1]
    mov     [rsp + 0], rax              ; limit = n - 1
    mov     qword [rsp + 16], 0         ; i = 0
    mov     rsi, FIB_MULT_64

.scan_lp:
    mov     r11, [rsp + 16]
    cmp     r11, [rsp + 0]
    jae     .scan_done

    mov     r8d, [r15 + r11 * 4]        ; a = toks[i]
    mov     edx, [r15 + r11 * 4 + 4]    ; b = toks[i + 1]

    mov     rax, r8
    shl     rax, 32
    or      rax, rdx                    ; key = (a << 32) | b
    imul    rax, rsi                    ; key * FIB_MULT_64
    mov     cl, byte [rsp + 8]          ; tok_ht_shift (44 for 2^20)
    shr     rax, cl                     ; initial slot
    and     rax, r14                    ; clamp to CTX_HT_MASK

.probe_lp:
    mov     rdi, rax
    shl     rdi, 4                      ; slot * 16
    mov     ecx, [r13 + rdi + 12]       ; rank_plus_1
    test    ecx, ecx
    jz      .scan_next                  ; empty slot -> pair not found
    cmp     [r13 + rdi + 0], r8d        ; entry.a == a?
    jne     .probe_next
    cmp     [r13 + rdi + 4], edx        ; entry.b == b?
    jne     .probe_next

    ; Match! Check if rank_plus_1 < best_rank
    cmp     ecx, ebp
    jae     .scan_next
    mov     ebp, ecx
    mov     r9, r11
    mov     r10d, [r13 + rdi + 8]       ; entry.merged_id
    jmp     .scan_next

.probe_next:
    inc     rax
    and     rax, r14
    jmp     .probe_lp

.scan_next:
    inc     qword [rsp + 16]
    jmp     .scan_lp

.scan_done:
    cmp     r9, 0
    jl      .done                       ; no mergeable pair found

    ; Apply best merge: toks[best_idx] = best_merged, shift tail left by 1
    mov     [r15 + r9 * 4], r10d
    lea     rcx, [r9 + 1]
    lea     rdx, [rbx - 1]
.shift_lp:
    cmp     rcx, rdx
    jae     .shift_done
    mov     eax, [r15 + rcx * 4 + 4]
    mov     [r15 + rcx * 4], eax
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

; ============================================================================
; int64 dump_logits_file(void)
; Writes seq 0 logits ([model_vocab_size] * 4 bytes from [logits_buf_ptr])
; to [opt_dump_logits]. Returns 0 on success, negative errno on failure.
; ============================================================================
dump_logits_file:
    push    rbx
    push    r12
    sub     rsp, 8                      ; maintain 16-byte stack alignment
    mov     rdi, [opt_dump_logits]
    call    sys_openat_wr
    test    rax, rax
    js      .err_open_ret
    mov     rbx, rax                    ; fd
    mov     edi, ebx
    mov     rsi, [logits_buf_ptr]
    mov     rdx, [model_vocab_size]
    shl     rdx, 2                      ; seq 0: model_vocab_size * sizeof(float)
    call    sys_write_all
    mov     r12, rax                    ; save sys_write_all result before sys_close
    mov     edi, ebx
    call    sys_close
    test    r12, r12
    js      .err
    xor     eax, eax
    add     rsp, 8
    pop     r12
    pop     rbx
    ret
.err_open_ret:
    mov     r12, rax
.err:
    mov     edi, 2
    lea     rsi, [str_err_dump]
    call    write_cstr
    mov     rax, r12                    ; propagate negative error code to caller
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ============================================================================
; void print_metrics(uint64 prefill_toks [rdi], uint64 decode_toks [rsi],
;                    uint64 conc [rdx])
; Prints prefill/decode latency & tok/s plus Strata cache statistics to stderr.
; ============================================================================
print_metrics:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 24

    mov     r12, rdi                    ; prefill_toks
    mov     r13, rsi                    ; decode_toks
    mov     r14, rdx                    ; conc

    ; --- Prefill line ---
    mov     edi, 2
    lea     rsi, [str_m_prefill]
    call    write_cstr
    mov     edi, 2
    mov     rsi, r12
    call    write_u64
    mov     edi, 2
    lea     rsi, [str_m_toks_in]
    call    write_cstr

    vcvtsi2sd xmm0, xmm0, qword [t_prefill_ns]
    vdivsd  xmm0, xmm0, [rel c_1e6]
    mov     edi, 2
    call    write_f64_2dp
    mov     edi, 2
    lea     rsi, [str_m_ms_eq]
    call    write_cstr

    vcvtsi2sd xmm0, xmm0, r12
    vmulsd  xmm0, xmm0, [rel c_1e9]
    mov     rax, [t_prefill_ns]
    test    rax, rax
    jnz     .pf_ns_ok
    mov     rax, 1
.pf_ns_ok:
    vcvtsi2sd xmm1, xmm1, rax
    vdivsd  xmm0, xmm0, xmm1
    mov     edi, 2
    call    write_f64_2dp
    mov     edi, 2
    lea     rsi, [str_m_toks_s]
    call    write_cstr

    ; --- Decode line ---
    mov     edi, 2
    lea     rsi, [str_m_decode]
    call    write_cstr
    mov     edi, 2
    mov     rsi, r13
    call    write_u64
    mov     edi, 2
    lea     rsi, [str_m_toks_in]
    call    write_cstr

    vcvtsi2sd xmm0, xmm0, qword [t_decode_ns]
    vdivsd  xmm0, xmm0, [rel c_1e6]
    mov     edi, 2
    call    write_f64_2dp
    mov     edi, 2
    lea     rsi, [str_m_ms_eq]
    call    write_cstr

    vcvtsi2sd xmm0, xmm0, r13
    vmulsd  xmm0, xmm0, [rel c_1e9]
    mov     rax, [t_decode_ns]
    test    rax, rax
    jnz     .dc_ns_ok
    mov     rax, 1
.dc_ns_ok:
    vcvtsi2sd xmm1, xmm1, rax
    vdivsd  xmm0, xmm0, xmm1
    vmovsd  [rsp], xmm0                 ; spill total_tok_s across calls
    mov     edi, 2
    call    write_f64_2dp
    mov     edi, 2
    lea     rsi, [str_m_agg]
    call    write_cstr

    ; per_seq_tok_s = total_tok_s / conc
    vmovsd  xmm0, [rsp]
    vcvtsi2sd xmm1, xmm1, r14
    vdivsd  xmm0, xmm0, xmm1
    mov     edi, 2
    call    write_f64_2dp
    mov     edi, 2
    lea     rsi, [str_m_per]
    call    write_cstr

    ; --- Strata cache stats line ---
    mov     edi, 2
    lea     rsi, [str_m_strata]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [strata_stats + 0]     ; hits
    call    write_u64
    mov     edi, 2
    lea     rsi, [str_m_misses]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [strata_stats + 8]     ; misses
    call    write_u64
    mov     edi, 2
    lea     rsi, [str_m_hitrate]
    call    write_cstr

    mov     rax, [strata_stats + 0]     ; hits
    mov     rdx, [strata_stats + 8]     ; misses
    add     rdx, rax                    ; total = hits + misses
    test    rdx, rdx
    jz      .hr_zero
    vcvtsi2sd xmm0, xmm0, rax
    vmulsd  xmm0, xmm0, [rel c_100]
    vcvtsi2sd xmm1, xmm1, rdx
    vdivsd  xmm0, xmm0, xmm1
    jmp     .hr_print
.hr_zero:
    vxorpd  xmm0, xmm0, xmm0
.hr_print:
    mov     edi, 2
    call    write_f64_2dp
    mov     edi, 2
    lea     rsi, [str_m_prom]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [strata_stats + 16]    ; promotions
    call    write_u64
    mov     edi, 2
    lea     rsi, [str_m_slots]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [strata_stats + 24]    ; slots_total
    call    write_u64
    mov     edi, 2
    lea     rsi, [str_nl]
    call    write_cstr

    ; --- Micro-profile line (ms/tok during decode) ---
    test    r13, r13
    jz      .skip_prof_print
    vcvtsi2sd xmm1, xmm1, r13
    vmulsd  xmm1, xmm1, [rel c_1e6]
    vmovsd  [rsp + 8], xmm1             ; denom = decode_toks * 1e6

    mov     edi, 2
    lea     rsi, [str_m_prof]
    call    write_cstr
    vcvtsi2sd xmm0, xmm0, qword [prof_stats + 0]
    vdivsd  xmm0, xmm0, [rsp + 8]
    mov     edi, 2
    call    write_f64_2dp

    mov     edi, 2
    lea     rsi, [str_m_p_cpu]
    call    write_cstr
    vcvtsi2sd xmm0, xmm0, qword [prof_stats + 8]
    vdivsd  xmm0, xmm0, [rsp + 8]
    mov     edi, 2
    call    write_f64_2dp

    mov     edi, 2
    lea     rsi, [str_m_p_gpu]
    call    write_cstr
    vcvtsi2sd xmm0, xmm0, qword [prof_stats + 16]
    vdivsd  xmm0, xmm0, [rsp + 8]
    mov     edi, 2
    call    write_f64_2dp

    mov     edi, 2
    lea     rsi, [str_m_p_dma]
    call    write_cstr
    vcvtsi2sd xmm0, xmm0, qword [prof_stats + 24]
    vdivsd  xmm0, xmm0, [rsp + 8]
    mov     edi, 2
    call    write_f64_2dp

    mov     edi, 2
    lea     rsi, [str_m_p_lm]
    call    write_cstr
    vcvtsi2sd xmm0, xmm0, qword [prof_stats + 32]
    vdivsd  xmm0, xmm0, [rsp + 8]
    mov     edi, 2
    call    write_f64_2dp

    mov     edi, 2
    lea     rsi, [str_m_p_oth]
    call    write_cstr
    vcvtsi2sd xmm0, xmm0, qword [prof_stats + 40]
    vdivsd  xmm0, xmm0, [rsp + 8]
    mov     edi, 2
    call    write_f64_2dp

    mov     edi, 2
    lea     rsi, [str_nl]
    call    write_cstr
.skip_prof_print:

    add     rsp, 24
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

section .rodata
align 8
c_100:                  dq 100.0
c_1e6:                  dq 1000000.0
c_1e9:                  dq 1000000000.0

str_default_model:      db "models/inkling2-mini/inkling2-mini-q2_0.ik2bin", 0
str_default_prompt:     db "The capital of France is", 0

str_opt_m:              db "-m", 0
str_opt_p:              db "-p", 0
str_opt_n:              db "-n", 0
str_opt_max_seq:        db "--max-seq", 0
str_opt_bench:          db "--bench", 0
str_opt_conc:           db "--conc", 0
str_opt_prompt:         db "--prompt", 0
str_opt_gen:            db "--gen", 0
str_opt_dump_logits:    db "--dump-logits", 0

str_banner:             db "[inkling2-vk] max_seq=", 0
str_conc_lbl:           db " | conc=", 0
str_init_lbl:           db " | init=", 0
str_ms_nl:              db " ms", 10, 0
str_nl:                 db 10, 0

str_m_prefill:          db "[inkling2-vk] PREFILL: ", 0
str_m_decode:           db "[inkling2-vk] DECODE:  ", 0
str_m_toks_in:          db " toks in ", 0
str_m_ms_eq:            db " ms = ", 0
str_m_toks_s:           db " tok/s", 10, 0
str_m_agg:              db " tok/s (", 0
str_m_per:              db " tok/s/seq)", 10, 0
str_m_strata:           db "[inkling2-vk] STRATA:  hits=", 0
str_m_misses:           db " misses=", 0
str_m_hitrate:          db " hit_rate=", 0
str_m_prom:             db "% promotions=", 0
str_m_slots:            db " slots=", 0
str_m_prof:             db "[inkling2-vk] PROF(ms/tok): pre_moe=", 0
str_m_p_cpu:            db " cpu_miss=", 0
str_m_p_gpu:            db " gpu_wait=", 0
str_m_p_dma:            db " promo_dma=", 0
str_m_p_lm:             db " lm_head=", 0
str_m_p_oth:            db " other=", 0

str_err_open:           db "[inkling2-vk] ERROR: failed to open .ik2bin model", 10, 0
str_err_stat:           db "[inkling2-vk] ERROR: fstat failed on model file", 10, 0
str_err_mmap:           db "[inkling2-vk] ERROR: mmap failed", 10, 0
str_err_hdr:            db "[inkling2-vk] ERROR: invalid .ik2bin v1 header", 10, 0
str_err_vk:             db "[inkling2-vk] ERROR: ik2_vk_init failed", 10, 0
str_err_step:           db "[inkling2-vk] ERROR: ik2_vk_forward_batch failed", 10, 0
str_err_dump:           db "[inkling2-vk] WARN: failed to write --dump-logits file", 10, 0

section .bss
alignb 16
g_ctx:                  resb CTX_SIZE
stat_buf:               resb STAT_SIZE

alignb 8
opt_model:              resq 1
opt_prompt:             resq 1
opt_n:                  resq 1
opt_max_seq:            resq 1
opt_bench:              resq 1
opt_conc:               resq 1
opt_bench_prompt:       resq 1
opt_bench_gen:          resq 1
opt_dump_logits:        resq 1

model_fd:               resq 1
model_mmap_base:        resq 1
model_mmap_size:        resq 1
model_vocab_size:       resq 1
model_eos_id:           resq 1
tok_ht_shift:           resq 1
logits_buf_ptr:         resq 1
logits_buf_bytes:       resq 1
vk_initialized:         resq 1

n_prompt_saved:         resq 1
n_bench_gen_saved:      resq 1
t_init_ns:              resq 1
t_prefill_start:        resq 1
t_prefill_ns:           resq 1
t_decode_start:         resq 1
t_decode_ns:            resq 1
strata_stats:           resq 4          ; [hits, misses, promotions, slots_total]
prof_stats:             resq 6          ; [pre_moe, cpu_miss, gpu_wait, promo_dma, lm_head, other]

alignb 16
batch_toks:             resd IK2_MAX_BATCH
batch_poss:             resd IK2_MAX_BATCH
batch_out:              resd IK2_MAX_BATCH
g_prompt_toks:          resd IK2_FULL_CAP
