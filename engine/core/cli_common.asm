; ============================================================================
; cli_common.asm — Shared Pure x86-64 NASM CLI, mmap, BPE, Logits Dump &
;                  Benchmark Harness for all Strata MoE Vulkan Graphs
; Zero C, zero C++, zero libc — strictly AVX1 profile
;
; Entry: void eng_cli_run(const EngModelOps *ops [rdi], uint64 argc [rsi],
;                         const char **argv [rdx])   (does not return; exits)
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "cli_common.inc"

extern sys_openat_ro
extern sys_openat_wr
extern sys_fstat
extern sys_mmap_file
extern sys_mmap_anon
extern sys_munmap
extern sys_close
extern sys_write_all
extern sys_clock_ns
extern sys_exit_group

extern tok_write_stdout
global g_ctx

global eng_cli_run
global eng_encode_bpe

section .text

; ============================================================================
; void eng_cli_run(ops [rdi], argc [rsi], argv [rdx])
; ============================================================================
eng_cli_run:
    sub     rsp, 8                      ; 16B stack align for all calls
    mov     [g_ops], rdi
    mov     r12, rsi                    ; r12 = argc
    mov     r13, rdx                    ; r13 = argv
    mov     rbp, rdi                    ; rbp = EngModelOps*

    ; Default CLI options from EngModelOps
    mov     rax, [rbp + EMO_DEFAULT_MODEL]
    mov     [opt_model], rax
    mov     qword [opt_prompt], 0
    mov     qword [opt_n], 32
    mov     qword [opt_max_seq], 4096
    mov     qword [opt_conc], 1
    mov     qword [opt_kv_mode], 0
    mov     qword [opt_bench], 0
    mov     eax, [rbp + EMO_DEF_BENCH_PROMPT]
    mov     [opt_bench_prompt], rax
    mov     eax, [rbp + EMO_DEF_BENCH_GEN]
    mov     [opt_bench_gen], rax
    mov     qword [opt_sat_pos], 0
    mov     qword [opt_dump_logits], 0

    mov     qword [model_fd], -1
    mov     qword [model_mmap_base], 0
    mov     qword [model_mmap_size], 0
    mov     qword [logits_buf_ptr], 0
    mov     qword [logits_buf_bytes], 0
    mov     qword [vk_initialized], 0

    ; Parse argv[1 .. argc-1]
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
    lea     rsi, [str_opt_conc]
    call    str_eq
    test    rax, rax
    jnz     .parse_conc

    mov     rdi, r14
    lea     rsi, [str_opt_kv_type]
    call    str_eq
    test    rax, rax
    jnz     .parse_kv_type

    mov     rdi, r14
    lea     rsi, [str_opt_kv_q2]
    call    str_eq
    test    rax, rax
    jnz     .parse_kv_q2_flag

    mov     rdi, r14
    lea     rsi, [str_opt_bench]
    call    str_eq
    test    rax, rax
    jnz     .parse_bench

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
    lea     rsi, [str_opt_sat_pos]
    call    str_eq
    test    rax, rax
    jnz     .parse_sat_pos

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

.parse_conc:
    inc     rbx
    cmp     rbx, r12
    jge     .args_done
    mov     rdi, [r13 + rbx * 8]
    call    parse_u64
    mov     [opt_conc], rax
    inc     rbx
    jmp     .arg_loop

.parse_kv_type:
    inc     rbx
    cmp     rbx, r12
    jge     .args_done
    mov     r14, [r13 + rbx * 8]
    mov     rdi, r14
    lea     rsi, [str_kv_q2]
    call    str_eq
    test    rax, rax
    jnz     .kv_set_q2
    mov     rdi, r14
    lea     rsi, [str_kv_q2_0]
    call    str_eq
    test    rax, rax
    jnz     .kv_set_q2
    mov     qword [opt_kv_mode], 0
    jmp     .kv_done
.kv_set_q2:
    mov     qword [opt_kv_mode], 1
.kv_done:
    inc     rbx
    jmp     .arg_loop

.parse_kv_q2_flag:
    mov     qword [opt_kv_mode], 1
    inc     rbx
    jmp     .arg_loop

.parse_bench:
    mov     qword [opt_bench], 1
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

.parse_sat_pos:
    inc     rbx
    cmp     rbx, r12
    jge     .args_done
    mov     rdi, [r13 + rbx * 8]
    call    parse_u64
    mov     [opt_sat_pos], rax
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
    mov     rbp, [g_ops]
    ; Clamp max_seq to 1..min(ops->max_seq_cap, ENG_CLI_MAX_SEQ_CAP)
    mov     rax, [opt_max_seq]
    cmp     rax, 1
    jae     .ms_min_ok
    mov     rax, 1
.ms_min_ok:
    mov     ecx, [rbp + EMO_MAX_SEQ_CAP]
    cmp     rcx, ENG_CLI_MAX_SEQ_CAP
    jbe     .ms_cap_ok
    mov     ecx, ENG_CLI_MAX_SEQ_CAP
.ms_cap_ok:
    cmp     rax, rcx
    jbe     .ms_max_ok
    mov     rax, rcx
.ms_max_ok:
    mov     [opt_max_seq], rax

    ; Clamp conc to 1..min(ops->max_batch, ENG_CLI_MAX_BATCH)
    mov     rax, [opt_conc]
    cmp     rax, 1
    jae     .c_min_ok
    mov     rax, 1
.c_min_ok:
    mov     ecx, [rbp + EMO_MAX_BATCH]
    cmp     rcx, ENG_CLI_MAX_BATCH
    jbe     .c_cap_ok
    mov     ecx, ENG_CLI_MAX_BATCH
.c_cap_ok:
    cmp     rax, rcx
    jbe     .c_max_ok
    mov     rax, rcx
.c_max_ok:
    mov     [opt_conc], rax

    ; ========================================================================
    ; 1. Open, fstat, and mmap(PROT_READ, MAP_PRIVATE) the model file
    ; ========================================================================
    mov     rdi, [opt_model]
    call    sys_openat_ro
    test    rax, rax
    js      .err_open
    mov     [model_fd], rax

    mov     rdi, rax
    lea     rsi, [stat_buf]
    call    sys_fstat
    test    rax, rax
    js      .err_stat

    mov     rax, [stat_buf + STAT_ST_SIZE]
    mov     ecx, [rbp + EMO_HEADER_BYTES]
    cmp     rax, rcx
    jb      .err_hdr
    mov     [model_mmap_size], rax

    mov     rdi, rax
    mov     rsi, [model_fd]
    call    sys_mmap_file
    test    rax, rax
    js      .err_mmap
    mov     [model_mmap_base], rax
    mov     r12, rax                    ; r12 = mmap_base

    ; Validate magic, version, and parse model header via ops->fn_parse_hdr
    mov     eax, [rbp + EMO_MAGIC]
    cmp     [r12 + 0], eax
    jne     .err_hdr
    mov     eax, [rbp + EMO_VERSION]
    cmp     [r12 + 4], eax
    jne     .err_hdr

    mov     rdi, r12
    mov     rsi, [model_mmap_size]
    lea     rdx, [g_meta]
    call    qword [rbp + EMO_FN_PARSE_HDR]
    test    rax, rax
    jnz     .err_hdr

    mov     rax, [g_meta + EMM_TOTAL_FILE_BYTES]
    mov     ecx, [rbp + EMO_MIN_FILE_BYTES]
    cmp     rax, rcx
    jb      .err_hdr
    cmp     [model_mmap_size], rax
    jb      .err_hdr

    mov     rax, [g_meta + EMM_VOCAB_SIZE]
    mov     [model_vocab_size], rax
    mov     rax, [g_meta + EMM_EOS_ID]
    mov     [model_eos_id], rax
    mov     rax, [g_meta + EMM_EOS_ID2]
    mov     [model_eos_id2], rax

    ; ========================================================================
    ; 2. Initialize tokenizer in g_ctx from mmap_base + g_meta.off_tok
    ; ========================================================================
    mov     rax, [g_meta + EMM_OFF_TOK]
    mov     r10, [model_mmap_size]
    cmp     rax, r10
    ja      .err_hdr
    sub     r10, rax
    cmp     r10, ENG_TOK_HEADER_BYTES
    jb      .err_hdr

    lea     r9, [r12 + rax]             ; r9 = tok_base
    lea     r11, [g_ctx]                ; r11 = &g_ctx

    mov     rcx, [r9 + 48]              ; ht_size
    test    rcx, rcx
    jz      .err_hdr
    lea     rax, [rcx - 1]
    test    rcx, rax                    ; must be power of two
    jnz     .err_hdr
    mov     [r11 + CTX_HT_MASK], rax
    bsr     rdx, rcx
    mov     eax, 64
    sub     eax, edx
    mov     [tok_ht_shift], rax

    mov     rdx, [r9 + 24]              ; off_ht
    cmp     rdx, r10
    ja      .err_hdr
    mov     rax, r10
    sub     rax, rdx
    shr     rax, 4
    cmp     rcx, rax
    ja      .err_hdr
    lea     rax, [r9 + rdx]
    mov     [r11 + CTX_HT_PTR], rax

    mov     rcx, [r9 + 56]              ; vocab_unpadded
    test    rcx, rcx
    jnz     .vtok_ok
    mov     rcx, [g_meta + EMM_VOCAB_UNPADDED]
    test    rcx, rcx
    jz      .err_hdr
.vtok_ok:
    mov     rdx, [r9 + 0]               ; off_tok_offs
    cmp     rdx, r10
    ja      .err_hdr
    mov     r8, r10
    sub     r8, rdx
    shr     r8, 2
    test    r8, r8
    jz      .err_hdr
    dec     r8
    cmp     rcx, r8
    ja      .err_hdr
    lea     rax, [r9 + rdx]
    mov     [r11 + CTX_TOK_OFFS_PTR], rax

    mov     rdx, [r9 + 8]               ; off_tok_bytes
    cmp     rdx, r10
    ja      .err_hdr
    mov     rax, [r9 + 32]              ; len_tok_bytes
    mov     r8, r10
    sub     r8, rdx
    cmp     rax, r8
    ja      .err_hdr
    lea     rax, [r9 + rdx]
    mov     [r11 + CTX_TOK_BYTES_PTR], rax

    mov     rdx, [r9 + 16]              ; off_b2t
    cmp     rdx, r10
    ja      .err_hdr
    mov     r8, r10
    sub     r8, rdx
    cmp     r8, 1024
    jb      .err_hdr
    lea     rax, [r9 + rdx]
    mov     [r11 + CTX_B2T_PTR], rax

    mov     [r11 + CTX_VOCAB_SIZE], rcx
    mov     rax, [model_eos_id]
    mov     [r11 + CTX_EOS_1], rax
    mov     rax, [model_eos_id2]
    mov     [r11 + CTX_EOS_2], rax

    ; ========================================================================
    ; 3. Allocate logits dump buffer if --dump-logits was requested
    ; ========================================================================
    cmp     qword [opt_dump_logits], 0
    je      .no_logits_alloc
    mov     rcx, 1
    cmp     qword [opt_bench], 0
    je      .lb_batch_ok
    mov     rcx, [opt_conc]
.lb_batch_ok:
    mov     rax, [model_vocab_size]
    cmp     rax, [g_meta + EMM_VOCAB_UNPADDED]
    jae     .lb_vocab_ok
    mov     rax, [g_meta + EMM_VOCAB_UNPADDED]
.lb_vocab_ok:
    imul    rax, rcx
    shl     rax, 2
    mov     [logits_buf_bytes], rax
    mov     rdi, rax
    call    sys_mmap_anon
    cmp     rax, -4096
    ja      .err_mmap
    mov     [logits_buf_ptr], rax
.no_logits_alloc:

    ; ========================================================================
    ; 4. Initialize Vulkan engine via ops->fn_init(mmap, sz, max_seq, conc, kv_mode)
    ; ========================================================================
    call    sys_clock_ns
    mov     r14, rax

    mov     rdi, [model_mmap_base]
    mov     rsi, [model_mmap_size]
    mov     rdx, [opt_max_seq]
    mov     rcx, [opt_conc]
    mov     r8,  [opt_kv_mode]
    call    qword [rbp + EMO_FN_INIT]
    test    rax, rax
    jnz     .err_vk
    mov     qword [vk_initialized], 1

    call    sys_clock_ns
    sub     rax, r14
    mov     [t_init_ns], rax

    ; Print startup banner to stderr
    mov     edi, 2
    mov     rsi, [rbp + EMO_NAME_TAG]
    call    write_cstr
    mov     edi, 2
    lea     rsi, [str_max_seq_lbl]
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
    cmp     dword [rbp + EMO_HAS_KV_MODE], 0
    je      .banner_no_kv
    mov     edi, 2
    lea     rsi, [str_kv_lbl]
    call    write_cstr
    lea     rsi, [str_kv_q4]
    cmp     qword [opt_kv_mode], 1
    jne     .banner_kv_q4
    lea     rsi, [str_kv_q2]
.banner_kv_q4:
    mov     edi, 2
    call    write_cstr
.banner_no_kv:
    mov     edi, 2
    lea     rsi, [str_init_lbl]
    call    write_cstr
    vcvtsi2sd xmm0, xmm0, qword [t_init_ns]
    vdivsd  xmm0, xmm0, qword [c_1e6]
    mov     edi, 2
    call    write_f64_2
    mov     edi, 2
    lea     rsi, [str_ms_nl]
    call    write_cstr

    cmp     qword [opt_bench], 0
    jne     .run_bench

    ; ========================================================================
    ; 5A. Normal Prompt Generation Mode (B = 1)
    ; ========================================================================
    mov     r14, [opt_prompt]
    test    r14, r14
    jnz     .have_prompt
    lea     r14, [str_default_prompt]
.have_prompt:
    mov     rdi, r14
    call    str_len
    mov     rsi, rax
    mov     rdi, r14
    lea     rdx, [g_prompt_toks]
    mov     rcx, [opt_max_seq]
    call    eng_encode_bpe
    mov     r15, rax
    test    r15, r15
    jnz     .prompt_nonempty
    mov     eax, [rbp + EMO_DEF_BOS_ID]
    mov     dword [g_prompt_toks], eax
    mov     r15, 1
.prompt_nonempty:
    mov     [n_prompt_saved], r15

    ; Prefill prompt tokens (pos = 0 .. n_prompt - 1)
    call    sys_clock_ns
    mov     [t_prefill_start], rax

    xor     r13d, r13d                  ; pos = 0
.norm_prefill_lp:
    cmp     r13, r15
    jae     .norm_prefill_done

    mov     eax, [g_prompt_toks + r13 * 4]
    mov     [batch_toks], eax
    mov     [batch_poss], r13d

    xor     r8d, r8d
    lea     rax, [r13 + 1]
    cmp     rax, r15
    jne     .np_call
    mov     r8, [logits_buf_ptr]
.np_call:
    lea     rdi, [batch_toks]
    lea     rsi, [batch_poss]
    mov     rdx, 1
    lea     rcx, [batch_out]
    call    qword [rbp + EMO_FN_FORWARD_BATCH]
    test    rax, rax
    jnz     .err_step

    inc     r13
    jmp     .norm_prefill_lp
.norm_prefill_done:
    call    sys_clock_ns
    sub     rax, [t_prefill_start]
    mov     [t_prefill_ns], rax

    cmp     qword [opt_dump_logits], 0
    je      .np_no_dump
    mov     rdi, [opt_dump_logits]
    mov     rsi, [logits_buf_ptr]
    mov     rdx, [logits_buf_bytes]
    call    dump_logits_file
    test    rax, rax
    js      .err_dump
.np_no_dump:

    ; Decode loop: up to opt_n tokens
    call    qword [rbp + EMO_FN_PROF_RESET]
    call    sys_clock_ns
    mov     [t_decode_start], rax

    mov     r12d, [batch_out]
    xor     r14d, r14d                  ; gen_count = 0
    ; r13 = current pos (= n_prompt)
.norm_decode_lp:
    cmp     r14, [opt_n]
    jae     .nd_done
    cmp     r13, [opt_max_seq]
    jae     .nd_done
    cmp     r12d, dword [model_eos_id]
    je      .nd_done
    cmp     r12d, dword [model_eos_id2]
    je      .nd_done

    mov     edi, r12d
    call    tok_write_stdout

    mov     [batch_toks], r12d
    mov     [batch_poss], r13d
    lea     rdi, [batch_toks]
    lea     rsi, [batch_poss]
    mov     rdx, 1
    lea     rcx, [batch_out]
    xor     r8d, r8d
    call    qword [rbp + EMO_FN_FORWARD_BATCH]
    test    rax, rax
    jnz     .err_step

    mov     r12d, [batch_out]
    inc     r13
    inc     r14
    jmp     .norm_decode_lp
.nd_done:
    call    sys_clock_ns
    sub     rax, [t_decode_start]
    mov     [t_decode_ns], rax

    mov     edi, 1
    lea     rsi, [str_nl]
    call    write_cstr

    lea     rdi, [strata_stats]
    call    qword [rbp + EMO_FN_GET_STATS]
    lea     rdi, [prof_stats]
    call    qword [rbp + EMO_FN_PROF_GET]

    mov     rdi, [n_prompt_saved]
    mov     rsi, r14
    mov     rdx, 1
    call    print_metrics
    jmp     .cleanup

    ; ========================================================================
    ; 5B. Benchmark Mode (--bench [--sat-pos S])
    ; ========================================================================
.run_bench:
    mov     r14, [opt_conc]             ; B
    mov     r15, [opt_bench_prompt]     ; P
    mov     rbx, [opt_bench_gen]        ; G
    mov     rdx, [opt_sat_pos]          ; S

    cmp     r15, 1
    jae     .bp_min_ok
    mov     r15, 1
.bp_min_ok:
    mov     rax, [opt_max_seq]
    cmp     r15, rax
    jbe     .bp_max_ok
    mov     r15, rax
.bp_max_ok:
    cmp     rdx, rax
    jbe     .bs_max_ok
    mov     rdx, rax
.bs_max_ok:
    mov     rcx, r15
    cmp     rdx, rcx
    jbe     .bd_start_ok
    mov     rcx, rdx
.bd_start_ok:
    sub     rax, rcx
    cmp     rbx, rax
    jbe     .bg_max_ok
    mov     rbx, rax
.bg_max_ok:
    mov     [n_prompt_saved], r15
    mov     [n_sat_pos_saved], rdx
    mov     [n_bench_gen_saved], rbx

    call    qword [rbp + EMO_FN_RESET_KV]
    test    rax, rax
    jnz     .err_step

    ; Prefill phase: P steps of batch B
    call    sys_clock_ns
    mov     [t_prefill_start], rax

    xor     r13d, r13d                  ; pos = 0 .. P - 1
.bench_prefill_lp:
    cmp     r13, r15
    jae     .bench_prefill_done

    xor     ecx, ecx
.bp_fill_b:
    cmp     rcx, r14
    jae     .bp_fill_done
    mov     rax, rcx
    imul    rax, 13
    add     rax, r13
    imul    rax, 17
    add     rax, 100
    and     eax, 0x3FFF
    mov     [batch_toks + rcx * 4], eax
    mov     [batch_poss + rcx * 4], r13d
    inc     rcx
    jmp     .bp_fill_b
.bp_fill_done:

    lea     rdi, [batch_toks]
    lea     rsi, [batch_poss]
    mov     rdx, r14
    lea     rcx, [batch_out]
    xor     r8d, r8d
    call    qword [rbp + EMO_FN_FORWARD_BATCH]
    test    rax, rax
    jnz     .err_step

    inc     r13
    jmp     .bench_prefill_lp
.bench_prefill_done:
    call    sys_clock_ns
    sub     rax, [t_prefill_start]
    mov     [t_prefill_ns], rax

    ; Optional KV saturation
    mov     rax, [n_sat_pos_saved]
    cmp     rax, [n_prompt_saved]
    jbe     .no_sat_fill
    mov     rcx, [rbp + EMO_FN_FILL_KV_SAT]
    test    rcx, rcx
    jz      .no_sat_fill
    mov     rdi, rax
    mov     rsi, r14
    call    rcx
    test    rax, rax
    jnz     .err_step
    mov     r13, [n_sat_pos_saved]
.no_sat_fill:

    ; Decode phase: G steps of batch B
    call    qword [rbp + EMO_FN_PROF_RESET]
    call    sys_clock_ns
    mov     [t_decode_start], rax

    xor     r12d, r12d                  ; g = 0 .. G - 1
.bench_decode_lp:
    cmp     r12, rbx
    jae     .bench_decode_done

    xor     ecx, ecx
.bd_fill_b:
    cmp     rcx, r14
    jae     .bd_fill_done
    mov     eax, [batch_out + rcx * 4]
    mov     [batch_toks + rcx * 4], eax
    mov     [batch_poss + rcx * 4], r13d
    inc     rcx
    jmp     .bd_fill_b
.bd_fill_done:

    xor     r8d, r8d
    lea     rax, [r12 + 1]
    cmp     rax, rbx
    jne     .bd_call
    mov     r8, [logits_buf_ptr]
.bd_call:
    lea     rdi, [batch_toks]
    lea     rsi, [batch_poss]
    mov     rdx, r14
    lea     rcx, [batch_out]
    call    qword [rbp + EMO_FN_FORWARD_BATCH]
    test    rax, rax
    jnz     .err_step

    inc     r13
    inc     r12
    jmp     .bench_decode_lp
.bench_decode_done:
    call    sys_clock_ns
    sub     rax, [t_decode_start]
    mov     [t_decode_ns], rax

    cmp     qword [opt_dump_logits], 0
    je      .bd_no_dump
    mov     rdi, [opt_dump_logits]
    mov     rsi, [logits_buf_ptr]
    mov     rdx, [logits_buf_bytes]
    call    dump_logits_file
    test    rax, rax
    js      .err_dump
.bd_no_dump:

    lea     rdi, [strata_stats]
    call    qword [rbp + EMO_FN_GET_STATS]
    lea     rdi, [prof_stats]
    call    qword [rbp + EMO_FN_PROF_GET]

    mov     rdi, [n_prompt_saved]
    imul    rdi, r14
    mov     rsi, [n_bench_gen_saved]
    imul    rsi, r14
    mov     rdx, r14
    call    print_metrics

    ; ========================================================================
    ; 6. Clean Shutdown
    ; ========================================================================
.cleanup:
    xor     r12d, r12d
.cleanup_with_code:
    mov     rbp, [g_ops]
    cmp     qword [vk_initialized], 0
    je      .skip_vk_free
    call    qword [rbp + EMO_FN_FREE]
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
    jl      .do_exit
    call    sys_close
.do_exit:
    mov     edi, r12d
    call    sys_exit_group

.err_open:
    lea     rsi, [str_err_open]
    jmp     .print_err_exit
.err_stat:
    lea     rsi, [str_err_stat]
    jmp     .print_err_exit
.err_mmap:
    lea     rsi, [str_err_mmap]
    jmp     .print_err_exit
.err_hdr:
    lea     rsi, [str_err_hdr]
    jmp     .print_err_exit
.err_vk:
    lea     rsi, [str_err_vk]
    jmp     .print_err_exit
.err_step:
    lea     rsi, [str_err_step]
    jmp     .print_err_exit
.err_dump:
    mov     rbp, [g_ops]
    mov     edi, 2
    mov     rsi, [rbp + EMO_NAME_TAG]
    call    write_cstr
    mov     edi, 2
    lea     rsi, [str_err_dump]
    call    write_cstr
    jmp     .cleanup

.print_err_exit:
    push    rsi
    sub     rsp, 8                      ; maintain 16B stack alignment
    mov     rbp, [g_ops]
    mov     edi, 2
    mov     rsi, [rbp + EMO_NAME_TAG]
    call    write_cstr
    add     rsp, 8
    pop     rsi
    mov     edi, 2
    call    write_cstr
    mov     r12d, 1
    jmp     .cleanup_with_code

; ============================================================================
; uint64 eng_encode_bpe(const uint8 *text [rdi], uint64 len [rsi],
;                       uint32 *out_toks [rdx], uint64 max_toks [rcx])
; ============================================================================
eng_encode_bpe:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40

    test    rsi, rsi
    jz      .ret_zero
    test    rcx, rcx
    jz      .ret_zero

    cmp     rsi, rcx
    jbe     .len_ok
    mov     rsi, rcx
.len_ok:
    mov     r12, rdx                    ; out_toks
    mov     r13, rsi                    ; cur_len

    lea     rbp, [g_ctx]
    mov     r8,  [rbp + CTX_B2T_PTR]
    xor     ebx, ebx
.byte_loop:
    cmp     rbx, r13
    jae     .byte_done
    movzx   eax, byte [rdi + rbx]
    mov     eax, [r8 + rax * 4]
    mov     [r12 + rbx * 4], eax
    inc     rbx
    jmp     .byte_loop
.byte_done:

    mov     r14, [rbp + CTX_HT_MASK]
    mov     r15, [rbp + CTX_HT_PTR]
    mov     rax, [tok_ht_shift]
    mov     [rsp + 8], rax
    mov     rax, FIB_MULT_64
    mov     [rsp + 0], rax

.merge_pass:
    cmp     r13, 2
    jb      .done

    mov     r8d, 0xFFFFFFFF             ; best_rank
    mov     r9, -1                      ; best_idx
    xor     r10d, r10d                  ; best_merged

    xor     rbx, rbx
    lea     r11, [r13 - 1]
    mov     rsi, [rsp + 0]
.scan_pairs:
    cmp     rbx, r11
    jae     .scan_done

    mov     eax, [r12 + rbx * 4]
    mov     edx, [r12 + rbx * 4 + 4]
    mov     [rsp + 16], eax
    mov     [rsp + 20], edx

    shl     rax, 32
    or      rax, rdx
    imul    rax, rsi
    mov     cl, byte [rsp + 8]
    shr     rax, cl
    and     rax, r14
    mov     [rsp + 24], rax             ; save start_slot

.ht_probe:
    mov     rcx, rax
    shl     rcx, 4
    mov     edi, [r15 + rcx + 12]
    test    edi, edi
    jz      .pair_next
    mov     ebp, [rsp + 16]
    cmp     [r15 + rcx + 0], ebp
    jne     .ht_adv
    mov     ebp, [rsp + 20]
    cmp     [r15 + rcx + 4], ebp
    jne     .ht_adv
    cmp     edi, r8d
    jae     .pair_next
    mov     r8d, edi
    mov     r9, rbx
    mov     r10d, [r15 + rcx + 8]
    jmp     .pair_next

.ht_adv:
    inc     rax
    and     rax, r14
    cmp     rax, [rsp + 24]
    je      .pair_next
    jmp     .ht_probe

.pair_next:
    inc     rbx
    jmp     .scan_pairs

.scan_done:
    cmp     r9, 0
    jl      .done

    mov     [r12 + r9 * 4], r10d
    lea     rbx, [r9 + 1]
    lea     r11, [r13 - 1]
.shift_lp:
    cmp     rbx, r11
    jae     .shift_done
    mov     eax, [r12 + rbx * 4 + 4]
    mov     [r12 + rbx * 4], eax
    inc     rbx
    jmp     .shift_lp
.shift_done:
    dec     r13
    jmp     .merge_pass

.done:
    mov     rax, r13
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

.ret_zero:
    xor     eax, eax
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; int64 dump_logits_file(path [rdi], ptr [rsi], bytes [rdx])
; ============================================================================
dump_logits_file:
    push    rbx
    push    r12
    push    r13
    mov     r12, rsi
    mov     r13, rdx

    call    sys_openat_wr
    test    rax, rax
    js      .fail
    mov     rbx, rax

    mov     rdi, rbx
    mov     rsi, r12
    mov     rdx, r13
    call    sys_write_all
    mov     r12, rax

    mov     rdi, rbx
    call    sys_close

    mov     rax, r12
    test    rax, rax
    js      .fail
    xor     eax, eax
    jmp     .ret
.fail:
    mov     rax, -1
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; void print_metrics(prefill_toks [rdi], decode_toks [rsi], conc [rdx])
; ============================================================================
print_metrics:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     rbp, [g_ops]

    ; --- PREFILL line ---
    mov     edi, 2
    mov     rsi, [rbp + EMO_NAME_TAG]
    call    write_cstr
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
    vdivsd  xmm0, xmm0, qword [c_1e6]
    mov     edi, 2
    call    write_f64_2

    mov     edi, 2
    lea     rsi, [str_m_ms_eq]
    call    write_cstr

    vcvtsi2sd xmm0, xmm0, r12
    vcvtsi2sd xmm1, xmm1, qword [t_prefill_ns]
    vdivsd  xmm1, xmm1, qword [c_1e9]
    vxorpd  xmm2, xmm2, xmm2
    vucomisd xmm1, xmm2
    jbe     .pf_zero
    vdivsd  xmm0, xmm0, xmm1
    jmp     .pf_print
.pf_zero:
    vxorpd  xmm0, xmm0, xmm0
.pf_print:
    mov     edi, 2
    call    write_f64_2
    mov     edi, 2
    lea     rsi, [str_m_toks_s]
    call    write_cstr

    ; --- DECODE line ---
    mov     edi, 2
    mov     rsi, [rbp + EMO_NAME_TAG]
    call    write_cstr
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
    vdivsd  xmm0, xmm0, qword [c_1e6]
    mov     edi, 2
    call    write_f64_2

    mov     edi, 2
    lea     rsi, [str_m_ms_eq]
    call    write_cstr

    vcvtsi2sd xmm0, xmm0, r13
    vcvtsi2sd xmm1, xmm1, qword [t_decode_ns]
    vdivsd  xmm1, xmm1, qword [c_1e9]
    vxorpd  xmm2, xmm2, xmm2
    vucomisd xmm1, xmm2
    jbe     .dc_zero
    vdivsd  xmm0, xmm0, xmm1
    jmp     .dc_print
.dc_zero:
    vxorpd  xmm0, xmm0, xmm0
.dc_print:
    vmovsd  [f64_tmp], xmm0
    mov     edi, 2
    call    write_f64_2

    cmp     r14, 1
    jbe     .dc_end_s
    mov     edi, 2
    lea     rsi, [str_m_agg]
    call    write_cstr
    vmovsd  xmm0, [f64_tmp]
    vcvtsi2sd xmm1, xmm1, r14
    vdivsd  xmm0, xmm0, xmm1
    mov     edi, 2
    call    write_f64_2
    mov     edi, 2
    lea     rsi, [str_m_per]
    call    write_cstr
    jmp     .strata_line
.dc_end_s:
    mov     edi, 2
    lea     rsi, [str_m_toks_s]
    call    write_cstr

.strata_line:
    mov     edi, 2
    mov     rsi, [rbp + EMO_NAME_TAG]
    call    write_cstr
    mov     edi, 2
    lea     rsi, [str_m_strata]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [strata_stats + 0]
    call    write_u64
    mov     edi, 2
    lea     rsi, [str_m_misses]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [strata_stats + 8]
    call    write_u64
    mov     edi, 2
    lea     rsi, [str_m_hitrate]
    call    write_cstr

    mov     rax, [strata_stats + 0]
    mov     rcx, [strata_stats + 8]
    add     rcx, rax
    test    rcx, rcx
    jz      .hr_zero
    vcvtsi2sd xmm0, xmm0, rax
    vcvtsi2sd xmm1, xmm1, rcx
    vdivsd  xmm0, xmm0, xmm1
    vmulsd  xmm0, xmm0, qword [c_100]
    jmp     .hr_print
.hr_zero:
    vxorpd  xmm0, xmm0, xmm0
.hr_print:
    mov     edi, 2
    call    write_f64_2

    mov     edi, 2
    lea     rsi, [str_m_prom]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [strata_stats + 16]
    call    write_u64
    mov     edi, 2
    lea     rsi, [str_m_slots]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [strata_stats + 24]
    call    write_u64
    mov     edi, 2
    lea     rsi, [str_nl]
    call    write_cstr

    ; --- Micro-profile line (ms/tok during DECODE phase) ---
    test    r13, r13
    jz      .skip_prof_print
    vcvtsi2sd xmm1, xmm1, r13
    vmulsd  xmm1, xmm1, qword [c_1e6]
    vmovsd  [f64_tmp], xmm1

    mov     edi, 2
    mov     rsi, [rbp + EMO_NAME_TAG]
    call    write_cstr
    mov     edi, 2
    lea     rsi, [str_m_prof]
    call    write_cstr
    vcvtsi2sd xmm0, xmm0, qword [prof_stats + 0]
    vdivsd  xmm0, xmm0, qword [f64_tmp]
    mov     edi, 2
    call    write_f64_2
    mov     edi, 2
    lea     rsi, [str_m_p_cpu]
    call    write_cstr
    vcvtsi2sd xmm0, xmm0, qword [prof_stats + 8]
    vdivsd  xmm0, xmm0, qword [f64_tmp]
    mov     edi, 2
    call    write_f64_2
    mov     edi, 2
    lea     rsi, [str_m_p_gpu]
    call    write_cstr
    vcvtsi2sd xmm0, xmm0, qword [prof_stats + 16]
    vdivsd  xmm0, xmm0, qword [f64_tmp]
    mov     edi, 2
    call    write_f64_2
    mov     edi, 2
    lea     rsi, [str_m_p_dma]
    call    write_cstr
    vcvtsi2sd xmm0, xmm0, qword [prof_stats + 24]
    vdivsd  xmm0, xmm0, qword [f64_tmp]
    mov     edi, 2
    call    write_f64_2
    mov     edi, 2
    lea     rsi, [str_m_p_lm]
    call    write_cstr
    vcvtsi2sd xmm0, xmm0, qword [prof_stats + 32]
    vdivsd  xmm0, xmm0, qword [f64_tmp]
    mov     edi, 2
    call    write_f64_2
    mov     edi, 2
    lea     rsi, [str_m_p_oth]
    call    write_cstr
    vcvtsi2sd xmm0, xmm0, qword [prof_stats + 40]
    vdivsd  xmm0, xmm0, qword [f64_tmp]
    mov     edi, 2
    call    write_f64_2
    mov     edi, 2
    lea     rsi, [str_nl]
    call    write_cstr
.skip_prof_print:

    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Pure-ASM String, Integer, and Float Formatting Helpers
; ============================================================================
str_len:
    xor     eax, eax
.lp:
    cmp     byte [rdi + rax], 0
    je      .done
    inc     rax
    jmp     .lp
.done:
    ret

str_eq:
    xor     ecx, ecx
.lp:
    mov     al, [rdi + rcx]
    mov     dl, [rsi + rcx]
    cmp     al, dl
    jne     .ne
    test    al, al
    jz      .eq
    inc     rcx
    jmp     .lp
.eq:
    mov     eax, 1
    ret
.ne:
    xor     eax, eax
    ret

parse_u64:
    xor     eax, eax
.lp:
    movzx   ecx, byte [rdi]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .done
    imul    rax, rax, 10
    add     rax, rcx
    inc     rdi
    jmp     .lp
.done:
    ret

write_cstr:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     ebx, edi
    mov     r12, rsi
    mov     rdi, r12
    call    str_len
    mov     edi, ebx
    mov     rsi, r12
    mov     rdx, rax
    call    sys_write_all
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

write_u64:
    push    rbx
    sub     rsp, 32
    mov     ebx, edi
    mov     rax, rsi
    lea     rdi, [rsp + 31]
    mov     byte [rdi], 0
    mov     rcx, 10
    test    rax, rax
    jnz     .lp
    dec     rdi
    mov     byte [rdi], '0'
    jmp     .emit
.lp:
    test    rax, rax
    jz      .emit
    xor     edx, edx
    div     rcx
    add     dl, '0'
    dec     rdi
    mov     [rdi], dl
    jmp     .lp
.emit:
    lea     rdx, [rsp + 31]
    sub     rdx, rdi
    mov     rsi, rdi
    mov     edi, ebx
    call    sys_write_all
    add     rsp, 32
    pop     rbx
    ret

write_f64_2:
    push    rbx
    push    r12
    sub     rsp, 40
    mov     ebx, edi
    vxorpd  xmm1, xmm1, xmm1
    vmaxsd  xmm0, xmm0, xmm1
    vmulsd  xmm0, xmm0, qword [c_100]
    vaddsd  xmm0, xmm0, qword [c_half]
    vcvttsd2si rax, xmm0
    test    rax, rax
    jns     .pos
    xor     eax, eax
.pos:
    xor     edx, edx
    mov     rcx, 100
    div     rcx
    mov     r12, rdx

    mov     edi, ebx
    mov     rsi, rax
    call    write_u64

    mov     byte [rsp + 0], '.'
    mov     rax, r12
    xor     edx, edx
    mov     rcx, 10
    div     rcx
    add     al, '0'
    add     dl, '0'
    mov     [rsp + 1], al
    mov     [rsp + 2], dl

    mov     edi, ebx
    mov     rsi, rsp
    mov     rdx, 3
    call    sys_write_all

    add     rsp, 40
    pop     r12
    pop     rbx
    ret

section .rodata
align 8
c_half:                 dq 0.5
c_100:                  dq 100.0
c_1e6:                  dq 1000000.0
c_1e9:                  dq 1000000000.0

str_default_prompt:     db "The capital of France is", 0

str_opt_m:              db "-m", 0
str_opt_p:              db "-p", 0
str_opt_n:              db "-n", 0
str_opt_max_seq:        db "--max-seq", 0
str_opt_conc:           db "--conc", 0
str_opt_kv_type:        db "--kv-type", 0
str_opt_kv_q2:          db "--kv-q2", 0
str_opt_bench:          db "--bench", 0
str_opt_prompt:         db "--prompt", 0
str_opt_gen:            db "--gen", 0
str_opt_sat_pos:        db "--sat-pos", 0
str_opt_dump_logits:    db "--dump-logits", 0

str_kv_q4:              db "q4", 0
str_kv_q2:              db "q2", 0
str_kv_q2_0:            db "q2_0", 0

str_max_seq_lbl:        db " max_seq=", 0
str_conc_lbl:           db " | conc=", 0
str_kv_lbl:             db " | kv=", 0
str_init_lbl:           db " | init=", 0
str_ms_nl:              db " ms", 10, 0
str_nl:                 db 10, 0

str_m_prefill:          db " PREFILL: ", 0
str_m_decode:           db " DECODE:  ", 0
str_m_toks_in:          db " toks in ", 0
str_m_ms_eq:            db " ms = ", 0
str_m_toks_s:           db " tok/s", 10, 0
str_m_agg:              db " tok/s (", 0
str_m_per:              db " tok/s/seq)", 10, 0
str_m_strata:           db " STRATA:  hits=", 0
str_m_misses:           db " misses=", 0
str_m_hitrate:          db " hit_rate=", 0
str_m_prom:             db "% promotions=", 0
str_m_slots:            db " slots=", 0
str_m_prof:             db " PROF(ms/tok): pre_moe=", 0
str_m_p_cpu:            db " cpu_miss=", 0
str_m_p_gpu:            db " gpu_wait=", 0
str_m_p_dma:            db " promo_dma=", 0
str_m_p_lm:             db " lm_head=", 0
str_m_p_oth:            db " other=", 0

str_err_open:           db " ERROR: failed to open model file", 10, 0
str_err_stat:           db " ERROR: fstat failed on model file", 10, 0
str_err_mmap:           db " ERROR: mmap failed", 10, 0
str_err_hdr:            db " ERROR: invalid model v1 header", 10, 0
str_err_vk:             db " ERROR: vk_init failed", 10, 0
str_err_step:           db " ERROR: vk_forward_batch failed", 10, 0
str_err_dump:           db " WARN: failed to write --dump-logits file", 10, 0

section .bss
alignb 16
g_ops:                  resq 1
g_meta:                 resb EMM_STRUCT_SIZE
g_ctx:                  resb CTX_SIZE
stat_buf:               resb STAT_SIZE

opt_model:              resq 1
opt_prompt:             resq 1
opt_n:                  resq 1
opt_max_seq:            resq 1
opt_conc:               resq 1
opt_kv_mode:            resq 1
opt_bench:              resq 1
opt_bench_prompt:       resq 1
opt_bench_gen:          resq 1
opt_sat_pos:            resq 1
opt_dump_logits:        resq 1

model_fd:               resq 1
model_mmap_base:        resq 1
model_mmap_size:        resq 1
model_vocab_size:       resq 1
model_eos_id:           resq 1
model_eos_id2:          resq 1
tok_ht_shift:           resq 1
logits_buf_ptr:         resq 1
logits_buf_bytes:       resq 1
vk_initialized:         resq 1

n_prompt_saved:         resq 1
n_sat_pos_saved:        resq 1
n_bench_gen_saved:      resq 1
t_init_ns:              resq 1
t_prefill_start:        resq 1
t_prefill_ns:           resq 1
t_decode_start:         resq 1
t_decode_ns:            resq 1
f64_tmp:                resq 1
strata_stats:           resq 4
prof_stats:             resq 6

alignb 16
batch_toks:             resd ENG_CLI_MAX_BATCH
batch_poss:             resd ENG_CLI_MAX_BATCH
batch_out:              resd ENG_CLI_MAX_BATCH
g_prompt_toks:          resd ENG_CLI_MAX_SEQ_CAP

section .note.GNU-stack noalloc noexec nowrite progbits
