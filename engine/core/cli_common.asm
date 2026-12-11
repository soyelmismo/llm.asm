; ============================================================================
; cli_common.asm — Unified Pure x86-64 NASM CLI, mmap, BPE, Logits Dump,
;                  Sampling, Interactive Chat, Benchmark & HTTP Harness
;                  for all 5 llm-asm Graphs (MiniCPM5, Inkling2, Gemma4,
;                  Qwen3, LFM3)
; Zero C, zero C++, zero libc — strictly AVX1 profile
;
; Entry: void eng_cli_run(const EngModelOps *ops [rdi], uint64 argc [rsi],
;                         const char **argv [rdx])   (does not return; exits)
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "cli_common.inc"
%include "serve_http.inc"

extern sys_openat_ro
extern sys_fstat
extern sys_mmap_file
extern sys_mmap_anon
extern sys_munmap
extern sys_close
extern sys_clock_ns
extern sys_exit_group
extern sys_write_all
extern sys_write_file_all
extern sys_print_rate_line
extern sys_read_stdin_line
extern str_len
extern str_eq
extern parse_u64
extern parse_f32
extern write_cstr
extern write_u64
extern write_f64_2dp

extern tok_encode_bpe
extern tok_encode_bpe_v2
extern tok_write_stdout
extern argmax_f32
extern sample_top_p
extern eng_http_serve
extern g_ctx

global eng_cli_run
global eng_parse_u64_strict
global eng_parse_tokens_csv
global eng_single_step_batch
global opt_router_mode
global opt_model

section .text

; ============================================================================
; uint64 eng_parse_u64_strict(const char *s [rdi]) -> rax, CF=0 ok / CF=1 err
; Requires >= 1 ASCII digit '0'..'9', rejects non-digits and u64 overflow.
; ============================================================================
eng_parse_u64_strict:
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
; int64 eng_parse_tokens_csv(const char *csv [rdi], uint32 *out [rsi],
;                            uint64 max_toks [rdx]) -> rax = count or -1
; Parses comma/whitespace-separated decimal uint32 token IDs into out[].
; Validates each ID < g_ctx.vocab_size when vocab_size > 0 (else < 2^32).
; ============================================================================
eng_parse_tokens_csv:
    xor     r8, r8                      ; count = 0
    mov     r9, rdi                     ; p
    mov     r11, [g_ctx + CTX_VOCAB_SIZE]
    test    r11, r11
    jnz     .skip_sep
    mov     r11, 0x100000000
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
    cmp     rcx, r11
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
    mov     [rsi + r8 * 4], ecx
    inc     r8
    jmp     .skip_sep
.err:
    mov     rax, -1
    ret
.done:
    mov     rax, r8
    ret

; ============================================================================
; int64 eng_single_step_batch(const uint32 *toks [rdi], const uint32 *seqs [rsi],
;                             const uint32 *poss [rdx], uint32 B [ecx],
;                             uint32 need_logits [r8d], uint32 *out_toks [r9])
; Shared adapter for single-slot/single-forward graphs (Qwen3, LFM3).
; Calls [g_ops]->EMO_FN_FORWARD_SINGLE(toks[i], poss[i], need_logits, 0).
; Returns 0 on success, -1 on error.
; ============================================================================
eng_single_step_batch:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                     ; 6 pushes(48) + 24 + ret(8) = 80 -> 16B aligned

    mov     rax, [g_ops]
    test    rax, rax
    jz      .err
    mov     rax, [rax + EMO_FN_FORWARD_SINGLE]
    test    rax, rax
    jz      .err

    mov     [rsp + 0], rax              ; fn_forward_single
    mov     [rsp + 8], ecx              ; B
    mov     [rsp + 12], r8d             ; need_logits
    mov     r12, rdi                    ; toks
    mov     r13, rdx                    ; poss
    mov     r14, r9                     ; out_toks
    xor     ebx, ebx                    ; i = 0
    mov     ebp, [rsp + 8]              ; B
.lp:
    cmp     ebx, ebp
    jae     .ok
    mov     edi, [r12 + rbx * 4]        ; toks[i]
    mov     esi, [r13 + rbx * 4]        ; poss[i] (zero-extended to u64)
    mov     edx, [rsp + 12]             ; compute_logits = need_logits
    xor     ecx, ecx                    ; copy_logits = 0
    call    qword [rsp + 0]
    cmp     eax, 0xFFFFFFFF
    je      .err
    cmp     dword [rsp + 12], 0
    je      .next
    test    r14, r14
    jz      .next
    mov     [r14 + rbx * 4], eax
.next:
    inc     ebx
    jmp     .lp
.ok:
    xor     eax, eax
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
    mov     qword [opt_has_prompt], 0
    mov     qword [opt_n], 32
    test    dword [rbp + EMO_FLAGS], EMOF_SINGLE_FWD
    jz      .def_n_ok
    mov     qword [opt_n], 128
.def_n_ok:
    mov     qword [opt_n_set], 0
    mov     qword [opt_max_seq], 4096
    mov     qword [opt_max_seq_set], 0
    mov     qword [opt_conc], 1
    mov     qword [opt_conc_set], 0
    mov     qword [opt_kv_mode], 0
    test    dword [rbp + EMO_FLAGS], EMOF_DEFAULT_KV_Q2
    jz      .def_kv_ok
    mov     qword [opt_kv_mode], 1
.def_kv_ok:
    mov     dword [opt_router_mode], 0
    mov     qword [opt_bench], 0
    mov     eax, [rbp + EMO_DEF_BENCH_PROMPT]
    test    eax, eax
    jnz     .def_bp_ok
    mov     eax, 64
.def_bp_ok:
    mov     [opt_bench_prompt], rax
    mov     eax, [rbp + EMO_DEF_BENCH_GEN]
    test    eax, eax
    jnz     .def_bg_ok
    mov     eax, 32
.def_bg_ok:
    mov     [opt_bench_gen], rax
    mov     qword [opt_sat_pos], 0
    mov     qword [opt_dump_logits], 0
    mov     qword [opt_serve], 0
    mov     qword [opt_serve_stdio], 0
    mov     qword [opt_port], SERVE_DEFAULT_PORT
    mov     dword [opt_raw], 0
    mov     dword [opt_think], 0
    mov     dword [opt_spec], 0
    mov     dword [opt_chat], 0
    mov     dword [opt_print_toks], 0
    mov     dword [opt_temp], 0         ; 0.0f = greedy
    mov     dword [opt_topp], 0x3F733333 ; 0.95f
    mov     qword [opt_rng], 42
    mov     qword [opt_tokens_csv], 0
    mov     qword [opt_prefill_bench], 0
    mov     qword [opt_start_pos], 0
    mov     qword [g_chat_pos], 0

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
    lea     rsi, [str_opt_h]
    call    str_eq
    test    rax, rax
    jnz     .print_help_ok

    mov     rdi, r14
    lea     rsi, [str_opt_help]
    call    str_eq
    test    rax, rax
    jnz     .print_help_ok

    mov     rdi, r14
    lea     rsi, [str_opt_m]
    call    str_eq
    test    rax, rax
    jnz     .parse_m

    mov     rdi, r14
    lea     rsi, [str_opt_model]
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
    lea     rsi, [str_opt_max_tokens]
    call    str_eq
    test    rax, rax
    jnz     .parse_n

    mov     rdi, r14
    lea     rsi, [str_opt_max_seq]
    call    str_eq
    test    rax, rax
    jnz     .parse_max_seq

    mov     rdi, r14
    lea     rsi, [str_opt_ctx]
    call    str_eq
    test    rax, rax
    jnz     .parse_max_seq

    mov     rdi, r14
    lea     rsi, [str_opt_c]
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
    lea     rsi, [str_opt_kv]
    call    str_eq
    test    rax, rax
    jnz     .parse_kv_type

    mov     rdi, r14
    lea     rsi, [str_opt_router_mode]
    call    str_eq
    test    rax, rax
    jnz     .parse_router_mode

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
    lea     rsi, [str_opt_prompt_len]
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

    mov     rdi, r14
    lea     rsi, [str_opt_serve]
    call    str_eq
    test    rax, rax
    jnz     .parse_serve

    mov     rdi, r14
    lea     rsi, [str_opt_serve_stdio]
    call    str_eq
    test    rax, rax
    jnz     .parse_serve_stdio

    mov     rdi, r14
    lea     rsi, [str_opt_port]
    call    str_eq
    test    rax, rax
    jnz     .parse_port

    mov     rdi, r14
    lea     rsi, [str_opt_raw]
    call    str_eq
    test    rax, rax
    jnz     .parse_raw

    mov     rdi, r14
    lea     rsi, [str_opt_think]
    call    str_eq
    test    rax, rax
    jnz     .parse_think

    mov     rdi, r14
    lea     rsi, [str_opt_spec]
    call    str_eq
    test    rax, rax
    jnz     .parse_spec

    mov     rdi, r14
    lea     rsi, [str_opt_chat]
    call    str_eq
    test    rax, rax
    jnz     .parse_chat

    mov     rdi, r14
    lea     rsi, [str_opt_temp]
    call    str_eq
    test    rax, rax
    jnz     .parse_temp

    mov     rdi, r14
    lea     rsi, [str_opt_topp]
    call    str_eq
    test    rax, rax
    jnz     .parse_topp

    mov     rdi, r14
    lea     rsi, [str_opt_seed]
    call    str_eq
    test    rax, rax
    jnz     .parse_seed

    mov     rdi, r14
    lea     rsi, [str_opt_tokens]
    call    str_eq
    test    rax, rax
    jnz     .parse_tokens

    mov     rdi, r14
    lea     rsi, [str_opt_print_tokens]
    call    str_eq
    test    rax, rax
    jnz     .parse_print_tokens

    mov     rdi, r14
    lea     rsi, [str_opt_prefill_bench]
    call    str_eq
    test    rax, rax
    jnz     .parse_prefill_bench

    mov     rdi, r14
    lea     rsi, [str_opt_start_pos]
    call    str_eq
    test    rax, rax
    jnz     .parse_start_pos

    mov     rdi, r14
    lea     rsi, [str_opt_t]
    call    str_eq
    test    rax, rax
    jnz     .parse_t_noop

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
    mov     qword [opt_has_prompt], 1
    inc     rbx
    jmp     .arg_loop

.parse_n:
    inc     rbx
    cmp     rbx, r12
    jge     .args_done
    mov     rdi, [r13 + rbx * 8]
    call    parse_u64
    mov     [opt_n], rax
    mov     qword [opt_n_set], 1
    inc     rbx
    jmp     .arg_loop

.parse_max_seq:
    inc     rbx
    cmp     rbx, r12
    jge     .args_done
    mov     rdi, [r13 + rbx * 8]
    call    parse_u64
    mov     [opt_max_seq], rax
    mov     qword [opt_max_seq_set], 1
    inc     rbx
    jmp     .arg_loop

.parse_conc:
    inc     rbx
    cmp     rbx, r12
    jge     .args_done
    mov     rdi, [r13 + rbx * 8]
    call    parse_u64
    mov     [opt_conc], rax
    mov     qword [opt_conc_set], 1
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

.parse_router_mode:
    inc     rbx
    cmp     rbx, r12
    jge     .args_done
    mov     r14, [r13 + rbx * 8]
    mov     rdi, r14
    lea     rsi, [str_router_fast]
    call    str_eq
    test    rax, rax
    jnz     .rm_set_fast
    mov     dword [opt_router_mode], 0
    jmp     .rm_done
.rm_set_fast:
    mov     dword [opt_router_mode], 1
.rm_done:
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
    cmp     qword [opt_n_set], 0
    jne     .bg_next
    mov     [opt_n], rax
.bg_next:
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

.parse_serve:
    mov     qword [opt_serve], 1
    inc     rbx
    cmp     rbx, r12
    jge     .args_done
    mov     rdi, [r13 + rbx * 8]
    movzx   eax, byte [rdi]
    sub     eax, '0'
    cmp     eax, 9
    ja      .arg_loop                   ; next arg is not numeric -> keep as next flag
    call    parse_u64
    test    rax, rax
    jz      .serve_port_skip
    cmp     rax, 65535
    ja      .serve_port_skip
    mov     [opt_port], rax
.serve_port_skip:
    inc     rbx
    jmp     .arg_loop

.parse_serve_stdio:
    mov     qword [opt_serve_stdio], 1
    inc     rbx
    jmp     .arg_loop

.parse_port:
    inc     rbx
    cmp     rbx, r12
    jge     .args_done
    mov     rdi, [r13 + rbx * 8]
    call    parse_u64
    test    rax, rax
    jz      .port_skip
    cmp     rax, 65535
    ja      .port_skip
    mov     [opt_port], rax
.port_skip:
    inc     rbx
    jmp     .arg_loop

.parse_raw:
    mov     dword [opt_raw], 1
    inc     rbx
    jmp     .arg_loop

.parse_think:
    mov     dword [opt_think], 1
    inc     rbx
    jmp     .arg_loop

.parse_spec:
    mov     dword [opt_spec], 1
    inc     rbx
    jmp     .arg_loop

.parse_chat:
    mov     dword [opt_chat], 1
    inc     rbx
    jmp     .arg_loop

.parse_temp:
    inc     rbx
    cmp     rbx, r12
    jge     .args_done
    mov     rdi, [r13 + rbx * 8]
    call    parse_f32
    vmovss  [opt_temp], xmm0
    inc     rbx
    jmp     .arg_loop

.parse_topp:
    inc     rbx
    cmp     rbx, r12
    jge     .args_done
    mov     rdi, [r13 + rbx * 8]
    call    parse_f32
    vmovss  [opt_topp], xmm0
    inc     rbx
    jmp     .arg_loop

.parse_seed:
    inc     rbx
    cmp     rbx, r12
    jge     .args_done
    mov     rdi, [r13 + rbx * 8]
    call    parse_u64
    test    rax, rax
    jnz     .seed_store
    mov     rax, 1                      ; xorshift64* state must be non-zero
.seed_store:
    mov     [opt_rng], rax
    inc     rbx
    jmp     .arg_loop

.parse_tokens:
    inc     rbx
    cmp     rbx, r12
    jge     .args_done
    mov     rax, [r13 + rbx * 8]
    mov     [opt_tokens_csv], rax
    inc     rbx
    jmp     .arg_loop

.parse_print_tokens:
    mov     dword [opt_print_toks], 1
    inc     rbx
    jmp     .arg_loop

.parse_prefill_bench:
    inc     rbx
    cmp     rbx, r12
    jge     .args_done
    mov     rdi, [r13 + rbx * 8]
    call    parse_u64
    mov     [opt_prefill_bench], rax
    inc     rbx
    jmp     .arg_loop

.parse_start_pos:
    inc     rbx
    cmp     rbx, r12
    jge     .args_done
    mov     rdi, [r13 + rbx * 8]
    call    parse_u64
    mov     [opt_start_pos], rax
    inc     rbx
    jmp     .arg_loop

.parse_t_noop:
    inc     rbx
    cmp     rbx, r12
    jge     .args_done
    inc     rbx                         ; consume numeric thread arg as no-op
    jmp     .arg_loop

.print_help_ok:
    mov     edi, 2
    lea     rsi, [str_usage]
    call    write_cstr
    xor     edi, edi
    call    sys_exit_group

.args_done:
    ; In --serve mode, default concurrency to 8 unless explicitly set via --conc
    cmp     qword [opt_serve], 0
    je      .serve_conc_ok
    cmp     qword [opt_conc_set], 0
    jne     .serve_conc_ok
    mov     qword [opt_conc], 8
.serve_conc_ok:
    mov     rbp, [g_ops]

    ; Clamp max_seq to 1..ops->max_seq_cap (if cap != 0)
    mov     rax, [opt_max_seq]
    cmp     rax, 1
    jae     .ms_min_ok
    mov     rax, 1
.ms_min_ok:
    mov     ecx, [rbp + EMO_MAX_SEQ_CAP]
    test    ecx, ecx
    jz      .ms_max_ok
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
    test    ecx, ecx
    jnz     .c_have_cap
    mov     ecx, 1
.c_have_cap:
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
    ; 1. Model & Vulkan Initialization
    ;    Branch A: EMOF_INIT_BY_PATH -> ops->fn_init_path(path, ctx, conc)
    ;    Branch B: legacy mmap + ops->fn_parse_hdr + ops->fn_init (MC5/IK2)
    ; ========================================================================
    test    dword [rbp + EMO_FLAGS], EMOF_INIT_BY_PATH
    jnz     .init_by_path

    ; --- Branch B: Legacy mmap + header parse + tokenizer init ---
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

    ; Initialize tokenizer in g_ctx from mmap_base + g_meta.off_tok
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

    ; Allocate logits dump buffer if --dump-logits was requested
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

    ; Initialize Vulkan engine via ops->fn_init(mmap, sz, max_seq, conc, kv_mode)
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
    jmp     .print_banner

    ; --- Branch A: EMOF_INIT_BY_PATH ---
.init_by_path:
    mov     rax, [rbp + EMO_FN_INIT_PATH]
    test    rax, rax
    jz      .err_vk

    call    sys_clock_ns
    mov     r14, rax

    mov     rdi, [opt_model]
    mov     rsi, [opt_max_seq]
    mov     rdx, [opt_conc]
    call    qword [rbp + EMO_FN_INIT_PATH]
    test    rax, rax
    jnz     .err_vk
    mov     qword [vk_initialized], 1

    call    sys_clock_ns
    sub     rax, r14
    mov     [t_init_ns], rax

    ; Populate runtime vocab_size
    mov     rax, [rbp + EMO_FN_GET_VOCAB]
    test    rax, rax
    jz      .ibp_vocab_ctx
    call    rax
    jmp     .ibp_vocab_store
.ibp_vocab_ctx:
    mov     rax, [g_ctx + CTX_VOCAB_SIZE]
.ibp_vocab_store:
    mov     [model_vocab_size], rax

    ; Populate runtime max_seq
    mov     rax, [rbp + EMO_FN_GET_MAX_SEQ]
    test    rax, rax
    jz      .ibp_maxseq_ctx
    call    rax
    test    rax, rax
    jz      .ibp_maxseq_done
    mov     [opt_max_seq], rax
    jmp     .ibp_maxseq_done
.ibp_maxseq_ctx:
    mov     rax, [g_ctx + CTX_MAX_SEQ]
    test    rax, rax
    jz      .ibp_maxseq_done
    mov     [opt_max_seq], rax
.ibp_maxseq_done:

    ; Populate EOS IDs from g_ctx + ops
    mov     rax, [g_ctx + CTX_EOS_1]
    mov     [model_eos_id], rax
    mov     eax, [rbp + ENG_OPS_EOS2_ID]
    test    eax, eax
    jnz     .ibp_eos2_store
    mov     rax, [g_ctx + CTX_EOS_2]
.ibp_eos2_store:
    mov     [model_eos_id2], rax

    ; Populate tok_ht_shift from EMO_HT_SHIFT or EMO_TOK_MODE default
    mov     eax, [rbp + EMO_HT_SHIFT]
    test    eax, eax
    jnz     .ibp_hts_store
    cmp     dword [rbp + EMO_TOK_MODE], EMO_TOK_V1
    jne     .ibp_hts_v2
    mov     eax, 45
    jmp     .ibp_hts_store
.ibp_hts_v2:
    mov     eax, 44
.ibp_hts_store:
    mov     [tok_ht_shift], rax

.print_banner:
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
    call    write_f64_2dp
    mov     edi, 2
    lea     rsi, [str_ms_nl]
    call    write_cstr

    ; Mode dispatch
    cmp     qword [opt_serve], 0
    jne     .run_serve

    cmp     qword [opt_serve_stdio], 0
    jne     .run_serve_stdio

    cmp     qword [opt_prefill_bench], 0
    jne     .run_prefill_bench

    cmp     qword [opt_bench], 0
    jne     .run_bench

    cmp     dword [opt_chat], 0
    jne     .run_chat

    ; ========================================================================
    ; 5A. Normal Single-Shot Prompt Generation Mode (B = 1)
    ; ========================================================================
    mov     rcx, [opt_max_seq]
    cmp     rcx, ENG_CLI_MAX_SEQ_CAP
    jbe     .np_cap_ok
    mov     rcx, ENG_CLI_MAX_SEQ_CAP
.np_cap_ok:
    mov     rax, [opt_tokens_csv]
    test    rax, rax
    jz      .np_encode_text
    mov     rdi, rax
    lea     rsi, [g_prompt_toks]
    mov     rdx, rcx
    call    eng_parse_tokens_csv
    test    rax, rax
    js      .err_tokens
    mov     r15, rax
    jmp     .np_have_toks

.np_encode_text:
    mov     rdi, [opt_prompt]
    test    rdi, rdi
    jnz     .np_prompt_ptr_ok
    lea     rdi, [str_default_prompt]
.np_prompt_ptr_ok:
    lea     rsi, [g_prompt_toks]
    mov     rdx, rcx
    call    cli_encode_prompt
    mov     r15, rax

.np_have_toks:
    test    r15, r15
    jz      .cleanup

    ; Validate start_pos < opt_max_seq and clamp prompt length
    mov     rax, [opt_start_pos]
    cmp     rax, [opt_max_seq]
    jae     .err_start_pos
    mov     rcx, [opt_max_seq]
    sub     rcx, rax
    cmp     r15, rcx
    jbe     .np_len_ok
    mov     r15, rcx
.np_len_ok:
    mov     [n_prompt_saved], r15

    ; Optional --print-tokens (PROMPT_TOKENS:...)
    cmp     dword [opt_print_toks], 0
    je      .np_chk_spec
    mov     edi, 2
    lea     rsi, [str_ptoks]
    call    write_cstr
    lea     rdi, [g_prompt_toks]
    mov     rsi, r15
    call    write_tok_csv_stderr

.np_chk_spec:
    ; Optional --spec hook (Gemma 4 lossless n-gram speculative decoding)
    cmp     dword [opt_spec], 0
    je      .np_do_prefill
    mov     rax, [rbp + EMO_FN_RUN_SPEC]
    test    rax, rax
    jz      .np_do_prefill
    lea     rdi, [g_prompt_toks]
    mov     rsi, r15
    mov     rdx, [opt_n]
    mov     rcx, [opt_model]
    call    rax
    test    rax, rax
    js      .err_step
    jmp     .cleanup

.np_do_prefill:
    ; Determine if CPU logits copy is needed during prefill
    xor     ebx, ebx                    ; need_copy_logits = 0
    cmp     qword [opt_dump_logits], 0
    jne     .np_need_copy
    test    dword [rbp + EMO_FLAGS], EMOF_HAS_SAMPLING
    jz      .np_pf_go
    vxorps  xmm0, xmm0, xmm0
    vucomiss xmm0, [opt_temp]
    jae     .np_pf_go
.np_need_copy:
    mov     ebx, 1

.np_pf_go:
    call    sys_clock_ns
    mov     [t_prefill_start], rax

    lea     rdi, [g_prompt_toks]
    mov     rsi, [opt_start_pos]
    mov     rdx, r15
    mov     ecx, ebx
    call    cli_prefill_tokens
    cmp     eax, 0xFFFFFFFF
    je      .err_step
    mov     r12d, eax                   ; first raw argmax token

    call    sys_clock_ns
    sub     rax, [t_prefill_start]
    mov     [t_prefill_ns], rax

    ; Optional --dump-logits
    cmp     qword [opt_dump_logits], 0
    je      .np_no_dump
    call    cli_dump_logits_file
    test    rax, rax
    js      .err_dump
.np_no_dump:

    ; Select first generated token (sampling or argmax)
    mov     edi, r12d
    mov     esi, ebx
    call    cli_select_token
    mov     r12d, eax

    ; Decode loop: up to opt_n tokens
    mov     rax, [rbp + EMO_FN_PROF_RESET]
    test    rax, rax
    jz      .np_dec_t0
    call    rax
.np_dec_t0:
    call    sys_clock_ns
    mov     [t_decode_start], rax

    ; Determine if decode steps need CPU logits copy (temp > 0)
    xor     ebx, ebx
    test    dword [rbp + EMO_FLAGS], EMOF_HAS_SAMPLING
    jz      .np_dec_init
    vxorps  xmm0, xmm0, xmm0
    vucomiss xmm0, [opt_temp]
    jae     .np_dec_init
    mov     ebx, 1

.np_dec_init:
    mov     r13, [opt_start_pos]
    add     r13, r15                    ; r13 = current pos
    xor     r14d, r14d                  ; gen_count = 0
.norm_decode_lp:
    cmp     r14, [opt_n]
    jae     .nd_done
    cmp     r13, [opt_max_seq]
    jae     .nd_done
    cmp     r12d, dword [model_eos_id]
    je      .nd_done
    cmp     r12d, dword [model_eos_id2]
    je      .nd_done

    cmp     dword [opt_print_toks], 0
    je      .nd_write
    cmp     r14, ENG_CLI_MAX_GEN_LOG
    jae     .nd_write
    mov     [g_gen_toks + r14 * 4], r12d
.nd_write:
    mov     edi, r12d
    call    tok_write_stdout
    inc     r14

    cmp     r14, [opt_n]
    jae     .nd_done
    cmp     r13, [opt_max_seq]
    jae     .nd_done

    mov     edi, r12d
    mov     rsi, r13
    mov     edx, ebx
    call    cli_step_one_decode
    cmp     eax, 0xFFFFFFFF
    je      .err_step

    mov     edi, eax
    mov     esi, ebx
    call    cli_select_token
    mov     r12d, eax
    inc     r13
    jmp     .norm_decode_lp

.nd_done:
    call    sys_clock_ns
    sub     rax, [t_decode_start]
    mov     [t_decode_ns], rax

    mov     edi, 1
    lea     rsi, [str_nl]
    call    write_cstr

    cmp     dword [opt_print_toks], 0
    je      .nd_metrics
    mov     edi, 2
    lea     rsi, [str_gtoks]
    call    write_cstr
    lea     rdi, [g_gen_toks]
    mov     rsi, r14
    mov     rax, ENG_CLI_MAX_GEN_LOG
    cmp     rsi, rax
    cmova   rsi, rax
    call    write_tok_csv_stderr

.nd_metrics:
    mov     rax, [rbp + EMO_FN_GET_STATS]
    test    rax, rax
    jz      .nd_no_stats
    lea     rdi, [strata_stats]
    call    rax
.nd_no_stats:
    mov     rax, [rbp + EMO_FN_PROF_GET]
    test    rax, rax
    jz      .nd_no_prof
    lea     rdi, [prof_stats]
    call    rax
.nd_no_prof:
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

    mov     rax, [rbp + EMO_FN_RESET_KV]
    test    rax, rax
    jz      .bench_init_seqs
    call    rax
    test    rax, rax
    jnz     .err_step

.bench_init_seqs:
    xor     ecx, ecx
.b_seq_lp:
    cmp     rcx, r14
    jae     .b_seq_done
    mov     [batch_seqs + rcx * 4], ecx
    inc     rcx
    jmp     .b_seq_lp
.b_seq_done:

    ; Prefill phase: P steps of batch B
    call    sys_clock_ns
    mov     [t_prefill_start], rax

    xor     r13d, r13d                  ; pos = 0 .. P - 1
    ; Fast-path 0: EMO_FN_PREFILL_CHUNK (conc==1 or prompt_len >= 16)
    cmp     qword [rbp + EMO_FN_PREFILL_CHUNK], 0
    je      .bp_chk_chunk8
    cmp     r14, 1
    je      .bp_use_pfc
    cmp     r15, 16
    jb      .bp_chk_chunk8
.bp_use_pfc:
    push    rbx                         ; save G; keep 16B stack alignment (+8 below)
    sub     rsp, 8
    mov     r12d, [rbp + EMO_PREFILL_MAX_CHUNK]
    test    r12d, r12d
    jnz     .bp_pfc_mc_ok
    mov     r12d, 64
.bp_pfc_mc_ok:
    cmp     r12, ENG_CLI_MAX_SEQ_CAP
    jbe     .bp_pfc_mc_clamped
    mov     r12, ENG_CLI_MAX_SEQ_CAP
.bp_pfc_mc_clamped:
    xor     ebx, ebx                    ; s = 0 .. B - 1
.bp_pfc_stream_lp:
    cmp     rbx, r14
    jae     .bp_pfc_all_done
    xor     r13d, r13d                  ; pos = 0 .. P - 1
.bp_pfc_chunk_lp:
    cmp     r13, r15
    jae     .bp_pfc_stream_next
    mov     rcx, r15
    sub     rcx, r13                    ; rem = P - pos
    cmp     rcx, r12
    jbe     .bp_pfc_cnt_ok
    mov     rcx, r12                    ; chunk = min(rem, max_chunk)
.bp_pfc_cnt_ok:
    xor     edx, edx
.bp_pfc_fill:
    cmp     rdx, rcx
    jae     .bp_pfc_fill_done
    mov     rax, rbx
    imul    rax, 13
    add     rax, r13
    add     rax, rdx
    imul    rax, 17
    add     rax, 100
    and     eax, 0x3FFF
    mov     [g_prompt_toks + rdx * 4], eax
    inc     rdx
    jmp     .bp_pfc_fill
.bp_pfc_fill_done:
    xor     r8d, r8d
    lea     rax, [r13 + rcx]
    cmp     rax, r15
    jne     .bp_pfc_call
    mov     r8d, 1
.bp_pfc_call:
    mov     [rsp + 0], rcx              ; save chunk count across call
    mov     edi, ebx                    ; seq_id = s
    lea     rsi, [g_prompt_toks]        ; const u32 *toks
    mov     edx, r13d                   ; start_pos = pos
    lea     r9, [batch_out + rbx * 4]   ; u32 *out_tok = &batch_out[s]
    call    qword [rbp + EMO_FN_PREFILL_CHUNK]
    test    rax, rax
    jnz     .bp_pfc_err
    add     r13, [rsp + 0]
    jmp     .bp_pfc_chunk_lp
.bp_pfc_stream_next:
    inc     rbx
    jmp     .bp_pfc_stream_lp
.bp_pfc_err:
    add     rsp, 8
    pop     rbx
    jmp     .err_step
.bp_pfc_all_done:
    add     rsp, 8
    pop     rbx
    mov     r13, r15                    ; pos = P for decode phase
    jmp     .bench_prefill_done

.bp_chk_chunk8:
    ; Fast-path: conc==1 + EMOF_PREFILL_CHUNK8 + ENG_OPS_FN_STEP_BATCH
    cmp     r14, 1
    jne     .bench_prefill_lp
    test    dword [rbp + EMO_FLAGS], EMOF_PREFILL_CHUNK8
    jz      .bench_prefill_lp
    cmp     qword [rbp + ENG_OPS_FN_STEP_BATCH], 0
    je      .bench_prefill_lp
.bp_c1_chunk8:
    lea     rax, [r13 + 8]
    cmp     rax, r15
    jae     .bench_prefill_lp
    xor     ecx, ecx
.bp_c1_fill:
    lea     edx, [r13d + ecx]
    mov     eax, edx
    imul    eax, 31
    and     eax, 0x3FFF
    add     eax, 100
    mov     [batch_toks + rcx * 4], eax
    mov     dword [batch_seqs + rcx * 4], 0
    mov     [batch_poss + rcx * 4], edx
    inc     ecx
    cmp     ecx, 8
    jb      .bp_c1_fill
    lea     rdi, [batch_toks]
    lea     rsi, [batch_seqs]
    lea     rdx, [batch_poss]
    mov     ecx, 8
    xor     r8d, r8d
    lea     r9, [batch_out]
    call    qword [rbp + ENG_OPS_FN_STEP_BATCH]
    test    rax, rax
    jnz     .err_step
    add     r13, 8
    jmp     .bp_c1_chunk8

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

    cmp     qword [rbp + EMO_FN_FORWARD_BATCH], 0
    je      .bp_use_step_batch
    lea     rdi, [batch_toks]
    lea     rsi, [batch_poss]
    mov     rdx, r14
    lea     rcx, [batch_out]
    xor     r8d, r8d
    call    qword [rbp + EMO_FN_FORWARD_BATCH]
    test    rax, rax
    jnz     .err_step
    jmp     .bp_next_pos

.bp_use_step_batch:
    xor     r8d, r8d
    lea     rax, [r13 + 1]
    cmp     rax, r15
    jne     .bp_sb_call
    mov     r8d, 1
.bp_sb_call:
    lea     rdi, [batch_toks]
    lea     rsi, [batch_seqs]
    lea     rdx, [batch_poss]
    mov     ecx, r14d
    lea     r9, [batch_out]
    mov     rax, [rbp + ENG_OPS_FN_STEP_BATCH]
    test    rax, rax
    jnz     .bp_sb_go
    lea     rax, [eng_single_step_batch]
.bp_sb_go:
    call    rax
    test    rax, rax
    jnz     .err_step

.bp_next_pos:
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
    mov     rax, [rbp + EMO_FN_PROF_RESET]
    test    rax, rax
    jz      .bd_t0
    call    rax
.bd_t0:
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

    cmp     qword [rbp + EMO_FN_FORWARD_BATCH], 0
    je      .bd_use_step_batch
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
    jmp     .bd_next

.bd_use_step_batch:
    lea     rdi, [batch_toks]
    lea     rsi, [batch_seqs]
    lea     rdx, [batch_poss]
    mov     ecx, r14d
    mov     r8d, 1
    lea     r9, [batch_out]
    mov     rax, [rbp + ENG_OPS_FN_STEP_BATCH]
    test    rax, rax
    jnz     .bd_sb_go
    lea     rax, [eng_single_step_batch]
.bd_sb_go:
    call    rax
    test    rax, rax
    jnz     .err_step

.bd_next:
    inc     r13
    inc     r12
    jmp     .bench_decode_lp
.bench_decode_done:
    call    sys_clock_ns
    sub     rax, [t_decode_start]
    mov     [t_decode_ns], rax

    cmp     qword [opt_dump_logits], 0
    je      .bd_no_dump
    call    cli_dump_logits_file
    test    rax, rax
    js      .err_dump
.bd_no_dump:

    mov     rax, [rbp + EMO_FN_GET_STATS]
    test    rax, rax
    jz      .bd_no_stats
    lea     rdi, [strata_stats]
    call    rax
.bd_no_stats:
    mov     rax, [rbp + EMO_FN_PROF_GET]
    test    rax, rax
    jz      .bd_no_prof
    lea     rdi, [prof_stats]
    call    rax
.bd_no_prof:
    mov     rdi, [n_prompt_saved]
    imul    rdi, r14
    mov     rsi, [n_bench_gen_saved]
    imul    rsi, r14
    mov     rdx, r14
    call    print_metrics
    jmp     .cleanup

    ; ========================================================================
    ; 5C. Synthetic Prefill Benchmark (--prefill-bench N [--start-pos S])
    ; ========================================================================
.run_prefill_bench:
    mov     r12, [opt_prefill_bench]
    mov     r13, [opt_start_pos]
    mov     rax, [opt_max_seq]
    cmp     r13, rax
    jae     .err_start_pos
    sub     rax, r13
    cmp     r12, rax
    ja      .err_start_pos

    ; Fill g_prompt_toks[0..min(r12, ENG_CLI_MAX_SEQ_CAP)-1] with synthetic tokens
    mov     rcx, r12
    cmp     rcx, ENG_CLI_MAX_SEQ_CAP
    jbe     .pfb_fill_init
    mov     rcx, ENG_CLI_MAX_SEQ_CAP
.pfb_fill_init:
    xor     edx, edx
.pfb_fill_lp:
    cmp     rdx, rcx
    jae     .pfb_fill_done
    mov     eax, edx
    and     eax, 63
    add     eax, 10
    mov     [g_prompt_toks + rdx * 4], eax
    inc     rdx
    jmp     .pfb_fill_lp
.pfb_fill_done:

    call    sys_clock_ns
    mov     [t_prefill_start], rax

    mov     r14, r12                    ; remaining
.pfb_chunk_lp:
    test    r14, r14
    jz      .pfb_done
    mov     r15, r14
    cmp     r15, ENG_CLI_MAX_SEQ_CAP
    jbe     .pfb_call
    mov     r15, ENG_CLI_MAX_SEQ_CAP
.pfb_call:
    lea     rdi, [g_prompt_toks]
    mov     rsi, r13
    mov     rdx, r15
    xor     ecx, ecx
    call    cli_prefill_tokens
    cmp     eax, 0xFFFFFFFF
    je      .err_step
    add     r13, r15
    sub     r14, r15
    jmp     .pfb_chunk_lp

.pfb_done:
    call    sys_clock_ns
    sub     rax, [t_prefill_start]
    mov     rdx, rax
    mov     edi, 2
    mov     rsi, [rbp + EMO_NAME_TAG]
    push    rdx
    sub     rsp, 8
    call    write_cstr
    add     rsp, 8
    pop     rdx
    lea     rdi, [str_m_prefill]
    mov     rsi, r12
    lea     rcx, [str_m_toks_in]
    lea     r8,  [str_m_ms_eq]
    lea     r9,  [str_m_toks_s]
    call    sys_print_rate_line
    jmp     .cleanup

    ; ========================================================================
    ; 5D. Interactive Multi-Turn Chat REPL (--chat)
    ; ========================================================================
.run_chat:
    mov     edi, 2
    lea     rsi, [str_chat_help]
    call    write_cstr

    ; If -p was also supplied, run it as Turn 1
    cmp     qword [opt_has_prompt], 0
    je      .chat_lp
    mov     rdi, [opt_prompt]
    test    rdi, rdi
    jz      .chat_lp
    call    cli_run_chat_turn
    test    rax, rax
    js      .err_step

.chat_lp:
    mov     edi, 2
    lea     rsi, [str_chat_prompt]
    call    write_cstr

    lea     rdi, [g_line_buf]
    mov     esi, 65536
    call    sys_read_stdin_line
    test    rax, rax
    js      .cleanup                    ; EOF / Ctrl-D

    ; Trim leading spaces/tabs
    lea     r12, [g_line_buf]
.chat_trim_lead:
    mov     al, [r12]
    cmp     al, ' '
    je      .chat_adv_lead
    cmp     al, 9
    je      .chat_adv_lead
    jmp     .chat_trim_tail
.chat_adv_lead:
    inc     r12
    jmp     .chat_trim_lead

.chat_trim_tail:
    mov     rdi, r12
    call    str_len
    test    rax, rax
    jz      .chat_lp
    lea     rcx, [r12 + rax - 1]
.chat_tt_lp:
    cmp     rcx, r12
    jb      .chat_chk_cmd
    mov     al, [rcx]
    cmp     al, ' '
    je      .chat_tt_chop
    cmp     al, 9
    je      .chat_tt_chop
    jmp     .chat_chk_cmd
.chat_tt_chop:
    mov     byte [rcx], 0
    dec     rcx
    jmp     .chat_tt_lp

.chat_chk_cmd:
    mov     rdi, r12
    lea     rsi, [str_cmd_quit]
    call    str_eq
    test    rax, rax
    jnz     .cleanup

    mov     rdi, r12
    lea     rsi, [str_cmd_exit_slash]
    call    str_eq
    test    rax, rax
    jnz     .cleanup

    mov     rdi, r12
    lea     rsi, [str_cmd_exit]
    call    str_eq
    test    rax, rax
    jnz     .cleanup

    mov     rdi, r12
    lea     rsi, [str_cmd_clear]
    call    str_eq
    test    rax, rax
    jnz     .chat_do_clear

    mov     rdi, r12
    lea     rsi, [str_cmd_new]
    call    str_eq
    test    rax, rax
    jnz     .chat_do_clear

    mov     rdi, r12
    lea     rsi, [str_cmd_reset]
    call    str_eq
    test    rax, rax
    jnz     .chat_do_clear

    mov     rdi, r12
    lea     rsi, [str_cmd_think]
    call    str_eq
    test    rax, rax
    jz      .chat_chk_nothink
    mov     dword [opt_think], 1
    mov     edi, 2
    lea     rsi, [str_think_on]
    call    write_cstr
    jmp     .chat_lp

.chat_chk_nothink:
    mov     rdi, r12
    lea     rsi, [str_cmd_nothink]
    call    str_eq
    test    rax, rax
    jz      .chat_do_turn
    mov     dword [opt_think], 0
    mov     edi, 2
    lea     rsi, [str_think_off]
    call    write_cstr
    jmp     .chat_lp

.chat_do_clear:
    mov     qword [g_chat_pos], 0
    mov     rax, [rbp + ENG_OPS_FN_RESET_SLOT]
    test    rax, rax
    jz      .chat_clr_kv
    xor     edi, edi
    call    rax
    jmp     .chat_clr_msg
.chat_clr_kv:
    mov     rax, [rbp + EMO_FN_RESET_KV]
    test    rax, rax
    jz      .chat_clr_msg
    call    rax
.chat_clr_msg:
    mov     edi, 2
    lea     rsi, [str_chat_cleared]
    call    write_cstr
    jmp     .chat_lp

.chat_do_turn:
    mov     rdi, r12
    call    cli_run_chat_turn
    test    rax, rax
    js      .err_step
    jmp     .chat_lp

    ; ========================================================================
    ; 5E. Binary Stdio Server Hook (--serve-stdio, e.g. LFM3)
    ; ========================================================================
.run_serve_stdio:
    mov     rax, [rbp + EMO_FN_SERVE_STDIO]
    test    rax, rax
    jz      .cleanup
    mov     rdi, [opt_max_seq]
    call    rax
    jmp     .cleanup

    ; ========================================================================
    ; 5F. Native Multi-Session HTTP Server Mode (--serve [PORT])
    ; ========================================================================
.run_serve:
    lea     r14, [g_serve_ops]
    xor     eax, eax
    mov     ecx, SERVE_OPS_SIZE / 8
.srv_zero:
    mov     [r14 + rcx * 8 - 8], rax
    dec     ecx
    jnz     .srv_zero

    mov     rax, [rbp + ENG_OPS_MODEL_ID]
    mov     [r14 + SERVE_OPS_MODEL_NAME], rax

    ; vocab_size: prefer model_vocab_size, fallback g_ctx.CTX_VOCAB_SIZE
    mov     rax, [model_vocab_size]
    test    rax, rax
    jnz     .srv_vocab_ok
    mov     rax, [g_ctx + CTX_VOCAB_SIZE]
.srv_vocab_ok:
    mov     [r14 + SERVE_OPS_VOCAB_SIZE], rax

    mov     rcx, [opt_conc]
    mov     [r14 + SERVE_OPS_MAX_SLOTS], rcx

    ; cap_per_slot: if EMO_FN_GET_MAX_SEQ == 0 and SEQ_IS_TOTAL != 0, divide by conc
    mov     rax, [opt_max_seq]
    cmp     qword [rbp + EMO_FN_GET_MAX_SEQ], 0
    jne     .srv_seq_check
    cmp     dword [rbp + ENG_OPS_SEQ_IS_TOTAL], 0
    je      .srv_seq_check
    xor     edx, edx
    div     rcx
.srv_seq_check:
    test    rax, rax
    jnz     .srv_seq_ok
    mov     eax, 1
.srv_seq_ok:
    mov     [r14 + SERVE_OPS_MAX_SEQ], rax

    mov     eax, [rbp + ENG_OPS_CHAT_FMT]
    mov     [r14 + SERVE_OPS_CHAT_FMT], eax
    mov     eax, [rbp + EMO_DEF_BOS_ID]
    mov     [r14 + SERVE_OPS_BOS_ID], eax
    mov     eax, [model_eos_id]
    mov     [r14 + SERVE_OPS_EOS1_ID], eax
    mov     eax, [rbp + ENG_OPS_EOS2_ID]
    test    eax, eax
    jnz     .srv_eos2_ok
    mov     eax, [model_eos_id2]
.srv_eos2_ok:
    mov     [r14 + SERVE_OPS_EOS2_ID], eax

    ; Tokenizer mode & ht_shift:
    ;   EMO_TOK_V1 (1) -> SERVE_TOK_V1 (0), default ht_shift=45
    ;   EMO_TOK_DEFAULT (0) or EMO_TOK_V2 (2) -> SERVE_TOK_V2 (1), default ht_shift=tok_ht_shift (44)
    cmp     dword [rbp + EMO_TOK_MODE], EMO_TOK_V1
    jne     .srv_tok_v2
    mov     dword [r14 + SERVE_OPS_TOK_MODE], SERVE_TOK_V1
    mov     eax, [rbp + EMO_HT_SHIFT]
    test    eax, eax
    jnz     .srv_hts_ok
    mov     eax, 45
    jmp     .srv_hts_ok
.srv_tok_v2:
    mov     dword [r14 + SERVE_OPS_TOK_MODE], SERVE_TOK_V2
    mov     eax, [rbp + EMO_HT_SHIFT]
    test    eax, eax
    jnz     .srv_hts_ok
    mov     eax, [tok_ht_shift]
    test    eax, eax
    jnz     .srv_hts_ok
    mov     eax, 44
.srv_hts_ok:
    mov     [r14 + SERVE_OPS_HT_SHIFT], eax

    ; Step batch function: ENG_OPS_FN_STEP_BATCH, or eng_single_step_batch if EMO_FN_FORWARD_SINGLE != 0
    mov     rax, [rbp + ENG_OPS_FN_STEP_BATCH]
    test    rax, rax
    jnz     .srv_step_ok
    cmp     qword [rbp + EMO_FN_FORWARD_SINGLE], 0
    je      .srv_step_ok
    lea     rax, [eng_single_step_batch]
.srv_step_ok:
    mov     [r14 + SERVE_OPS_FN_STEP_BATCH], rax
    mov     rax, [rbp + ENG_OPS_FN_RESET_SLOT]
    mov     [r14 + SERVE_OPS_FN_RESET_SLOT], rax
    mov     qword [r14 + SERVE_OPS_FN_ENCODE], 0
    mov     rax, [rbp + EMO_FN_PREFILL_CHUNK]
    mov     [r14 + SERVE_OPS_FN_PREFILL_CHUNK], rax
    mov     eax, [rbp + EMO_PREFILL_MAX_CHUNK]
    mov     [r14 + SERVE_OPS_PREFILL_MAX_CHUNK], eax
    mov     rax, [rbp + EMO_FN_KV_PAGE_BYTES]
    mov     [r14 + SERVE_OPS_FN_KV_PAGE_BYTES], rax
    mov     rax, [rbp + EMO_FN_EXPORT_KV]
    mov     [r14 + SERVE_OPS_FN_EXPORT_KV], rax
    mov     rax, [rbp + EMO_FN_IMPORT_KV]
    mov     [r14 + SERVE_OPS_FN_IMPORT_KV], rax
    mov     rax, [rbp + EMO_FN_COPY_KV_SLOT]
    mov     [r14 + SERVE_OPS_FN_COPY_KV_SLOT], rax
    mov     rax, [rbp + EMO_FN_GET_LOGITS]
    mov     [r14 + SERVE_OPS_FN_GET_LOGITS], rax

    mov     rdi, r14
    mov     rsi, [opt_port]
    call    eng_http_serve
    jmp     .cleanup

    ; ========================================================================
    ; 6. Clean Shutdown
    ; ========================================================================
.cleanup:
    xor     r12d, r12d
.cleanup_with_code:
    mov     rbp, [g_ops]
    cmp     qword [vk_initialized], 0
    je      .skip_vk_free
    mov     rax, [rbp + EMO_FN_FREE]
    test    rax, rax
    jz      .skip_vk_free
    call    rax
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
.err_tokens:
    lea     rsi, [str_err_tokens]
    jmp     .print_err_exit
.err_start_pos:
    lea     rsi, [str_err_start_pos]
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
; Internal: uint64 cli_encode_prompt(const char *text [rdi], uint32 *out [rsi],
;                                    uint64 max_toks [rdx]) -> rax = n_toks
; Uses EMO_FN_BUILD_PROMPT if non-null, else BOS + BPE v1/v2.
; ============================================================================
cli_encode_prompt:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    sub     rsp, 16                     ; 5 pushes(40) + 16 + ret(8) = 64 -> 16B aligned

    mov     rbp, [g_ops]
    mov     r12, rdi                    ; text
    mov     r13, rsi                    ; out
    mov     r14, rdx                    ; max_toks

    mov     rax, [rbp + EMO_FN_BUILD_PROMPT]
    test    rax, rax
    jz      .use_std_bpe
    mov     rdi, r12
    mov     rsi, r13
    mov     rdx, r14
    mov     ecx, [opt_raw]
    mov     r8d, [opt_think]
    call    rax
    jmp     .ret

.use_std_bpe:
    cmp     dword [rbp + EMO_TOK_MODE], EMO_TOK_V1
    jne     .use_v2

    ; BPE v1 (Gemma 4 / LFM3 / Qwen3 fallback)
    xor     ebx, ebx                    ; n_prefix = 0
    cmp     dword [opt_raw], 0
    jne     .v1_encode
    cmp     qword [g_chat_pos], 0
    jne     .v1_encode
    mov     eax, [rbp + EMO_DEF_BOS_ID]
    cmp     eax, 0xFFFFFFFF
    je      .v1_encode
    test    r14, r14
    jz      .v1_zero
    mov     [r13], eax
    add     r13, 4
    dec     r14
    mov     ebx, 1
.v1_encode:
    mov     rdi, r12
    call    str_len
    mov     rsi, rax
    mov     rdi, r12
    mov     rdx, r13
    mov     rcx, r14
    call    tok_encode_bpe
    add     rax, rbx
    jmp     .ret
.v1_zero:
    xor     eax, eax
    jmp     .ret

.use_v2:
    mov     rdi, r12
    call    str_len
    mov     rsi, rax
    mov     rdi, r12
    mov     rdx, r13
    mov     rcx, r14
    mov     r8, [tok_ht_shift]
    call    tok_encode_bpe_v2
    test    rax, rax
    jnz     .ret
    test    r14, r14
    jz      .ret
    mov     ecx, [rbp + EMO_DEF_BOS_ID]
    cmp     ecx, 0xFFFFFFFF
    je      .ret
    mov     [r13], ecx
    mov     eax, 1
.ret:
    add     rsp, 16
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Internal: uint32 cli_prefill_tokens(const uint32 *toks [rdi],
;                                     uint64 start_pos [rsi], uint64 count [rdx],
;                                     uint32 copy_last_logits [ecx])
; Returns eax = last argmax token ID, or 0xFFFFFFFF on error.
; ============================================================================
cli_prefill_tokens:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                     ; 6 pushes(48) + 24 + ret(8) = 80 -> 16B aligned

    mov     rbp, [g_ops]
    mov     r12, rdi                    ; toks
    mov     r13, rsi                    ; start_pos
    mov     r14, rdx                    ; count
    mov     [rsp + 0], ecx              ; copy_last_logits
    xor     r15d, r15d                  ; last_tok = 0

    test    r14, r14
    jz      .done

    ; Branch 1: EMO_FN_PREFILL_RANGE
    mov     rax, [rbp + EMO_FN_PREFILL_RANGE]
    test    rax, rax
    jz      .chk_pfc
    mov     rdi, r12
    mov     rsi, r13
    mov     rdx, r14
    mov     ecx, 1                      ; compute_last_logits = 1
    mov     r8d, [rsp + 0]              ; copy_last_logits
    call    rax
    test    rax, rax
    js      .err
    cmp     eax, 0xFFFFFFFF
    je      .err
    mov     r15d, eax
    jmp     .done

.chk_pfc:
    ; Branch 1b: EMO_FN_PREFILL_CHUNK (chunked prefill on seq_id=0)
    cmp     qword [rbp + EMO_FN_PREFILL_CHUNK], 0
    je      .chk_chunk8

    mov     eax, [rbp + EMO_PREFILL_MAX_CHUNK]
    test    eax, eax
    jnz     .pfc_mc_ok
    mov     eax, 64
.pfc_mc_ok:
    mov     [rsp + 16], rax             ; max_chunk
    mov     rax, r14                    ; n_chunk_toks = count
    cmp     dword [rsp + 0], 0          ; copy_last_logits?
    je      .pfc_lim_ok
    cmp     qword [rbp + EMO_FN_FORWARD_BATCH], 0
    je      .pfc_lim_ok
    dec     rax                         ; leave last token for FN_FORWARD_BATCH logits copy
.pfc_lim_ok:
    mov     [rsp + 8], rax              ; n_chunk_toks
    xor     ebx, ebx                    ; i = 0
.pfc_lp:
    cmp     rbx, [rsp + 8]
    jae     .pfc_after
    mov     rcx, [rsp + 8]
    sub     rcx, rbx                    ; rem = n_chunk_toks - i
    cmp     rcx, [rsp + 16]
    jbe     .pfc_cnt_ok
    mov     rcx, [rsp + 16]
.pfc_cnt_ok:
    xor     r8d, r8d
    lea     rax, [rbx + rcx]
    cmp     rax, r14
    jne     .pfc_call
    mov     r8d, 1                      ; need_last_logits = 1 on final token
.pfc_call:
    mov     r15, rcx                    ; save chunk count in callee-saved r15
    xor     edi, edi                    ; seq_id = 0
    lea     rsi, [r12 + rbx * 4]        ; toks + i
    lea     edx, [r13d + ebx]           ; start_pos + i
    ; ecx = chunk, r8d = need_last_logits
    lea     r9, [batch_out]             ; out_tok
    call    qword [rbp + EMO_FN_PREFILL_CHUNK]
    test    rax, rax
    jnz     .err
    add     rbx, r15
    jmp     .pfc_lp
.pfc_after:
    cmp     rbx, r14
    jb      .fb_lp                      ; finish final token via FN_FORWARD_BATCH for logits copy
    mov     r15d, [batch_out]
    jmp     .done

.chk_chunk8:
    ; Branch 2: EMOF_PREFILL_CHUNK8 + ENG_OPS_FN_STEP_BATCH
    test    dword [rbp + EMO_FLAGS], EMOF_PREFILL_CHUNK8
    jz      .chk_single
    cmp     qword [rbp + ENG_OPS_FN_STEP_BATCH], 0
    je      .chk_single

    xor     ebx, ebx                    ; i = 0
.c8_lp:
    lea     rax, [rbx + 8]
    cmp     rax, r14
    jae     .c8_tail
    xor     ecx, ecx
.c8_fill:
    lea     rdx, [rbx + rcx]
    mov     eax, [r12 + rdx * 4]
    mov     [batch_toks + rcx * 4], eax
    mov     dword [batch_seqs + rcx * 4], 0
    lea     eax, [r13d + edx]
    mov     [batch_poss + rcx * 4], eax
    inc     ecx
    cmp     ecx, 8
    jb      .c8_fill
    lea     rdi, [batch_toks]
    lea     rsi, [batch_seqs]
    lea     rdx, [batch_poss]
    mov     ecx, 8
    xor     r8d, r8d                    ; need_logits = 0
    lea     r9, [batch_out]
    call    qword [rbp + ENG_OPS_FN_STEP_BATCH]
    test    rax, rax
    jnz     .err
    add     rbx, 8
    jmp     .c8_lp

.c8_tail:
    cmp     rbx, r14
    jae     .done
    mov     eax, [r12 + rbx * 4]
    mov     [batch_toks], eax
    mov     dword [batch_seqs], 0
    lea     eax, [r13d + ebx]
    mov     [batch_poss], eax
    xor     r8d, r8d
    lea     rax, [rbx + 1]
    cmp     rax, r14
    jne     .c8_tail_call
    mov     r8d, 1
.c8_tail_call:
    lea     rdi, [batch_toks]
    lea     rsi, [batch_seqs]
    lea     rdx, [batch_poss]
    mov     ecx, 1
    lea     r9, [batch_out]
    call    qword [rbp + ENG_OPS_FN_STEP_BATCH]
    test    rax, rax
    jnz     .err
    mov     r15d, [batch_out]
    inc     rbx
    jmp     .c8_tail

.chk_single:
    ; Branch 3: EMOF_SINGLE_FWD + EMO_FN_FORWARD_SINGLE
    test    dword [rbp + EMO_FLAGS], EMOF_SINGLE_FWD
    jz      .chk_fwd_batch
    cmp     qword [rbp + EMO_FN_FORWARD_SINGLE], 0
    je      .chk_fwd_batch

    xor     ebx, ebx
.sf_lp:
    cmp     rbx, r14
    jae     .done
    mov     edi, [r12 + rbx * 4]
    lea     rsi, [r13 + rbx]
    xor     edx, edx
    xor     ecx, ecx
    lea     rax, [rbx + 1]
    cmp     rax, r14
    jne     .sf_call
    mov     edx, 1
    mov     ecx, [rsp + 0]
.sf_call:
    call    qword [rbp + EMO_FN_FORWARD_SINGLE]
    cmp     eax, 0xFFFFFFFF
    je      .err
    mov     r15d, eax
    inc     rbx
    jmp     .sf_lp

.chk_fwd_batch:
    ; Branch 4: Legacy EMO_FN_FORWARD_BATCH (MC5 / IK2)
    cmp     qword [rbp + EMO_FN_FORWARD_BATCH], 0
    je      .use_step_b1

    xor     ebx, ebx
.fb_lp:
    cmp     rbx, r14
    jae     .done
    mov     eax, [r12 + rbx * 4]
    mov     [batch_toks], eax
    lea     eax, [r13d + ebx]
    mov     [batch_poss], eax
    xor     r8d, r8d
    lea     rax, [rbx + 1]
    cmp     rax, r14
    jne     .fb_call
    mov     r8, [logits_buf_ptr]
.fb_call:
    lea     rdi, [batch_toks]
    lea     rsi, [batch_poss]
    mov     rdx, 1
    lea     rcx, [batch_out]
    call    qword [rbp + EMO_FN_FORWARD_BATCH]
    test    rax, rax
    jnz     .err
    mov     r15d, [batch_out]
    inc     rbx
    jmp     .fb_lp

.use_step_b1:
    ; Branch 5: Fallback ENG_OPS_FN_STEP_BATCH (B = 1)
    cmp     qword [rbp + ENG_OPS_FN_STEP_BATCH], 0
    je      .err
    xor     ebx, ebx
.sb1_lp:
    cmp     rbx, r14
    jae     .done
    mov     eax, [r12 + rbx * 4]
    mov     [batch_toks], eax
    mov     dword [batch_seqs], 0
    lea     eax, [r13d + ebx]
    mov     [batch_poss], eax
    xor     r8d, r8d
    lea     rax, [rbx + 1]
    cmp     rax, r14
    jne     .sb1_call
    mov     r8d, 1
.sb1_call:
    lea     rdi, [batch_toks]
    lea     rsi, [batch_seqs]
    lea     rdx, [batch_poss]
    mov     ecx, 1
    lea     r9, [batch_out]
    call    qword [rbp + ENG_OPS_FN_STEP_BATCH]
    test    rax, rax
    jnz     .err
    mov     r15d, [batch_out]
    inc     rbx
    jmp     .sb1_lp

.done:
    mov     eax, r15d
    jmp     .ret
.err:
    mov     eax, 0xFFFFFFFF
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
; Internal: uint32 cli_step_one_decode(uint32 tok [edi], uint64 pos [rsi],
;                                      uint32 copy_logits [edx])
; Returns eax = argmax token ID, or 0xFFFFFFFF on error.
; ============================================================================
cli_step_one_decode:
    push    rbp                         ; 1 push(8) + ret(8) = 16 -> 16B aligned
    mov     rbp, [g_ops]

    test    dword [rbp + EMO_FLAGS], EMOF_SINGLE_FWD
    jz      .try_fwd_batch
    mov     rax, [rbp + EMO_FN_FORWARD_SINGLE]
    test    rax, rax
    jz      .try_fwd_batch
    mov     ecx, edx                    ; copy_logits
    mov     edx, 1                      ; compute_logits = 1
    call    rax
    pop     rbp
    ret

.try_fwd_batch:
    mov     [batch_toks], edi
    mov     [batch_poss], esi
    mov     rax, [rbp + EMO_FN_FORWARD_BATCH]
    test    rax, rax
    jz      .try_step_batch
    lea     rdi, [batch_toks]
    lea     rsi, [batch_poss]
    mov     rdx, 1
    lea     rcx, [batch_out]
    xor     r8d, r8d
    call    rax
    test    rax, rax
    jnz     .err
    mov     eax, [batch_out]
    pop     rbp
    ret

.try_step_batch:
    mov     rax, [rbp + ENG_OPS_FN_STEP_BATCH]
    test    rax, rax
    jz      .err
    mov     dword [batch_seqs], 0
    lea     rdi, [batch_toks]
    lea     rsi, [batch_seqs]
    lea     rdx, [batch_poss]
    mov     ecx, 1
    mov     r8d, 1
    lea     r9, [batch_out]
    call    rax
    test    rax, rax
    jnz     .err
    mov     eax, [batch_out]
    pop     rbp
    ret

.err:
    mov     eax, 0xFFFFFFFF
    pop     rbp
    ret

; ============================================================================
; Internal: float* cli_get_logits_ptr(void) -> rax (or NULL)
; ============================================================================
cli_get_logits_ptr:
    push    rbp                         ; 1 push(8) + ret(8) = 16 -> 16B aligned
    mov     rbp, [g_ops]
    mov     rax, [rbp + EMO_FN_GET_LOGITS]
    test    rax, rax
    jz      .fallback
    call    rax
    pop     rbp
    ret
.fallback:
    mov     rax, [logits_buf_ptr]
    test    rax, rax
    jnz     .ret
    mov     rax, [g_ctx + CTX_BUF_LOGITS]
.ret:
    pop     rbp
    ret

; ============================================================================
; Internal: int64 cli_dump_logits_file(void) -> rax (0 OK, <0 err)
; ============================================================================
cli_dump_logits_file:
    push    rbx                         ; 1 push(8) + ret(8) = 16 -> 16B aligned
    call    cli_get_logits_ptr
    test    rax, rax
    jz      .err
    mov     rsi, rax
    mov     rdx, [logits_buf_bytes]
    test    rdx, rdx
    jnz     .do_write
    mov     rdx, [model_vocab_size]
    test    rdx, rdx
    jnz     .shl_vocab
    mov     rdx, [g_ctx + CTX_VOCAB_SIZE]
.shl_vocab:
    shl     rdx, 2
.do_write:
    mov     rdi, [opt_dump_logits]
    call    sys_write_file_all
    pop     rbx
    ret
.err:
    mov     rax, -1
    pop     rbx
    ret

; ============================================================================
; Internal: uint32 cli_select_token(uint32 vk_tok [edi], uint32 has_cpu_logits [esi])
; If EMOF_HAS_SAMPLING and opt_temp > 0, runs sample_top_p on CPU logits.
; If has_cpu_logits != 0 and opt_temp <= 0, runs argmax_f32 on CPU logits.
; Otherwise returns vk_tok directly.
; ============================================================================
cli_select_token:
    push    rbx
    push    r12
    sub     rsp, 8                      ; 2 pushes(16) + 8 + ret(8) = 32 -> 16B aligned
    mov     ebx, edi                    ; vk_tok
    mov     r12d, esi                   ; has_cpu_logits

    mov     rax, [g_ops]
    test    dword [rax + EMO_FLAGS], EMOF_HAS_SAMPLING
    jz      .ret_vk

    vmovss  xmm0, [opt_temp]
    vxorps  xmm1, xmm1, xmm1
    vucomiss xmm0, xmm1
    jbe     .greedy

    call    cli_get_logits_ptr
    test    rax, rax
    jz      .ret_vk
    mov     rsi, [g_ctx + CTX_BUF_PROBS]
    test    rsi, rsi
    jz      .ret_vk
    mov     rdi, rax
    mov     rdx, [model_vocab_size]
    test    rdx, rdx
    jnz     .do_sample
    mov     rdx, [g_ctx + CTX_VOCAB_SIZE]
.do_sample:
    lea     rcx, [opt_rng]
    vmovss  xmm0, [opt_temp]
    vmovss  xmm1, [opt_topp]
    call    sample_top_p
    jmp     .ret

.greedy:
    test    r12d, r12d
    jz      .ret_vk
    call    cli_get_logits_ptr
    test    rax, rax
    jz      .ret_vk
    mov     rdi, rax
    mov     rsi, [model_vocab_size]
    test    rsi, rsi
    jnz     .do_argmax
    mov     rsi, [g_ctx + CTX_VOCAB_SIZE]
.do_argmax:
    call    argmax_f32
    jmp     .ret

.ret_vk:
    mov     eax, ebx
.ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ============================================================================
; Internal: int64 cli_run_chat_turn(const char *user_text [rdi]) -> 0 OK / -1 err
; Runs one multi-turn chat exchange preserving g_chat_pos.
; ============================================================================
cli_run_chat_turn:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                     ; 6 pushes(48) + 24 + ret(8) = 80 -> 16B aligned

    mov     rbp, [g_ops]
    mov     rcx, [opt_max_seq]
    cmp     rcx, ENG_CLI_MAX_SEQ_CAP
    jbe     .cap_ok
    mov     rcx, ENG_CLI_MAX_SEQ_CAP
.cap_ok:
    lea     rsi, [g_prompt_toks]
    mov     rdx, rcx
    call    cli_encode_prompt
    mov     r15, rax                    ; n_prompt
    test    r15, r15
    jz      .ok

    ; Auto-reset KV if insufficient room left
    mov     rax, [g_chat_pos]
    test    rax, rax
    jz      .room_ok
    lea     rcx, [rax + r15 + 32]
    cmp     rcx, [opt_max_seq]
    jb      .room_ok
    mov     qword [g_chat_pos], 0
    mov     rax, [rbp + ENG_OPS_FN_RESET_SLOT]
    test    rax, rax
    jz      .rst_kv
    xor     edi, edi
    call    rax
    jmp     .rst_msg
.rst_kv:
    mov     rax, [rbp + EMO_FN_RESET_KV]
    test    rax, rax
    jz      .rst_msg
    call    rax
.rst_msg:
    mov     edi, 2
    lea     rsi, [str_ctx_full]
    call    write_cstr
.room_ok:
    ; Sampling copy flag
    xor     ebx, ebx
    test    dword [rbp + EMO_FLAGS], EMOF_HAS_SAMPLING
    jz      .do_pf
    vxorps  xmm0, xmm0, xmm0
    vucomiss xmm0, [opt_temp]
    jae     .do_pf
    mov     ebx, 1

.do_pf:
    mov     r13, [g_chat_pos]
    lea     rdi, [g_prompt_toks]
    mov     rsi, r13
    mov     rdx, r15
    mov     ecx, ebx
    call    cli_prefill_tokens
    cmp     eax, 0xFFFFFFFF
    je      .err
    add     r13, r15

    mov     edi, eax
    mov     esi, ebx
    call    cli_select_token
    mov     r12d, eax                   ; next_tok
    xor     r14d, r14d                  ; gen_count = 0

.gen_lp:
    cmp     r14, [opt_n]
    jae     .gen_done
    cmp     r13, [opt_max_seq]
    jae     .gen_done
    cmp     r12d, dword [model_eos_id]
    je      .gen_done
    cmp     r12d, dword [model_eos_id2]
    je      .gen_done

    mov     edi, r12d
    call    tok_write_stdout
    inc     r14

    cmp     r14, [opt_n]
    jae     .gen_done
    cmp     r13, [opt_max_seq]
    jae     .gen_done

    mov     edi, r12d
    mov     rsi, r13
    mov     edx, ebx
    call    cli_step_one_decode
    cmp     eax, 0xFFFFFFFF
    je      .err

    mov     edi, eax
    mov     esi, ebx
    call    cli_select_token
    mov     r12d, eax
    inc     r13
    jmp     .gen_lp

.gen_done:
    mov     edi, 1
    lea     rsi, [str_nl]
    call    write_cstr

    ; Close assistant turn in KV cache with EOS1 when not --raw
    cmp     dword [opt_raw], 0
    jne     .save_pos
    cmp     r13, [opt_max_seq]
    jae     .save_pos
    mov     eax, [model_eos_id]
    test    eax, eax
    jz      .save_pos
    cmp     eax, 0xFFFFFFFF
    je      .save_pos
    test    dword [rbp + EMO_FLAGS], EMOF_SINGLE_FWD
    jz      .close_turn_batch
    mov     rcx, [rbp + EMO_FN_FORWARD_SINGLE]
    test    rcx, rcx
    jz      .close_turn_batch
    mov     edi, eax
    mov     rsi, r13
    xor     edx, edx
    xor     ecx, ecx
    call    qword [rbp + EMO_FN_FORWARD_SINGLE]
    cmp     eax, 0xFFFFFFFF
    je      .err
    inc     r13
    jmp     .save_pos

.close_turn_batch:
    ; Non-SINGLE_FWD models (e.g. Nanbeige4.3): inject model_eos_id into KV cache
    mov     [batch_toks], eax
    mov     rax, [rbp + ENG_OPS_FN_STEP_BATCH]
    test    rax, rax
    jz      .close_turn_prefill
    mov     dword [batch_seqs], 0
    mov     [batch_poss], r13d
    lea     rdi, [batch_toks]
    lea     rsi, [batch_seqs]
    lea     rdx, [batch_poss]
    mov     ecx, 1                      ; B = 1
    xor     r8d, r8d                    ; need_logits = 0
    xor     r9d, r9d                    ; out_toks = NULL
    call    rax
    test    rax, rax
    jnz     .err
    inc     r13
    jmp     .save_pos

.close_turn_prefill:
    mov     rax, [rbp + EMO_FN_PREFILL_CHUNK]
    test    rax, rax
    jz      .save_pos
    xor     edi, edi                    ; seq_id = 0
    lea     rsi, [batch_toks]
    mov     edx, r13d                   ; start_pos
    mov     ecx, 1                      ; count = 1
    xor     r8d, r8d                    ; need_last_logits = 0
    xor     r9d, r9d                    ; out_tok = NULL
    call    rax
    test    rax, rax
    jnz     .err
    inc     r13

.save_pos:
    mov     [g_chat_pos], r13
.ok:
    xor     eax, eax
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
; Internal: void write_tok_csv_stderr(const uint32 *toks [rdi], uint64 count [rsi])
; ============================================================================
write_tok_csv_stderr:
    push    rbx
    push    r12
    push    r13                         ; 3 pushes(24) + ret(8) = 32 -> 16B aligned
    mov     r12, rdi
    mov     r13, rsi
    xor     ebx, ebx
.lp:
    cmp     rbx, r13
    jae     .done
    test    rbx, rbx
    jz      .num
    mov     edi, 2
    lea     rsi, [str_comma]
    mov     edx, 1
    call    sys_write_all
.num:
    mov     edi, 2
    mov     esi, [r12 + rbx * 4]
    call    write_u64
    inc     rbx
    jmp     .lp
.done:
    mov     edi, 2
    lea     rsi, [str_nl]
    mov     edx, 1
    call    sys_write_all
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
    lea     rdi, [str_m_prefill]
    mov     rsi, r12
    mov     rdx, [t_prefill_ns]
    lea     rcx, [str_m_toks_in]
    lea     r8,  [str_m_ms_eq]
    lea     r9,  [str_m_toks_s]
    call    sys_print_rate_line

    ; --- DECODE line ---
    mov     edi, 2
    mov     rsi, [rbp + EMO_NAME_TAG]
    call    write_cstr
    lea     rdi, [str_m_decode]
    mov     rsi, r13
    mov     rdx, [t_decode_ns]
    lea     rcx, [str_m_toks_in]
    lea     r8,  [str_m_ms_eq]
    lea     r9,  [str_m_toks_s]
    cmp     r14, 1
    jbe     .dc_call
    lea     r9,  [str_m_agg]
.dc_call:
    call    sys_print_rate_line

    cmp     r14, 1
    jbe     .strata_line
    vcvtsi2sd xmm1, xmm1, r14
    vdivsd  xmm0, xmm0, xmm1
    mov     edi, 2
    call    write_f64_2dp
    mov     edi, 2
    lea     rsi, [str_m_per]
    call    write_cstr

.strata_line:
    cmp     qword [rbp + EMO_FN_GET_STATS], 0
    je      .prof_check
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
    call    write_f64_2dp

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

.prof_check:
    cmp     qword [rbp + EMO_FN_PROF_GET], 0
    je      .skip_prof_print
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
    call    write_f64_2dp
    mov     edi, 2
    lea     rsi, [str_m_p_cpu]
    call    write_cstr
    vcvtsi2sd xmm0, xmm0, qword [prof_stats + 8]
    vdivsd  xmm0, xmm0, qword [f64_tmp]
    mov     edi, 2
    call    write_f64_2dp
    mov     edi, 2
    lea     rsi, [str_m_p_gpu]
    call    write_cstr
    vcvtsi2sd xmm0, xmm0, qword [prof_stats + 16]
    vdivsd  xmm0, xmm0, qword [f64_tmp]
    mov     edi, 2
    call    write_f64_2dp
    mov     edi, 2
    lea     rsi, [str_m_p_dma]
    call    write_cstr
    vcvtsi2sd xmm0, xmm0, qword [prof_stats + 24]
    vdivsd  xmm0, xmm0, qword [f64_tmp]
    mov     edi, 2
    call    write_f64_2dp
    mov     edi, 2
    lea     rsi, [str_m_p_lm]
    call    write_cstr
    vcvtsi2sd xmm0, xmm0, qword [prof_stats + 32]
    vdivsd  xmm0, xmm0, qword [f64_tmp]
    mov     edi, 2
    call    write_f64_2dp
    mov     edi, 2
    lea     rsi, [str_m_p_oth]
    call    write_cstr
    vcvtsi2sd xmm0, xmm0, qword [prof_stats + 40]
    vdivsd  xmm0, xmm0, qword [f64_tmp]
    mov     edi, 2
    call    write_f64_2dp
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

section .rodata
align 8
c_100:                  dq 100.0
c_1e6:                  dq 1000000.0

str_default_prompt:     db "The capital of France is", 0

str_opt_h:              db "-h", 0
str_opt_help:           db "--help", 0
str_opt_m:              db "-m", 0
str_opt_model:          db "--model", 0
str_opt_p:              db "-p", 0
str_opt_n:              db "-n", 0
str_opt_max_tokens:     db "--max-tokens", 0
str_opt_max_seq:        db "--max-seq", 0
str_opt_ctx:            db "--ctx", 0
str_opt_c:              db "-c", 0
str_opt_conc:           db "--conc", 0
str_opt_kv_type:        db "--kv-type", 0
str_opt_kv:             db "--kv", 0
str_opt_router_mode:    db "--router-mode", 0
str_router_fast:        db "fast", 0
str_opt_kv_q2:          db "--kv-q2", 0
str_opt_bench:          db "--bench", 0
str_opt_prompt:         db "--prompt", 0
str_opt_prompt_len:     db "--prompt-len", 0
str_opt_gen:            db "--gen", 0
str_opt_sat_pos:        db "--sat-pos", 0
str_opt_dump_logits:    db "--dump-logits", 0
str_opt_serve:          db "--serve", 0
str_opt_serve_stdio:    db "--serve-stdio", 0
str_opt_port:           db "--port", 0
str_opt_raw:            db "--raw", 0
str_opt_think:          db "--think", 0
str_opt_spec:           db "--spec", 0
str_opt_chat:           db "--chat", 0
str_opt_temp:           db "--temp", 0
str_opt_topp:           db "--topp", 0
str_opt_seed:           db "--seed", 0
str_opt_tokens:         db "--tokens", 0
str_opt_print_tokens:   db "--print-tokens", 0
str_opt_prefill_bench:  db "--prefill-bench", 0
str_opt_start_pos:      db "--start-pos", 0
str_opt_t:              db "-t", 0

str_cmd_quit:           db "/quit", 0
str_cmd_exit_slash:     db "/exit", 0
str_cmd_exit:           db "exit", 0
str_cmd_clear:          db "/clear", 0
str_cmd_new:            db "/new", 0
str_cmd_reset:          db "/reset", 0
str_cmd_think:          db "/think", 0
str_cmd_nothink:        db "/nothink", 0

str_kv_q4:              db "q4", 0
str_kv_q2:              db "q2", 0
str_kv_q2_0:            db "q2_0", 0

str_max_seq_lbl:        db " max_seq=", 0
str_conc_lbl:           db " | conc=", 0
str_kv_lbl:             db " | kv=", 0
str_init_lbl:           db " | init=", 0
str_ms_nl:              db " ms", 10, 0
str_nl:                 db 10, 0
str_comma:              db ","

str_ptoks:              db "PROMPT_TOKENS:", 0
str_gtoks:              db "GEN_TOKENS:", 0

str_chat_help:          db "[chat] Interactive mode (/clear, /think, /nothink, /quit)", 10, 0
str_chat_prompt:        db 10, "> ", 0
str_chat_cleared:       db "[chat] history cleared", 10, 0
str_ctx_full:           db "[chat] context full, resetting KV-cache", 10, 0
str_think_on:           db "[mode] think=1", 10, 0
str_think_off:          db "[mode] think=0", 10, 0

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

str_usage:
    db "Usage: llm-asm -m <model.{g4bin,mc5bin,ik2bin,lfm3bin,asmbin}> [options]", 10
    db "  -m, --model <path>      Model file path (auto-detected by magic)", 10
    db "  -p <prompt>             Input prompt text", 10
    db "  -n, --gen, --max-tokens Max generated tokens", 10
    db "  -c, --ctx, --max-seq    Context / KV cache length", 10
    db "  --conc <N>              Concurrent slots (1..32)", 10
    db "  --serve [PORT]          Start OpenAI-compatible HTTP/SSE server", 10
    db "  --port <PORT>           HTTP server port (default 18089)", 10
    db "  --chat                  Interactive multi-turn chat REPL", 10
    db "  --raw / --think         Raw prompt / enable thinking mode", 10
    db "  --temp <f> --topp <f>   Sampling temperature & top-p (--seed <u>)", 10
    db "  --tokens <csv>          Explicit comma-separated token IDs", 10
    db "  --dump-logits <path>    Dump float32 prefill logits to file", 10
    db "  --print-tokens          Print PROMPT_TOKENS / GEN_TOKENS to stderr", 10
    db "  --bench / --spec        Benchmark mode / lossless speculative decode", 10
    db "  --prefill-bench <N>     Synthetic prefill benchmark (--start-pos <S>)", 10
    db "  --serve-stdio           Binary framed stdio daemon mode", 10, 0

str_err_open:           db " ERROR: failed to open model file", 10, 0
str_err_stat:           db " ERROR: fstat failed on model file", 10, 0
str_err_mmap:           db " ERROR: mmap failed", 10, 0
str_err_hdr:            db " ERROR: invalid model v1 header", 10, 0
str_err_vk:             db " ERROR: vk_init failed", 10, 0
str_err_step:           db " ERROR: vk_forward_batch failed", 10, 0
str_err_tokens:         db " ERROR: invalid or out-of-range token ID in --tokens", 10, 0
str_err_start_pos:      db " ERROR: --start-pos exceeds context window", 10, 0
str_err_dump:           db " WARN: failed to write --dump-logits file", 10, 0

section .bss
alignb 16
g_ops:                  resq 1
g_meta:                 resb EMM_STRUCT_SIZE
g_serve_ops:            resb SERVE_OPS_SIZE
stat_buf:               resb STAT_SIZE

opt_model:              resq 1
opt_prompt:             resq 1
opt_has_prompt:         resq 1
opt_n:                  resq 1
opt_n_set:              resq 1
opt_max_seq:            resq 1
opt_max_seq_set:        resq 1
opt_conc:               resq 1
opt_conc_set:           resq 1
opt_kv_mode:            resq 1
opt_bench:              resq 1
opt_bench_prompt:       resq 1
opt_bench_gen:          resq 1
opt_sat_pos:            resq 1
opt_dump_logits:        resq 1
opt_serve:              resq 1
opt_serve_stdio:        resq 1
opt_port:               resq 1
opt_rng:                resq 1
opt_tokens_csv:         resq 1
opt_prefill_bench:      resq 1
opt_start_pos:          resq 1
g_chat_pos:             resq 1

opt_raw:                resd 1
opt_think:              resd 1
opt_spec:               resd 1
opt_chat:               resd 1
opt_print_toks:         resd 1
opt_temp:               resd 1
opt_router_mode:        resd 1
opt_topp:               resd 1
alignb 8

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
batch_seqs:             resd ENG_CLI_MAX_BATCH
batch_poss:             resd ENG_CLI_MAX_BATCH
batch_out:              resd ENG_CLI_MAX_BATCH
g_prompt_toks:          resd ENG_CLI_MAX_SEQ_CAP
g_gen_toks:             resd ENG_CLI_MAX_GEN_LOG
g_line_buf:             resb 65536

section .note.GNU-stack noalloc noexec nowrite progbits
