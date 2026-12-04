; ============================================================================
; main.asm — Pure x86-64 NASM CLI, 32K Prefill Chunking & Lossless Speculative
;            Decoding (--spec) for Gemma 4 E4B
; Zero C, zero libc — _start entry point
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "g4_constants.inc"

extern g_ctx
extern g_g4
extern g4_model_init
extern g4_model_free
extern g4_vk_init
extern g4_vk_free
extern g4_vk_step_batch

extern tok_encode_bpe
extern tok_write_stdout
extern sys_clock_ns
extern sys_exit_group
extern str_len
extern str_eq
extern parse_u64
extern write_cstr
extern write_u64
extern write_f64_2dp

global _start

section .text

_start:
    mov     r12, [rsp]                  ; argc
    lea     r13, [rsp + 8]              ; argv
    and     rsp, -16

    ; Defaults
    lea     rax, [str_default_model]
    mov     [opt_model], rax
    mov     qword [opt_ctx], 32768
    mov     qword [opt_conc], 1
    mov     qword [opt_prompt_len], 64
    mov     qword [opt_gen], 32
    mov     qword [opt_prompt], 0
    mov     qword [opt_bench], 0
    mov     qword [opt_spec], 0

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
    lea     rsi, [str_opt_ctx]
    call    str_eq
    test    rax, rax
    jnz     .parse_ctx

    mov     rdi, r14
    lea     rsi, [str_opt_conc]
    call    str_eq
    test    rax, rax
    jnz     .parse_conc

    mov     rdi, r14
    lea     rsi, [str_opt_plen]
    call    str_eq
    test    rax, rax
    jnz     .parse_plen

    mov     rdi, r14
    lea     rsi, [str_opt_gen]
    call    str_eq
    test    rax, rax
    jnz     .parse_gen

    mov     rdi, r14
    lea     rsi, [str_opt_p]
    call    str_eq
    test    rax, rax
    jnz     .parse_p

    mov     rdi, r14
    lea     rsi, [str_opt_bench]
    call    str_eq
    test    rax, rax
    jnz     .parse_bench

    mov     rdi, r14
    lea     rsi, [str_opt_spec]
    call    str_eq
    test    rax, rax
    jnz     .parse_spec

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

.parse_ctx:
    inc     rbx
    cmp     rbx, r12
    jge     .args_done
    mov     rdi, [r13 + rbx * 8]
    call    parse_u64
    mov     [opt_ctx], rax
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

.parse_plen:
    inc     rbx
    cmp     rbx, r12
    jge     .args_done
    mov     rdi, [r13 + rbx * 8]
    call    parse_u64
    mov     [opt_prompt_len], rax
    inc     rbx
    jmp     .arg_loop

.parse_gen:
    inc     rbx
    cmp     rbx, r12
    jge     .args_done
    mov     rdi, [r13 + rbx * 8]
    call    parse_u64
    mov     [opt_gen], rax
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

.parse_bench:
    mov     qword [opt_bench], 1
    inc     rbx
    jmp     .arg_loop

.parse_spec:
    mov     qword [opt_spec], 1
    inc     rbx
    jmp     .arg_loop

.args_done:
    ; Clamp conc to 1..8
    mov     rax, [opt_conc]
    cmp     rax, 1
    jae     .c_min_ok
    mov     rax, 1
.c_min_ok:
    cmp     rax, G4_MAX_BATCH
    jbe     .c_max_ok
    mov     rax, G4_MAX_BATCH
.c_max_ok:
    mov     [opt_conc], rax

    ; 1. Init model
    mov     rdi, [opt_model]
    mov     rsi, [opt_ctx]
    mov     rdx, [opt_conc]
    call    g4_model_init
    test    rax, rax
    js      .err_model

    ; 2. Init Vulkan + upload GPU weights
    call    sys_clock_ns
    mov     r12, rax
    call    g4_vk_init
    test    rax, rax
    js      .err_vk
    call    sys_clock_ns
    sub     rax, r12
    mov     [t_init_ns], rax

    ; Print header banner
    mov     edi, 2                      ; stderr
    lea     rsi, [str_banner]
    call    write_cstr
    lea     rbx, [g_g4]
    mov     rax, [rbx + G4S_VRAM_TOTAL_BYTES]
    shr     rax, 20                     ; MiB
    mov     edi, 2
    mov     rsi, rax
    call    write_u64
    mov     edi, 2
    lea     rsi, [str_mib_ctx]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [rbx + G4S_TOTAL_CTX]
    call    write_u64
    mov     edi, 2
    lea     rsi, [str_conc_lbl]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [opt_conc]
    call    write_u64
    mov     edi, 2
    lea     rsi, [str_cap_lbl]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [rbx + G4S_CAP_FULL]
    call    write_u64
    mov     edi, 2
    lea     rsi, [str_nl]
    call    write_cstr

    ; Zero speculative counters
    mov     qword [spec_gpu_steps], 0
    mov     qword [spec_draft_steps], 0
    mov     qword [spec_accepted_toks], 0

    ; Dispatch mode: bench vs prompt generation
    cmp     qword [opt_bench], 0
    jne     .run_bench

    ; ========================================================================
    ; Interactive / Text Generation Mode (-p "...")
    ; Supports up to 32K prompt tokens with full-32K B=8 prefill chunking
    ; and optional 100% lossless --spec n-gram speculative decoding.
    ; ========================================================================
    mov     r14, [opt_prompt]
    test    r14, r14
    jnz     .have_prompt
    lea     r14, [str_default_prompt]
.have_prompt:
    ; Encode directly into g_spec_hist[0..32767] (Token 0 = BOS (2))
    mov     dword [g_spec_hist], 2
    mov     rdi, r14
    call    str_len
    mov     rsi, rax                    ; text_len
    mov     rdi, r14                    ; text
    lea     rdx, [g_spec_hist + 4]      ; out_toks
    mov     rcx, 32767                  ; max_toks
    call    tok_encode_bpe
    inc     rax                         ; +1 for BOS
    mov     r15, rax                    ; n_prompt_toks
    ; Clamp prompt length to cap_full so pos < cap_full
    lea     rbx, [g_g4]
    mov     rax, [rbx + G4S_CAP_FULL]
    cmp     r15, rax
    jbe     .p_cap_ok
    mov     r15, rax
.p_cap_ok:
    mov     [n_prompt_saved], r15

    ; Prefill prompt tokens: B=8 chunking across full 32K while pos + 8 < n_prompt_toks
    call    sys_clock_ns
    mov     [t_prefill_start], rax

    xor     ebp, ebp                    ; pos = 0
.p_chunk8:
    lea     rax, [rbp + 8]
    cmp     rax, r15
    jae     .p_loop                     ; leave final 1..8 tokens for B=1 (final computes logits)
    xor     ecx, ecx
.p_chunk8_fill:
    lea     edx, [ebp + ecx]
    mov     eax, [g_spec_hist + rdx * 4]
    mov     [batch_toks + rcx * 4], eax
    mov     dword [batch_seqs + rcx * 4], 0
    mov     [batch_poss + rcx * 4], edx
    inc     ecx
    cmp     ecx, 8
    jb      .p_chunk8_fill

    lea     rdi, [batch_toks]
    lea     rsi, [batch_seqs]
    lea     rdx, [batch_poss]
    mov     ecx, 8
    xor     r8d, r8d                    ; compute_logits = 0
    lea     r9, [batch_out]
    call    g4_vk_step_batch
    test    rax, rax
    js      .err_step

    add     ebp, 8
    jmp     .p_chunk8

.p_loop:
    mov     eax, [g_spec_hist + rbp * 4]
    mov     [batch_toks], eax
    mov     dword [batch_seqs], 0
    mov     [batch_poss], ebp

    lea     rax, [rbp + 1]
    xor     r8d, r8d                    ; compute_logits = 0
    cmp     rax, r15
    jne     .p_step
    mov     r8d, 1                      ; last prompt token -> compute logits!
.p_step:
    lea     rdi, [batch_toks]
    lea     rsi, [batch_seqs]
    lea     rdx, [batch_poss]
    mov     ecx, 1
    lea     r9, [batch_out]
    call    g4_vk_step_batch
    test    rax, rax
    js      .err_step

    inc     rbp
    cmp     rbp, r15
    jb      .p_loop

    call    sys_clock_ns
    sub     rax, [t_prefill_start]
    mov     [t_prefill_ns], rax

    ; Decode loop (standard B=1 or lossless --spec)
    call    sys_clock_ns
    mov     [t_decode_start], rax

    mov     r12d, [batch_out]           ; first generated token (cur_tok)
    xor     r13d, r13d                  ; gen_count = 0
    cmp     qword [opt_spec], 0
    jne     .gen_spec_loop

.gen_loop:
    cmp     r13, [opt_gen]
    jae     .gen_done
    ; Validate pos < cap_full before stepping
    lea     rbx, [g_g4]
    cmp     rbp, [rbx + G4S_CAP_FULL]
    jae     .gen_done

    ; Check EOS (1 or 106)
    cmp     r12d, 1
    je      .gen_done
    cmp     r12d, 106
    je      .gen_done

    ; Print token to stdout
    mov     edi, r12d
    call    tok_write_stdout

    ; Next decode step
    mov     [batch_toks], r12d
    mov     dword [batch_seqs], 0
    mov     [batch_poss], ebp
    lea     rdi, [batch_toks]
    lea     rsi, [batch_seqs]
    lea     rdx, [batch_poss]
    mov     ecx, 1
    mov     r8d, 1
    lea     r9, [batch_out]
    call    g4_vk_step_batch
    test    rax, rax
    js      .err_step

    mov     r12d, [batch_out]
    inc     ebp
    inc     r13
    jmp     .gen_loop

; --- Lossless Speculative Decode Loop (-p --spec) ---
.gen_spec_loop:
    cmp     r13, [opt_gen]
    jae     .gen_done
    lea     rbx, [g_g4]
    cmp     rbp, [rbx + G4S_CAP_FULL]
    jae     .gen_done

    ; Check EOS (1 or 106)
    cmp     r12d, 1
    je      .gen_done
    cmp     r12d, 106
    je      .gen_done

    ; Print cur_tok & record in g_spec_hist[pos] (r13 counts ONLY tokens produced by decode GPU steps)
    mov     edi, r12d
    call    tok_write_stdout
    cmp     rbp, 32768
    jae     .gs_no_hist0
    mov     [g_spec_hist + rbp * 4], r12d
.gs_no_hist0:

    ; Try n-gram draft lookup: rem = opt_gen - r13
    mov     [batch_toks], r12d
    mov     rdi, rbp                    ; pos
    mov     rsi, [opt_gen]
    sub     rsi, r13                    ; rem
    lea     rbx, [g_g4]
    mov     rdx, [rbx + G4S_CAP_FULL]   ; cap_full
    lea     rcx, [batch_toks]           ; fills batch_toks[1..K]
    call    spec_find_ngram
    mov     r14, rax                    ; K (0, 3, or 7)
    test    r14, r14
    jz      .gs_fallback_b1

    ; Speculative batch B = K + 1 (4 or 8)
    lea     ecx, [r14d + 1]
    xor     eax, eax
.gs_fill_meta:
    mov     dword [batch_seqs + rax * 4], 0
    lea     edx, [ebp + eax]
    mov     [batch_poss + rax * 4], edx
    inc     eax
    cmp     eax, ecx
    jb      .gs_fill_meta

    lea     rdi, [batch_toks]
    lea     rsi, [batch_seqs]
    lea     rdx, [batch_poss]
    ; ecx = K + 1
    mov     r8d, 1
    lea     r9, [batch_out]
    call    g4_vk_step_batch
    test    rax, rax
    js      .err_step

    inc     qword [spec_gpu_steps]
    inc     qword [spec_draft_steps]

    ; Greedy lossless verification loop: i = 0 .. K-1
    xor     r15d, r15d
.gs_verify:
    cmp     r15, r14
    jae     .gs_all_matched
    inc     rbp                         ; advance pos to draft[i+1] slot
    inc     r13                         ; GPU verified/produced batch_out[i]
    mov     eax, [batch_out + r15 * 4]  ; true greedy next token
    cmp     eax, [batch_toks + r15 * 4 + 4] ; matches draft[i+1]?
    jne     .gs_mismatch

    ; Match! draft[i+1] is already KV-cached at rbp
    inc     qword [spec_accepted_toks]
    cmp     eax, 1
    je      .gen_done
    cmp     eax, 106
    je      .gen_done
    cmp     r13, [opt_gen]
    jae     .gen_done
    mov     r12d, eax                   ; preserve across tok_write_stdout
    mov     edi, eax
    call    tok_write_stdout
    cmp     rbp, 32768
    jae     .gs_no_hist_i
    mov     [g_spec_hist + rbp * 4], r12d
.gs_no_hist_i:
    inc     r15
    jmp     .gs_verify

.gs_mismatch:
    ; Rejected drafts at >= rbp will be overwritten by next step at rbp
    mov     r12d, eax
    jmp     .gen_spec_loop

.gs_all_matched:
    ; All K drafts matched -> accept bonus token batch_out[K] as next cur_tok at rbp+1
    inc     rbp
    inc     r13
    mov     r12d, [batch_out + r14 * 4]
    jmp     .gen_spec_loop

.gs_fallback_b1:
    mov     dword [batch_seqs], 0
    mov     [batch_poss], ebp
    lea     rdi, [batch_toks]
    lea     rsi, [batch_seqs]
    lea     rdx, [batch_poss]
    mov     ecx, 1
    mov     r8d, 1
    lea     r9, [batch_out]
    call    g4_vk_step_batch
    test    rax, rax
    js      .err_step

    inc     qword [spec_gpu_steps]
    mov     r12d, [batch_out]
    inc     rbp
    inc     r13
    jmp     .gen_spec_loop

.gen_done:
    call    sys_clock_ns
    sub     rax, [t_decode_start]
    mov     [t_decode_ns], rax

    mov     edi, 1
    lea     rsi, [str_nl]
    call    write_cstr

    ; Print stats to stderr
    mov     rdi, [n_prompt_saved]       ; prefill toks
    mov     rsi, r13                    ; decode toks
    mov     rdx, 1                      ; conc
    call    print_metrics
    jmp     .cleanup

    ; ========================================================================
    ; Concurrent Saturation Benchmark Mode (--bench --ctx 32768 --conc B)
    ; ========================================================================
.run_bench:
    mov     r14, [opt_conc]             ; B
    mov     r15, [opt_prompt_len]       ; P per stream
    ; Clamp P + gen <= cap_full (guard against unsigned underflow)
    lea     rbx, [g_g4]
    mov     rax, [rbx + G4S_CAP_FULL]
    cmp     rax, [opt_gen]
    jbe     .plen_underflow
    sub     rax, [opt_gen]
    cmp     r15, rax
    jbe     .plen_ok
    mov     r15, rax
    jmp     .plen_ok
.plen_underflow:
    mov     r15, 1
    jmp     .plen_min
.plen_ok:
    cmp     r15, 1
    jae     .plen_min
    mov     r15, 1
.plen_min:
    mov     [n_prompt_saved], r15

    ; Initialize seq_ids = [0, 1, ..., B-1]
    xor     ecx, ecx
.init_seqs:
    mov     [batch_seqs + rcx * 4], ecx
    inc     ecx
    cmp     rcx, r14
    jb      .init_seqs

    ; --- Prefill phase: P steps of batch B ---
    call    sys_clock_ns
    mov     [t_prefill_start], rax

    xor     ebp, ebp                    ; pos = 0..P-1
    ; Fast-path: for conc==1, chunk prefill by 8 positions across FULL 32K (SWA_CAP=520 is 100% causally exact!)
    cmp     r14, 1
    jne     .bp_loop
.bp_c1_chunk:
    lea     rax, [rbp + 8]
    cmp     rax, r15
    jae     .bp_loop                    ; leave final 1..8 toks for single-step (final token computes logits)
    xor     ecx, ecx
.bp_c1_fill:
    lea     edx, [ebp + ecx]
    mov     eax, edx
    imul    eax, 31
    and     eax, 0x3FFF
    add     eax, 100
    test    edx, edx
    jnz     .bp_c1_tok_ok
    mov     eax, 2
.bp_c1_tok_ok:
    mov     [batch_toks + rcx * 4], eax
    mov     dword [batch_seqs + rcx * 4], 0
    mov     [batch_poss + rcx * 4], edx
    cmp     edx, 32768
    jae     .bp_c1_nohist
    mov     [g_spec_hist + rdx * 4], eax
.bp_c1_nohist:
    inc     ecx
    cmp     ecx, 8
    jb      .bp_c1_fill

    lea     rdi, [batch_toks]
    lea     rsi, [batch_seqs]
    lea     rdx, [batch_poss]
    mov     ecx, 8
    xor     r8d, r8d                    ; compute_logits = 0
    lea     r9, [batch_out]
    call    g4_vk_step_batch
    test    rax, rax
    js      .err_step

    add     ebp, 8
    jmp     .bp_c1_chunk

.bp_loop:
    cmp     rbp, r15
    jae     .bp_done
    xor     ecx, ecx
.bp_fill:
    ; Distinct deterministic tokens per stream & pos (valid vocab IDs 100..50000)
    mov     eax, ebp
    imul    eax, 31
    add     eax, ecx
    and     eax, 0x3FFF
    add     eax, 100
    test    ebp, ebp
    jnz     .bp_tok_ok
    mov     eax, 2                      ; BOS at pos 0
.bp_tok_ok:
    mov     [batch_toks + rcx * 4], eax
    mov     [batch_poss + rcx * 4], ebp
    inc     ecx
    cmp     rcx, r14
    jb      .bp_fill

    ; Save stream 0 token in g_spec_hist[pos] for c=1 --spec
    cmp     r14, 1
    jne     .bp_nohist
    cmp     rbp, 32768
    jae     .bp_nohist
    mov     eax, [batch_toks]
    mov     [g_spec_hist + rbp * 4], eax
.bp_nohist:

    lea     rax, [rbp + 1]
    xor     r8d, r8d                    ; compute_logits = 0 during prefill
    cmp     rax, r15
    jne     .bp_step
    mov     r8d, 1                      ; compute logits on final prefill step
.bp_step:
    lea     rdi, [batch_toks]
    lea     rsi, [batch_seqs]
    lea     rdx, [batch_poss]
    mov     ecx, r14d
    lea     r9, [batch_out]
    call    g4_vk_step_batch
    test    rax, rax
    js      .err_step

    inc     ebp
    cmp     rbp, r15
    jb      .bp_loop
.bp_done:

    call    sys_clock_ns
    sub     rax, [t_prefill_start]
    mov     [t_prefill_ns], rax

    ; --- Decode phase: opt_gen steps of batch B (or lossless --spec for conc==1) ---
    call    sys_clock_ns
    mov     [t_decode_start], rax

    xor     r13, r13                    ; gen_count = 0..G-1
    cmp     r14, 1
    jne     .bd_loop
    cmp     qword [opt_spec], 0
    jne     .bd_spec_start

.bd_loop:
    cmp     r13, [opt_gen]
    jae     .bd_done
    lea     rbx, [g_g4]
    cmp     rbp, [rbx + G4S_CAP_FULL]
    jae     .bd_done

    xor     ecx, ecx
.bd_fill:
    mov     eax, [batch_out + rcx * 4]
    mov     [batch_toks + rcx * 4], eax
    mov     [batch_poss + rcx * 4], ebp
    inc     ecx
    cmp     rcx, r14
    jb      .bd_fill

    lea     rdi, [batch_toks]
    lea     rsi, [batch_seqs]
    lea     rdx, [batch_poss]
    mov     ecx, r14d
    mov     r8d, 1                      ; compute logits + argmax
    lea     r9, [batch_out]
    call    g4_vk_step_batch
    test    rax, rax
    js      .err_step

    inc     ebp
    inc     r13
    jmp     .bd_loop

; --- Benchmark Speculative Decode Loop (--bench --conc 1 --spec) ---
.bd_spec_start:
    mov     r12d, [batch_out]           ; first generated token (cur_tok)
.bd_spec_loop:
    cmp     r13, [opt_gen]
    jae     .bd_done
    lea     rbx, [g_g4]
    cmp     rbp, [rbx + G4S_CAP_FULL]
    jae     .bd_done

    cmp     rbp, 32768
    jae     .bs_no_hist0
    mov     [g_spec_hist + rbp * 4], r12d
.bs_no_hist0:

    mov     [batch_toks], r12d
    mov     rdi, rbp
    mov     rsi, [opt_gen]
    sub     rsi, r13                    ; rem
    lea     rbx, [g_g4]
    mov     rdx, [rbx + G4S_CAP_FULL]
    lea     rcx, [batch_toks]
    call    spec_find_ngram
    mov     r15, rax                    ; K (0, 3, or 7)
    test    r15, r15
    jz      .bs_fallback_b1

    lea     ecx, [r15d + 1]
    xor     eax, eax
.bs_fill_meta:
    mov     dword [batch_seqs + rax * 4], 0
    lea     edx, [ebp + eax]
    mov     [batch_poss + rax * 4], edx
    inc     eax
    cmp     eax, ecx
    jb      .bs_fill_meta

    lea     rdi, [batch_toks]
    lea     rsi, [batch_seqs]
    lea     rdx, [batch_poss]
    mov     r8d, 1
    lea     r9, [batch_out]
    call    g4_vk_step_batch
    test    rax, rax
    js      .err_step

    inc     qword [spec_gpu_steps]
    inc     qword [spec_draft_steps]

    xor     ecx, ecx                    ; i = 0 .. K-1
.bs_verify:
    cmp     rcx, r15
    jae     .bs_all_matched
    inc     rbp
    inc     r13
    mov     eax, [batch_out + rcx * 4]
    cmp     eax, [batch_toks + rcx * 4 + 4]
    jne     .bs_mismatch

    inc     qword [spec_accepted_toks]
    cmp     rbp, 32768
    jae     .bs_no_hist_i
    mov     [g_spec_hist + rbp * 4], eax
.bs_no_hist_i:
    cmp     r13, [opt_gen]
    jae     .bd_done
    inc     rcx
    jmp     .bs_verify

.bs_mismatch:
    mov     r12d, eax
    jmp     .bd_spec_loop

.bs_all_matched:
    inc     rbp
    inc     r13
    mov     r12d, [batch_out + r15 * 4]
    jmp     .bd_spec_loop

.bs_fallback_b1:
    mov     dword [batch_seqs], 0
    mov     [batch_poss], ebp
    lea     rdi, [batch_toks]
    lea     rsi, [batch_seqs]
    lea     rdx, [batch_poss]
    mov     ecx, 1
    mov     r8d, 1
    lea     r9, [batch_out]
    call    g4_vk_step_batch
    test    rax, rax
    js      .err_step

    inc     qword [spec_gpu_steps]
    mov     r12d, [batch_out]
    inc     rbp
    inc     r13
    jmp     .bd_spec_loop

.bd_done:
    call    sys_clock_ns
    sub     rax, [t_decode_start]
    mov     [t_decode_ns], rax

    ; Print metrics: prefill_toks = P * B, decode_toks = G * B
    mov     rdi, [n_prompt_saved]
    imul    rdi, r14
    mov     rsi, r13
    imul    rsi, r14
    mov     rdx, r14
    call    print_metrics

.cleanup:
    call    g4_vk_free
    call    g4_model_free
    xor     edi, edi
    call    sys_exit_group

.err_model:
    mov     edi, 2
    lea     rsi, [str_err_model]
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group
.err_vk:
    mov     edi, 2
    lea     rsi, [str_err_vk]
    call    write_cstr
    mov     edi, 2
    call    sys_exit_group
.err_step:
    mov     edi, 2
    lea     rsi, [str_err_step]
    call    write_cstr
    mov     edi, 3
    call    sys_exit_group

; ============================================================================
; uint64 spec_find_ngram(uint64 pos [rdi], uint64 rem [rsi],
;                        uint64 cap_full [rdx], uint32 *out_draft [rcx])
; Searches backward in g_spec_hist[max(0,pos-8192)..pos-1] for longest suffix
; match n = 4, 3, 2. Fills out_draft[1..K] and returns K = 7, 3, or 0.
; ============================================================================
spec_find_ngram:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    cmp     rsi, 4
    jb      .no_match
    cmp     rdi, 4
    jb      .no_match
    cmp     rdi, 32768
    jae     .no_match
    lea     rax, [rdi + 3]
    cmp     rax, rdx
    jae     .no_match

    lea     rbx, [g_spec_hist]
    ; min_m = (pos > 8192) ? (pos - 8192) : 0
    xor     r8d, r8d
    cmp     rdi, 8192
    jbe     .min_ok
    lea     r8, [rdi - 8192]
.min_ok:
    mov     r9d, 4                      ; try n = 4, 3, 2
.n_loop:
    lea     r10, [r8 + r9 - 1]          ; min valid m for this n
    lea     r11, [rdi - 1]              ; m = pos - 1 down to r10
.m_loop:
    cmp     r11, r10
    jb      .n_next

    ; Compare g_spec_hist[m - k] == g_spec_hist[pos - k] for k = 0 .. n-1
    xor     r12d, r12d
.cmp_k:
    mov     r13, r11
    sub     r13, r12
    mov     r14, rdi
    sub     r14, r12
    mov     eax, [rbx + r13 * 4]
    cmp     eax, [rbx + r14 * 4]
    jne     .m_prev
    inc     r12
    cmp     r12, r9
    jb      .cmp_k

    ; Suffix matched at m! Check K=7 (B=8): n>=3 && rem>=8 && pos+7<cap_full && m+7<=pos
    cmp     r9d, 3
    jb      .try_k3
    cmp     rsi, 8
    jb      .try_k3
    lea     rax, [rdi + 7]
    cmp     rax, rdx
    jae     .try_k3
    lea     rax, [r11 + 7]
    cmp     rax, rdi
    ja      .try_k3

    ; Copy 7 draft tokens: out_draft[1..7] = g_spec_hist[m+1..m+7]
    mov     r12d, 1
.copy7:
    lea     r13, [r11 + r12]
    mov     eax, [rbx + r13 * 4]
    mov     [rcx + r12 * 4], eax
    inc     r12
    cmp     r12, 8
    jb      .copy7
    mov     eax, 7
    jmp     .ret

.try_k3:
    ; Check K=3 (B=4): m+3 <= pos (rem>=4 and pos+3<cap_full already verified)
    lea     rax, [r11 + 3]
    cmp     rax, rdi
    ja      .m_prev

    ; Copy 3 draft tokens: out_draft[1..3] = g_spec_hist[m+1..m+3]
    mov     eax, [rbx + r11 * 4 + 4]
    mov     [rcx + 4], eax
    mov     eax, [rbx + r11 * 4 + 8]
    mov     [rcx + 8], eax
    mov     eax, [rbx + r11 * 4 + 12]
    mov     [rcx + 12], eax
    mov     eax, 3
    jmp     .ret

.m_prev:
    dec     r11
    jmp     .m_loop

.n_next:
    dec     r9d
    cmp     r9d, 2
    jae     .n_loop

.no_match:
    xor     eax, eax
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; print_metrics(prefill_toks [rdi], decode_toks [rsi], conc [rdx])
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

    ; Prefill line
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

    ; Decode line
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
    vmovsd  [rsp], xmm0                 ; spill agg tok/s across SysV calls
    mov     edi, 2
    call    write_f64_2dp
    mov     edi, 2
    lea     rsi, [str_m_agg]
    call    write_cstr

    ; Per-stream tok/s
    vmovsd  xmm0, [rsp]
    vcvtsi2sd xmm1, xmm1, r14
    vdivsd  xmm0, xmm0, xmm1
    mov     edi, 2
    call    write_f64_2dp
    mov     edi, 2
    lea     rsi, [str_m_per]
    call    write_cstr

    ; Speculative stats line if --spec active and conc == 1
    cmp     qword [opt_spec], 0
    je      .done
    cmp     r14, 1
    jne     .done
    mov     edi, 2
    lea     rsi, [str_m_spec]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [spec_gpu_steps]
    call    write_u64
    mov     edi, 2
    lea     rsi, [str_m_spec_draft]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [spec_draft_steps]
    call    write_u64
    mov     edi, 2
    lea     rsi, [str_m_spec_acc]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [spec_accepted_toks]
    call    write_u64
    mov     edi, 2
    lea     rsi, [str_m_spec_avg]
    call    write_cstr

    mov     rax, [spec_gpu_steps]
    test    rax, rax
    jnz     .spec_div_ok
    mov     rax, 1
.spec_div_ok:
    vcvtsi2sd xmm0, xmm0, r13
    vcvtsi2sd xmm1, xmm1, rax
    vdivsd  xmm0, xmm0, xmm1
    mov     edi, 2
    call    write_f64_2dp
    mov     edi, 2
    lea     rsi, [str_nl]
    call    write_cstr

.done:
    add     rsp, 24
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

section .rodata
align 8
c_1e6:              dq 1000000.0
c_1e9:              dq 1000000000.0

str_default_model:  db "models/gemma4-e4b/gemma4-e4b-q4_0.g4bin", 0
str_default_prompt: db "The capital of France is", 0
str_opt_m:          db "-m", 0
str_opt_ctx:        db "--ctx", 0
str_opt_conc:       db "--conc", 0
str_opt_plen:       db "--prompt-len", 0
str_opt_gen:        db "--gen", 0
str_opt_p:          db "-p", 0
str_opt_bench:      db "--bench", 0
str_opt_spec:       db "--spec", 0

str_banner:         db "[gemma4-vk] VRAM=", 0
str_mib_ctx:        db " MiB | total_ctx=", 0
str_conc_lbl:       db " | conc=", 0
str_cap_lbl:        db " | cap_per_stream=", 0
str_nl:             db 10, 0
str_m_prefill:      db "[gemma4-vk] PREFILL: ", 0
str_m_decode:       db "[gemma4-vk] DECODE:  ", 0
str_m_toks_in:      db " toks in ", 0
str_m_ms_eq:        db " ms = ", 0
str_m_toks_s:       db " tok/s", 10, 0
str_m_agg:          db " tok/s agg (", 0
str_m_per:          db " tok/s/stream)", 10, 0
str_m_spec:         db "[gemma4-vk] SPEC:    gpu_steps=", 0
str_m_spec_draft:   db " | draft_steps=", 0
str_m_spec_acc:     db " | accepted_drafts=", 0
str_m_spec_avg:     db " | avg_tok_per_step=", 0

str_err_model:      db "[gemma4-vk] ERROR: model_init failed", 10, 0
str_err_vk:         db "[gemma4-vk] ERROR: vk_init failed", 10, 0
str_err_step:       db "[gemma4-vk] ERROR: vk_step_batch failed", 10, 0

section .bss
alignb 8
opt_model:          resq 1
opt_ctx:            resq 1
opt_conc:           resq 1
opt_prompt_len:     resq 1
opt_gen:            resq 1
opt_prompt:         resq 1
opt_bench:          resq 1
opt_spec:           resq 1
n_prompt_saved:     resq 1
t_init_ns:          resq 1
t_prefill_start:    resq 1
t_prefill_ns:       resq 1
t_decode_start:     resq 1
t_decode_ns:        resq 1
spec_gpu_steps:     resq 1
spec_draft_steps:   resq 1
spec_accepted_toks: resq 1

alignb 16
batch_toks:         resd G4_MAX_BATCH
batch_seqs:         resd G4_MAX_BATCH
batch_poss:         resd G4_MAX_BATCH
batch_out:          resd G4_MAX_BATCH
g_spec_hist:        resd 32768
