; ============================================================================
; g4_spec.asm — Lossless N-Gram Speculative Decoding (--spec) for Gemma 4 E4B
; Pure x86-64 NASM assembly (zero C, zero libc, zero .bss, strictly AVX1)
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "g4_constants.inc"

extern g_g4
extern g4_vk_step_batch
extern tok_write_stdout
extern sys_mmap_anon
extern sys_munmap
extern sys_clock_ns
extern sys_print_rate_line
extern write_cstr
extern write_u64
extern write_f64_2dp

global g4_run_spec_decode

%define SPEC_HIST_CAP   32768
%define SPEC_HIST_BYTES (SPEC_HIST_CAP * 4)

; Stack frame layout for g4_run_spec_decode (248 bytes: 6 pushes(48) + 248 + ret(8) = 304 -> 16B aligned)
%define SF_HIST_PTR     0       ; qword: mmap'd uint32[32768] history buffer
%define SF_N_PROMPT     8       ; qword: n_prompt
%define SF_MAX_GEN      16      ; qword: max_gen
%define SF_CAP_FULL     24      ; qword: g_g4.cap_full
%define SF_T_PF_NS      32      ; qword: prefill elapsed ns
%define SF_T_DEC_NS     40      ; qword: decode elapsed ns
%define SF_T_START      48      ; qword: start timestamp ns
%define SF_GPU_STEPS    56      ; qword: spec_gpu_steps
%define SF_DRAFT_STEPS  64      ; qword: spec_draft_steps
%define SF_ACC_TOKS     72      ; qword: spec_accepted_toks
%define SF_BATCH_TOKS   80      ; dword[8] (32 bytes)
%define SF_BATCH_SEQS   112     ; dword[8] (32 bytes)
%define SF_BATCH_POSS   144     ; dword[8] (32 bytes)
%define SF_BATCH_OUT    176     ; dword[8] (32 bytes)
%define SF_FRAME_SIZE   216     ; 6 pushes(48) + 216 + ret(8) = 272 (16B aligned!)

section .text

; ============================================================================
; int64 g4_run_spec_decode(const uint32 *prompt_toks [rdi], uint64 n_prompt [rsi],
;                          uint64 max_gen [rdx], const char *model_path [rcx])
; Runs B=8 chunked prefill + 100% lossless n-gram speculative decode + metrics.
; Returns 0 on success, -1 on error.
; ============================================================================
g4_run_spec_decode:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, SF_FRAME_SIZE

    mov     r12, rdi                    ; prompt_toks
    mov     r15, rsi                    ; n_prompt
    mov     [rsp + SF_MAX_GEN], rdx
    mov     qword [rsp + SF_HIST_PTR], 0
    mov     qword [rsp + SF_GPU_STEPS], 0
    mov     qword [rsp + SF_DRAFT_STEPS], 0
    mov     qword [rsp + SF_ACC_TOKS], 0

    lea     rax, [g_g4]
    mov     rax, [rax + G4S_CAP_FULL]
    mov     [rsp + SF_CAP_FULL], rax
    cmp     r15, rax
    jbe     .cap_ok
    mov     r15, rax
.cap_ok:
    cmp     r15, SPEC_HIST_CAP
    jbe     .hcap_ok
    mov     r15, SPEC_HIST_CAP
.hcap_ok:
    mov     [rsp + SF_N_PROMPT], r15
    test    r15, r15
    jz      .ok

    ; Allocate temporary 128 KiB history buffer via anonymous mmap (0 bytes .bss)
    mov     rdi, SPEC_HIST_BYTES
    call    sys_mmap_anon
    cmp     rax, -4096
    ja      .fail
    mov     [rsp + SF_HIST_PTR], rax
    mov     rbx, rax                    ; rbx = hist_ptr

    ; Copy prompt_toks[0..n_prompt-1] into hist[0..n_prompt-1]
    cld
    mov     rdi, rbx
    mov     rsi, r12
    mov     rcx, r15
    rep     movsd

    ; --- 1. Prefill phase (B=8 chunking while pos + 8 < n_prompt) ---
    call    sys_clock_ns
    mov     [rsp + SF_T_START], rax

    xor     ebp, ebp                    ; pos = 0
.pf_chunk8:
    lea     rax, [rbp + 8]
    cmp     rax, r15
    jae     .pf_tail
    xor     ecx, ecx
.pf_c8_fill:
    lea     edx, [ebp + ecx]
    mov     eax, [rbx + rdx * 4]
    mov     [rsp + SF_BATCH_TOKS + rcx * 4], eax
    mov     dword [rsp + SF_BATCH_SEQS + rcx * 4], 0
    mov     [rsp + SF_BATCH_POSS + rcx * 4], edx
    inc     ecx
    cmp     ecx, 8
    jb      .pf_c8_fill

    lea     rdi, [rsp + SF_BATCH_TOKS]
    lea     rsi, [rsp + SF_BATCH_SEQS]
    lea     rdx, [rsp + SF_BATCH_POSS]
    mov     ecx, 8
    xor     r8d, r8d                    ; compute_logits = 0
    lea     r9, [rsp + SF_BATCH_OUT]
    call    g4_vk_step_batch
    test    rax, rax
    js      .fail

    add     ebp, 8
    jmp     .pf_chunk8

.pf_tail:
    cmp     rbp, r15
    jae     .pf_done
    mov     eax, [rbx + rbp * 4]
    mov     [rsp + SF_BATCH_TOKS], eax
    mov     dword [rsp + SF_BATCH_SEQS], 0
    mov     [rsp + SF_BATCH_POSS], ebp
    xor     r8d, r8d
    lea     rax, [rbp + 1]
    cmp     rax, r15
    jne     .pf_tail_call
    mov     r8d, 1                      ; final prompt token computes logits
.pf_tail_call:
    lea     rdi, [rsp + SF_BATCH_TOKS]
    lea     rsi, [rsp + SF_BATCH_SEQS]
    lea     rdx, [rsp + SF_BATCH_POSS]
    mov     ecx, 1
    lea     r9, [rsp + SF_BATCH_OUT]
    call    g4_vk_step_batch
    test    rax, rax
    js      .fail

    inc     rbp
    jmp     .pf_tail

.pf_done:
    call    sys_clock_ns
    sub     rax, [rsp + SF_T_START]
    mov     [rsp + SF_T_PF_NS], rax

    ; --- 2. Lossless N-Gram Speculative Decode Loop ---
    call    sys_clock_ns
    mov     [rsp + SF_T_START], rax

    mov     r12d, [rsp + SF_BATCH_OUT]  ; cur_tok
    xor     r13d, r13d                  ; gen_count = 0

.loop:
    cmp     r13, [rsp + SF_MAX_GEN]
    jae     .dec_done
    cmp     rbp, [rsp + SF_CAP_FULL]
    jae     .dec_done
    cmp     r12d, 1                     ; EOS1
    je      .dec_done
    cmp     r12d, 106                   ; EOS2 (<end_of_turn>)
    je      .dec_done

    mov     edi, r12d
    call    tok_write_stdout

    cmp     rbp, SPEC_HIST_CAP
    jae     .no_hist0
    mov     [rbx + rbp * 4], r12d
.no_hist0:
    mov     [rsp + SF_BATCH_TOKS], r12d
    mov     rdi, rbx                    ; hist_ptr
    mov     rsi, rbp                    ; pos
    mov     rdx, [rsp + SF_MAX_GEN]
    sub     rdx, r13                    ; rem
    mov     rcx, [rsp + SF_CAP_FULL]    ; cap_full
    lea     r8, [rsp + SF_BATCH_TOKS]   ; fills batch_toks[1..K]
    call    spec_find_ngram
    mov     r14, rax                    ; K (0, 3, or 7)
    test    r14, r14
    jz      .fallback_b1

    ; Speculative batch B = K + 1 (4 or 8)
    lea     ecx, [r14d + 1]
    xor     eax, eax
.fill_meta:
    mov     dword [rsp + SF_BATCH_SEQS + rax * 4], 0
    lea     edx, [ebp + eax]
    mov     [rsp + SF_BATCH_POSS + rax * 4], edx
    inc     eax
    cmp     eax, ecx
    jb      .fill_meta

    lea     rdi, [rsp + SF_BATCH_TOKS]
    lea     rsi, [rsp + SF_BATCH_SEQS]
    lea     rdx, [rsp + SF_BATCH_POSS]
    mov     r8d, 1
    lea     r9, [rsp + SF_BATCH_OUT]
    call    g4_vk_step_batch
    test    rax, rax
    js      .fail

    inc     qword [rsp + SF_GPU_STEPS]
    inc     qword [rsp + SF_DRAFT_STEPS]

    ; Greedy lossless verification loop: i = 0 .. K-1
    xor     r15d, r15d
.verify:
    cmp     r15, r14
    jae     .all_matched
    inc     rbp
    inc     r13
    mov     eax, [rsp + SF_BATCH_OUT + r15 * 4]
    cmp     eax, [rsp + SF_BATCH_TOKS + r15 * 4 + 4]
    jne     .mismatch

    inc     qword [rsp + SF_ACC_TOKS]
    cmp     eax, 1
    je      .dec_done
    cmp     eax, 106
    je      .dec_done
    cmp     r13, [rsp + SF_MAX_GEN]
    jae     .dec_done

    mov     r12d, eax
    mov     edi, eax
    call    tok_write_stdout
    cmp     rbp, SPEC_HIST_CAP
    jae     .verify_next
    mov     [rbx + rbp * 4], r12d
.verify_next:
    inc     r15
    jmp     .verify

.mismatch:
    mov     r12d, eax
    jmp     .loop

.all_matched:
    inc     rbp
    inc     r13
    mov     r12d, [rsp + SF_BATCH_OUT + r14 * 4]
    jmp     .loop

.fallback_b1:
    mov     dword [rsp + SF_BATCH_SEQS], 0
    mov     [rsp + SF_BATCH_POSS], ebp
    lea     rdi, [rsp + SF_BATCH_TOKS]
    lea     rsi, [rsp + SF_BATCH_SEQS]
    lea     rdx, [rsp + SF_BATCH_POSS]
    mov     ecx, 1
    mov     r8d, 1
    lea     r9, [rsp + SF_BATCH_OUT]
    call    g4_vk_step_batch
    test    rax, rax
    js      .fail

    inc     qword [rsp + SF_GPU_STEPS]
    mov     r12d, [rsp + SF_BATCH_OUT]
    inc     rbp
    inc     r13
    jmp     .loop

.dec_done:
    call    sys_clock_ns
    sub     rax, [rsp + SF_T_START]
    mov     [rsp + SF_T_DEC_NS], rax

    mov     edi, 1
    lea     rsi, [str_nl]
    call    write_cstr

    ; Print PREFILL / DECODE / SPEC stats to stderr
    lea     rdi, [str_m_prefill]
    mov     rsi, [rsp + SF_N_PROMPT]
    mov     rdx, [rsp + SF_T_PF_NS]
    lea     rcx, [str_m_toks_in]
    lea     r8,  [str_m_ms_eq]
    lea     r9,  [str_m_toks_s]
    call    sys_print_rate_line

    lea     rdi, [str_m_decode]
    mov     rsi, r13
    mov     rdx, [rsp + SF_T_DEC_NS]
    lea     rcx, [str_m_toks_in]
    lea     r8,  [str_m_ms_eq]
    lea     r9,  [str_m_toks_s]
    call    sys_print_rate_line

    mov     edi, 2
    lea     rsi, [str_m_spec]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [rsp + SF_GPU_STEPS]
    call    write_u64
    mov     edi, 2
    lea     rsi, [str_m_spec_draft]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [rsp + SF_DRAFT_STEPS]
    call    write_u64
    mov     edi, 2
    lea     rsi, [str_m_spec_acc]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [rsp + SF_ACC_TOKS]
    call    write_u64
    mov     edi, 2
    lea     rsi, [str_m_spec_avg]
    call    write_cstr

    mov     rax, [rsp + SF_GPU_STEPS]
    test    rax, rax
    jnz     .div_ok
    mov     rax, 1
.div_ok:
    vcvtsi2sd xmm0, xmm0, r13
    vcvtsi2sd xmm1, xmm1, rax
    vdivsd  xmm0, xmm0, xmm1
    mov     edi, 2
    call    write_f64_2dp
    mov     edi, 2
    lea     rsi, [str_nl]
    call    write_cstr

.ok:
    xor     r12d, r12d
    jmp     .unmap
.fail:
    mov     r12, -1
.unmap:
    mov     rdi, [rsp + SF_HIST_PTR]
    test    rdi, rdi
    jz      .ret
    mov     rsi, SPEC_HIST_BYTES
    call    sys_munmap
.ret:
    mov     rax, r12
    add     rsp, SF_FRAME_SIZE
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; uint64 spec_find_ngram(const uint32 *hist [rdi], uint64 pos [rsi],
;                        uint64 rem [rdx], uint64 cap_full [rcx],
;                        uint32 *out_draft [r8])
; Searches backward in hist[max(0,pos-8192)..pos-1] for longest suffix match
; n = 4, 3, 2. Fills out_draft[1..K] and returns K = 7, 3, or 0.
; ============================================================================
spec_find_ngram:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    mov     rbx, rdi                    ; hist
    cmp     rdx, 4                      ; rem >= 4
    jb      .no_match
    cmp     rsi, 4                      ; pos >= 4
    jb      .no_match
    cmp     rsi, SPEC_HIST_CAP
    jae     .no_match
    lea     rax, [rsi + 3]
    cmp     rax, rcx                    ; pos + 3 < cap_full
    jae     .no_match

    ; rbp = min_m = (pos > 8192) ? (pos - 8192) : 0
    xor     ebp, ebp
    cmp     rsi, 8192
    jbe     .min_ok
    lea     rbp, [rsi - 8192]
.min_ok:
    mov     r9d, 4                      ; try n = 4, 3, 2
.n_loop:
    lea     r10, [rbp + r9 - 1]         ; min valid m for this n
    lea     r11, [rsi - 1]              ; m = pos - 1 down to r10
.m_loop:
    cmp     r11, r10
    jb      .n_next

    ; Compare hist[m - k] == hist[pos - k] for k = 0 .. n-1
    xor     r12d, r12d
.cmp_k:
    mov     r13, r11
    sub     r13, r12
    mov     r14, rsi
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
    cmp     rdx, 8
    jb      .try_k3
    lea     rax, [rsi + 7]
    cmp     rax, rcx
    jae     .try_k3
    lea     rax, [r11 + 7]
    cmp     rax, rsi
    ja      .try_k3

    mov     r12d, 1
.copy7:
    lea     r13, [r11 + r12]
    mov     eax, [rbx + r13 * 4]
    mov     [r8 + r12 * 4], eax
    inc     r12
    cmp     r12, 8
    jb      .copy7
    mov     eax, 7
    jmp     .ret

.try_k3:
    lea     rax, [r11 + 3]
    cmp     rax, rsi
    ja      .m_prev
    mov     eax, [rbx + r11 * 4 + 4]
    mov     [r8 + 4], eax
    mov     eax, [rbx + r11 * 4 + 8]
    mov     [r8 + 8], eax
    mov     eax, [rbx + r11 * 4 + 12]
    mov     [r8 + 12], eax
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

section .rodata
str_nl:             db 10, 0
str_m_prefill:      db "[gemma4-vk] PREFILL: ", 0
str_m_decode:       db "[gemma4-vk] DECODE:  ", 0
str_m_toks_in:      db " toks in ", 0
str_m_ms_eq:        db " ms = ", 0
str_m_toks_s:       db " tok/s", 10, 0
str_m_spec:         db "[gemma4-vk] SPEC:    gpu_steps=", 0
str_m_spec_draft:   db " | draft_steps=", 0
str_m_spec_acc:     db " | accepted_drafts=", 0
str_m_spec_avg:     db " | avg_tok_per_step=", 0

section .note.GNU-stack noalloc noexec nowrite progbits
