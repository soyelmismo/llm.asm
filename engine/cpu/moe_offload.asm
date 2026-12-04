; ============================================================================
; moe_offload.asm — Unified Pure AVX1 CPU MoE Offload Dispatcher
; Supports both Q4_0 (MiniCPM5) and Q2_0 (Inkling-2) via EngMoeOps descriptor.
; Features:
;   - Expert-deduplicated grouping (m = 1..8, up to 128 misses / 128 groups)
;   - Insertion sort by m descending for optimal dynamic lock-xadd load balance
;   - Group-parallel path (n_groups >= n_threads) with lazy TLS zeroing
;   - Row-parallel path (n_groups < n_threads) for both m == 1 and m >= 2
;   - Strictly AVX1 profile (zero AVX2, zero FMA, zero F16C, zero libc)
;
; Exported symbols:
;   void  eng_cpu_moe_set_ops(const EngMoeOps *ops [rdi])
;   int64 eng_cpu_moe_run_misses(const EngMissJob *jobs [rdi], uint64 n_misses [rsi],
;                                const void *exp_base [rdx], const float *x_in [rcx],
;                                float *y_out [r8], uint64 B [r9])
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "cpu_common.inc"

extern eng_tp_dispatch_wait
extern eng_tp_get_n_threads

global eng_cpu_moe_set_ops
global eng_cpu_moe_run_misses

section .text

; ============================================================================
; void eng_cpu_moe_set_ops(const EngMoeOps *ops [rdi])
; ============================================================================
eng_cpu_moe_set_ops:
    mov     [rel moe_ops_ptr], rdi
    ret

; ============================================================================
; int64 eng_cpu_moe_run_misses(
;     rdi = ptr_jobs, rsi = n_misses, rdx = exp_base,
;     rcx = x_in_batch, r8 = y_out_batch, r9 = B
; )
; ============================================================================
eng_cpu_moe_run_misses:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    mov     rbp, [rel moe_ops_ptr]      ; rbp = EngMoeOps*
    test    rbp, rbp
    jz      .ret_zero

    ; Clamp B to ENG_MAX_BATCH (8)
    test    r9, r9
    jz      .ret_zero
    cmp     r9, ENG_MAX_BATCH
    jbe     .b_ok
    mov     r9, ENG_MAX_BATCH
.b_ok:
    ; Zero ptr_y_out_batch[0 .. B * dim_bytes - 1]
    mov     rax, [rbp + EMOE_DIM_BYTES]
    imul    rax, r9                     ; total bytes = B * dim_bytes (multiple of 128)
    vxorps  ymm0, ymm0, ymm0
    xor     r10d, r10d
.zero_y:
    cmp     r10, rax
    jae     .zero_y_done
    vmovups [r8 + r10], ymm0
    vmovups [r8 + r10 + 32], ymm0
    vmovups [r8 + r10 + 64], ymm0
    vmovups [r8 + r10 + 96], ymm0
    add     r10, 128
    jmp     .zero_y
.zero_y_done:

    test    rsi, rsi
    jz      .ret_zero
    cmp     rsi, ENG_MAX_MISSES
    jbe     .nm_ok
    mov     rsi, ENG_MAX_MISSES
.nm_ok:

    ; Copy x_in_batch (B * dim_bytes) into 64B-aligned cached RAM buffer
    lea     r11, [rel moe_x_cached]
    xor     r10d, r10d
.copy_x_cached:
    cmp     r10, rax
    jae     .copy_x_done
    vmovups ymm0, [rcx + r10]
    vmovups ymm1, [rcx + r10 + 32]
    vmovups ymm2, [rcx + r10 + 64]
    vmovups ymm3, [rcx + r10 + 96]
    vmovaps [r11 + r10], ymm0
    vmovaps [r11 + r10 + 32], ymm1
    vmovaps [r11 + r10 + 64], ymm2
    vmovaps [r11 + r10 + 96], ymm3
    add     r10, 128
    jmp     .copy_x_cached
.copy_x_done:
    vzeroupper

    ; Store dispatch parameters for all threads
    mov     [rel moe_job_ptr], rdi
    mov     [rel moe_job_count], rsi
    mov     [rel moe_job_exp_base], rdx
    mov     [rel moe_job_x_in], r11
    mov     [rel moe_job_y_out], r8
    mov     [rel moe_job_B], r9

    ; ------------------------------------------------------------------------
    ; Group / deduplicate jobs by expert_byte_offset into moe_groups[0..n_grp-1]
    ; ------------------------------------------------------------------------
    lea     r12, [rel moe_groups]
    xor     r13d, r13d                  ; r13 = n_groups = 0
    xor     r14d, r14d                  ; r14 = j = 0
.grp_job_lp:
    cmp     r14, rsi
    jae     .grp_build_done

    mov     rax, r14
    shl     rax, 5                      ; j * 32
    add     rax, rdi

    mov     ebx, [rax + ENG_MJOB_BATCH_IDX]
    cmp     rbx, r9
    jae     .grp_next_job

    mov     rcx, [rax + ENG_MJOB_EXP_OFF]
    mov     edx, [rax + ENG_MJOB_WEIGHT]

    xor     r10d, r10d
.grp_scan_lp:
    cmp     r10, r13
    jae     .grp_new
    mov     r11, r10
    shl     r11, 6
    cmp     [r12 + r11 + ENG_GRP_EXP_OFF], rcx
    jne     .grp_scan_next
    mov     r15d, [r12 + r11 + ENG_GRP_M]
    cmp     r15d, ENG_MAX_BATCH
    jae     .grp_scan_next
    add     r11, r12
    mov     byte [r11 + ENG_GRP_B_IDX + r15], bl
    mov     dword [r11 + ENG_GRP_WEIGHT + r15*4], edx
    inc     r15d
    mov     dword [r11 + ENG_GRP_M], r15d
    jmp     .grp_next_job
.grp_scan_next:
    inc     r10
    jmp     .grp_scan_lp

.grp_new:
    cmp     r13, ENG_MAX_GROUPS
    jae     .grp_next_job
    mov     r11, r13
    shl     r11, 6
    mov     [r12 + r11 + ENG_GRP_EXP_OFF], rcx
    mov     dword [r12 + r11 + ENG_GRP_M], 1
    mov     byte [r12 + r11 + ENG_GRP_B_IDX], bl
    mov     dword [r12 + r11 + ENG_GRP_WEIGHT], edx
    inc     r13

.grp_next_job:
    inc     r14
    jmp     .grp_job_lp

.grp_build_done:
    test    r13, r13
    jz      .ret_zero
    mov     [rel moe_grp_count], r13

    call    eng_tp_get_n_threads
    mov     rbx, rax                    ; rbx = n_threads
    cmp     rbx, 1
    jle     .single_thread
    cmp     r13, rbx
    jb      .row_parallel_loop

    ; Sort moe_groups[0..r13-1] by m descending (insertion sort, 64B/group)
    mov     r14, 1
.sort_outer:
    cmp     r14, r13
    jae     .sort_done
    mov     rax, r14
    shl     rax, 6
    vmovaps ymm0, [r12 + rax]
    vmovaps ymm1, [r12 + rax + 32]
    mov     ecx, [r12 + rax + ENG_GRP_M]
    mov     r15, r14
.sort_inner:
    test    r15, r15
    jz      .sort_place
    lea     r10, [r15 - 1]
    shl     r10, 6
    cmp     dword [r12 + r10 + ENG_GRP_M], ecx
    jae     .sort_place
    vmovaps ymm2, [r12 + r10]
    vmovaps ymm3, [r12 + r10 + 32]
    mov     r11, r15
    shl     r11, 6
    vmovaps [r12 + r11], ymm2
    vmovaps [r12 + r11 + 32], ymm3
    dec     r15
    jmp     .sort_inner
.sort_place:
    mov     r11, r15
    shl     r11, 6
    vmovaps [r12 + r11], ymm0
    vmovaps [r12 + r11 + 32], ymm1
    inc     r14
    jmp     .sort_outer
.sort_done:
    vzeroupper

    ; Group-parallel dispatch (n_groups >= n_threads)
    mov     dword [rel moe_grp_next], 0
    mov     dword [rel moe_tp_mode], 0
    lea     rdi, [rel moe_run_worker_slice]
    call    eng_tp_dispatch_wait
    jmp     .reduce_tls

; ----------------------------------------------------------------------------
; Row-parallel path (n_groups < n_threads): split rows across all threads
; ----------------------------------------------------------------------------
.row_parallel_loop:
    xor     r14d, r14d                  ; g = 0
    mov     r15, [rel moe_grp_count]
.rp_grp_lp:
    cmp     r14, r15
    jae     .ret_zero

    mov     rax, r14
    shl     rax, 6
    lea     r12, [rel moe_groups]
    add     r12, rax                    ; r12 = &moe_groups[g]

    mov     rcx, [r12 + ENG_GRP_EXP_OFF]
    add     rcx, [rel moe_job_exp_base]
    mov     [rel moe_rp_exp_ptr], rcx
    mov     [rel moe_rp_grp_ptr], r12

    mov     eax, [r12 + ENG_GRP_M]
    cmp     eax, 1
    jg      .rp_grp_multi

    ; --- Row-parallel m == 1 ---
    movzx   edi, byte [r12 + ENG_GRP_B_IDX]
    mov     ecx, [r12 + ENG_GRP_WEIGHT]
    mov     [rel moe_rp_weight], ecx

    mov     rdx, [rbp + EMOE_DIM_BYTES]
    imul    rdx, rdi
    mov     rcx, [rel moe_job_x_in]
    add     rcx, rdx
    mov     [rel moe_rp_x_ptr], rcx

    mov     rcx, [rel moe_job_y_out]
    add     rcx, rdx
    mov     [rel moe_rp_y_ptr], rcx

    ; Phase 1: precompute xsum -> parallel gate_up + act
    mov     rdi, [rel moe_rp_x_ptr]
    lea     rsi, [rel moe_tls_scr + ENG_SCR_XSUM_OFF]
    mov     edx, [rbp + EMOE_GU_NB]
    call    qword [rbp + EMOE_FN_PRECOMPUTE]

    mov     dword [rel moe_tp_mode], 1
    lea     rdi, [rel moe_run_worker_slice]
    call    eng_tp_dispatch_wait

    ; Phase 2: precompute hsum -> parallel down + weighted accum
    lea     rdi, [rel moe_tls_scr + ENG_SCR_H_OFF]
    lea     rsi, [rel moe_tls_scr + ENG_SCR_XSUM_OFF]
    mov     edx, [rbp + EMOE_DN_NB]
    call    qword [rbp + EMOE_FN_PRECOMPUTE]

    mov     dword [rel moe_tp_mode], 2
    lea     rdi, [rel moe_run_worker_slice]
    call    eng_tp_dispatch_wait
    jmp     .rp_next_grp

.rp_grp_multi:
    ; --- Row-parallel m >= 2 ---
    xor     r13d, r13d
.rp_xsum_lp:
    cmp     r13d, [r12 + ENG_GRP_M]
    jae     .rp_xsum_done
    movzx   eax, byte [r12 + ENG_GRP_B_IDX + r13]
    imul    rax, [rbp + EMOE_DIM_BYTES]
    add     rax, [rel moe_job_x_in]
    mov     rdi, rax
    mov     rsi, [rbp + EMOE_XSUM_STRIDE]
    imul    rsi, r13
    lea     rdx, [rel moe_tls_scr + ENG_SCR_XSUM_OFF]
    add     rsi, rdx
    mov     edx, [rbp + EMOE_GU_NB]
    call    qword [rbp + EMOE_FN_PRECOMPUTE]
    inc     r13d
    jmp     .rp_xsum_lp
.rp_xsum_done:

    mov     dword [rel moe_tp_mode], 3
    lea     rdi, [rel moe_run_worker_slice]
    call    eng_tp_dispatch_wait

    xor     r13d, r13d
.rp_hsum_lp:
    cmp     r13d, [r12 + ENG_GRP_M]
    jae     .rp_hsum_done
    mov     rdi, [rbp + EMOE_FFN_BYTES]
    imul    rdi, r13
    lea     rax, [rel moe_tls_scr + ENG_SCR_H_OFF]
    add     rdi, rax
    mov     rsi, [rbp + EMOE_XSUM_STRIDE]
    imul    rsi, r13
    lea     rax, [rel moe_tls_scr + ENG_SCR_XSUM_OFF]
    add     rsi, rax
    mov     edx, [rbp + EMOE_DN_NB]
    call    qword [rbp + EMOE_FN_PRECOMPUTE]
    inc     r13d
    jmp     .rp_hsum_lp
.rp_hsum_done:

    mov     dword [rel moe_tp_mode], 4
    lea     rdi, [rel moe_run_worker_slice]
    call    eng_tp_dispatch_wait

.rp_next_grp:
    inc     r14
    jmp     .rp_grp_lp

.single_thread:
    mov     dword [rel moe_grp_next], 0
    mov     dword [rel moe_tp_mode], 0
    xor     edi, edi
    call    moe_run_worker_slice
    mov     rbx, 1
    jmp     .reduce_tls

.reduce_tls:
    mov     r12, [rel moe_job_y_out]
    mov     r13, [rel moe_job_B]
    imul    r13, [rbp + EMOE_DIM_BYTES]
    lea     r14, [rel moe_tls_y]
    lea     r15, [rel moe_tls_used]
    xor     ecx, ecx
.red_tid:
    cmp     rcx, rbx
    jae     .red_done
    mov     rax, rcx
    shl     rax, 6
    cmp     dword [r15 + rax], 0
    je      .red_next
    imul    rdx, rcx, ENG_TLS_Y_STRIDE
    lea     rsi, [r14 + rdx]
    xor     eax, eax
.red_vec:
    cmp     rax, r13
    jae     .red_next
    vmovups ymm0, [r12 + rax]
    vmovups ymm1, [r12 + rax + 32]
    vmovups ymm2, [r12 + rax + 64]
    vmovups ymm3, [r12 + rax + 96]
    vaddps  ymm0, ymm0, [rsi + rax]
    vaddps  ymm1, ymm1, [rsi + rax + 32]
    vaddps  ymm2, ymm2, [rsi + rax + 64]
    vaddps  ymm3, ymm3, [rsi + rax + 96]
    vmovups [r12 + rax], ymm0
    vmovups [r12 + rax + 32], ymm1
    vmovups [r12 + rax + 64], ymm2
    vmovups [r12 + rax + 96], ymm3
    add     rax, 128
    jmp     .red_vec
.red_next:
    inc     rcx
    jmp     .red_tid
.red_done:
    vzeroupper

.ret_zero:
    xor     eax, eax
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Internal: moe_run_worker_slice(rdi = tid)
; ============================================================================
moe_run_worker_slice:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8                      ; 6 pushes + 8B -> 16B aligned

    mov     r12, rdi                    ; tid
    mov     rbp, [rel moe_ops_ptr]      ; ops
    mov     eax, [rel moe_tp_mode]
    cmp     eax, 1
    je      moe_rp_phase1_gu
    cmp     eax, 2
    je      moe_rp_phase2_dn
    cmp     eax, 3
    je      moe_rp_phase3_gu_grp
    cmp     eax, 4
    je      moe_rp_phase4_dn_grp

    ; --- Mode 0: Group-parallel dynamic scheduling ---
    lea     rax, [rel moe_tls_used]
    mov     rcx, r12
    shl     rcx, 6
    mov     dword [rax + rcx], 0

    imul    rbx, r12, ENG_TLS_Y_STRIDE
    lea     rax, [rel moe_tls_y]
    add     rbx, rax                    ; rbx = &moe_tls_y[tid]

    imul    r13, r12, ENG_TLS_SCR_STRIDE
    lea     rax, [rel moe_tls_scr]
    add     r13, rax                    ; r13 = scratch base for tid

    mov     r15, [rel moe_grp_count]
    xor     r14d, r14d                  ; zeroed_tls_flag

.grp_dyn_lp:
    mov     eax, 1
    lock xadd dword [rel moe_grp_next], eax
    cmp     rax, r15
    jae     moe_rws_done

    test    r14d, r14d
    jnz     .grp_tls_ready
    mov     r14d, 1
    lea     rdx, [rel moe_tls_used]
    mov     rcx, r12
    shl     rcx, 6
    mov     dword [rdx + rcx], 1

    mov     rcx, [rel moe_job_B]
    imul    rcx, [rbp + EMOE_DIM_BYTES]
    vxorps  ymm0, ymm0, ymm0
    xor     edx, edx
.zero_tls:
    cmp     rdx, rcx
    jae     .grp_tls_ready
    vmovaps [rbx + rdx], ymm0
    vmovaps [rbx + rdx + 32], ymm0
    vmovaps [rbx + rdx + 64], ymm0
    vmovaps [rbx + rdx + 96], ymm0
    add     rdx, 128
    jmp     .zero_tls

.grp_tls_ready:
    shl     rax, 6
    lea     rsi, [rel moe_groups]
    add     rsi, rax                    ; rsi = &moe_groups[g]

    mov     rdi, [rsi + ENG_GRP_EXP_OFF]
    add     rdi, [rel moe_job_exp_base] ; rdi = expert_ptr

    cmp     dword [rsi + ENG_GRP_M], 1
    jg      .run_grp_multi

    ; m == 1 fast path
    movzx   eax, byte [rsi + ENG_GRP_B_IDX]
    vmovss  xmm0, [rsi + ENG_GRP_WEIGHT]
    mov     rdx, [rbp + EMOE_DIM_BYTES]
    imul    rdx, rax
    mov     rsi, [rel moe_job_x_in]
    add     rsi, rdx
    lea     rdx, [rbx + rdx]
    mov     rcx, r13
    call    moe_run_single_expert
    jmp     .grp_dyn_lp

.run_grp_multi:
    mov     rdx, rbx
    mov     rcx, r13
    call    moe_run_grouped_expert
    jmp     .grp_dyn_lp

moe_rws_done:
    vzeroupper
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; --- Row-parallel m == 1 Phase 1 (gate_up + act) ---
moe_rp_phase1_gu:
    call    eng_tp_get_n_threads
    mov     rcx, rax
    mov     eax, [rbp + EMOE_GU_N8]
    imul    rax, r12
    xor     edx, edx
    div     rcx
    shl     rax, 3
    mov     r14, rax                    ; r0 (multiple of 8)

    lea     rax, [r12 + 1]
    mov     r8d, [rbp + EMOE_GU_N8]
    imul    rax, r8
    xor     edx, edx
    div     rcx
    shl     rax, 3
    mov     r15, rax                    ; r1 (multiple of 8)
    mov     rbx, r15
    sub     rbx, r14                    ; chunk

    mov     rdi, [rel moe_rp_exp_ptr]
    mov     rsi, [rel moe_rp_x_ptr]
    lea     rdx, [rel moe_tls_scr]
    mov     rcx, r14
    mov     r8,  r15
    call    qword [rbp + EMOE_FN_GU_RANGE]

    lea     rdi, [rel moe_tls_scr + ENG_SCR_G_OFF]
    lea     rsi, [rel moe_tls_scr + ENG_SCR_U_OFF]
    lea     rdx, [rel moe_tls_scr + ENG_SCR_H_OFF]
    lea     rdi, [rdi + r14 * 4]
    lea     rsi, [rsi + r14 * 4]
    lea     rdx, [rdx + r14 * 4]
    mov     ecx, ebx
    call    qword [rbp + EMOE_FN_ACT]
    jmp     moe_rws_done

; --- Row-parallel m == 1 Phase 2 (down + weighted accum) ---
moe_rp_phase2_dn:
    call    eng_tp_get_n_threads
    mov     rcx, rax
    mov     eax, [rbp + EMOE_DN_N2]
    imul    rax, r12
    xor     edx, edx
    div     rcx
    shl     rax, 1
    mov     r14, rax

    lea     rax, [r12 + 1]
    mov     r8d, [rbp + EMOE_DN_N2]
    imul    rax, r8
    xor     edx, edx
    div     rcx
    shl     rax, 1
    mov     r15, rax

    mov     rdi, [rel moe_rp_exp_ptr]
    lea     rsi, [rel moe_tls_scr]
    mov     rdx, [rel moe_rp_y_ptr]
    vmovss  xmm0, [rel moe_rp_weight]
    mov     rcx, r14
    mov     r8,  r15
    call    qword [rbp + EMOE_FN_DN_RANGE]
    jmp     moe_rws_done

; --- Row-parallel m >= 2 Phase 3 (grouped gate_up + act) ---
moe_rp_phase3_gu_grp:
    call    eng_tp_get_n_threads
    mov     rcx, rax
    mov     eax, [rbp + EMOE_GU_N8]
    imul    rax, r12
    xor     edx, edx
    div     rcx
    shl     rax, 3
    mov     r14, rax

    lea     rax, [r12 + 1]
    mov     r8d, [rbp + EMOE_GU_N8]
    imul    rax, r8
    xor     edx, edx
    div     rcx
    shl     rax, 3
    mov     r15, rax
    mov     rbx, r15
    sub     rbx, r14

    mov     rdi, [rel moe_rp_exp_ptr]
    mov     rsi, [rel moe_rp_grp_ptr]
    mov     rdx, [rel moe_job_x_in]
    lea     rcx, [rel moe_tls_scr]
    mov     r8,  r14
    mov     r9,  r15
    call    qword [rbp + EMOE_FN_GU_RANGE_GRP]

    mov     r12, [rel moe_rp_grp_ptr]
    xor     r13d, r13d
.rp3_act_lp:
    cmp     r13d, [r12 + ENG_GRP_M]
    jae     moe_rws_done
    mov     rax, [rbp + EMOE_FFN_BYTES]
    imul    rax, r13
    lea     rcx, [rax + r14 * 4]
    lea     rdi, [rel moe_tls_scr + ENG_SCR_G_OFF]
    lea     rsi, [rel moe_tls_scr + ENG_SCR_U_OFF]
    lea     rdx, [rel moe_tls_scr + ENG_SCR_H_OFF]
    add     rdi, rcx
    add     rsi, rcx
    add     rdx, rcx
    mov     ecx, ebx
    call    qword [rbp + EMOE_FN_ACT]
    inc     r13d
    jmp     .rp3_act_lp

; --- Row-parallel m >= 2 Phase 4 (grouped down) ---
moe_rp_phase4_dn_grp:
    call    eng_tp_get_n_threads
    mov     rcx, rax
    mov     eax, [rbp + EMOE_DN_N2]
    imul    rax, r12
    xor     edx, edx
    div     rcx
    shl     rax, 1
    mov     r14, rax

    lea     rax, [r12 + 1]
    mov     r8d, [rbp + EMOE_DN_N2]
    imul    rax, r8
    xor     edx, edx
    div     rcx
    shl     rax, 1
    mov     r15, rax

    mov     rdi, [rel moe_rp_exp_ptr]
    mov     rsi, [rel moe_rp_grp_ptr]
    lea     rdx, [rel moe_tls_scr]
    mov     rcx, [rel moe_job_y_out]
    mov     r8,  r14
    mov     r9,  r15
    call    qword [rbp + EMOE_FN_DN_RANGE_GRP]
    jmp     moe_rws_done

; ============================================================================
; Internal: moe_run_single_expert(rdi=exp, rsi=x, rdx=y_tls, rcx=scr, xmm0=w)
; ============================================================================
moe_run_single_expert:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40

    mov     rbp, [rel moe_ops_ptr]
    mov     [rsp + 0], rdi
    mov     [rsp + 8], rsi
    mov     [rsp + 16], rdx
    mov     [rsp + 24], rcx
    vmovss  [rsp + 32], xmm0

    ; Step 1: precompute xsum
    mov     rdi, rsi
    lea     rsi, [rcx + ENG_SCR_XSUM_OFF]
    mov     edx, [rbp + EMOE_GU_NB]
    call    qword [rbp + EMOE_FN_PRECOMPUTE]

    ; Step 2: gate_up [0 .. gu_n)
    mov     rdi, [rsp + 0]
    mov     rsi, [rsp + 8]
    mov     rdx, [rsp + 24]
    xor     ecx, ecx
    mov     r8d, [rbp + EMOE_GU_N]
    call    qword [rbp + EMOE_FN_GU_RANGE]

    ; Step 3: activation (SwiGLU or SiTU)
    mov     r15, [rsp + 24]
    lea     rdi, [r15 + ENG_SCR_G_OFF]
    lea     rsi, [r15 + ENG_SCR_U_OFF]
    lea     rdx, [r15 + ENG_SCR_H_OFF]
    mov     ecx, [rbp + EMOE_GU_N]
    call    qword [rbp + EMOE_FN_ACT]

    ; Step 4: precompute hsum
    lea     rdi, [r15 + ENG_SCR_H_OFF]
    lea     rsi, [r15 + ENG_SCR_XSUM_OFF]
    mov     edx, [rbp + EMOE_DN_NB]
    call    qword [rbp + EMOE_FN_PRECOMPUTE]

    ; Step 5: down [0 .. dn_n) + weighted accum
    mov     rdi, [rsp + 0]
    mov     rsi, [rsp + 24]
    mov     rdx, [rsp + 16]
    vmovss  xmm0, [rsp + 32]
    xor     ecx, ecx
    mov     r8d, [rbp + EMOE_DN_N]
    call    qword [rbp + EMOE_FN_DN_RANGE]

    vzeroupper
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Internal: moe_run_grouped_expert(rdi=exp, rsi=grp, rdx=tls_y, rcx=scr)
; ============================================================================
moe_run_grouped_expert:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24

    mov     r12, rdi                    ; expert_ptr
    mov     r13, rsi                    ; grp_ptr
    mov     r14, rdx                    ; tls_y_base
    mov     r15, rcx                    ; scratch_ptr
    mov     rbp, [rel moe_ops_ptr]
    mov     eax, [r13 + ENG_GRP_M]
    mov     [rsp + 0], eax              ; m

    ; Step 1: precompute xsum[0..m-1]
    xor     ebx, ebx
.ge_xsum_lp:
    cmp     ebx, [rsp + 0]
    jae     .ge_xsum_done
    movzx   eax, byte [r13 + ENG_GRP_B_IDX + rbx]
    imul    rax, [rbp + EMOE_DIM_BYTES]
    add     rax, [rel moe_job_x_in]
    mov     rdi, rax
    mov     rsi, [rbp + EMOE_XSUM_STRIDE]
    imul    rsi, rbx
    lea     rsi, [r15 + rsi + ENG_SCR_XSUM_OFF]
    mov     edx, [rbp + EMOE_GU_NB]
    call    qword [rbp + EMOE_FN_PRECOMPUTE]
    inc     ebx
    jmp     .ge_xsum_lp
.ge_xsum_done:

    ; Step 2: grouped gate_up
    mov     rdi, r12
    mov     rsi, r13
    mov     rdx, [rel moe_job_x_in]
    mov     rcx, r15
    xor     r8d, r8d
    mov     r9d, [rbp + EMOE_GU_N]
    call    qword [rbp + EMOE_FN_GU_RANGE_GRP]

    ; Step 3: activation for k = 0..m-1
    xor     ebx, ebx
.ge_act_lp:
    cmp     ebx, [rsp + 0]
    jae     .ge_act_done
    mov     rax, [rbp + EMOE_FFN_BYTES]
    imul    rax, rbx
    lea     rdi, [r15 + rax + ENG_SCR_G_OFF]
    lea     rsi, [r15 + rax + ENG_SCR_U_OFF]
    lea     rdx, [r15 + rax + ENG_SCR_H_OFF]
    mov     ecx, [rbp + EMOE_GU_N]
    call    qword [rbp + EMOE_FN_ACT]
    inc     ebx
    jmp     .ge_act_lp
.ge_act_done:

    ; Step 4: precompute hsum[0..m-1]
    xor     ebx, ebx
.ge_hsum_lp:
    cmp     ebx, [rsp + 0]
    jae     .ge_hsum_done
    mov     rdi, [rbp + EMOE_FFN_BYTES]
    imul    rdi, rbx
    lea     rdi, [r15 + rdi + ENG_SCR_H_OFF]
    mov     rsi, [rbp + EMOE_XSUM_STRIDE]
    imul    rsi, rbx
    lea     rsi, [r15 + rsi + ENG_SCR_XSUM_OFF]
    mov     edx, [rbp + EMOE_DN_NB]
    call    qword [rbp + EMOE_FN_PRECOMPUTE]
    inc     ebx
    jmp     .ge_hsum_lp
.ge_hsum_done:

    ; Step 5: grouped down
    mov     rdi, r12
    mov     rsi, r13
    mov     rdx, r15
    mov     rcx, r14
    xor     r8d, r8d
    mov     r9d, [rbp + EMOE_DN_N]
    call    qword [rbp + EMOE_FN_DN_RANGE_GRP]

    vzeroupper
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

section .bss
alignb 64
moe_ops_ptr:        resq 1
moe_job_ptr:        resq 1
moe_job_count:      resq 1
moe_job_exp_base:   resq 1
moe_job_x_in:       resq 1
moe_job_y_out:      resq 1
moe_job_B:          resq 1
moe_grp_count:      resq 1

alignb 64
moe_grp_next:       resd 1

alignb 64
moe_tls_used:       resb ENG_CPU_MAX_THREADS * 64

alignb 64
moe_groups:         resb ENG_MAX_GROUPS * ENG_GRP_SIZE

alignb 64
moe_tls_y:          resb ENG_CPU_MAX_THREADS * ENG_TLS_Y_STRIDE

alignb 64
moe_tls_scr:        resb ENG_CPU_MAX_THREADS * ENG_TLS_SCR_STRIDE

alignb 64
moe_x_cached:       resb ENG_TLS_Y_STRIDE

alignb 64
moe_tp_mode:        resd 1
moe_rp_weight:      resd 1
moe_rp_exp_ptr:     resq 1
moe_rp_grp_ptr:     resq 1
moe_rp_x_ptr:       resq 1
moe_rp_y_ptr:       resq 1

section .note.GNU-stack noalloc noexec nowrite progbits
