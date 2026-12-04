; ============================================================================
; moe_offload.asm — Unified Pure AVX1 CPU MoE Offload Dispatcher
; Supports both Q4_0 (MiniCPM5) and Q2_0 (Inkling-2) via EngMoeOps descriptor.
; Features:
;   - O(n_misses + 160..256) CSR expert grouping (m = 1..64, up to 1024 misses / 256 groups)
;   - Flat CSR arrays moe_grp_b_idx[1024] / moe_grp_w[1024] (never splits M > 8 experts)
;   - O(n_groups + B) counting sort by m descending for optimal dynamic lock-xadd load balance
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
global moe_grp_b_idx
global moe_grp_w

; ============================================================================
; Inline Macros (zero call overhead)
; ============================================================================

; Compute thread row slice [r0, r1) into r14, r15 for tid in r12, ops in rbp.
;   %1 = EngMoeOps field offset (EMOE_GU_N8 or EMOE_DN_N2)
;   %2 = shift bits (3 for multiple-of-8, 1 for multiple-of-2)
; Clobbers rax, rcx, rdx, r8.
%macro MOE_CALC_ROW_SLICE 2
    call    eng_tp_get_n_threads
    mov     rcx, rax
    mov     eax, [rbp + %1]
    imul    rax, r12
    xor     edx, edx
    div     rcx
    shl     rax, %2
    mov     r14, rax

    lea     rax, [r12 + 1]
    mov     r8d, [rbp + %1]
    imul    rax, r8
    xor     edx, edx
    div     rcx
    shl     rax, %2
    mov     r15, rax
%endmacro

; Precompute xsum[0..m-1] for grouped expert:
;   %1 = grp_reg, %2 = scr_base_reg, %3 = idx_reg32, %4 = idx_reg64 (rbp = ops)
%macro MOE_PRECOMPUTE_GRP_XSUM 4
    xor     %3, %3
%%lp:
    cmp     %3, [%1 + ENG_GRP_M]
    jae     %%done
    mov     eax, [%1 + ENG_GRP_CSR_OFF]
    add     rax, %4
    lea     rcx, [rel moe_grp_b_idx]
    movzx   eax, byte [rcx + rax]
    imul    rax, [rbp + EMOE_DIM_BYTES]
    add     rax, [rel moe_job_x_in]
    mov     rdi, rax
    mov     rsi, [rbp + EMOE_XSUM_STRIDE]
    imul    rsi, %4
    lea     rsi, [%2 + rsi + ENG_SCR_XSUM_OFF]
    mov     edx, [rbp + EMOE_GU_NB]
    call    qword [rbp + EMOE_FN_PRECOMPUTE]
    inc     %3
    jmp     %%lp
%%done:
%endmacro

; Precompute hsum[0..m-1] for grouped expert:
;   %1 = grp_reg, %2 = scr_base_reg, %3 = idx_reg32, %4 = idx_reg64 (rbp = ops)
%macro MOE_PRECOMPUTE_GRP_HSUM 4
    xor     %3, %3
%%lp:
    cmp     %3, [%1 + ENG_GRP_M]
    jae     %%done
    mov     rdi, [rbp + EMOE_FFN_BYTES]
    imul    rdi, %4
    lea     rdi, [%2 + rdi + ENG_SCR_H_OFF]
    mov     rsi, [rbp + EMOE_XSUM_STRIDE]
    imul    rsi, %4
    lea     rsi, [%2 + rsi + ENG_SCR_XSUM_OFF]
    mov     edx, [rbp + EMOE_DN_NB]
    call    qword [rbp + EMOE_FN_PRECOMPUTE]
    inc     %3
    jmp     %%lp
%%done:
%endmacro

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
    sub     rsp, 8                      ; 6 pushes + 8B -> 16B aligned

    mov     rbp, [rel moe_ops_ptr]      ; rbp = EngMoeOps*
    test    rbp, rbp
    jz      .ret_zero

    ; Clamp B to ENG_MAX_BATCH (64)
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
    ; O(n_misses + max_eid) CSR grouping by exp_id (0..255) into moe_groups_tmp
    ; + flat contiguous moe_grp_b_idx[1024] & moe_grp_w[1024] (never splits M>8).
    ; Falls back safely to linear exp_off grouping if any exp_id >= 256.
    ; ------------------------------------------------------------------------
    lea     r10, [rel moe_csr_cnt]
    vxorps  ymm0, ymm0, ymm0
    xor     eax, eax
.csr_zero_cnt:
    vmovaps [r10 + rax], ymm0
    vmovaps [r10 + rax + 32], ymm0
    vmovaps [r10 + rax + 64], ymm0
    vmovaps [r10 + rax + 96], ymm0
    add     rax, 128
    cmp     rax, ENG_CSR_HIST_BINS * 2
    jb      .csr_zero_cnt

    ; Pass 1: count valid misses per exp_id, track max_eid in r11d
    xor     r11d, r11d                  ; max_eid = 0
    xor     r14d, r14d                  ; j = 0
.csr_p1_lp:
    cmp     r14, rsi
    jae     .csr_p1_done
    mov     rax, r14
    shl     rax, 5                      ; j * 32
    add     rax, rdi
    mov     ebx, [rax + ENG_MJOB_BATCH_IDX]
    cmp     rbx, r9
    jae     .csr_p1_next
    mov     ecx, [rax + ENG_MJOB_EXP_ID]
    cmp     ecx, ENG_CSR_HIST_BINS
    jae     .grp_fallback_linear
    inc     word [r10 + rcx * 2]
    cmp     ecx, r11d
    cmova   r11d, ecx
.csr_p1_next:
    inc     r14
    jmp     .csr_p1_lp
.csr_p1_done:

    ; Prefix sum over eid = 0..max_eid -> assign gid and csr_off
    lea     r12, [rel moe_groups_tmp]
    lea     r8,  [rel moe_csr_gid]
    xor     r13d, r13d                  ; n_groups = 0
    xor     r15d, r15d                  ; csr_cursor = 0
    xor     edx, edx                    ; eid = 0
.csr_pfx_lp:
    cmp     edx, r11d
    ja      .csr_pfx_done
    movzx   ecx, word [r10 + rdx * 2]
    test    ecx, ecx
    jz      .csr_pfx_next
    cmp     r13, ENG_MAX_GROUPS
    jae     .csr_pfx_done
    mov     word [r8 + rdx * 2], r13w
    mov     rax, r13
    shl     rax, 6
    mov     dword [r12 + rax + ENG_GRP_M], 0
    mov     dword [r12 + rax + ENG_GRP_CSR_OFF], r15d
    add     r15d, ecx
    inc     r13
.csr_pfx_next:
    inc     edx
    jmp     .csr_pfx_lp
.csr_pfx_done:
    test    r13, r13
    jz      .ret_zero_vzu

    ; Pass 2: scatter b_idx & weight into flat CSR arrays + inline first min(M,8)
    lea     r10, [rel moe_grp_b_idx]
    lea     r11, [rel moe_grp_w]
    xor     r14d, r14d                  ; j = 0
.csr_p2_lp:
    cmp     r14, rsi
    jae     .grp_build_done
    mov     rax, r14
    shl     rax, 5
    add     rax, rdi
    mov     ebx, [rax + ENG_MJOB_BATCH_IDX]
    cmp     rbx, r9
    jae     .csr_p2_next
    mov     ecx, [rax + ENG_MJOB_EXP_ID]
    movzx   edx, word [r8 + rcx * 2]
    shl     rdx, 6
    add     rdx, r12                    ; rdx = &moe_groups_tmp[gid]
    mov     r15d, [rdx + ENG_GRP_M]
    cmp     r15d, ENG_MAX_BATCH
    jae     .csr_p2_next
    test    r15d, r15d
    jnz     .csr_p2_has_off
    mov     rcx, [rax + ENG_MJOB_EXP_OFF]
    mov     [rdx + ENG_GRP_EXP_OFF], rcx
.csr_p2_has_off:
    mov     ecx, [rdx + ENG_GRP_CSR_OFF]
    add     ecx, r15d
    mov     byte [r10 + rcx], bl
    mov     eax, [rax + ENG_MJOB_WEIGHT]
    mov     dword [r11 + rcx * 4], eax
    cmp     r15d, ENG_MAX_GRP_M
    jae     .csr_p2_inc_m
    mov     byte [rdx + ENG_GRP_B_IDX + r15], bl
    mov     dword [rdx + ENG_GRP_WEIGHT + r15 * 4], eax
.csr_p2_inc_m:
    inc     r15d
    mov     dword [rdx + ENG_GRP_M], r15d
.csr_p2_next:
    inc     r14
    jmp     .csr_p2_lp

    ; --- Safe fallback for models with exp_id >= 256 ---
.grp_fallback_linear:
    lea     r12, [rel moe_groups_tmp]
    xor     r13d, r13d                  ; n_groups = 0
    xor     r14d, r14d                  ; j = 0
.fb_p1_lp:
    cmp     r14, rsi
    jae     .fb_pfx
    mov     rax, r14
    shl     rax, 5
    add     rax, rdi
    mov     ebx, [rax + ENG_MJOB_BATCH_IDX]
    cmp     rbx, r9
    jae     .fb_p1_next
    mov     rcx, [rax + ENG_MJOB_EXP_OFF]
    xor     r10d, r10d
.fb_scan1:
    cmp     r10, r13
    jae     .fb_new
    mov     r11, r10
    shl     r11, 6
    cmp     [r12 + r11 + ENG_GRP_EXP_OFF], rcx
    jne     .fb_scan1_next
    mov     r15d, [r12 + r11 + ENG_GRP_M]
    cmp     r15d, ENG_MAX_BATCH
    jae     .fb_p1_next
    inc     r15d
    mov     dword [r12 + r11 + ENG_GRP_M], r15d
    jmp     .fb_p1_next
.fb_scan1_next:
    inc     r10
    jmp     .fb_scan1
.fb_new:
    cmp     r13, ENG_MAX_GROUPS
    jae     .fb_p1_next
    mov     r11, r13
    shl     r11, 6
    mov     [r12 + r11 + ENG_GRP_EXP_OFF], rcx
    mov     dword [r12 + r11 + ENG_GRP_M], 1
    inc     r13
.fb_p1_next:
    inc     r14
    jmp     .fb_p1_lp
.fb_pfx:
    test    r13, r13
    jz      .ret_zero_vzu
    xor     r10d, r10d                  ; g = 0
    xor     r15d, r15d                  ; csr_cursor = 0
.fb_pfx_lp:
    cmp     r10, r13
    jae     .fb_p2
    mov     rax, r10
    shl     rax, 6
    mov     ecx, [r12 + rax + ENG_GRP_M]
    mov     dword [r12 + rax + ENG_GRP_CSR_OFF], r15d
    mov     dword [r12 + rax + ENG_GRP_M], 0
    add     r15d, ecx
    inc     r10
    jmp     .fb_pfx_lp
.fb_p2:
    lea     r8,  [rel moe_grp_b_idx]
    lea     rdx, [rel moe_grp_w]
    xor     r14d, r14d
.fb_p2_lp:
    cmp     r14, rsi
    jae     .grp_build_done
    mov     rax, r14
    shl     rax, 5
    add     rax, rdi
    mov     ebx, [rax + ENG_MJOB_BATCH_IDX]
    cmp     rbx, r9
    jae     .fb_p2_next
    mov     rcx, [rax + ENG_MJOB_EXP_OFF]
    xor     r10d, r10d
.fb_scan2:
    cmp     r10, r13
    jae     .fb_p2_next
    mov     r11, r10
    shl     r11, 6
    cmp     [r12 + r11 + ENG_GRP_EXP_OFF], rcx
    jne     .fb_scan2_next
    add     r11, r12
    mov     r15d, [r11 + ENG_GRP_M]
    cmp     r15d, ENG_MAX_BATCH
    jae     .fb_p2_next
    mov     ecx, [r11 + ENG_GRP_CSR_OFF]
    add     ecx, r15d
    mov     byte [r8 + rcx], bl
    mov     eax, [rax + ENG_MJOB_WEIGHT]
    mov     dword [rdx + rcx * 4], eax
    cmp     r15d, ENG_MAX_GRP_M
    jae     .fb_p2_inc_m
    mov     byte [r11 + ENG_GRP_B_IDX + r15], bl
    mov     dword [r11 + ENG_GRP_WEIGHT + r15 * 4], eax
.fb_p2_inc_m:
    inc     r15d
    mov     dword [r11 + ENG_GRP_M], r15d
    jmp     .fb_p2_next
.fb_scan2_next:
    inc     r10
    jmp     .fb_scan2
.fb_p2_next:
    inc     r14
    jmp     .fb_p2_lp

    ; ------------------------------------------------------------------------
    ; O(n_groups + B) counting sort by M descending: moe_groups_tmp -> moe_groups
    ; ------------------------------------------------------------------------
.grp_build_done:
    test    r13, r13
    jz      .ret_zero_vzu

    lea     r10, [rel moe_sort_cnt]
    vxorps  ymm0, ymm0, ymm0
    vmovaps [r10 + 0],   ymm0
    vmovaps [r10 + 32],  ymm0
    vmovaps [r10 + 64],  ymm0
    vmovaps [r10 + 96],  ymm0
    vmovaps [r10 + 128], ymm0

    ; Count groups per M
    xor     r14d, r14d
.cs_cnt_lp:
    cmp     r14, r13
    jae     .cs_cnt_done
    mov     rax, r14
    shl     rax, 6
    mov     ecx, [r12 + rax + ENG_GRP_M]
    inc     word [r10 + rcx * 2]
    inc     r14
    jmp     .cs_cnt_lp
.cs_cnt_done:

    ; Descending prefix sum for m = ENG_MAX_BATCH .. 1
    lea     r11, [rel moe_sort_off]
    mov     ecx, ENG_MAX_BATCH
    xor     edx, edx                    ; pos = 0
.cs_pfx_lp:
    movzx   eax, word [r10 + rcx * 2]
    mov     word [r11 + rcx * 2], dx
    add     edx, eax
    dec     ecx
    jnz     .cs_pfx_lp

    ; Scatter 64B groups into moe_groups in descending-M order
    lea     r8, [rel moe_groups]
    xor     r14d, r14d
.cs_scat_lp:
    cmp     r14, r13
    jae     .cs_done
    mov     rax, r14
    shl     rax, 6
    mov     ecx, [r12 + rax + ENG_GRP_M]
    movzx   edx, word [r11 + rcx * 2]
    lea     r15d, [edx + 1]
    mov     word [r11 + rcx * 2], r15w
    shl     rdx, 6
    vmovaps ymm0, [r12 + rax]
    vmovaps ymm1, [r12 + rax + 32]
    vmovaps [r8 + rdx], ymm0
    vmovaps [r8 + rdx + 32], ymm1
    inc     r14
    jmp     .cs_scat_lp
.cs_done:
    vzeroupper

    mov     [rel moe_grp_count], r13
    mov     [rel moe_grp_limit], r13

    call    eng_tp_get_n_threads
    mov     rbx, rax                    ; rbx = n_threads
    cmp     rbx, 1
    jle     .single_thread
    cmp     r13, rbx
    jb      .row_parallel_loop

    ; B == 1 tail-balance split: run full multiples of n_threads group-parallel,
    ; then run the remaining 1..(n_threads-1) groups row-parallel after .reduce_tls.
    cmp     qword [rel moe_job_B], 1
    jne     .gp_dispatch
    mov     rax, r13
    xor     edx, edx
    div     rbx
    test    rdx, rdx
    jz      .gp_dispatch
    imul    rax, rbx
    mov     [rel moe_grp_limit], rax

.gp_dispatch:
    ; Group-parallel dispatch (groups 0 .. moe_grp_limit - 1)
    mov     dword [rel moe_grp_next], 0
    mov     dword [rel moe_tp_mode], 0
    lea     rdi, [rel moe_run_worker_slice]
    call    eng_tp_dispatch_wait
    jmp     .reduce_tls

; ----------------------------------------------------------------------------
; Row-parallel path (n_groups < n_threads, or B == 1 tail): split rows across all threads
; ----------------------------------------------------------------------------
.row_parallel_loop:
    xor     r14d, r14d                  ; g = 0
    mov     r15, [rel moe_grp_count]
.row_parallel_tail:
    lea     rbx, [rel moe_tls_scr]      ; shared scratch base for row-parallel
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
    lea     rsi, [rbx + ENG_SCR_XSUM_OFF]
    mov     edx, [rbp + EMOE_GU_NB]
    call    qword [rbp + EMOE_FN_PRECOMPUTE]

    mov     dword [rel moe_tp_mode], 1
    lea     rdi, [rel moe_run_worker_slice]
    call    eng_tp_dispatch_wait

    ; Phase 2: precompute hsum -> parallel down + weighted accum
    lea     rdi, [rbx + ENG_SCR_H_OFF]
    lea     rsi, [rbx + ENG_SCR_XSUM_OFF]
    mov     edx, [rbp + EMOE_DN_NB]
    call    qword [rbp + EMOE_FN_PRECOMPUTE]

    mov     dword [rel moe_tp_mode], 2
    lea     rdi, [rel moe_run_worker_slice]
    call    eng_tp_dispatch_wait
    jmp     .rp_next_grp

.rp_grp_multi:
    ; --- Row-parallel m >= 2 ---
    MOE_PRECOMPUTE_GRP_XSUM r12, rbx, r13d, r13

    mov     dword [rel moe_tp_mode], 3
    lea     rdi, [rel moe_run_worker_slice]
    call    eng_tp_dispatch_wait

    MOE_PRECOMPUTE_GRP_HSUM r12, rbx, r13d, r13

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
    mov     r14, [rel moe_grp_limit]
    mov     r15, [rel moe_grp_count]
    cmp     r14, r15
    jb      .row_parallel_tail

.ret_zero_vzu:
    vzeroupper
.ret_zero:
    xor     eax, eax
    add     rsp, 8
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

    mov     r15, [rel moe_grp_limit]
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
    MOE_CALC_ROW_SLICE EMOE_GU_N8, 3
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
    MOE_CALC_ROW_SLICE EMOE_DN_N2, 1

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
    MOE_CALC_ROW_SLICE EMOE_GU_N8, 3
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
    MOE_CALC_ROW_SLICE EMOE_DN_N2, 1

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

    ; Step 1: precompute xsum[0..m-1]
    MOE_PRECOMPUTE_GRP_XSUM r13, r15, ebx, rbx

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
    cmp     ebx, [r13 + ENG_GRP_M]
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
    MOE_PRECOMPUTE_GRP_HSUM r13, r15, ebx, rbx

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
moe_grp_limit:      resq 1

alignb 64
moe_grp_next:       resd 1

alignb 64
moe_tls_used:       resb ENG_CPU_MAX_THREADS * 64

alignb 64
moe_groups:         resb ENG_MAX_GROUPS * ENG_GRP_SIZE

alignb 64
moe_groups_tmp:     resb ENG_MAX_GROUPS * ENG_GRP_SIZE

alignb 64
moe_grp_b_idx:      resb ENG_MAX_MISSES

alignb 64
moe_grp_w:          resd ENG_MAX_MISSES + 4

alignb 64
moe_csr_cnt:        resw ENG_CSR_HIST_BINS

alignb 64
moe_csr_gid:        resw ENG_CSR_HIST_BINS

alignb 64
moe_sort_cnt:       resb 160

alignb 64
moe_sort_off:       resb 160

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
