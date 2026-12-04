; ============================================================================
; q2_0_avx1.asm — Pure AVX1 Q2_0 MoE Microkernels (Inkling-2-Mini)
;   - dot4, dot2, gu_range, dn_range, gu_range_grp, dn_range_grp
;   - eng_q2_precompute_blk_sum1p5, eng_safe_tanh_avx1, eng_situ_vec_avx1
;   - eng_moe_ops_q2_ik2 descriptor for unified engine/cpu/moe_offload.asm
; Strictly AVX1 profile (zero AVX2, zero FMA, zero F16C, zero LUTs)
; ============================================================================

bits 64
default rel

%include "cpu_common.inc"

%define Q2_GU_N                 1152
%define Q2_GU_N8                144
%define Q2_GU_NB                36
%define Q2_GU_QBYTES            576
%define Q2_GU_ROW_B             648
%define Q2_GU_HALF_B            746496
%define Q2_GU_TOTAL_B           1492992
%define Q2_DN_N                 2304
%define Q2_DN_N2                1152
%define Q2_DN_NB                18
%define Q2_DN_QBYTES            288
%define Q2_DN_ROW_B             324
%define Q2_DIM_BYTES            9216
%define Q2_FFN_BYTES            4608
%define Q2_XSUM_STRIDE          144

extern eng_fp16_to_f32
extern eng_expf_avx1

global eng_q2_row_dot4
global eng_q2_row_dot2
global eng_q2_gu_range_grp
global eng_q2_dn_range_grp
global eng_q2_gu_range
global eng_q2_dn_range
global eng_q2_precompute_blk_sum1p5
global eng_safe_tanh_avx1
global eng_situ_vec_avx1
global eng_moe_ops_q2_ik2

section .text
; Internal: eng_q2_row_dot4(
;     rdi = row_ptr,          (Q2_0 row: qbytes quants + n_blocks fp16 scales)
;     rsi = x_ptrs,           (const float *[4])
;     rdx = xsum_ptrs,        (const float *[4])
;     ecx = n_blocks,         (36 for gate_up, 18 for down)
;     r8d = qbytes,           (576 for gate_up, 288 for down)
;     r9  = prefetch_row_ptr  (next Q2_0 row to prefetcht0)
; ) -> xmm0 = [dot0, dot1, dot2, dot3]
;
; Unpacks each 8-weight Q2_0 chunk ONCE into ymm0 and multiplies-accumulates
; against 4 input vectors in ymm2..ymm5 with ZERO register spills.
; Converts each block's fp16 scale ONCE and applies to all 4 vectors packed.
; ============================================================================
eng_q2_row_dot4:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    vmovdqa xmm10, [rel shuf_b0]
    vmovdqa xmm11, [rel shuf_b1]
    vmovdqa xmm12, [rel w_shift_mul]
    vmovdqa xmm13, [rel i_mask3]

    lea     rbx, [rdi + r8]             ; rbx = scale_ptr (row_ptr + qbytes)
    mov     rbp, rdx                    ; rbp = xsum_ptrs
    mov     r15, r9                     ; r15 = prefetch_row_ptr
    mov     r9d, ecx                    ; r9  = n_blocks

    ; Prefetch next row's scale block(s)
    prefetcht0 [r15 + r8]
    prefetcht0 [r15 + r8 + 64]

    mov     r11, [rsi + 0]              ; x0
    mov     r12, [rsi + 8]              ; x1
    mov     r13, [rsi + 16]             ; x2
    mov     r14, [rsi + 24]             ; x3

    vxorps  xmm7, xmm7, xmm7            ; row_acc[0..3] packed in xmm7
    xor     r8d, r8d                    ; bi = 0 .. n_blocks - 1

.d4_blk_lp:
    cmp     r8, r9
    jae     .d4_done

    ; Prefetch 1 cache line of next row every 4 blocks (4 * 16B = 64B)
    test    r8d, 3
    jnz     .d4_no_pf
    mov     rax, r8
    shl     rax, 4
    prefetcht0 [r15 + rax]
.d4_no_pf:

    vmovdqu xmm6, [rdi]                 ; 16 B quants (64 weights)
    vxorps  ymm2, ymm2, ymm2            ; blk_acc_0
    vxorps  ymm3, ymm3, ymm3            ; blk_acc_1
    vxorps  ymm4, ymm4, ymm4            ; blk_acc_2
    vxorps  ymm5, ymm5, ymm5            ; blk_acc_3

%assign __k 0
%rep 8
    vpshufb     xmm0, xmm6, xmm10
    vpshufb     xmm1, xmm6, xmm11
    vpmullw     xmm0, xmm0, xmm12
    vpmullw     xmm1, xmm1, xmm12
    vpsrld      xmm0, xmm0, 6
    vpsrld      xmm1, xmm1, 6
    vpand       xmm0, xmm0, xmm13
    vpand       xmm1, xmm1, xmm13
    vinsertf128 ymm0, ymm0, xmm1, 1
    vcvtdq2ps   ymm0, ymm0              ; ymm0 = 8 unpacked float weights (0..3)

    vmulps      ymm1, ymm0, [r11 + __k*32]
    vaddps      ymm2, ymm2, ymm1
    vmulps      ymm1, ymm0, [r12 + __k*32]
    vaddps      ymm3, ymm3, ymm1
    vmulps      ymm1, ymm0, [r13 + __k*32]
    vaddps      ymm4, ymm4, ymm1
    vmulps      ymm1, ymm0, [r14 + __k*32]
    vaddps      ymm5, ymm5, ymm1
%if __k < 7
    vpsrldq     xmm6, xmm6, 2
%endif
%assign __k __k + 1
%endrep

    ; Packed horizontal sum of ymm2..ymm5 -> xmm2 = [s0, s1, s2, s3]
    vextractf128 xmm0, ymm2, 1
    vaddps      xmm2, xmm2, xmm0
    vextractf128 xmm0, ymm3, 1
    vaddps      xmm3, xmm3, xmm0
    vextractf128 xmm0, ymm4, 1
    vaddps      xmm4, xmm4, xmm0
    vextractf128 xmm0, ymm5, 1
    vaddps      xmm5, xmm5, xmm0
    vhaddps     xmm2, xmm2, xmm3
    vhaddps     xmm4, xmm4, xmm5
    vhaddps     xmm2, xmm2, xmm4        ; xmm2 = [sum0, sum1, sum2, sum3]

    ; Convert fp16 block scale ONCE and broadcast to all 4 lanes of xmm15
    movzx       eax, word [rbx + r8*2]
    call        eng_fp16_to_f32         ; xmm0 = d (clobbers eax, ecx, edx, r10d, xmm0)
    vshufps     xmm15, xmm0, xmm0, 0

    ; Gather [xsum0[bi], xsum1[bi], xsum2[bi], xsum3[bi]] into xmm0
    mov         rax, [rbp + 0]
    vmovss      xmm0, [rax + r8*4]
    mov         rax, [rbp + 8]
    vinsertps   xmm0, xmm0, [rax + r8*4], 0x10
    mov         rax, [rbp + 16]
    vinsertps   xmm0, xmm0, [rax + r8*4], 0x20
    mov         rax, [rbp + 24]
    vinsertps   xmm0, xmm0, [rax + r8*4], 0x30

    vsubps      xmm2, xmm2, xmm0
    vmulps      xmm2, xmm2, xmm15
    vaddps      xmm7, xmm7, xmm2

    add         rdi, 16
    add         r11, 256
    add         r12, 256
    add         r13, 256
    add         r14, 256
    inc         r8
    jmp         .d4_blk_lp

.d4_done:
    vmovaps     xmm0, xmm7
    pop         r15
    pop         r14
    pop         r13
    pop         r12
    pop         rbp
    pop         rbx
    ret

; ============================================================================
; Internal: eng_q2_row_dot2(
;     rdi = row_ptr,
;     rsi = x_ptrs,           (const float *[2])
;     rdx = xsum_ptrs,        (const float *[2])
;     ecx = n_blocks,
;     r8d = qbytes,
;     r9  = prefetch_row_ptr
; ) -> xmm0 = [dot0, dot1, ?, ?]
; ============================================================================
eng_q2_row_dot2:
    push    rbx
    push    rbp
    push    r12
    push    r15

    vmovdqa xmm10, [rel shuf_b0]
    vmovdqa xmm11, [rel shuf_b1]
    vmovdqa xmm12, [rel w_shift_mul]
    vmovdqa xmm13, [rel i_mask3]

    lea     rbx, [rdi + r8]             ; scale_ptr
    mov     rbp, rdx                    ; xsum_ptrs
    mov     r15, r9                     ; prefetch_row_ptr
    mov     r9d, ecx                    ; n_blocks

    prefetcht0 [r15 + r8]
    prefetcht0 [r15 + r8 + 64]

    mov     r11, [rsi + 0]              ; x0
    mov     r12, [rsi + 8]              ; x1

    vxorps  xmm7, xmm7, xmm7            ; row_acc[0..1]
    xor     r8d, r8d                    ; bi = 0

.d2_blk_lp:
    cmp     r8, r9
    jae     .d2_done

    test    r8d, 3
    jnz     .d2_no_pf
    mov     rax, r8
    shl     rax, 4
    prefetcht0 [r15 + rax]
.d2_no_pf:

    vmovdqu xmm6, [rdi]
    vxorps  ymm2, ymm2, ymm2            ; blk_acc_0
    vxorps  ymm3, ymm3, ymm3            ; blk_acc_1

%assign __k 0
%rep 8
    vpshufb     xmm0, xmm6, xmm10
    vpshufb     xmm1, xmm6, xmm11
    vpmullw     xmm0, xmm0, xmm12
    vpmullw     xmm1, xmm1, xmm12
    vpsrld      xmm0, xmm0, 6
    vpsrld      xmm1, xmm1, 6
    vpand       xmm0, xmm0, xmm13
    vpand       xmm1, xmm1, xmm13
    vinsertf128 ymm0, ymm0, xmm1, 1
    vcvtdq2ps   ymm0, ymm0

    vmulps      ymm1, ymm0, [r11 + __k*32]
    vaddps      ymm2, ymm2, ymm1
    vmulps      ymm1, ymm0, [r12 + __k*32]
    vaddps      ymm3, ymm3, ymm1
%if __k < 7
    vpsrldq     xmm6, xmm6, 2
%endif
%assign __k __k + 1
%endrep

    vextractf128 xmm0, ymm2, 1
    vaddps      xmm2, xmm2, xmm0
    vextractf128 xmm0, ymm3, 1
    vaddps      xmm3, xmm3, xmm0
    vhaddps     xmm2, xmm2, xmm3
    vhaddps     xmm2, xmm2, xmm2        ; [sum0, sum1, sum0, sum1]

    movzx       eax, word [rbx + r8*2]
    call        eng_fp16_to_f32
    vshufps     xmm15, xmm0, xmm0, 0

    mov         rax, [rbp + 0]
    vmovss      xmm0, [rax + r8*4]
    mov         rax, [rbp + 8]
    vinsertps   xmm0, xmm0, [rax + r8*4], 0x10

    vsubps      xmm2, xmm2, xmm0
    vmulps      xmm2, xmm2, xmm15
    vaddps      xmm7, xmm7, xmm2

    add         rdi, 16
    add         r11, 256
    add         r12, 256
    inc         r8
    jmp         .d2_blk_lp

.d2_done:
    vmovaps     xmm0, xmm7
    pop         r15
    pop         r12
    pop         rbp
    pop         rbx
    ret

; ============================================================================
; Internal: eng_q2_gu_range_grp(
;     rdi = expert_ptr,
;     rsi = grp_ptr,
;     rdx = x_in_batch,
;     rcx = scratch_ptr,
;     r8  = r0,
;     r9  = r1
; )
; Reads each gate row and each up row ONCE from RAM and evaluates all m
; vectors in tiles of up to 4 (2nd tile for m=5..8 hits L1d cache).
; ============================================================================
eng_q2_gu_range_grp:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Stack frame (168 B -> 6*8 + 168 + 8 = 224, 16B aligned):
    ;   [rsp +   0 ..  63] : x_ptrs[8]
    ;   [rsp +  64 .. 127] : xsum_ptrs[8]
    ;   [rsp + 128]        : r1
    ;   [rsp + 136]        : m (u64)
    ;   [rsp + 144]        : scratch_ptr
    sub     rsp, 168

    mov     [rsp + 128], r9             ; r1
    mov     eax, [rsi + ENG_GRP_M]
    mov     [rsp + 136], rax            ; m
    mov     [rsp + 144], rcx            ; scratch_ptr

    ; Build x_ptrs[0..7] and xsum_ptrs[0..7] (pad unused lanes with lane 0)
    xor     r10d, r10d
.gug_prep_lp:
    cmp     r10, 8
    jae     .gug_prep_done
    mov     r11, r10
    cmp     r11, [rsp + 136]
    jb      .gug_valid_k
    xor     r11d, r11d                  ; pad with k = 0
.gug_valid_k:
    movzx   eax, byte [rsi + ENG_GRP_B_IDX + r11]
    imul    rax, rax, Q2_DIM_BYTES
    add     rax, rdx
    mov     [rsp + r10*8], rax
    imul    rax, r11, Q2_XSUM_STRIDE
    lea     rax, [rcx + rax + ENG_SCR_XSUM_OFF]
    mov     [rsp + 64 + r10*8], rax
    inc     r10
    jmp     .gug_prep_lp
.gug_prep_done:

    imul    rax, r8, Q2_GU_ROW_B
    lea     r12, [rdi + rax]            ; g_row_ptr = expert_ptr + r0 * 648
    lea     r13, [r12 + Q2_GU_HALF_B]  ; u_row_ptr = g_row_ptr + 1152 * 648
    mov     rbx, r8                     ; r = r0 .. r1 - 1
    mov     r15, [rsp + 144]            ; scratch_ptr

.gug_row_lp:
    cmp     rbx, [rsp + 128]
    jae     .gug_done

    ; Compute prefetch pointer for next g_row / u_row (clamp at last row)
    lea     r14, [rbx + 1]
    xor     ebp, ebp
    cmp     r14, [rsp + 128]
    jae     .gug_pf_zero
    mov     ebp, Q2_GU_ROW_B
.gug_pf_zero:
    ; --- Gate row: tile 0 (k = 0..min(m,4)-1) ---
    mov     rdi, r12
    lea     rsi, [rsp + 0]
    lea     rdx, [rsp + 64]
    mov     ecx, Q2_GU_NB
    mov     r8d, Q2_GU_QBYTES
    lea     r9,  [r12 + rbp]
    mov     r14, [rsp + 136]            ; m
    cmp     r14, 2
    jbe     .gug_g0_dot2
    call    eng_q2_row_dot4
    jmp     .gug_g0_store
.gug_g0_dot2:
    call    eng_q2_row_dot2
.gug_g0_store:
    ; Store min(m, 4) lanes into g_buf[0..rem-1][r]
    lea     rax, [r15 + ENG_SCR_G_OFF + rbx*4]
    vmovss  [rax], xmm0
    vshufps xmm1, xmm0, xmm0, 1
    vmovss  [rax + Q2_FFN_BYTES], xmm1
    cmp     r14, 3
    jb      .gug_g_done
    vshufps xmm1, xmm0, xmm0, 2
    vmovss  [rax + Q2_FFN_BYTES*2], xmm1
    cmp     r14, 4
    jb      .gug_g_done
    vshufps xmm1, xmm0, xmm0, 3
    vmovss  [rax + Q2_FFN_BYTES*3], xmm1

    ; --- Gate row: tile 1 (k = 4..m-1, only if m > 4; g_row is hot in L1d!) ---
    cmp     r14, 4
    jbe     .gug_g_done
    mov     rdi, r12
    lea     rsi, [rsp + 32]
    lea     rdx, [rsp + 96]
    mov     ecx, Q2_GU_NB
    mov     r8d, Q2_GU_QBYTES
    lea     r9,  [r12 + rbp]
    cmp     r14, 6
    jbe     .gug_g1_dot2
    call    eng_q2_row_dot4
    jmp     .gug_g1_store
.gug_g1_dot2:
    call    eng_q2_row_dot2
.gug_g1_store:
    lea     rax, [r15 + ENG_SCR_G_OFF + Q2_FFN_BYTES*4 + rbx*4]
    vmovss  [rax], xmm0
    cmp     r14, 6
    jb      .gug_g_done
    vshufps xmm1, xmm0, xmm0, 1
    vmovss  [rax + Q2_FFN_BYTES], xmm1
    cmp     r14, 7
    jb      .gug_g_done
    vshufps xmm1, xmm0, xmm0, 2
    vmovss  [rax + Q2_FFN_BYTES*2], xmm1
    cmp     r14, 8
    jb      .gug_g_done
    vshufps xmm1, xmm0, xmm0, 3
    vmovss  [rax + Q2_FFN_BYTES*3], xmm1
.gug_g_done:

    ; --- Up row: tile 0 (k = 0..min(m,4)-1) ---
    mov     rdi, r13
    lea     rsi, [rsp + 0]
    lea     rdx, [rsp + 64]
    mov     ecx, Q2_GU_NB
    mov     r8d, Q2_GU_QBYTES
    lea     r9,  [r13 + rbp]
    cmp     r14, 2
    jbe     .gug_u0_dot2
    call    eng_q2_row_dot4
    jmp     .gug_u0_store
.gug_u0_dot2:
    call    eng_q2_row_dot2
.gug_u0_store:
    lea     rax, [r15 + ENG_SCR_U_OFF + rbx*4]
    vmovss  [rax], xmm0
    vshufps xmm1, xmm0, xmm0, 1
    vmovss  [rax + Q2_FFN_BYTES], xmm1
    cmp     r14, 3
    jb      .gug_u_done
    vshufps xmm1, xmm0, xmm0, 2
    vmovss  [rax + Q2_FFN_BYTES*2], xmm1
    cmp     r14, 4
    jb      .gug_u_done
    vshufps xmm1, xmm0, xmm0, 3
    vmovss  [rax + Q2_FFN_BYTES*3], xmm1

    ; --- Up row: tile 1 (k = 4..m-1, only if m > 4; u_row is hot in L1d!) ---
    cmp     r14, 4
    jbe     .gug_u_done
    mov     rdi, r13
    lea     rsi, [rsp + 32]
    lea     rdx, [rsp + 96]
    mov     ecx, Q2_GU_NB
    mov     r8d, Q2_GU_QBYTES
    lea     r9,  [r13 + rbp]
    cmp     r14, 6
    jbe     .gug_u1_dot2
    call    eng_q2_row_dot4
    jmp     .gug_u1_store
.gug_u1_dot2:
    call    eng_q2_row_dot2
.gug_u1_store:
    lea     rax, [r15 + ENG_SCR_U_OFF + Q2_FFN_BYTES*4 + rbx*4]
    vmovss  [rax], xmm0
    cmp     r14, 6
    jb      .gug_u_done
    vshufps xmm1, xmm0, xmm0, 1
    vmovss  [rax + Q2_FFN_BYTES], xmm1
    cmp     r14, 7
    jb      .gug_u_done
    vshufps xmm1, xmm0, xmm0, 2
    vmovss  [rax + Q2_FFN_BYTES*2], xmm1
    cmp     r14, 8
    jb      .gug_u_done
    vshufps xmm1, xmm0, xmm0, 3
    vmovss  [rax + Q2_FFN_BYTES*3], xmm1
.gug_u_done:

    add     r12, Q2_GU_ROW_B
    add     r13, Q2_GU_ROW_B
    inc     rbx
    jmp     .gug_row_lp

.gug_done:
    vzeroupper
    add     rsp, 168
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Internal: eng_q2_dn_range_grp(
;     rdi = expert_ptr,
;     rsi = grp_ptr,
;     rdx = scratch_ptr,
;     rcx = y_base_ptr,
;     r8  = r0,
;     r9  = r1
; )
; Reads each down row ONCE from RAM, evaluates all m vectors in tiles of up
; to 4, scales by grp.weight[k], and accumulates into y_base_ptr[b_idx[k]][r].
; ============================================================================
eng_q2_dn_range_grp:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Stack frame (232 B -> 6*8 + 232 + 8 = 288, 16B aligned):
    ;   [rsp +   0 ..  63] : h_ptrs[8]
    ;   [rsp +  64 .. 127] : hsum_ptrs[8]
    ;   [rsp + 128 .. 191] : y_ptrs[8]
    ;   [rsp + 192]        : r1
    ;   [rsp + 200]        : m (u64)
    ;   [rsp + 208]        : grp_ptr
    sub     rsp, 232

    mov     [rsp + 192], r9             ; r1
    mov     eax, [rsi + ENG_GRP_M]
    mov     [rsp + 200], rax            ; m
    mov     [rsp + 208], rsi            ; grp_ptr

    ; Build h_ptrs[0..7], hsum_ptrs[0..7], y_ptrs[0..7]
    xor     r10d, r10d
.dng_prep_lp:
    cmp     r10, 8
    jae     .dng_prep_done
    mov     r11, r10
    cmp     r11, [rsp + 200]
    jb      .dng_valid_k
    xor     r11d, r11d
.dng_valid_k:
    imul    rax, r11, Q2_FFN_BYTES
    lea     rax, [rdx + rax + ENG_SCR_H_OFF]
    mov     [rsp + r10*8], rax
    imul    rax, r11, Q2_XSUM_STRIDE
    lea     rax, [rdx + rax + ENG_SCR_XSUM_OFF]
    mov     [rsp + 64 + r10*8], rax
    movzx   eax, byte [rsi + ENG_GRP_B_IDX + r11]
    imul    rax, rax, Q2_DIM_BYTES
    add     rax, rcx
    mov     [rsp + 128 + r10*8], rax
    inc     r10
    jmp     .dng_prep_lp
.dng_prep_done:

    imul    rax, r8, Q2_DN_ROW_B
    lea     r12, [rdi + Q2_GU_TOTAL_B]
    add     r12, rax                    ; dn_row_ptr = down + r0 * 324
    mov     r13, [rsp + 208]            ; grp_ptr (for weights)
    mov     r14, [rsp + 200]            ; m
    mov     rbx, r8                     ; r = r0 .. r1 - 1

.dng_row_lp:
    cmp     rbx, [rsp + 192]
    jae     .dng_done

    lea     rax, [rbx + 1]
    xor     ebp, ebp
    cmp     rax, [rsp + 192]
    jae     .dng_pf_zero
    mov     ebp, Q2_DN_ROW_B
.dng_pf_zero:
    ; --- Down row: tile 0 (k = 0..min(m,4)-1) ---
    mov     rdi, r12
    lea     rsi, [rsp + 0]
    lea     rdx, [rsp + 64]
    mov     ecx, Q2_DN_NB
    mov     r8d, Q2_DN_QBYTES
    lea     r9,  [r12 + rbp]
    cmp     r14, 2
    jbe     .dng_t0_dot2
    call    eng_q2_row_dot4
    jmp     .dng_t0_accum
.dng_t0_dot2:
    call    eng_q2_row_dot2
.dng_t0_accum:
    vmulps  xmm0, xmm0, [r13 + ENG_GRP_WEIGHT]
    mov     rax, [rsp + 128]
    vaddss  xmm1, xmm0, [rax + rbx*4]
    vmovss  [rax + rbx*4], xmm1

    vshufps xmm2, xmm0, xmm0, 1
    mov     rax, [rsp + 136]
    vaddss  xmm1, xmm2, [rax + rbx*4]
    vmovss  [rax + rbx*4], xmm1

    cmp     r14, 3
    jb      .dng_next_row
    vshufps xmm2, xmm0, xmm0, 2
    mov     rax, [rsp + 144]
    vaddss  xmm1, xmm2, [rax + rbx*4]
    vmovss  [rax + rbx*4], xmm1

    cmp     r14, 4
    jb      .dng_next_row
    vshufps xmm2, xmm0, xmm0, 3
    mov     rax, [rsp + 152]
    vaddss  xmm1, xmm2, [rax + rbx*4]
    vmovss  [rax + rbx*4], xmm1

    ; --- Down row: tile 1 (k = 4..m-1, only if m > 4; dn_row is hot in L1d!) ---
    cmp     r14, 4
    jbe     .dng_next_row
    mov     rdi, r12
    lea     rsi, [rsp + 32]
    lea     rdx, [rsp + 96]
    mov     ecx, Q2_DN_NB
    mov     r8d, Q2_DN_QBYTES
    lea     r9,  [r12 + rbp]
    cmp     r14, 6
    jbe     .dng_t1_dot2
    call    eng_q2_row_dot4
    jmp     .dng_t1_accum
.dng_t1_dot2:
    call    eng_q2_row_dot2
.dng_t1_accum:
    vmulps  xmm0, xmm0, [r13 + ENG_GRP_WEIGHT + 16]
    mov     rax, [rsp + 160]
    vaddss  xmm1, xmm0, [rax + rbx*4]
    vmovss  [rax + rbx*4], xmm1

    cmp     r14, 6
    jb      .dng_next_row
    vshufps xmm2, xmm0, xmm0, 1
    mov     rax, [rsp + 168]
    vaddss  xmm1, xmm2, [rax + rbx*4]
    vmovss  [rax + rbx*4], xmm1

    cmp     r14, 7
    jb      .dng_next_row
    vshufps xmm2, xmm0, xmm0, 2
    mov     rax, [rsp + 176]
    vaddss  xmm1, xmm2, [rax + rbx*4]
    vmovss  [rax + rbx*4], xmm1

    cmp     r14, 8
    jb      .dng_next_row
    vshufps xmm2, xmm0, xmm0, 3
    mov     rax, [rsp + 184]
    vaddss  xmm1, xmm2, [rax + rbx*4]
    vmovss  [rax + rbx*4], xmm1

.dng_next_row:
    add     r12, Q2_DN_ROW_B
    inc     rbx
    jmp     .dng_row_lp

.dng_done:
    vzeroupper
    add     rsp, 232
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Internal: eng_q2_gu_range(rdi=expert_ptr, rsi=x_ptr, rdx=scratch_ptr, rcx=r0, r8=r1)
; Fast m==1 fused gate_up kernel with prefetcht0 lookahead for next Q2_0 rows.
; ============================================================================
eng_q2_gu_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                     ; [rsp+0] = r1
    mov     [rsp + 0], r8

    vmovdqa xmm10, [rel shuf_b0]
    vmovdqa xmm11, [rel shuf_b1]
    vmovdqa xmm12, [rel w_shift_mul]
    vmovdqa xmm13, [rel i_mask3]

    imul    rax, rcx, Q2_GU_ROW_B
    lea     r12, [rdi + rax]            ; g_row_ptr = expert_ptr + r0 * 648
    lea     r13, [r12 + Q2_GU_HALF_B]  ; u_row_ptr = g_row_ptr + 1152 * 648
    mov     r14, rsi                    ; x_ptr
    mov     r15, rdx                    ; scratch_ptr
    lea     rbp, [r15 + ENG_SCR_XSUM_OFF] ; xsum_ptr
    mov     rbx, rcx                    ; r = r0 .. r1 - 1

.gu_row_lp:
    cmp     rbx, [rsp + 0]
    jae     .gu_done

    ; Prefetch next row's scale lines (g and u)
    prefetcht0 [r12 + Q2_GU_ROW_B + Q2_GU_QBYTES]
    prefetcht0 [r13 + Q2_GU_ROW_B + Q2_GU_QBYTES]

    vxorps  xmm14, xmm14, xmm14         ; row_acc_g = 0.0
    vxorps  xmm15, xmm15, xmm15         ; row_acc_u = 0.0
    xor     r8d, r8d                    ; bi = 0 .. 35

.gu_blk_lp:
    cmp     r8d, Q2_GU_NB
    jae     .gu_row_store

    mov     r9, r8
    shl     r9, 4                       ; bi * 16 (quant byte offset)
    test    r8d, 3
    jnz     .gu_no_pf
    prefetcht0 [r12 + r9 + Q2_GU_ROW_B]
    prefetcht0 [r13 + r9 + Q2_GU_ROW_B]
.gu_no_pf:
    vmovdqu xmm6, [r12 + r9]            ; 16 B quants for g (64 weights)
    vmovdqu xmm7, [r13 + r9]            ; 16 B quants for u (64 weights)

    mov     r9, r8
    shl     r9, 8                       ; bi * 256 (64 floats in x)
    lea     r11, [r14 + r9]             ; &x[bi*64]

    vxorps  ymm8, ymm8, ymm8            ; blk_acc_g
    vxorps  ymm9, ymm9, ymm9            ; blk_acc_u

    ; Unroll 8 chunks of 8 weights (= 64 weights)
%assign __k 0
%rep 8
    vmovups     ymm5, [r11 + __k*32]

    vpshufb     xmm0, xmm6, xmm10
    vpshufb     xmm1, xmm6, xmm11
    vpshufb     xmm2, xmm7, xmm10
    vpshufb     xmm3, xmm7, xmm11

    vpmullw     xmm0, xmm0, xmm12
    vpmullw     xmm1, xmm1, xmm12
    vpmullw     xmm2, xmm2, xmm12
    vpmullw     xmm3, xmm3, xmm12

    vpsrld      xmm0, xmm0, 6
    vpsrld      xmm1, xmm1, 6
    vpsrld      xmm2, xmm2, 6
    vpsrld      xmm3, xmm3, 6

    vpand       xmm0, xmm0, xmm13
    vpand       xmm1, xmm1, xmm13
    vpand       xmm2, xmm2, xmm13
    vpand       xmm3, xmm3, xmm13

    vinsertf128 ymm0, ymm0, xmm1, 1
    vinsertf128 ymm2, ymm2, xmm3, 1
    vcvtdq2ps   ymm0, ymm0
    vcvtdq2ps   ymm2, ymm2

    vmulps      ymm0, ymm0, ymm5
    vmulps      ymm2, ymm2, ymm5
    vaddps      ymm8, ymm8, ymm0
    vaddps      ymm9, ymm9, ymm2
%if __k < 7
    vpsrldq     xmm6, xmm6, 2
    vpsrldq     xmm7, xmm7, 2
%endif
%assign __k __k + 1
%endrep

    ; Horizontal sum blk_acc_g (ymm8) -> xmm4
    vextractf128 xmm0, ymm8, 1
    vaddps      xmm4, xmm8, xmm0
    vhaddps     xmm4, xmm4, xmm4
    vhaddps     xmm4, xmm4, xmm4
    vsubss      xmm4, xmm4, [rbp + r8*4]
    movzx       eax, word [r12 + Q2_GU_QBYTES + r8*2]
    call        eng_fp16_to_f32         ; xmm0 = d_g (clobbers eax, ecx, edx, r10d, xmm0)
    vmulss      xmm4, xmm4, xmm0
    vaddss      xmm14, xmm14, xmm4

    ; Horizontal sum blk_acc_u (ymm9) -> xmm4
    vextractf128 xmm0, ymm9, 1
    vaddps      xmm4, xmm9, xmm0
    vhaddps     xmm4, xmm4, xmm4
    vhaddps     xmm4, xmm4, xmm4
    vsubss      xmm4, xmm4, [rbp + r8*4]
    movzx       eax, word [r13 + Q2_GU_QBYTES + r8*2]
    call        eng_fp16_to_f32         ; xmm0 = d_u
    vmulss      xmm4, xmm4, xmm0
    vaddss      xmm15, xmm15, xmm4

    inc         r8d
    jmp         .gu_blk_lp

.gu_row_store:
    vmovss      [r15 + ENG_SCR_G_OFF + rbx*4], xmm14
    vmovss      [r15 + ENG_SCR_U_OFF + rbx*4], xmm15
    add         r12, Q2_GU_ROW_B
    add         r13, Q2_GU_ROW_B
    inc         rbx
    jmp         .gu_row_lp

.gu_done:
    vzeroupper
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Internal: eng_q2_dn_range(rdi=expert_ptr, rsi=scratch_ptr, rdx=y_ptr,
;                        xmm0=weight, rcx=r0, r8=r1)
; Fast m==1 2-row down kernel with prefetcht0 lookahead for next Q2_0 rows.
; ============================================================================
eng_q2_dn_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                     ; [rsp+32] = weight, [rsp+0] = r1
    mov     [rsp + 0], r8
    vmovss  [rsp + 32], xmm0

    vmovdqa xmm10, [rel shuf_b0]
    vmovdqa xmm11, [rel shuf_b1]
    vmovdqa xmm12, [rel w_shift_mul]
    vmovdqa xmm13, [rel i_mask3]

    imul    rax, rcx, Q2_DN_ROW_B
    lea     r12, [rdi + Q2_GU_TOTAL_B]
    add     r12, rax                    ; down_ptr (row r0)
    lea     r13, [r12 + Q2_DN_ROW_B]   ; down_ptr (row r0 + 1)
    lea     r14, [rsi + ENG_SCR_H_OFF]  ; h_buf
    lea     rbp, [rsi + ENG_SCR_XSUM_OFF] ; hsum_ptr
    mov     r15, rdx                    ; y_ptr
    mov     rbx, rcx                    ; r = r0, r0+2, ..., r1 - 2

.dn_row_lp:
    cmp     rbx, [rsp + 0]
    jae     .dn_done

    prefetcht0 [r12 + Q2_DN_ROW_B*2 + Q2_DN_QBYTES]
    prefetcht0 [r13 + Q2_DN_ROW_B*2 + Q2_DN_QBYTES]

    vxorps      xmm14, xmm14, xmm14     ; row_acc_0 = 0.0
    vxorps      xmm15, xmm15, xmm15     ; row_acc_1 = 0.0
    xor         r8d, r8d                ; bi = 0 .. 17

.dn_blk_lp:
    cmp         r8d, Q2_DN_NB
    jae         .dn_row_store

    mov         r9, r8
    shl         r9, 4                   ; bi * 16
    test        r8d, 3
    jnz         .dn_no_pf
    prefetcht0  [r12 + r9 + Q2_DN_ROW_B*2]
    prefetcht0  [r13 + r9 + Q2_DN_ROW_B*2]
.dn_no_pf:
    vmovdqu     xmm6, [r12 + r9]        ; 16 B quants for row r
    vmovdqu     xmm7, [r13 + r9]        ; 16 B quants for row r + 1

    mov         r9, r8
    shl         r9, 8                   ; bi * 256
    lea         r11, [r14 + r9]         ; &h[bi*64]

    vxorps      ymm8, ymm8, ymm8        ; blk_acc_0
    vxorps      ymm9, ymm9, ymm9        ; blk_acc_1

%assign __k 0
%rep 8
    vmovups     ymm5, [r11 + __k*32]

    vpshufb     xmm0, xmm6, xmm10
    vpshufb     xmm1, xmm6, xmm11
    vpshufb     xmm2, xmm7, xmm10
    vpshufb     xmm3, xmm7, xmm11

    vpmullw     xmm0, xmm0, xmm12
    vpmullw     xmm1, xmm1, xmm12
    vpmullw     xmm2, xmm2, xmm12
    vpmullw     xmm3, xmm3, xmm12

    vpsrld      xmm0, xmm0, 6
    vpsrld      xmm1, xmm1, 6
    vpsrld      xmm2, xmm2, 6
    vpsrld      xmm3, xmm3, 6

    vpand       xmm0, xmm0, xmm13
    vpand       xmm1, xmm1, xmm13
    vpand       xmm2, xmm2, xmm13
    vpand       xmm3, xmm3, xmm13

    vinsertf128 ymm0, ymm0, xmm1, 1
    vinsertf128 ymm2, ymm2, xmm3, 1
    vcvtdq2ps   ymm0, ymm0
    vcvtdq2ps   ymm2, ymm2

    vmulps      ymm0, ymm0, ymm5
    vmulps      ymm2, ymm2, ymm5
    vaddps      ymm8, ymm8, ymm0
    vaddps      ymm9, ymm9, ymm2
%if __k < 7
    vpsrldq     xmm6, xmm6, 2
    vpsrldq     xmm7, xmm7, 2
%endif
%assign __k __k + 1
%endrep

    ; Horizontal sum blk_acc_0 -> xmm4
    vextractf128 xmm0, ymm8, 1
    vaddps      xmm4, xmm8, xmm0
    vhaddps     xmm4, xmm4, xmm4
    vhaddps     xmm4, xmm4, xmm4
    vsubss      xmm4, xmm4, [rbp + r8*4]
    movzx       eax, word [r12 + Q2_DN_QBYTES + r8*2]
    call        eng_fp16_to_f32
    vmulss      xmm4, xmm4, xmm0
    vaddss      xmm14, xmm14, xmm4

    ; Horizontal sum blk_acc_1 -> xmm4
    vextractf128 xmm0, ymm9, 1
    vaddps      xmm4, xmm9, xmm0
    vhaddps     xmm4, xmm4, xmm4
    vhaddps     xmm4, xmm4, xmm4
    vsubss      xmm4, xmm4, [rbp + r8*4]
    movzx       eax, word [r13 + Q2_DN_QBYTES + r8*2]
    call        eng_fp16_to_f32
    vmulss      xmm4, xmm4, xmm0
    vaddss      xmm15, xmm15, xmm4

    inc         r8d
    jmp         .dn_blk_lp

.dn_row_store:
    vmovss      xmm0, [rsp + 32]        ; weight
    vmulss      xmm14, xmm14, xmm0
    vmulss      xmm15, xmm15, xmm0
    vaddss      xmm14, xmm14, [r15 + rbx*4]
    vaddss      xmm15, xmm15, [r15 + rbx*4 + 4]
    vmovss      [r15 + rbx*4], xmm14
    vmovss      [r15 + rbx*4 + 4], xmm15

    add         r12, Q2_DN_ROW_B * 2
    add         r13, Q2_DN_ROW_B * 2
    add         rbx, 2
    jmp         .dn_row_lp

.dn_done:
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
; Internal: eng_q2_precompute_blk_sum1p5(rdi = x_ptr, rsi = out_sum, edx = n_blocks)
; For each block bi = 0..n_blocks-1, computes:
;   out_sum[bi] = 1.5f * sum_{i=0..63} x_ptr[bi*64 + i]
; ============================================================================
eng_q2_precompute_blk_sum1p5:
    vmovss      xmm4, [rel f_1p5]
    xor         ecx, ecx
.blk_lp:
    cmp         ecx, edx
    jae         .done
    mov         rax, rcx
    shl         rax, 8                  ; bi * 256 bytes (64 floats)
    vmovups     ymm0, [rdi + rax]
    vmovups     ymm1, [rdi + rax + 32]
    vaddps      ymm0, ymm0, [rdi + rax + 64]
    vaddps      ymm1, ymm1, [rdi + rax + 96]
    vaddps      ymm0, ymm0, [rdi + rax + 128]
    vaddps      ymm1, ymm1, [rdi + rax + 160]
    vaddps      ymm0, ymm0, [rdi + rax + 192]
    vaddps      ymm1, ymm1, [rdi + rax + 224]
    vaddps      ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0
    vmulss      xmm0, xmm0, xmm4
    vmovss      [rsi + rcx*4], xmm0
    inc         ecx
    jmp         .blk_lp
.done:
    ret

; ============================================================================

; ============================================================================
; Internal: ymm0 = eng_safe_tanh_avx1(ymm0)
; Computes tanh(clamp(x, -20.0, 20.0)) strictly in AVX1.
; Clobbers ONLY ymm0..ymm7 (ymm8..ymm15 preserved).
; ============================================================================
eng_safe_tanh_avx1:
    vbroadcastss ymm6, [rel i_abs_mask]
    vbroadcastss ymm7, [rel i_sign_mask]
    vandps      ymm7, ymm0, ymm7        ; sign_x
    vandps      ymm6, ymm0, ymm6        ; |x|
    vbroadcastss ymm1, [rel f_20p0]
    vminps      ymm6, ymm6, ymm1        ; abs_x = min(|x|, 20.0)

    vbroadcastss ymm1, [rel f_neg2]
    vmulps      ymm0, ymm6, ymm1        ; -2.0 * abs_x
    call        eng_expf_avx1           ; ymm0 = e = exp(-2 * abs_x) in (0, 1]

    vbroadcastss ymm1, [rel f_one]
    vsubps      ymm2, ymm1, ymm0        ; 1 - e
    vaddps      ymm3, ymm1, ymm0        ; 1 + e
    vdivps      ymm0, ymm2, ymm3        ; |tanh| via exp

    ; Small-x blend (abs_x < 0.03125): abs_x * (1 - abs_x^2 / 3)
    vmulps      ymm2, ymm6, ymm6        ; abs_x^2
    vbroadcastss ymm3, [rel f_neg_third]
    vmulps      ymm2, ymm2, ymm3
    vaddps      ymm2, ymm2, ymm1        ; 1 - abs_x^2 / 3
    vmulps      ymm2, ymm2, ymm6        ; abs_x * (1 - abs_x^2 / 3)

    vbroadcastss ymm3, [rel f_tanh_thresh]
    vcmpps      ymm4, ymm6, ymm3, 1     ; _CMP_LT_OS: abs_x < 0.03125
    vblendvps   ymm0, ymm0, ymm2, ymm4
    vorps       ymm0, ymm0, ymm7        ; restore sign
    ret

; ============================================================================
; Internal: eng_situ_vec_avx1(rdi = g_buf, rsi = u_buf, rdx = h_buf, ecx = n)
; n must be a multiple of 8 (1152).
; SiTU(g, u) = (4.0 * safe_tanh(g * 0.25) * sigmoid(g)) * (25.0 * safe_tanh(u * 0.04))
; ============================================================================
eng_situ_vec_avx1:
    push        rbx
    push        r12
    push        r13
    push        r14
    sub         rsp, 8                  ; 16B aligned before calls

    mov         r12, rdi                ; g_buf
    mov         r13, rsi                ; u_buf
    mov         r14, rdx                ; h_buf
    mov         ebx, ecx
    shl         rbx, 2                  ; n_bytes

    vbroadcastss ymm11, [rel i_abs_mask]
    vbroadcastss ymm12, [rel i_sign_mask]
    vbroadcastss ymm13, [rel f_one]
    vbroadcastss ymm14, [rel f_0p25]
    vbroadcastss ymm15, [rel f_0p04]

    xor         ecx, ecx
.lp:
    cmp         rcx, rbx
    jae         .done

    vmovups     ymm8, [r12 + rcx]       ; g
    vmovups     ymm9, [r13 + rcx]       ; u

    ; sig_g = 1 / (1 + exp(-g)) via overflow-free e = exp(-|g|)
    vandps      ymm0, ymm8, ymm11       ; |g|
    vxorps      ymm0, ymm0, ymm12       ; -|g|
    call        eng_expf_avx1           ; ymm0 = e = exp(-|g|)
    vblendvps   ymm1, ymm13, ymm0, ymm8 ; num = (g < 0) ? e : 1.0
    vaddps      ymm0, ymm0, ymm13       ; 1.0 + e
    vdivps      ymm10, ymm1, ymm0       ; ymm10 = sig_g

    ; gate_a = 4.0 * safe_tanh(g * 0.25) * sig_g
    vmulps      ymm0, ymm8, ymm14
    call        eng_safe_tanh_avx1
    vbroadcastss ymm1, [rel f_4p0]
    vmulps      ymm0, ymm0, ymm1
    vmulps      ymm10, ymm10, ymm0      ; ymm10 = gate_a

    ; up_a = 25.0 * safe_tanh(u * 0.04)
    vmulps      ymm0, ymm9, ymm15
    call        eng_safe_tanh_avx1
    vbroadcastss ymm1, [rel f_25p0]
    vmulps      ymm0, ymm0, ymm1        ; ymm0 = up_a

    ; h = gate_a * up_a
    vmulps      ymm0, ymm10, ymm0
    vmovups     [r14 + rcx], ymm0

    add         rcx, 32
    jmp         .lp

.done:
    add         rsp, 8
    pop         r14
    pop         r13
    pop         r12
    pop         rbx
    ret


section .rodata
align 32
shuf_b0:        db 0, -1, -1, -1,  0, -1, -1, -1,  0, -1, -1, -1,  0, -1, -1, -1
shuf_b1:        db 1, -1, -1, -1,  1, -1, -1, -1,  1, -1, -1, -1,  1, -1, -1, -1
w_shift_mul:    dd 64, 16, 4, 1
i_mask3:        dd 3, 3, 3, 3

align 4
f_one:          dd 1.0
f_1p5:          dd 1.5
f_0p25:         dd 0.25
f_0p04:         dd 0.04
f_4p0:          dd 4.0
f_25p0:         dd 25.0
f_20p0:         dd 20.0
f_neg2:         dd -2.0
f_neg_third:    dd -0.3333333432674408
f_tanh_thresh:  dd 0.03125
i_abs_mask:     dd 0x7FFFFFFF
i_sign_mask:    dd 0x80000000

section .data
align 8
eng_moe_ops_q2_ik2:
    dq Q2_DIM_BYTES
    dq Q2_FFN_BYTES
    dq Q2_XSUM_STRIDE
    dd Q2_GU_N
    dd Q2_GU_N8
    dd Q2_GU_NB
    dd Q2_DN_N
    dd Q2_DN_N2
    dd Q2_DN_NB
    dq eng_q2_precompute_blk_sum1p5
    dq eng_situ_vec_avx1
    dq eng_q2_gu_range
    dq eng_q2_dn_range
    dq eng_q2_gu_range_grp
    dq eng_q2_dn_range_grp

section .note.GNU-stack noalloc noexec nowrite progbits
