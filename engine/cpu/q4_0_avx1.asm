; ============================================================================
; q4_0_avx1.asm — Pure AVX1 Q4_0 MoE Microkernels (R16+R20 Optimizations)
;   - dot8, dot4, dot2, 2-row/4-row + 4-wide branchless SIMD fp16->f32
;   - eng_q4_precompute_blk_sum8, eng_swiglu_vec_avx1
;   - eng_moe_ops_q4_mc5 descriptor for unified engine/cpu/moe_offload.asm
; Strictly AVX1 profile (zero AVX2, zero FMA, zero F16C, zero LUTs)
; ============================================================================

bits 64
default rel

%include "cpu_common.inc"

%define Q4_GU_N                 512
%define Q4_GU_N8                64
%define Q4_GU_NB                64
%define Q4_GU_QBYTES            1024
%define Q4_GU_ROW_B             1152
%define Q4_GU_HALF_B            589824
%define Q4_GU_TOTAL_B           1179648
%define Q4_DN_N                 2048
%define Q4_DN_N2                1024
%define Q4_DN_NB                16
%define Q4_DN_QBYTES            256
%define Q4_DN_ROW_B             288
%define Q4_DIM_BYTES            8192
%define Q4_FFN_BYTES            2048
%define Q4_XSUM_STRIDE          256

extern eng_fp16_to_f32
extern eng_expf_avx1

global eng_q4_row_dot8
global eng_q4_row_dot4
global eng_q4_row_dot2
global eng_q4_gu_range_grp
global eng_q4_dn_range_grp
global eng_q4_gu_range
global eng_q4_dn_range
global eng_q4_precompute_blk_sum8
global eng_swiglu_vec_avx1
global eng_moe_ops_q4_mc5

section .text
; ============================================================================
; Internal: eng_q4_row_dot8(
;     rdi = row_ptr,          (Q4_0 row: qbytes nibbles + n_blocks fp16 scales)
;     rsi = x_ptrs,           (const float *[8])
;     rdx = xsum_ptrs,        (const float *[8])
;     ecx = n_blocks,         (64 for gate_up, 16 for down)
;     r8d = qbytes,           (1024 for gate_up, 256 for down)
;     r9  = prefetch_row_ptr  (next Q4_0 row to prefetcht0)
; ) -> ymm0 = [dot0, dot1, dot2, dot3, dot4, dot5, dot6, dot7]
;
; 100% pure AVX1 (0 AVX2/FMA/F16C): reads each Q4_0 row from RAM ONCE, unpacks
; each 32-weight block ONCE into xmm4/xmm5, accumulates 8 vectors in ymm8..ymm15,
; and converts each block's fp16 scale ONCE.
; ============================================================================
eng_q4_row_dot8:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                     ; 6*8 + 24 + 8 = 80 (16B aligned)

    vmovdqa xmm6, [rel b_mask0f]        ; 16x 0x0F nibble mask

    lea     rbx, [rdi + r8]             ; rbx = scale_ptr (row_ptr + qbytes)
    mov     rbp, rdx                    ; rbp = xsum_ptrs
    mov     [rsp + 0], rcx              ; n_blocks (zero-extended from ecx by caller)
    mov     [rsp + 8], r9               ; prefetch_row_ptr

    ; Prefetch next row's scale block(s)
    prefetcht0 [r9 + r8]
    prefetcht0 [r9 + r8 + 64]

    mov     r11, [rsi + 0]              ; x0
    mov     r12, [rsi + 8]              ; x1
    mov     r13, [rsi + 16]             ; x2
    mov     r14, [rsi + 24]             ; x3
    mov     r15, [rsi + 32]             ; x4
    mov     r9,  [rsi + 40]             ; x5

    vxorps  ymm7, ymm7, ymm7            ; row_acc[0..7]
    xor     r8d, r8d                    ; bi = 0 .. n_blocks - 1

.d8_blk_lp:
    cmp     r8, [rsp + 0]
    jae     .d8_done

    ; Prefetch 1 cache line of next row every 4 blocks (4 * 16B = 64B)
    test    r8d, 3
    jnz     .d8_no_pf
    mov     rax, r8
    shl     rax, 4
    mov     rcx, [rsp + 8]
    prefetcht0 [rcx + rax]
.d8_no_pf:

    ; Compute x6 and x7 pointers for current block (rcx, rdx)
    mov     rax, r8
    shl     rax, 7                      ; bi * 128 bytes (32 floats)
    mov     rcx, [rsi + 48]
    add     rcx, rax                    ; x6 + bi*128
    mov     rdx, [rsi + 56]
    add     rdx, rax                    ; x7 + bi*128

    ; Load 16B nibbles -> sequential uint8 weights w[0..15] in xmm4, w[16..31] in xmm5
    vmovdqu     xmm0, [rdi]
    vpand       xmm1, xmm0, xmm6        ; low nibbles  (even weights w0, w2, ..., w30)
    vpsrlw      xmm0, xmm0, 4
    vpand       xmm0, xmm0, xmm6        ; high nibbles (odd  weights w1, w3, ..., w31)
    vpunpcklbw  xmm4, xmm1, xmm0        ; w[0..15]
    vpunpckhbw  xmm5, xmm1, xmm0        ; w[16..31]

    vxorps  ymm8,  ymm8,  ymm8          ; blk_acc_0
    vxorps  ymm9,  ymm9,  ymm9          ; blk_acc_1
    vxorps  ymm10, ymm10, ymm10         ; blk_acc_2
    vxorps  ymm11, ymm11, ymm11         ; blk_acc_3
    vxorps  ymm12, ymm12, ymm12         ; blk_acc_4
    vxorps  ymm13, ymm13, ymm13         ; blk_acc_5
    vxorps  ymm14, ymm14, ymm14         ; blk_acc_6
    vxorps  ymm15, ymm15, ymm15         ; blk_acc_7

    ; Chunk 0: w[0..7]
    vpmovzxbd   xmm0, xmm4
    vpsrldq     xmm1, xmm4, 4
    vpmovzxbd   xmm1, xmm1
    vinsertf128 ymm0, ymm0, xmm1, 1
    vcvtdq2ps   ymm0, ymm0
    vmulps      ymm1, ymm0, [r11 + 0]
    vaddps      ymm8, ymm8, ymm1
    vmulps      ymm1, ymm0, [r12 + 0]
    vaddps      ymm9, ymm9, ymm1
    vmulps      ymm1, ymm0, [r13 + 0]
    vaddps      ymm10, ymm10, ymm1
    vmulps      ymm1, ymm0, [r14 + 0]
    vaddps      ymm11, ymm11, ymm1
    vmulps      ymm1, ymm0, [r15 + 0]
    vaddps      ymm12, ymm12, ymm1
    vmulps      ymm1, ymm0, [r9 + 0]
    vaddps      ymm13, ymm13, ymm1
    vmulps      ymm1, ymm0, [rcx + 0]
    vaddps      ymm14, ymm14, ymm1
    vmulps      ymm1, ymm0, [rdx + 0]
    vaddps      ymm15, ymm15, ymm1

    ; Chunk 1: w[8..15]
    vpsrldq     xmm4, xmm4, 8
    vpmovzxbd   xmm0, xmm4
    vpsrldq     xmm1, xmm4, 4
    vpmovzxbd   xmm1, xmm1
    vinsertf128 ymm0, ymm0, xmm1, 1
    vcvtdq2ps   ymm0, ymm0
    vmulps      ymm1, ymm0, [r11 + 32]
    vaddps      ymm8, ymm8, ymm1
    vmulps      ymm1, ymm0, [r12 + 32]
    vaddps      ymm9, ymm9, ymm1
    vmulps      ymm1, ymm0, [r13 + 32]
    vaddps      ymm10, ymm10, ymm1
    vmulps      ymm1, ymm0, [r14 + 32]
    vaddps      ymm11, ymm11, ymm1
    vmulps      ymm1, ymm0, [r15 + 32]
    vaddps      ymm12, ymm12, ymm1
    vmulps      ymm1, ymm0, [r9 + 32]
    vaddps      ymm13, ymm13, ymm1
    vmulps      ymm1, ymm0, [rcx + 32]
    vaddps      ymm14, ymm14, ymm1
    vmulps      ymm1, ymm0, [rdx + 32]
    vaddps      ymm15, ymm15, ymm1

    ; Chunk 2: w[16..23]
    vpmovzxbd   xmm0, xmm5
    vpsrldq     xmm1, xmm5, 4
    vpmovzxbd   xmm1, xmm1
    vinsertf128 ymm0, ymm0, xmm1, 1
    vcvtdq2ps   ymm0, ymm0
    vmulps      ymm1, ymm0, [r11 + 64]
    vaddps      ymm8, ymm8, ymm1
    vmulps      ymm1, ymm0, [r12 + 64]
    vaddps      ymm9, ymm9, ymm1
    vmulps      ymm1, ymm0, [r13 + 64]
    vaddps      ymm10, ymm10, ymm1
    vmulps      ymm1, ymm0, [r14 + 64]
    vaddps      ymm11, ymm11, ymm1
    vmulps      ymm1, ymm0, [r15 + 64]
    vaddps      ymm12, ymm12, ymm1
    vmulps      ymm1, ymm0, [r9 + 64]
    vaddps      ymm13, ymm13, ymm1
    vmulps      ymm1, ymm0, [rcx + 64]
    vaddps      ymm14, ymm14, ymm1
    vmulps      ymm1, ymm0, [rdx + 64]
    vaddps      ymm15, ymm15, ymm1

    ; Chunk 3: w[24..31]
    vpsrldq     xmm5, xmm5, 8
    vpmovzxbd   xmm0, xmm5
    vpsrldq     xmm1, xmm5, 4
    vpmovzxbd   xmm1, xmm1
    vinsertf128 ymm0, ymm0, xmm1, 1
    vcvtdq2ps   ymm0, ymm0
    vmulps      ymm1, ymm0, [r11 + 96]
    vaddps      ymm8, ymm8, ymm1
    vmulps      ymm1, ymm0, [r12 + 96]
    vaddps      ymm9, ymm9, ymm1
    vmulps      ymm1, ymm0, [r13 + 96]
    vaddps      ymm10, ymm10, ymm1
    vmulps      ymm1, ymm0, [r14 + 96]
    vaddps      ymm11, ymm11, ymm1
    vmulps      ymm1, ymm0, [r15 + 96]
    vaddps      ymm12, ymm12, ymm1
    vmulps      ymm1, ymm0, [r9 + 96]
    vaddps      ymm13, ymm13, ymm1
    vmulps      ymm1, ymm0, [rcx + 96]
    vaddps      ymm14, ymm14, ymm1
    vmulps      ymm1, ymm0, [rdx + 96]
    vaddps      ymm15, ymm15, ymm1

    ; Packed horizontal sum of ymm8..ymm11 -> xmm2 = [s0, s1, s2, s3]
    vextractf128 xmm0, ymm8, 1
    vaddps      xmm8, xmm8, xmm0
    vextractf128 xmm0, ymm9, 1
    vaddps      xmm9, xmm9, xmm0
    vextractf128 xmm0, ymm10, 1
    vaddps      xmm10, xmm10, xmm0
    vextractf128 xmm0, ymm11, 1
    vaddps      xmm11, xmm11, xmm0
    vhaddps     xmm8, xmm8, xmm9
    vhaddps     xmm10, xmm10, xmm11
    vhaddps     xmm2, xmm8, xmm10

    ; Packed horizontal sum of ymm12..ymm15 -> xmm3 = [s4, s5, s6, s7]
    vextractf128 xmm0, ymm12, 1
    vaddps      xmm12, xmm12, xmm0
    vextractf128 xmm0, ymm13, 1
    vaddps      xmm13, xmm13, xmm0
    vextractf128 xmm0, ymm14, 1
    vaddps      xmm14, xmm14, xmm0
    vextractf128 xmm0, ymm15, 1
    vaddps      xmm15, xmm15, xmm0
    vhaddps     xmm12, xmm12, xmm13
    vhaddps     xmm14, xmm14, xmm15
    vhaddps     xmm3, xmm12, xmm14

    vinsertf128 ymm2, ymm2, xmm3, 1     ; ymm2 = [s0..s7]

    ; Convert fp16 block scale ONCE and broadcast to all 8 lanes of ymm1
    movzx       eax, word [rbx + r8*2]
    call        eng_fp16_to_f32         ; xmm0 = d (clobbers eax, ecx, edx, r10d, xmm0)
    vshufps     xmm1, xmm0, xmm0, 0
    vinsertf128 ymm1, ymm1, xmm1, 1     ; ymm1 = [d x 8]

    ; Gather xsum[0..7][bi] into ymm0
    mov         rax, [rbp + 0]
    vmovss      xmm0, [rax + r8*4]
    mov         rax, [rbp + 8]
    vinsertps   xmm0, xmm0, [rax + r8*4], 0x10
    mov         rax, [rbp + 16]
    vinsertps   xmm0, xmm0, [rax + r8*4], 0x20
    mov         rax, [rbp + 24]
    vinsertps   xmm0, xmm0, [rax + r8*4], 0x30

    mov         rax, [rbp + 32]
    vmovss      xmm3, [rax + r8*4]
    mov         rax, [rbp + 40]
    vinsertps   xmm3, xmm3, [rax + r8*4], 0x10
    mov         rax, [rbp + 48]
    vinsertps   xmm3, xmm3, [rax + r8*4], 0x20
    mov         rax, [rbp + 56]
    vinsertps   xmm3, xmm3, [rax + r8*4], 0x30

    vinsertf128 ymm0, ymm0, xmm3, 1

    vsubps      ymm2, ymm2, ymm0
    vmulps      ymm2, ymm2, ymm1
    vaddps      ymm7, ymm7, ymm2

    add         rdi, 16
    add         r11, 128
    add         r12, 128
    add         r13, 128
    add         r14, 128
    add         r15, 128
    add         r9,  128
    inc         r8
    jmp         .d8_blk_lp

.d8_done:
    vmovaps     ymm0, ymm7
    add         rsp, 24
    pop         r15
    pop         r14
    pop         r13
    pop         r12
    pop         rbp
    pop         rbx
    ret

; ============================================================================
; Internal: eng_q4_row_dot4(
;     rdi = row_ptr,          (Q4_0 row: qbytes nibbles + n_blocks fp16 scales)
;     rsi = x_ptrs,           (const float *[4])
;     rdx = xsum_ptrs,        (const float *[4])
;     ecx = n_blocks,         (64 for gate_up, 16 for down)
;     r8d = qbytes,           (1024 for gate_up, 256 for down)
;     r9  = prefetch_row_ptr  (next Q4_0 row to prefetcht0)
; ) -> xmm0 = [dot0, dot1, dot2, dot3]
;
; Unpacks each 32-weight Q4_0 block ONCE into sequential bytes in xmm6/xmm8,
; converts 8 weights at a time into ymm0 and multiplies-accumulates against 4
; input vectors in ymm2..ymm5 with ZERO register spills.
; Converts each block's fp16 scale ONCE and applies to all 4 vectors packed.
; ============================================================================
eng_q4_row_dot4:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    vmovdqa xmm10, [rel b_mask0f]       ; 16x 0x0F nibble mask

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

    ; Load 16B nibbles -> sequential uint8 weights w[0..15] in xmm6, w[16..31] in xmm8
    vmovdqu     xmm0, [rdi]
    vpand       xmm1, xmm0, xmm10       ; low nibbles  (even weights w0, w2, ..., w30)
    vpsrlw      xmm0, xmm0, 4
    vpand       xmm0, xmm0, xmm10       ; high nibbles (odd  weights w1, w3, ..., w31)
    vpunpcklbw  xmm6, xmm1, xmm0        ; w[0..15]
    vpunpckhbw  xmm8, xmm1, xmm0        ; w[16..31]

    vxorps  ymm2, ymm2, ymm2            ; blk_acc_0
    vxorps  ymm3, ymm3, ymm3            ; blk_acc_1
    vxorps  ymm4, ymm4, ymm4            ; blk_acc_2
    vxorps  ymm5, ymm5, ymm5            ; blk_acc_3

    ; Chunk 0: w[0..7]
    vpmovzxbd   xmm0, xmm6
    vpsrldq     xmm1, xmm6, 4
    vpmovzxbd   xmm1, xmm1
    vinsertf128 ymm0, ymm0, xmm1, 1
    vcvtdq2ps   ymm0, ymm0
    vmulps      ymm1, ymm0, [r11 + 0]
    vaddps      ymm2, ymm2, ymm1
    vmulps      ymm1, ymm0, [r12 + 0]
    vaddps      ymm3, ymm3, ymm1
    vmulps      ymm1, ymm0, [r13 + 0]
    vaddps      ymm4, ymm4, ymm1
    vmulps      ymm1, ymm0, [r14 + 0]
    vaddps      ymm5, ymm5, ymm1

    ; Chunk 1: w[8..15]
    vpsrldq     xmm6, xmm6, 8
    vpmovzxbd   xmm0, xmm6
    vpsrldq     xmm1, xmm6, 4
    vpmovzxbd   xmm1, xmm1
    vinsertf128 ymm0, ymm0, xmm1, 1
    vcvtdq2ps   ymm0, ymm0
    vmulps      ymm1, ymm0, [r11 + 32]
    vaddps      ymm2, ymm2, ymm1
    vmulps      ymm1, ymm0, [r12 + 32]
    vaddps      ymm3, ymm3, ymm1
    vmulps      ymm1, ymm0, [r13 + 32]
    vaddps      ymm4, ymm4, ymm1
    vmulps      ymm1, ymm0, [r14 + 32]
    vaddps      ymm5, ymm5, ymm1

    ; Chunk 2: w[16..23]
    vpmovzxbd   xmm0, xmm8
    vpsrldq     xmm1, xmm8, 4
    vpmovzxbd   xmm1, xmm1
    vinsertf128 ymm0, ymm0, xmm1, 1
    vcvtdq2ps   ymm0, ymm0
    vmulps      ymm1, ymm0, [r11 + 64]
    vaddps      ymm2, ymm2, ymm1
    vmulps      ymm1, ymm0, [r12 + 64]
    vaddps      ymm3, ymm3, ymm1
    vmulps      ymm1, ymm0, [r13 + 64]
    vaddps      ymm4, ymm4, ymm1
    vmulps      ymm1, ymm0, [r14 + 64]
    vaddps      ymm5, ymm5, ymm1

    ; Chunk 3: w[24..31]
    vpsrldq     xmm8, xmm8, 8
    vpmovzxbd   xmm0, xmm8
    vpsrldq     xmm1, xmm8, 4
    vpmovzxbd   xmm1, xmm1
    vinsertf128 ymm0, ymm0, xmm1, 1
    vcvtdq2ps   ymm0, ymm0
    vmulps      ymm1, ymm0, [r11 + 96]
    vaddps      ymm2, ymm2, ymm1
    vmulps      ymm1, ymm0, [r12 + 96]
    vaddps      ymm3, ymm3, ymm1
    vmulps      ymm1, ymm0, [r13 + 96]
    vaddps      ymm4, ymm4, ymm1
    vmulps      ymm1, ymm0, [r14 + 96]
    vaddps      ymm5, ymm5, ymm1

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
    add         r11, 128
    add         r12, 128
    add         r13, 128
    add         r14, 128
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
; Internal: eng_q4_row_dot2(
;     rdi = row_ptr,
;     rsi = x_ptrs,           (const float *[2])
;     rdx = xsum_ptrs,        (const float *[2])
;     ecx = n_blocks,
;     r8d = qbytes,
;     r9  = prefetch_row_ptr
; ) -> xmm0 = [dot0, dot1, ?, ?]
; ============================================================================
eng_q4_row_dot2:
    push    rbx
    push    rbp
    push    r12
    push    r15

    vmovdqa xmm10, [rel b_mask0f]       ; 16x 0x0F nibble mask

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

    vmovdqu     xmm0, [rdi]
    vpand       xmm1, xmm0, xmm10
    vpsrlw      xmm0, xmm0, 4
    vpand       xmm0, xmm0, xmm10
    vpunpcklbw  xmm6, xmm1, xmm0        ; w[0..15]
    vpunpckhbw  xmm8, xmm1, xmm0        ; w[16..31]

    vxorps  ymm2, ymm2, ymm2            ; blk_acc_0
    vxorps  ymm3, ymm3, ymm3            ; blk_acc_1

    ; Chunk 0: w[0..7]
    vpmovzxbd   xmm0, xmm6
    vpsrldq     xmm1, xmm6, 4
    vpmovzxbd   xmm1, xmm1
    vinsertf128 ymm0, ymm0, xmm1, 1
    vcvtdq2ps   ymm0, ymm0
    vmulps      ymm1, ymm0, [r11 + 0]
    vaddps      ymm2, ymm2, ymm1
    vmulps      ymm1, ymm0, [r12 + 0]
    vaddps      ymm3, ymm3, ymm1

    ; Chunk 1: w[8..15]
    vpsrldq     xmm6, xmm6, 8
    vpmovzxbd   xmm0, xmm6
    vpsrldq     xmm1, xmm6, 4
    vpmovzxbd   xmm1, xmm1
    vinsertf128 ymm0, ymm0, xmm1, 1
    vcvtdq2ps   ymm0, ymm0
    vmulps      ymm1, ymm0, [r11 + 32]
    vaddps      ymm2, ymm2, ymm1
    vmulps      ymm1, ymm0, [r12 + 32]
    vaddps      ymm3, ymm3, ymm1

    ; Chunk 2: w[16..23]
    vpmovzxbd   xmm0, xmm8
    vpsrldq     xmm1, xmm8, 4
    vpmovzxbd   xmm1, xmm1
    vinsertf128 ymm0, ymm0, xmm1, 1
    vcvtdq2ps   ymm0, ymm0
    vmulps      ymm1, ymm0, [r11 + 64]
    vaddps      ymm2, ymm2, ymm1
    vmulps      ymm1, ymm0, [r12 + 64]
    vaddps      ymm3, ymm3, ymm1

    ; Chunk 3: w[24..31]
    vpsrldq     xmm8, xmm8, 8
    vpmovzxbd   xmm0, xmm8
    vpsrldq     xmm1, xmm8, 4
    vpmovzxbd   xmm1, xmm1
    vinsertf128 ymm0, ymm0, xmm1, 1
    vcvtdq2ps   ymm0, ymm0
    vmulps      ymm1, ymm0, [r11 + 96]
    vaddps      ymm2, ymm2, ymm1
    vmulps      ymm1, ymm0, [r12 + 96]
    vaddps      ymm3, ymm3, ymm1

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
    add         r11, 128
    add         r12, 128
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
; Internal: eng_q4_gu_range_grp(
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
eng_q4_gu_range_grp:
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
    imul    rax, rax, Q4_DIM_BYTES
    add     rax, rdx
    mov     [rsp + r10*8], rax
    imul    rax, r11, Q4_XSUM_STRIDE
    lea     rax, [rcx + rax + ENG_SCR_XSUM_OFF]
    mov     [rsp + 64 + r10*8], rax
    inc     r10
    jmp     .gug_prep_lp
.gug_prep_done:

    imul    rax, r8, Q4_GU_ROW_B
    lea     r12, [rdi + rax]            ; g_row_ptr = expert_ptr + r0 * 1152
    lea     r13, [r12 + Q4_GU_HALF_B]  ; u_row_ptr = g_row_ptr + 512 * 1152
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
    mov     ebp, Q4_GU_ROW_B
.gug_pf_zero:
    ; --- Gate row: single pass via dot2 (m<=2), dot4 (m<=4), or dot8 (m=5..8) ---
    mov     rdi, r12
    lea     rsi, [rsp + 0]
    lea     rdx, [rsp + 64]
    mov     ecx, Q4_GU_NB
    mov     r8d, Q4_GU_QBYTES
    lea     r9,  [r12 + rbp]
    mov     r14, [rsp + 136]            ; m
    cmp     r14, 4
    ja      .gug_g_dot8
    cmp     r14, 2
    jbe     .gug_g0_dot2
    call    eng_q4_row_dot4
    jmp     .gug_g0_store
.gug_g0_dot2:
    call    eng_q4_row_dot2
.gug_g0_store:
    lea     rax, [r15 + ENG_SCR_G_OFF + rbx*4]
    vmovss  [rax], xmm0
    vshufps xmm1, xmm0, xmm0, 1
    vmovss  [rax + Q4_FFN_BYTES], xmm1
    cmp     r14, 3
    jb      .gug_g_done
    vshufps xmm1, xmm0, xmm0, 2
    vmovss  [rax + Q4_FFN_BYTES*2], xmm1
    cmp     r14, 4
    jb      .gug_g_done
    vshufps xmm1, xmm0, xmm0, 3
    vmovss  [rax + Q4_FFN_BYTES*3], xmm1
    jmp     .gug_g_done

.gug_g_dot8:
    call    eng_q4_row_dot8
    lea     rax, [r15 + ENG_SCR_G_OFF + rbx*4]
    vmovss  [rax], xmm0
    vshufps xmm1, xmm0, xmm0, 1
    vmovss  [rax + Q4_FFN_BYTES], xmm1
    vshufps xmm1, xmm0, xmm0, 2
    vmovss  [rax + Q4_FFN_BYTES*2], xmm1
    vshufps xmm1, xmm0, xmm0, 3
    vmovss  [rax + Q4_FFN_BYTES*3], xmm1
    vextractf128 xmm0, ymm0, 1
    lea     rax, [r15 + ENG_SCR_G_OFF + Q4_FFN_BYTES*4 + rbx*4]
    vmovss  [rax], xmm0
    cmp     r14, 6
    jb      .gug_g_done
    vshufps xmm1, xmm0, xmm0, 1
    vmovss  [rax + Q4_FFN_BYTES], xmm1
    cmp     r14, 7
    jb      .gug_g_done
    vshufps xmm1, xmm0, xmm0, 2
    vmovss  [rax + Q4_FFN_BYTES*2], xmm1
    cmp     r14, 8
    jb      .gug_g_done
    vshufps xmm1, xmm0, xmm0, 3
    vmovss  [rax + Q4_FFN_BYTES*3], xmm1
.gug_g_done:

    ; --- Up row: single pass via dot2 (m<=2), dot4 (m<=4), or dot8 (m=5..8) ---
    mov     rdi, r13
    lea     rsi, [rsp + 0]
    lea     rdx, [rsp + 64]
    mov     ecx, Q4_GU_NB
    mov     r8d, Q4_GU_QBYTES
    lea     r9,  [r13 + rbp]
    cmp     r14, 4
    ja      .gug_u_dot8
    cmp     r14, 2
    jbe     .gug_u0_dot2
    call    eng_q4_row_dot4
    jmp     .gug_u0_store
.gug_u0_dot2:
    call    eng_q4_row_dot2
.gug_u0_store:
    lea     rax, [r15 + ENG_SCR_U_OFF + rbx*4]
    vmovss  [rax], xmm0
    vshufps xmm1, xmm0, xmm0, 1
    vmovss  [rax + Q4_FFN_BYTES], xmm1
    cmp     r14, 3
    jb      .gug_u_done
    vshufps xmm1, xmm0, xmm0, 2
    vmovss  [rax + Q4_FFN_BYTES*2], xmm1
    cmp     r14, 4
    jb      .gug_u_done
    vshufps xmm1, xmm0, xmm0, 3
    vmovss  [rax + Q4_FFN_BYTES*3], xmm1
    jmp     .gug_u_done

.gug_u_dot8:
    call    eng_q4_row_dot8
    lea     rax, [r15 + ENG_SCR_U_OFF + rbx*4]
    vmovss  [rax], xmm0
    vshufps xmm1, xmm0, xmm0, 1
    vmovss  [rax + Q4_FFN_BYTES], xmm1
    vshufps xmm1, xmm0, xmm0, 2
    vmovss  [rax + Q4_FFN_BYTES*2], xmm1
    vshufps xmm1, xmm0, xmm0, 3
    vmovss  [rax + Q4_FFN_BYTES*3], xmm1
    vextractf128 xmm0, ymm0, 1
    lea     rax, [r15 + ENG_SCR_U_OFF + Q4_FFN_BYTES*4 + rbx*4]
    vmovss  [rax], xmm0
    cmp     r14, 6
    jb      .gug_u_done
    vshufps xmm1, xmm0, xmm0, 1
    vmovss  [rax + Q4_FFN_BYTES], xmm1
    cmp     r14, 7
    jb      .gug_u_done
    vshufps xmm1, xmm0, xmm0, 2
    vmovss  [rax + Q4_FFN_BYTES*2], xmm1
    cmp     r14, 8
    jb      .gug_u_done
    vshufps xmm1, xmm0, xmm0, 3
    vmovss  [rax + Q4_FFN_BYTES*3], xmm1
.gug_u_done:

    add     r12, Q4_GU_ROW_B
    add     r13, Q4_GU_ROW_B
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
; Internal: eng_q4_dn_range_grp(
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
eng_q4_dn_range_grp:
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
    imul    rax, r11, Q4_FFN_BYTES
    lea     rax, [rdx + rax + ENG_SCR_H_OFF]
    mov     [rsp + r10*8], rax
    imul    rax, r11, Q4_XSUM_STRIDE
    lea     rax, [rdx + rax + ENG_SCR_XSUM_OFF]
    mov     [rsp + 64 + r10*8], rax
    movzx   eax, byte [rsi + ENG_GRP_B_IDX + r11]
    imul    rax, rax, Q4_DIM_BYTES
    add     rax, rcx
    mov     [rsp + 128 + r10*8], rax
    inc     r10
    jmp     .dng_prep_lp
.dng_prep_done:

    imul    rax, r8, Q4_DN_ROW_B
    lea     r12, [rdi + Q4_GU_TOTAL_B]
    add     r12, rax                    ; dn_row_ptr = down + r0 * 288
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
    mov     ebp, Q4_DN_ROW_B
.dng_pf_zero:
    ; --- Down row: single pass via dot2 (m<=2), dot4 (m<=4), or dot8 (m=5..8) ---
    mov     rdi, r12
    lea     rsi, [rsp + 0]
    lea     rdx, [rsp + 64]
    mov     ecx, Q4_DN_NB
    mov     r8d, Q4_DN_QBYTES
    lea     r9,  [r12 + rbp]
    cmp     r14, 4
    ja      .dng_dot8
    cmp     r14, 2
    jbe     .dng_t0_dot2
    call    eng_q4_row_dot4
    jmp     .dng_t0_accum
.dng_t0_dot2:
    call    eng_q4_row_dot2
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
    jmp     .dng_next_row

.dng_dot8:
    call    eng_q4_row_dot8
    vextractf128 xmm3, ymm0, 1
    vmulps  xmm0, xmm0, [r13 + ENG_GRP_WEIGHT]
    mov     rax, [rsp + 128]
    vaddss  xmm1, xmm0, [rax + rbx*4]
    vmovss  [rax + rbx*4], xmm1

    vshufps xmm2, xmm0, xmm0, 1
    mov     rax, [rsp + 136]
    vaddss  xmm1, xmm2, [rax + rbx*4]
    vmovss  [rax + rbx*4], xmm1

    vshufps xmm2, xmm0, xmm0, 2
    mov     rax, [rsp + 144]
    vaddss  xmm1, xmm2, [rax + rbx*4]
    vmovss  [rax + rbx*4], xmm1

    vshufps xmm2, xmm0, xmm0, 3
    mov     rax, [rsp + 152]
    vaddss  xmm1, xmm2, [rax + rbx*4]
    vmovss  [rax + rbx*4], xmm1

    vmulps  xmm0, xmm3, [r13 + ENG_GRP_WEIGHT + 16]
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
    add     r12, Q4_DN_ROW_B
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
; Internal: eng_q4_gu_range(rdi=expert_ptr, rsi=x_ptr, rdx=scratch_ptr, rcx=r0, r8=r1)
; Fast m==1 2-row-unrolled fused gate_up kernel (4 Q4_0 rows in parallel:
; g[r], u[r], g[r+1], u[r+1]), sharing L1 x loads, 4-wide AVX1 horizontal sum,
; 4-wide branchless AVX1 fp16->f32, and prefetcht0 2-cache-line lookahead.
; ============================================================================
eng_q4_gu_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                     ; [rsp+0] = r1, [rsp+8..23] = slow fp16 tmp
    mov     [rsp + 0], r8

    vmovdqa xmm14, [rel b_mask0f]       ; 16x 0x0F nibble mask

    imul    rax, rcx, Q4_GU_ROW_B
    lea     r12, [rdi + rax]            ; g0_ptr = expert_ptr + r0 * 1152
    lea     r13, [r12 + Q4_GU_HALF_B]  ; u0_ptr = g0_ptr + 512 * 1152
    mov     r14, rsi                    ; x_ptr
    mov     r15, rdx                    ; scratch_ptr
    lea     rbp, [r15 + ENG_SCR_XSUM_OFF] ; xsum_ptr
    mov     rbx, rcx                    ; r = r0 .. r1 - 1

    ; 2-row unrolled main loop (g0, u0, g1, u1 -> 4 Q4_0 rows sharing x)
    lea     rsi, [r12 + Q4_GU_ROW_B]   ; g1_ptr
    lea     rdi, [r13 + Q4_GU_ROW_B]   ; u1_ptr

.gu2_row_lp:
    lea     rax, [rbx + 2]
    cmp     rax, [rsp + 0]
    ja      .gu_tail_row_lp

    ; Prefetch next pair's scale lines (128 B = 2 cache lines per row)
    prefetcht0 [r12 + Q4_GU_ROW_B*2 + Q4_GU_QBYTES]
    prefetcht0 [r12 + Q4_GU_ROW_B*2 + Q4_GU_QBYTES + 64]
    prefetcht0 [r13 + Q4_GU_ROW_B*2 + Q4_GU_QBYTES]
    prefetcht0 [r13 + Q4_GU_ROW_B*2 + Q4_GU_QBYTES + 64]
    prefetcht0 [rsi + Q4_GU_ROW_B*2 + Q4_GU_QBYTES]
    prefetcht0 [rsi + Q4_GU_ROW_B*2 + Q4_GU_QBYTES + 64]
    prefetcht0 [rdi + Q4_GU_ROW_B*2 + Q4_GU_QBYTES]
    prefetcht0 [rdi + Q4_GU_ROW_B*2 + Q4_GU_QBYTES + 64]

    vxorps  xmm15, xmm15, xmm15         ; [acc_g0, acc_u0, acc_g1, acc_u1] = 0
    xor     r8d, r8d                    ; bi = 0 .. 63

.gu2_blk_lp:
    cmp     r8d, Q4_GU_NB
    jae     .gu2_row_store

    mov     r9, r8
    shl     r9, 4                       ; bi * 16 (quant byte offset)
    test    r8d, 3
    jnz     .gu2_no_pf
    ; Prefetch 2 cache lines (8 blocks) ahead in current 4 rows
    prefetcht0 [r12 + r9 + 128]
    prefetcht0 [r13 + r9 + 128]
    prefetcht0 [rsi + r9 + 128]
    prefetcht0 [rdi + r9 + 128]
.gu2_no_pf:
    mov     r11, r8
    shl     r11, 7                      ; bi * 128 (32 floats in x)
    add     r11, r14                    ; &x[bi*32]

    vxorps  ymm8,  ymm8,  ymm8          ; blk_acc_g0
    vxorps  ymm9,  ymm9,  ymm9          ; blk_acc_u0
    vxorps  ymm10, ymm10, ymm10         ; blk_acc_g1
    vxorps  ymm11, ymm11, ymm11         ; blk_acc_u1

    ; --- Half 0: bytes [0..7] -> weights w[0..15] for all 4 rows ---
    vmovq       xmm6,  [r12 + r9]
    vpand       xmm1,  xmm6, xmm14
    vpsrlw      xmm6,  xmm6, 4
    vpand       xmm6,  xmm6, xmm14
    vpunpcklbw  xmm6,  xmm1, xmm6       ; g0 w[0..15]

    vmovq       xmm7,  [r13 + r9]
    vpand       xmm1,  xmm7, xmm14
    vpsrlw      xmm7,  xmm7, 4
    vpand       xmm7,  xmm7, xmm14
    vpunpcklbw  xmm7,  xmm1, xmm7       ; u0 w[0..15]

    vmovq       xmm12, [rsi + r9]
    vpand       xmm1,  xmm12, xmm14
    vpsrlw      xmm12, xmm12, 4
    vpand       xmm12, xmm12, xmm14
    vpunpcklbw  xmm12, xmm1, xmm12      ; g1 w[0..15]

    vmovq       xmm13, [rdi + r9]
    vpand       xmm1,  xmm13, xmm14
    vpsrlw      xmm13, xmm13, 4
    vpand       xmm13, xmm13, xmm14
    vpunpcklbw  xmm13, xmm1, xmm13      ; u1 w[0..15]

    ; Chunk 0: w[0..7] sharing ymm5 = x[0..7]
    vmovups     ymm5, [r11 + 0]
    vpmovzxbd   xmm0, xmm6
    vpsrldq     xmm1, xmm6, 4
    vpmovzxbd   xmm1, xmm1
    vinsertf128 ymm0, ymm0, xmm1, 1
    vcvtdq2ps   ymm0, ymm0
    vmulps      ymm0, ymm0, ymm5
    vaddps      ymm8, ymm8, ymm0

    vpmovzxbd   xmm2, xmm7
    vpsrldq     xmm3, xmm7, 4
    vpmovzxbd   xmm3, xmm3
    vinsertf128 ymm2, ymm2, xmm3, 1
    vcvtdq2ps   ymm2, ymm2
    vmulps      ymm2, ymm2, ymm5
    vaddps      ymm9, ymm9, ymm2

    vpmovzxbd   xmm0, xmm12
    vpsrldq     xmm1, xmm12, 4
    vpmovzxbd   xmm1, xmm1
    vinsertf128 ymm0, ymm0, xmm1, 1
    vcvtdq2ps   ymm0, ymm0
    vmulps      ymm0, ymm0, ymm5
    vaddps      ymm10, ymm10, ymm0

    vpmovzxbd   xmm2, xmm13
    vpsrldq     xmm3, xmm13, 4
    vpmovzxbd   xmm3, xmm3
    vinsertf128 ymm2, ymm2, xmm3, 1
    vcvtdq2ps   ymm2, ymm2
    vmulps      ymm2, ymm2, ymm5
    vaddps      ymm11, ymm11, ymm2

    ; Chunk 1: w[8..15] sharing ymm5 = x[8..15]
    vmovups     ymm5, [r11 + 32]
    vpsrldq     xmm6,  xmm6,  8
    vpsrldq     xmm7,  xmm7,  8
    vpsrldq     xmm12, xmm12, 8
    vpsrldq     xmm13, xmm13, 8

    vpmovzxbd   xmm0, xmm6
    vpsrldq     xmm1, xmm6, 4
    vpmovzxbd   xmm1, xmm1
    vinsertf128 ymm0, ymm0, xmm1, 1
    vcvtdq2ps   ymm0, ymm0
    vmulps      ymm0, ymm0, ymm5
    vaddps      ymm8, ymm8, ymm0

    vpmovzxbd   xmm2, xmm7
    vpsrldq     xmm3, xmm7, 4
    vpmovzxbd   xmm3, xmm3
    vinsertf128 ymm2, ymm2, xmm3, 1
    vcvtdq2ps   ymm2, ymm2
    vmulps      ymm2, ymm2, ymm5
    vaddps      ymm9, ymm9, ymm2

    vpmovzxbd   xmm0, xmm12
    vpsrldq     xmm1, xmm12, 4
    vpmovzxbd   xmm1, xmm1
    vinsertf128 ymm0, ymm0, xmm1, 1
    vcvtdq2ps   ymm0, ymm0
    vmulps      ymm0, ymm0, ymm5
    vaddps      ymm10, ymm10, ymm0

    vpmovzxbd   xmm2, xmm13
    vpsrldq     xmm3, xmm13, 4
    vpmovzxbd   xmm3, xmm3
    vinsertf128 ymm2, ymm2, xmm3, 1
    vcvtdq2ps   ymm2, ymm2
    vmulps      ymm2, ymm2, ymm5
    vaddps      ymm11, ymm11, ymm2

    ; --- Half 1: bytes [8..15] -> weights w[16..31] for all 4 rows ---
    vmovq       xmm6,  [r12 + r9 + 8]
    vpand       xmm1,  xmm6, xmm14
    vpsrlw      xmm6,  xmm6, 4
    vpand       xmm6,  xmm6, xmm14
    vpunpcklbw  xmm6,  xmm1, xmm6       ; g0 w[16..31]

    vmovq       xmm7,  [r13 + r9 + 8]
    vpand       xmm1,  xmm7, xmm14
    vpsrlw      xmm7,  xmm7, 4
    vpand       xmm7,  xmm7, xmm14
    vpunpcklbw  xmm7,  xmm1, xmm7       ; u0 w[16..31]

    vmovq       xmm12, [rsi + r9 + 8]
    vpand       xmm1,  xmm12, xmm14
    vpsrlw      xmm12, xmm12, 4
    vpand       xmm12, xmm12, xmm14
    vpunpcklbw  xmm12, xmm1, xmm12      ; g1 w[16..31]

    vmovq       xmm13, [rdi + r9 + 8]
    vpand       xmm1,  xmm13, xmm14
    vpsrlw      xmm13, xmm13, 4
    vpand       xmm13, xmm13, xmm14
    vpunpcklbw  xmm13, xmm1, xmm13      ; u1 w[16..31]

    ; Chunk 2: w[16..23] sharing ymm5 = x[16..23]
    vmovups     ymm5, [r11 + 64]
    vpmovzxbd   xmm0, xmm6
    vpsrldq     xmm1, xmm6, 4
    vpmovzxbd   xmm1, xmm1
    vinsertf128 ymm0, ymm0, xmm1, 1
    vcvtdq2ps   ymm0, ymm0
    vmulps      ymm0, ymm0, ymm5
    vaddps      ymm8, ymm8, ymm0

    vpmovzxbd   xmm2, xmm7
    vpsrldq     xmm3, xmm7, 4
    vpmovzxbd   xmm3, xmm3
    vinsertf128 ymm2, ymm2, xmm3, 1
    vcvtdq2ps   ymm2, ymm2
    vmulps      ymm2, ymm2, ymm5
    vaddps      ymm9, ymm9, ymm2

    vpmovzxbd   xmm0, xmm12
    vpsrldq     xmm1, xmm12, 4
    vpmovzxbd   xmm1, xmm1
    vinsertf128 ymm0, ymm0, xmm1, 1
    vcvtdq2ps   ymm0, ymm0
    vmulps      ymm0, ymm0, ymm5
    vaddps      ymm10, ymm10, ymm0

    vpmovzxbd   xmm2, xmm13
    vpsrldq     xmm3, xmm13, 4
    vpmovzxbd   xmm3, xmm3
    vinsertf128 ymm2, ymm2, xmm3, 1
    vcvtdq2ps   ymm2, ymm2
    vmulps      ymm2, ymm2, ymm5
    vaddps      ymm11, ymm11, ymm2

    ; Chunk 3: w[24..31] sharing ymm5 = x[24..31]
    vmovups     ymm5, [r11 + 96]
    vpsrldq     xmm6,  xmm6,  8
    vpsrldq     xmm7,  xmm7,  8
    vpsrldq     xmm12, xmm12, 8
    vpsrldq     xmm13, xmm13, 8

    vpmovzxbd   xmm0, xmm6
    vpsrldq     xmm1, xmm6, 4
    vpmovzxbd   xmm1, xmm1
    vinsertf128 ymm0, ymm0, xmm1, 1
    vcvtdq2ps   ymm0, ymm0
    vmulps      ymm0, ymm0, ymm5
    vaddps      ymm8, ymm8, ymm0

    vpmovzxbd   xmm2, xmm7
    vpsrldq     xmm3, xmm7, 4
    vpmovzxbd   xmm3, xmm3
    vinsertf128 ymm2, ymm2, xmm3, 1
    vcvtdq2ps   ymm2, ymm2
    vmulps      ymm2, ymm2, ymm5
    vaddps      ymm9, ymm9, ymm2

    vpmovzxbd   xmm0, xmm12
    vpsrldq     xmm1, xmm12, 4
    vpmovzxbd   xmm1, xmm1
    vinsertf128 ymm0, ymm0, xmm1, 1
    vcvtdq2ps   ymm0, ymm0
    vmulps      ymm0, ymm0, ymm5
    vaddps      ymm10, ymm10, ymm0

    vpmovzxbd   xmm2, xmm13
    vpsrldq     xmm3, xmm13, 4
    vpmovzxbd   xmm3, xmm3
    vinsertf128 ymm2, ymm2, xmm3, 1
    vcvtdq2ps   ymm2, ymm2
    vmulps      ymm2, ymm2, ymm5
    vaddps      ymm11, ymm11, ymm2

    ; 4-wide horizontal sum: ymm8..11 -> xmm4 = [sum_g0, sum_u0, sum_g1, sum_u1]
    vextractf128 xmm0, ymm8,  1
    vaddps       xmm0, xmm8,  xmm0
    vextractf128 xmm1, ymm9,  1
    vaddps       xmm1, xmm9,  xmm1
    vextractf128 xmm2, ymm10, 1
    vaddps       xmm2, xmm10, xmm2
    vextractf128 xmm3, ymm11, 1
    vaddps       xmm3, xmm11, xmm3
    vhaddps      xmm0, xmm0,  xmm1
    vhaddps      xmm2, xmm2,  xmm3
    vhaddps      xmm4, xmm0,  xmm2
    vbroadcastss xmm1, [rbp + r8*4]
    vsubps       xmm4, xmm4,  xmm1

    ; 4-wide AVX1 fp16->f32 for [d_g0, d_u0, d_g1, d_u1] -> xmm0
    movzx   eax, word [r12 + Q4_GU_QBYTES + r8*2]
    vmovd   xmm0, eax
    movzx   eax, word [r13 + Q4_GU_QBYTES + r8*2]
    vpinsrd xmm0, xmm0, eax, 1
    movzx   eax, word [rsi + Q4_GU_QBYTES + r8*2]
    vpinsrd xmm0, xmm0, eax, 2
    movzx   eax, word [rdi + Q4_GU_QBYTES + r8*2]
    vpinsrd xmm0, xmm0, eax, 3

    vpand    xmm1, xmm0, [rel i_fp16_sign]
    vpslld   xmm1, xmm1, 16
    vpand    xmm2, xmm0, [rel i_fp16_abs]
    vpand    xmm3, xmm2, [rel i_fp16_exp]
    vpcmpeqd xmm5, xmm3, [rel i_fp16_exp]
    vxorps   xmm6, xmm6, xmm6
    vpcmpeqd xmm6, xmm3, xmm6
    vpand    xmm7, xmm6, xmm2
    vpor     xmm5, xmm5, xmm7
    vptest   xmm5, xmm5
    jnz      .gu2_fp16_slow
    vpslld   xmm2, xmm2, 13
    vpaddd   xmm2, xmm2, [rel i_fp16_bias]
    vpandn   xmm2, xmm6, xmm2
    vpor     xmm0, xmm2, xmm1
.gu2_fp16_done:
    vmulps   xmm4, xmm4, xmm0
    vaddps   xmm15, xmm15, xmm4

    inc     r8d
    jmp     .gu2_blk_lp

.gu2_fp16_slow:
    movzx   eax, word [r12 + Q4_GU_QBYTES + r8*2]
    call    eng_fp16_to_f32
    vmovss  [rsp + 8], xmm0
    movzx   eax, word [r13 + Q4_GU_QBYTES + r8*2]
    call    eng_fp16_to_f32
    vmovss  [rsp + 12], xmm0
    movzx   eax, word [rsi + Q4_GU_QBYTES + r8*2]
    call    eng_fp16_to_f32
    vmovss  [rsp + 16], xmm0
    movzx   eax, word [rdi + Q4_GU_QBYTES + r8*2]
    call    eng_fp16_to_f32
    vmovss  [rsp + 20], xmm0
    vmovups xmm0, [rsp + 8]
    jmp     .gu2_fp16_done

.gu2_row_store:
    vmovss      [r15 + ENG_SCR_G_OFF + rbx*4],     xmm15
    vextractps  [r15 + ENG_SCR_U_OFF + rbx*4],     xmm15, 1
    vextractps  [r15 + ENG_SCR_G_OFF + rbx*4 + 4], xmm15, 2
    vextractps  [r15 + ENG_SCR_U_OFF + rbx*4 + 4], xmm15, 3
    add     r12, Q4_GU_ROW_B * 2
    add     r13, Q4_GU_ROW_B * 2
    add     rsi, Q4_GU_ROW_B * 2
    add     rdi, Q4_GU_ROW_B * 2
    add     rbx, 2
    jmp     .gu2_row_lp

; 1-row tail if (r1 - r0) is odd
.gu_tail_row_lp:
    cmp     rbx, [rsp + 0]
    jae     .gu_done

    vxorps  xmm14, xmm14, xmm14
    vxorps  xmm15, xmm15, xmm15
    vmovdqa xmm10, [rel b_mask0f]
    xor     r8d, r8d

.gu_tail_blk_lp:
    cmp     r8d, Q4_GU_NB
    jae     .gu_tail_store

    mov     r9, r8
    shl     r9, 4
    vmovdqu     xmm0, [r12 + r9]
    vmovdqu     xmm2, [r13 + r9]
    vpand       xmm1, xmm0, xmm10
    vpsrlw      xmm0, xmm0, 4
    vpand       xmm0, xmm0, xmm10
    vpunpcklbw  xmm6, xmm1, xmm0
    vpunpckhbw  xmm11, xmm1, xmm0

    vpand       xmm3, xmm2, xmm10
    vpsrlw      xmm2, xmm2, 4
    vpand       xmm2, xmm2, xmm10
    vpunpcklbw  xmm7, xmm3, xmm2
    vpunpckhbw  xmm12, xmm3, xmm2

    mov     r9, r8
    shl     r9, 7
    lea     r11, [r14 + r9]
    vxorps  ymm8, ymm8, ymm8
    vxorps  ymm9, ymm9, ymm9

    vmovups     ymm5, [r11 + 0]
    vpmovzxbd   xmm0, xmm6
    vpsrldq     xmm1, xmm6, 4
    vpmovzxbd   xmm1, xmm1
    vpmovzxbd   xmm2, xmm7
    vpsrldq     xmm3, xmm7, 4
    vpmovzxbd   xmm3, xmm3
    vinsertf128 ymm0, ymm0, xmm1, 1
    vinsertf128 ymm2, ymm2, xmm3, 1
    vcvtdq2ps   ymm0, ymm0
    vcvtdq2ps   ymm2, ymm2
    vmulps      ymm0, ymm0, ymm5
    vmulps      ymm2, ymm2, ymm5
    vaddps      ymm8, ymm8, ymm0
    vaddps      ymm9, ymm9, ymm2

    vmovups     ymm5, [r11 + 32]
    vpsrldq     xmm6, xmm6, 8
    vpsrldq     xmm7, xmm7, 8
    vpmovzxbd   xmm0, xmm6
    vpsrldq     xmm1, xmm6, 4
    vpmovzxbd   xmm1, xmm1
    vpmovzxbd   xmm2, xmm7
    vpsrldq     xmm3, xmm7, 4
    vpmovzxbd   xmm3, xmm3
    vinsertf128 ymm0, ymm0, xmm1, 1
    vinsertf128 ymm2, ymm2, xmm3, 1
    vcvtdq2ps   ymm0, ymm0
    vcvtdq2ps   ymm2, ymm2
    vmulps      ymm0, ymm0, ymm5
    vmulps      ymm2, ymm2, ymm5
    vaddps      ymm8, ymm8, ymm0
    vaddps      ymm9, ymm9, ymm2

    vmovups     ymm5, [r11 + 64]
    vpmovzxbd   xmm0, xmm11
    vpsrldq     xmm1, xmm11, 4
    vpmovzxbd   xmm1, xmm1
    vpmovzxbd   xmm2, xmm12
    vpsrldq     xmm3, xmm12, 4
    vpmovzxbd   xmm3, xmm3
    vinsertf128 ymm0, ymm0, xmm1, 1
    vinsertf128 ymm2, ymm2, xmm3, 1
    vcvtdq2ps   ymm0, ymm0
    vcvtdq2ps   ymm2, ymm2
    vmulps      ymm0, ymm0, ymm5
    vmulps      ymm2, ymm2, ymm5
    vaddps      ymm8, ymm8, ymm0
    vaddps      ymm9, ymm9, ymm2

    vmovups     ymm5, [r11 + 96]
    vpsrldq     xmm11, xmm11, 8
    vpsrldq     xmm12, xmm12, 8
    vpmovzxbd   xmm0, xmm11
    vpsrldq     xmm1, xmm11, 4
    vpmovzxbd   xmm1, xmm1
    vpmovzxbd   xmm2, xmm12
    vpsrldq     xmm3, xmm12, 4
    vpmovzxbd   xmm3, xmm3
    vinsertf128 ymm0, ymm0, xmm1, 1
    vinsertf128 ymm2, ymm2, xmm3, 1
    vcvtdq2ps   ymm0, ymm0
    vcvtdq2ps   ymm2, ymm2
    vmulps      ymm0, ymm0, ymm5
    vmulps      ymm2, ymm2, ymm5
    vaddps      ymm8, ymm8, ymm0
    vaddps      ymm9, ymm9, ymm2

    vextractf128 xmm0, ymm8, 1
    vaddps      xmm4, xmm8, xmm0
    vhaddps     xmm4, xmm4, xmm4
    vhaddps     xmm4, xmm4, xmm4
    vsubss      xmm4, xmm4, [rbp + r8*4]
    movzx       eax, word [r12 + Q4_GU_QBYTES + r8*2]
    call        eng_fp16_to_f32
    vmulss      xmm4, xmm4, xmm0
    vaddss      xmm14, xmm14, xmm4

    vextractf128 xmm0, ymm9, 1
    vaddps      xmm4, xmm9, xmm0
    vhaddps     xmm4, xmm4, xmm4
    vhaddps     xmm4, xmm4, xmm4
    vsubss      xmm4, xmm4, [rbp + r8*4]
    movzx       eax, word [r13 + Q4_GU_QBYTES + r8*2]
    call        eng_fp16_to_f32
    vmulss      xmm4, xmm4, xmm0
    vaddss      xmm15, xmm15, xmm4

    inc         r8d
    jmp         .gu_tail_blk_lp

.gu_tail_store:
    vmovss      [r15 + ENG_SCR_G_OFF + rbx*4], xmm14
    vmovss      [r15 + ENG_SCR_U_OFF + rbx*4], xmm15
    add         r12, Q4_GU_ROW_B
    add         r13, Q4_GU_ROW_B
    inc         rbx
    jmp         .gu_tail_row_lp

.gu_done:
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
; Internal: eng_q4_dn_range(rdi=expert_ptr, rsi=scratch_ptr, rdx=y_ptr,
;                        xmm0=weight, rcx=r0, r8=r1)
; Fast m==1 4-row-unrolled down kernel (2x2-row parallel: rows r..r+3),
; sharing L1 h loads, 4-wide AVX1 horizontal sum, 4-wide branchless AVX1
; fp16->f32, and prefetcht0 lookahead + 2-row tail for odd pairs.
; ============================================================================
eng_q4_dn_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                     ; [rsp+0] = r1, [rsp+8..23] = slow fp16 tmp, [rsp+32] = weight
    mov     [rsp + 0], r8
    vmovss  [rsp + 32], xmm0

    vmovdqa xmm14, [rel b_mask0f]       ; 16x 0x0F nibble mask

    imul    rax, rcx, Q4_DN_ROW_B
    lea     r12, [rdi + Q4_GU_TOTAL_B]
    add     r12, rax                    ; row r0
    lea     r13, [r12 + Q4_DN_ROW_B]   ; row r0 + 1
    lea     r14, [rsi + ENG_SCR_H_OFF]  ; h_buf
    lea     rbp, [rsi + ENG_SCR_XSUM_OFF] ; hsum_ptr
    mov     r15, rdx                    ; y_ptr
    mov     rbx, rcx                    ; r = r0 .. r1

    lea     rsi, [r12 + Q4_DN_ROW_B*2] ; row r0 + 2
    lea     rdi, [r12 + Q4_DN_ROW_B*3] ; row r0 + 3

.dn4_row_lp:
    lea     rax, [rbx + 4]
    cmp     rax, [rsp + 0]
    ja      .dn2_tail_lp

    prefetcht0 [r12 + Q4_DN_ROW_B*4 + Q4_DN_QBYTES]
    prefetcht0 [r13 + Q4_DN_ROW_B*4 + Q4_DN_QBYTES]
    prefetcht0 [rsi + Q4_DN_ROW_B*4 + Q4_DN_QBYTES]
    prefetcht0 [rdi + Q4_DN_ROW_B*4 + Q4_DN_QBYTES]

    vxorps  xmm15, xmm15, xmm15         ; [acc_r0, acc_r1, acc_r2, acc_r3] = 0
    xor     r8d, r8d                    ; bi = 0 .. 15

.dn4_blk_lp:
    cmp     r8d, Q4_DN_NB
    jae     .dn4_row_store

    mov     r9, r8
    shl     r9, 4                       ; bi * 16
    test    r8d, 3
    jnz     .dn4_no_pf
    prefetcht0 [r12 + r9 + Q4_DN_ROW_B*4]
    prefetcht0 [r13 + r9 + Q4_DN_ROW_B*4]
    prefetcht0 [rsi + r9 + Q4_DN_ROW_B*4]
    prefetcht0 [rdi + r9 + Q4_DN_ROW_B*4]
.dn4_no_pf:
    mov     r11, r8
    shl     r11, 7                      ; bi * 128
    add     r11, r14                    ; &h[bi*32]

    vxorps  ymm8,  ymm8,  ymm8
    vxorps  ymm9,  ymm9,  ymm9
    vxorps  ymm10, ymm10, ymm10
    vxorps  ymm11, ymm11, ymm11

    ; --- Half 0: bytes [0..7] -> w[0..15] ---
    vmovq       xmm6,  [r12 + r9]
    vpand       xmm1,  xmm6, xmm14
    vpsrlw      xmm6,  xmm6, 4
    vpand       xmm6,  xmm6, xmm14
    vpunpcklbw  xmm6,  xmm1, xmm6

    vmovq       xmm7,  [r13 + r9]
    vpand       xmm1,  xmm7, xmm14
    vpsrlw      xmm7,  xmm7, 4
    vpand       xmm7,  xmm7, xmm14
    vpunpcklbw  xmm7,  xmm1, xmm7

    vmovq       xmm12, [rsi + r9]
    vpand       xmm1,  xmm12, xmm14
    vpsrlw      xmm12, xmm12, 4
    vpand       xmm12, xmm12, xmm14
    vpunpcklbw  xmm12, xmm1, xmm12

    vmovq       xmm13, [rdi + r9]
    vpand       xmm1,  xmm13, xmm14
    vpsrlw      xmm13, xmm13, 4
    vpand       xmm13, xmm13, xmm14
    vpunpcklbw  xmm13, xmm1, xmm13

    ; Chunk 0: w[0..7]
    vmovups     ymm5, [r11 + 0]
    vpmovzxbd   xmm0, xmm6
    vpsrldq     xmm1, xmm6, 4
    vpmovzxbd   xmm1, xmm1
    vinsertf128 ymm0, ymm0, xmm1, 1
    vcvtdq2ps   ymm0, ymm0
    vmulps      ymm0, ymm0, ymm5
    vaddps      ymm8, ymm8, ymm0

    vpmovzxbd   xmm2, xmm7
    vpsrldq     xmm3, xmm7, 4
    vpmovzxbd   xmm3, xmm3
    vinsertf128 ymm2, ymm2, xmm3, 1
    vcvtdq2ps   ymm2, ymm2
    vmulps      ymm2, ymm2, ymm5
    vaddps      ymm9, ymm9, ymm2

    vpmovzxbd   xmm0, xmm12
    vpsrldq     xmm1, xmm12, 4
    vpmovzxbd   xmm1, xmm1
    vinsertf128 ymm0, ymm0, xmm1, 1
    vcvtdq2ps   ymm0, ymm0
    vmulps      ymm0, ymm0, ymm5
    vaddps      ymm10, ymm10, ymm0

    vpmovzxbd   xmm2, xmm13
    vpsrldq     xmm3, xmm13, 4
    vpmovzxbd   xmm3, xmm3
    vinsertf128 ymm2, ymm2, xmm3, 1
    vcvtdq2ps   ymm2, ymm2
    vmulps      ymm2, ymm2, ymm5
    vaddps      ymm11, ymm11, ymm2

    ; Chunk 1: w[8..15]
    vmovups     ymm5, [r11 + 32]
    vpsrldq     xmm6,  xmm6,  8
    vpsrldq     xmm7,  xmm7,  8
    vpsrldq     xmm12, xmm12, 8
    vpsrldq     xmm13, xmm13, 8

    vpmovzxbd   xmm0, xmm6
    vpsrldq     xmm1, xmm6, 4
    vpmovzxbd   xmm1, xmm1
    vinsertf128 ymm0, ymm0, xmm1, 1
    vcvtdq2ps   ymm0, ymm0
    vmulps      ymm0, ymm0, ymm5
    vaddps      ymm8, ymm8, ymm0

    vpmovzxbd   xmm2, xmm7
    vpsrldq     xmm3, xmm7, 4
    vpmovzxbd   xmm3, xmm3
    vinsertf128 ymm2, ymm2, xmm3, 1
    vcvtdq2ps   ymm2, ymm2
    vmulps      ymm2, ymm2, ymm5
    vaddps      ymm9, ymm9, ymm2

    vpmovzxbd   xmm0, xmm12
    vpsrldq     xmm1, xmm12, 4
    vpmovzxbd   xmm1, xmm1
    vinsertf128 ymm0, ymm0, xmm1, 1
    vcvtdq2ps   ymm0, ymm0
    vmulps      ymm0, ymm0, ymm5
    vaddps      ymm10, ymm10, ymm0

    vpmovzxbd   xmm2, xmm13
    vpsrldq     xmm3, xmm13, 4
    vpmovzxbd   xmm3, xmm3
    vinsertf128 ymm2, ymm2, xmm3, 1
    vcvtdq2ps   ymm2, ymm2
    vmulps      ymm2, ymm2, ymm5
    vaddps      ymm11, ymm11, ymm2

    ; --- Half 1: bytes [8..15] -> w[16..31] ---
    vmovq       xmm6,  [r12 + r9 + 8]
    vpand       xmm1,  xmm6, xmm14
    vpsrlw      xmm6,  xmm6, 4
    vpand       xmm6,  xmm6, xmm14
    vpunpcklbw  xmm6,  xmm1, xmm6

    vmovq       xmm7,  [r13 + r9 + 8]
    vpand       xmm1,  xmm7, xmm14
    vpsrlw      xmm7,  xmm7, 4
    vpand       xmm7,  xmm7, xmm14
    vpunpcklbw  xmm7,  xmm1, xmm7

    vmovq       xmm12, [rsi + r9 + 8]
    vpand       xmm1,  xmm12, xmm14
    vpsrlw      xmm12, xmm12, 4
    vpand       xmm12, xmm12, xmm14
    vpunpcklbw  xmm12, xmm1, xmm12

    vmovq       xmm13, [rdi + r9 + 8]
    vpand       xmm1,  xmm13, xmm14
    vpsrlw      xmm13, xmm13, 4
    vpand       xmm13, xmm13, xmm14
    vpunpcklbw  xmm13, xmm1, xmm13

    ; Chunk 2: w[16..23]
    vmovups     ymm5, [r11 + 64]
    vpmovzxbd   xmm0, xmm6
    vpsrldq     xmm1, xmm6, 4
    vpmovzxbd   xmm1, xmm1
    vinsertf128 ymm0, ymm0, xmm1, 1
    vcvtdq2ps   ymm0, ymm0
    vmulps      ymm0, ymm0, ymm5
    vaddps      ymm8, ymm8, ymm0

    vpmovzxbd   xmm2, xmm7
    vpsrldq     xmm3, xmm7, 4
    vpmovzxbd   xmm3, xmm3
    vinsertf128 ymm2, ymm2, xmm3, 1
    vcvtdq2ps   ymm2, ymm2
    vmulps      ymm2, ymm2, ymm5
    vaddps      ymm9, ymm9, ymm2

    vpmovzxbd   xmm0, xmm12
    vpsrldq     xmm1, xmm12, 4
    vpmovzxbd   xmm1, xmm1
    vinsertf128 ymm0, ymm0, xmm1, 1
    vcvtdq2ps   ymm0, ymm0
    vmulps      ymm0, ymm0, ymm5
    vaddps      ymm10, ymm10, ymm0

    vpmovzxbd   xmm2, xmm13
    vpsrldq     xmm3, xmm13, 4
    vpmovzxbd   xmm3, xmm3
    vinsertf128 ymm2, ymm2, xmm3, 1
    vcvtdq2ps   ymm2, ymm2
    vmulps      ymm2, ymm2, ymm5
    vaddps      ymm11, ymm11, ymm2

    ; Chunk 3: w[24..31]
    vmovups     ymm5, [r11 + 96]
    vpsrldq     xmm6,  xmm6,  8
    vpsrldq     xmm7,  xmm7,  8
    vpsrldq     xmm12, xmm12, 8
    vpsrldq     xmm13, xmm13, 8

    vpmovzxbd   xmm0, xmm6
    vpsrldq     xmm1, xmm6, 4
    vpmovzxbd   xmm1, xmm1
    vinsertf128 ymm0, ymm0, xmm1, 1
    vcvtdq2ps   ymm0, ymm0
    vmulps      ymm0, ymm0, ymm5
    vaddps      ymm8, ymm8, ymm0

    vpmovzxbd   xmm2, xmm7
    vpsrldq     xmm3, xmm7, 4
    vpmovzxbd   xmm3, xmm3
    vinsertf128 ymm2, ymm2, xmm3, 1
    vcvtdq2ps   ymm2, ymm2
    vmulps      ymm2, ymm2, ymm5
    vaddps      ymm9, ymm9, ymm2

    vpmovzxbd   xmm0, xmm12
    vpsrldq     xmm1, xmm12, 4
    vpmovzxbd   xmm1, xmm1
    vinsertf128 ymm0, ymm0, xmm1, 1
    vcvtdq2ps   ymm0, ymm0
    vmulps      ymm0, ymm0, ymm5
    vaddps      ymm10, ymm10, ymm0

    vpmovzxbd   xmm2, xmm13
    vpsrldq     xmm3, xmm13, 4
    vpmovzxbd   xmm3, xmm3
    vinsertf128 ymm2, ymm2, xmm3, 1
    vcvtdq2ps   ymm2, ymm2
    vmulps      ymm2, ymm2, ymm5
    vaddps      ymm11, ymm11, ymm2

    ; 4-wide horizontal sum: ymm8..11 -> xmm4 = [sum_r0, sum_r1, sum_r2, sum_r3]
    vextractf128 xmm0, ymm8,  1
    vaddps       xmm0, xmm8,  xmm0
    vextractf128 xmm1, ymm9,  1
    vaddps       xmm1, xmm9,  xmm1
    vextractf128 xmm2, ymm10, 1
    vaddps       xmm2, xmm10, xmm2
    vextractf128 xmm3, ymm11, 1
    vaddps       xmm3, xmm11, xmm3
    vhaddps      xmm0, xmm0,  xmm1
    vhaddps      xmm2, xmm2,  xmm3
    vhaddps      xmm4, xmm0,  xmm2
    vbroadcastss xmm1, [rbp + r8*4]
    vsubps       xmm4, xmm4,  xmm1

    ; 4-wide AVX1 fp16->f32 for [d_r0, d_r1, d_r2, d_r3] -> xmm0
    movzx   eax, word [r12 + Q4_DN_QBYTES + r8*2]
    vmovd   xmm0, eax
    movzx   eax, word [r13 + Q4_DN_QBYTES + r8*2]
    vpinsrd xmm0, xmm0, eax, 1
    movzx   eax, word [rsi + Q4_DN_QBYTES + r8*2]
    vpinsrd xmm0, xmm0, eax, 2
    movzx   eax, word [rdi + Q4_DN_QBYTES + r8*2]
    vpinsrd xmm0, xmm0, eax, 3

    vpand    xmm1, xmm0, [rel i_fp16_sign]
    vpslld   xmm1, xmm1, 16
    vpand    xmm2, xmm0, [rel i_fp16_abs]
    vpand    xmm3, xmm2, [rel i_fp16_exp]
    vpcmpeqd xmm5, xmm3, [rel i_fp16_exp]
    vxorps   xmm6, xmm6, xmm6
    vpcmpeqd xmm6, xmm3, xmm6
    vpand    xmm7, xmm6, xmm2
    vpor     xmm5, xmm5, xmm7
    vptest   xmm5, xmm5
    jnz      .dn4_fp16_slow
    vpslld   xmm2, xmm2, 13
    vpaddd   xmm2, xmm2, [rel i_fp16_bias]
    vpandn   xmm2, xmm6, xmm2
    vpor     xmm0, xmm2, xmm1
.dn4_fp16_done:
    vmulps   xmm4, xmm4, xmm0
    vaddps   xmm15, xmm15, xmm4

    inc     r8d
    jmp     .dn4_blk_lp

.dn4_fp16_slow:
    movzx   eax, word [r12 + Q4_DN_QBYTES + r8*2]
    call    eng_fp16_to_f32
    vmovss  [rsp + 8], xmm0
    movzx   eax, word [r13 + Q4_DN_QBYTES + r8*2]
    call    eng_fp16_to_f32
    vmovss  [rsp + 12], xmm0
    movzx   eax, word [rsi + Q4_DN_QBYTES + r8*2]
    call    eng_fp16_to_f32
    vmovss  [rsp + 16], xmm0
    movzx   eax, word [rdi + Q4_DN_QBYTES + r8*2]
    call    eng_fp16_to_f32
    vmovss  [rsp + 20], xmm0
    vmovups xmm0, [rsp + 8]
    jmp     .dn4_fp16_done

.dn4_row_store:
    vbroadcastss xmm0, [rsp + 32]
    vmulps       xmm15, xmm15, xmm0
    vaddps       xmm15, xmm15, [r15 + rbx*4]
    vmovups      [r15 + rbx*4], xmm15

    add     r12, Q4_DN_ROW_B * 4
    add     r13, Q4_DN_ROW_B * 4
    add     rsi, Q4_DN_ROW_B * 4
    add     rdi, Q4_DN_ROW_B * 4
    add     rbx, 4
    jmp     .dn4_row_lp

; 2-row tail if (r1 - r0) is 2 mod 4 (e.g. 3 threads)
.dn2_tail_lp:
    cmp     rbx, [rsp + 0]
    jae     .dn_done

    vmovdqa     xmm10, [rel b_mask0f]
    vxorps      xmm14, xmm14, xmm14
    vxorps      xmm15, xmm15, xmm15
    xor         r8d, r8d

.dn2_tail_blk_lp:
    cmp         r8d, Q4_DN_NB
    jae         .dn2_tail_store

    mov         r9, r8
    shl         r9, 4
    vmovdqu     xmm0, [r12 + r9]
    vmovdqu     xmm2, [r13 + r9]
    vpand       xmm1, xmm0, xmm10
    vpsrlw      xmm0, xmm0, 4
    vpand       xmm0, xmm0, xmm10
    vpunpcklbw  xmm6, xmm1, xmm0
    vpunpckhbw  xmm11, xmm1, xmm0

    vpand       xmm3, xmm2, xmm10
    vpsrlw      xmm2, xmm2, 4
    vpand       xmm2, xmm2, xmm10
    vpunpcklbw  xmm7, xmm3, xmm2
    vpunpckhbw  xmm12, xmm3, xmm2

    mov         r9, r8
    shl         r9, 7
    lea         r11, [r14 + r9]
    vxorps      ymm8, ymm8, ymm8
    vxorps      ymm9, ymm9, ymm9

    vmovups     ymm5, [r11 + 0]
    vpmovzxbd   xmm0, xmm6
    vpsrldq     xmm1, xmm6, 4
    vpmovzxbd   xmm1, xmm1
    vpmovzxbd   xmm2, xmm7
    vpsrldq     xmm3, xmm7, 4
    vpmovzxbd   xmm3, xmm3
    vinsertf128 ymm0, ymm0, xmm1, 1
    vinsertf128 ymm2, ymm2, xmm3, 1
    vcvtdq2ps   ymm0, ymm0
    vcvtdq2ps   ymm2, ymm2
    vmulps      ymm0, ymm0, ymm5
    vmulps      ymm2, ymm2, ymm5
    vaddps      ymm8, ymm8, ymm0
    vaddps      ymm9, ymm9, ymm2

    vmovups     ymm5, [r11 + 32]
    vpsrldq     xmm6, xmm6, 8
    vpsrldq     xmm7, xmm7, 8
    vpmovzxbd   xmm0, xmm6
    vpsrldq     xmm1, xmm6, 4
    vpmovzxbd   xmm1, xmm1
    vpmovzxbd   xmm2, xmm7
    vpsrldq     xmm3, xmm7, 4
    vpmovzxbd   xmm3, xmm3
    vinsertf128 ymm0, ymm0, xmm1, 1
    vinsertf128 ymm2, ymm2, xmm3, 1
    vcvtdq2ps   ymm0, ymm0
    vcvtdq2ps   ymm2, ymm2
    vmulps      ymm0, ymm0, ymm5
    vmulps      ymm2, ymm2, ymm5
    vaddps      ymm8, ymm8, ymm0
    vaddps      ymm9, ymm9, ymm2

    vmovups     ymm5, [r11 + 64]
    vpmovzxbd   xmm0, xmm11
    vpsrldq     xmm1, xmm11, 4
    vpmovzxbd   xmm1, xmm1
    vpmovzxbd   xmm2, xmm12
    vpsrldq     xmm3, xmm12, 4
    vpmovzxbd   xmm3, xmm3
    vinsertf128 ymm0, ymm0, xmm1, 1
    vinsertf128 ymm2, ymm2, xmm3, 1
    vcvtdq2ps   ymm0, ymm0
    vcvtdq2ps   ymm2, ymm2
    vmulps      ymm0, ymm0, ymm5
    vmulps      ymm2, ymm2, ymm5
    vaddps      ymm8, ymm8, ymm0
    vaddps      ymm9, ymm9, ymm2

    vmovups     ymm5, [r11 + 96]
    vpsrldq     xmm11, xmm11, 8
    vpsrldq     xmm12, xmm12, 8
    vpmovzxbd   xmm0, xmm11
    vpsrldq     xmm1, xmm11, 4
    vpmovzxbd   xmm1, xmm1
    vpmovzxbd   xmm2, xmm12
    vpsrldq     xmm3, xmm12, 4
    vpmovzxbd   xmm3, xmm3
    vinsertf128 ymm0, ymm0, xmm1, 1
    vinsertf128 ymm2, ymm2, xmm3, 1
    vcvtdq2ps   ymm0, ymm0
    vcvtdq2ps   ymm2, ymm2
    vmulps      ymm0, ymm0, ymm5
    vmulps      ymm2, ymm2, ymm5
    vaddps      ymm8, ymm8, ymm0
    vaddps      ymm9, ymm9, ymm2

    vextractf128 xmm0, ymm8, 1
    vaddps      xmm4, xmm8, xmm0
    vhaddps     xmm4, xmm4, xmm4
    vhaddps     xmm4, xmm4, xmm4
    vsubss      xmm4, xmm4, [rbp + r8*4]
    movzx       eax, word [r12 + Q4_DN_QBYTES + r8*2]
    call        eng_fp16_to_f32
    vmulss      xmm4, xmm4, xmm0
    vaddss      xmm14, xmm14, xmm4

    vextractf128 xmm0, ymm9, 1
    vaddps      xmm4, xmm9, xmm0
    vhaddps     xmm4, xmm4, xmm4
    vhaddps     xmm4, xmm4, xmm4
    vsubss      xmm4, xmm4, [rbp + r8*4]
    movzx       eax, word [r13 + Q4_DN_QBYTES + r8*2]
    call        eng_fp16_to_f32
    vmulss      xmm4, xmm4, xmm0
    vaddss      xmm15, xmm15, xmm4

    inc         r8d
    jmp         .dn2_tail_blk_lp

.dn2_tail_store:
    vmovss      xmm0, [rsp + 32]
    vmulss      xmm14, xmm14, xmm0
    vmulss      xmm15, xmm15, xmm0
    vaddss      xmm14, xmm14, [r15 + rbx*4]
    vaddss      xmm15, xmm15, [r15 + rbx*4 + 4]
    vmovss      [r15 + rbx*4], xmm14
    vmovss      [r15 + rbx*4 + 4], xmm15
    add         r12, Q4_DN_ROW_B * 2
    add         r13, Q4_DN_ROW_B * 2
    add         rbx, 2
    jmp         .dn2_tail_lp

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
; Internal: eng_q4_precompute_blk_sum8(rdi = x_ptr, rsi = out_sum, edx = n_blocks)
; For each block bi = 0..n_blocks-1, computes:
;   out_sum[bi] = 8.0f * sum_{i=0..31} x_ptr[bi*32 + i]
; ============================================================================
eng_q4_precompute_blk_sum8:
    vmovss      xmm4, [rel f_8p0]
    xor         ecx, ecx
.blk_lp:
    cmp         ecx, edx
    jae         .done
    mov         rax, rcx
    shl         rax, 7                  ; bi * 128 bytes (32 floats)
    vmovups     ymm0, [rdi + rax]
    vmovups     ymm1, [rdi + rax + 32]
    vaddps      ymm0, ymm0, [rdi + rax + 64]
    vaddps      ymm1, ymm1, [rdi + rax + 96]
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
; Internal: eng_swiglu_vec_avx1(rdi = g_buf, rsi = u_buf, rdx = h_buf, ecx = n)
; n must be a multiple of 8 (512).
; SwiGLU(g, u) = (g / (1.0f + expf(-clamp(g, -88.0f, 88.0f)))) * u
; Computed overflow-free via e = exp(-|g|):
;   sig_g = (g < 0 ? e : 1.0) / (1.0 + e)
;   h     = (g * sig_g) * u
; ============================================================================
eng_swiglu_vec_avx1:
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
    vdivps      ymm1, ymm1, ymm0        ; sig_g = num / (1.0 + e)

    ; h = (g * sig_g) * u
    vmulps      ymm1, ymm8, ymm1        ; silu(g) = g * sig_g
    vmulps      ymm0, ymm1, ymm9        ; h = silu(g) * u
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
b_mask0f:       times 16 db 0x0F
i_fp16_sign:    dd 0x00008000, 0x00008000, 0x00008000, 0x00008000
i_fp16_abs:     dd 0x00007FFF, 0x00007FFF, 0x00007FFF, 0x00007FFF
i_fp16_exp:     dd 0x00007C00, 0x00007C00, 0x00007C00, 0x00007C00
i_fp16_bias:    dd 0x38000000, 0x38000000, 0x38000000, 0x38000000

align 4
f_one:          dd 1.0
f_8p0:          dd 8.0
i_abs_mask:     dd 0x7FFFFFFF
i_sign_mask:    dd 0x80000000

section .data
align 8
eng_moe_ops_q4_mc5:
    dq Q4_DIM_BYTES
    dq Q4_FFN_BYTES
    dq Q4_XSUM_STRIDE
    dd Q4_GU_N
    dd Q4_GU_N8
    dd Q4_GU_NB
    dd Q4_DN_N
    dd Q4_DN_N2
    dd Q4_DN_NB
    dq eng_q4_precompute_blk_sum8
    dq eng_swiglu_vec_avx1
    dq eng_q4_gu_range
    dq eng_q4_dn_range
    dq eng_q4_gu_range_grp
    dq eng_q4_dn_range_grp

section .note.GNU-stack noalloc noexec nowrite progbits
