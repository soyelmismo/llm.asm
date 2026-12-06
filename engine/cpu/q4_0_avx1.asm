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
%define Q4_GU_PF_OFF            128
%define Q4_DN_N                 2048
%define Q4_DN_N2                1024
%define Q4_DN_NB                16
%define Q4_DN_QBYTES            256
%define Q4_DN_ROW_B             288
%define Q4_DN_PF_OFF            (Q4_DN_ROW_B * 4)
%define Q4_DIM_BYTES            8192
%define Q4_FFN_BYTES            2048
%define Q4_XSUM_STRIDE          256

extern eng_fp16_to_f32
extern eng_expf_avx1
extern moe_grp_b_idx
extern moe_grp_w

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
global eng_cpu_q4_embed_lookup

; ============================================================================
; Q4_0 Inline Microkernel Macros (100% inline, zero call overhead)
; ============================================================================

; Unpack 8 sequential uint8 weights from %1 (optionally shifting right 8B if %3!=0),
; convert to 8 fp32 in ymm0, and accumulate against 8 input vectors in ymm8..ymm15.
%macro Q4_DOT8_CHUNK 3
%if %3
    vpsrldq     %1, %1, 8
%endif
    vpmovzxbd   xmm0, %1
    vpsrldq     xmm1, %1, 4
    vpmovzxbd   xmm1, xmm1
    vinsertf128 ymm0, ymm0, xmm1, 1
    vcvtdq2ps   ymm0, ymm0
    vmulps      ymm1, ymm0, [r11 + %2]
    vaddps      ymm8, ymm8, ymm1
    vmulps      ymm1, ymm0, [r12 + %2]
    vaddps      ymm9, ymm9, ymm1
    vmulps      ymm1, ymm0, [r13 + %2]
    vaddps      ymm10, ymm10, ymm1
    vmulps      ymm1, ymm0, [r14 + %2]
    vaddps      ymm11, ymm11, ymm1
    vmulps      ymm1, ymm0, [r15 + %2]
    vaddps      ymm12, ymm12, ymm1
    vmulps      ymm1, ymm0, [r9 + %2]
    vaddps      ymm13, ymm13, ymm1
    vmulps      ymm1, ymm0, [rcx + %2]
    vaddps      ymm14, ymm14, ymm1
    vmulps      ymm1, ymm0, [rdx + %2]
    vaddps      ymm15, ymm15, ymm1
%endmacro

; Unpack 8 weights from %1 and accumulate against 4 input vectors in ymm2..ymm5.
%macro Q4_DOT4_CHUNK 3
%if %3
    vpsrldq     %1, %1, 8
%endif
    vpmovzxbd   xmm0, %1
    vpsrldq     xmm1, %1, 4
    vpmovzxbd   xmm1, xmm1
    vinsertf128 ymm0, ymm0, xmm1, 1
    vcvtdq2ps   ymm0, ymm0
    vmulps      ymm1, ymm0, [r11 + %2]
    vaddps      ymm2, ymm2, ymm1
    vmulps      ymm1, ymm0, [r12 + %2]
    vaddps      ymm3, ymm3, ymm1
    vmulps      ymm1, ymm0, [r13 + %2]
    vaddps      ymm4, ymm4, ymm1
    vmulps      ymm1, ymm0, [r14 + %2]
    vaddps      ymm5, ymm5, ymm1
%endmacro

; Unpack 8 weights from %1 and accumulate against 2 input vectors in ymm2..ymm3.
%macro Q4_DOT2_CHUNK 3
%if %3
    vpsrldq     %1, %1, 8
%endif
    vpmovzxbd   xmm0, %1
    vpsrldq     xmm1, %1, 4
    vpmovzxbd   xmm1, xmm1
    vinsertf128 ymm0, ymm0, xmm1, 1
    vcvtdq2ps   ymm0, ymm0
    vmulps      ymm1, ymm0, [r11 + %2]
    vaddps      ymm2, ymm2, ymm1
    vmulps      ymm1, ymm0, [r12 + %2]
    vaddps      ymm3, ymm3, ymm1
%endmacro

; Grouped Gate/Up row dispatch in eng_q4_gu_range_grp (tiled 8 tokens at a time):
;   %1 = row_ptr reg (r12 for gate, r13 for up)
;   %2 = scratch offset (ENG_SCR_G_OFF or ENG_SCR_U_OFF)
; Reads row %1 (1152 B) ONCE from DDR3 into L1d and iterates tiles t=0,8,16..<m.
; Uses r15 = scratch_ptr, rbx = r, rbp = pf_off, r14 = tile offset t,
;      [rsp+0..511] = x_ptrs[64], [rsp+512..1023] = xsum_ptrs[64], [rsp+1032] = m.
%macro Q4_GUG_ROW_DISPATCH 2
    xor     r14d, r14d
%%tile_lp:
    mov     rax, [rsp + 1032]
    sub     rax, r14
    mov     rdi, %1
    lea     rsi, [rsp + r14*8]
    lea     rdx, [rsp + 512 + r14*8]
    mov     ecx, Q4_GU_NB
    mov     r8d, Q4_GU_QBYTES
    lea     r9,  [%1 + rbp]
    cmp     rax, 4
    ja      %%dot8
    cmp     rax, 2
    jbe     %%dot2
    call    eng_q4_row_dot4
    jmp     %%store4
%%dot2:
    call    eng_q4_row_dot2
%%store4:
    mov     rcx, [rsp + 1032]
    sub     rcx, r14
    imul    rax, r14, Q4_FFN_BYTES
    lea     rax, [r15 + rax + %2]
    lea     rax, [rax + rbx*4]
    vmovss  [rax], xmm0
    cmp     rcx, 2
    jb      %%done
    vshufps xmm1, xmm0, xmm0, 1
    vmovss  [rax + Q4_FFN_BYTES], xmm1
    cmp     rcx, 3
    jb      %%done
    vshufps xmm1, xmm0, xmm0, 2
    vmovss  [rax + Q4_FFN_BYTES*2], xmm1
    cmp     rcx, 4
    jb      %%done
    vshufps xmm1, xmm0, xmm0, 3
    vmovss  [rax + Q4_FFN_BYTES*3], xmm1
    jmp     %%done

%%dot8:
    call    eng_q4_row_dot8
    mov     rcx, [rsp + 1032]
    sub     rcx, r14
    imul    rax, r14, Q4_FFN_BYTES
    lea     rax, [r15 + rax + %2]
    lea     rax, [rax + rbx*4]
    vmovss  [rax], xmm0
    vshufps xmm1, xmm0, xmm0, 1
    vmovss  [rax + Q4_FFN_BYTES], xmm1
    vshufps xmm1, xmm0, xmm0, 2
    vmovss  [rax + Q4_FFN_BYTES*2], xmm1
    vshufps xmm1, xmm0, xmm0, 3
    vmovss  [rax + Q4_FFN_BYTES*3], xmm1
    vextractf128 xmm0, ymm0, 1
    add     rax, Q4_FFN_BYTES*4
    vmovss  [rax], xmm0
    cmp     rcx, 6
    jb      %%tile_next
    vshufps xmm1, xmm0, xmm0, 1
    vmovss  [rax + Q4_FFN_BYTES], xmm1
    cmp     rcx, 7
    jb      %%tile_next
    vshufps xmm1, xmm0, xmm0, 2
    vmovss  [rax + Q4_FFN_BYTES*2], xmm1
    cmp     rcx, 8
    jb      %%tile_next
    vshufps xmm1, xmm0, xmm0, 3
    vmovss  [rax + Q4_FFN_BYTES*3], xmm1
%%tile_next:
    add     r14, 8
    cmp     r14, [rsp + 1032]
    jb      %%tile_lp
%%done:
%endmacro

; Unpack 8 bytes (16 nibbles -> 16 sequential uint8 weights) at [%2 + r9 + %3]
; into %1 using mask xmm14 and scratch xmm1.
%macro Q4_UNPACK_HALF 3
    vmovq       %1, [%2 + r9 + %3]
    vpand       xmm1, %1, xmm14
    vpsrlw      %1, %1, 4
    vpand       %1, %1, xmm14
    vpunpcklbw  %1, xmm1, %1
%endmacro

; Convert 8 low uint8 weights in %1 to fp32 using scratch pair (xmm%3, xmm%4),
; multiply by ymm5, and accumulate into %2.
%macro Q4_ACCUM8 4
    vpmovzxbd   xmm%3, %1
    vpsrldq     xmm%4, %1, 4
    vpmovzxbd   xmm%4, xmm%4
    vinsertf128 ymm%3, ymm%3, xmm%4, 1
    vcvtdq2ps   ymm%3, ymm%3
    vmulps      ymm%3, ymm%3, ymm5
    vaddps      %2, %2, ymm%3
%endmacro

; Unified 4-row Q4_0 block loop shared by eng_q4_gu_range (GU) and eng_q4_dn_range (DN):
;   %1 = GU or DN (expands Q4_%1_NB, Q4_%1_QBYTES, Q4_%1_PF_OFF)
; Uses r12, r13, rsi, rdi = 4 row ptrs, r14 = x/h, rbp = xsum/hsum, r8d = 0 on entry,
; xmm14 = b_mask0f, accumulates 4 lanes into xmm15.
%macro Q4_BLK_4ROW 1
%%blk_lp:
    cmp     r8d, Q4_%1_NB
    jae     %%blk_done

    mov     r9, r8
    shl     r9, 4                       ; bi * 16 (quant byte offset)
    test    r8d, 3
    jnz     %%no_pf
    prefetcht0 [r12 + r9 + Q4_%1_PF_OFF]
    prefetcht0 [r13 + r9 + Q4_%1_PF_OFF]
    prefetcht0 [rsi + r9 + Q4_%1_PF_OFF]
    prefetcht0 [rdi + r9 + Q4_%1_PF_OFF]
%%no_pf:
    mov     r11, r8
    shl     r11, 7                      ; bi * 128 (32 floats)
    add     r11, r14

    vxorps  ymm8,  ymm8,  ymm8
    vxorps  ymm9,  ymm9,  ymm9
    vxorps  ymm10, ymm10, ymm10
    vxorps  ymm11, ymm11, ymm11

    ; --- Half 0: bytes [0..7] -> weights w[0..15] for all 4 rows ---
    Q4_UNPACK_HALF xmm6,  r12, 0
    Q4_UNPACK_HALF xmm7,  r13, 0
    Q4_UNPACK_HALF xmm12, rsi, 0
    Q4_UNPACK_HALF xmm13, rdi, 0

    ; Chunk 0: w[0..7] sharing ymm5
    vmovups     ymm5, [r11 + 0]
    Q4_ACCUM8   xmm6,  ymm8,  0, 1
    Q4_ACCUM8   xmm7,  ymm9,  2, 3
    Q4_ACCUM8   xmm12, ymm10, 0, 1
    Q4_ACCUM8   xmm13, ymm11, 2, 3

    ; Chunk 1: w[8..15] sharing ymm5
    vmovups     ymm5, [r11 + 32]
    vpsrldq     xmm6,  xmm6,  8
    vpsrldq     xmm7,  xmm7,  8
    vpsrldq     xmm12, xmm12, 8
    vpsrldq     xmm13, xmm13, 8
    Q4_ACCUM8   xmm6,  ymm8,  0, 1
    Q4_ACCUM8   xmm7,  ymm9,  2, 3
    Q4_ACCUM8   xmm12, ymm10, 0, 1
    Q4_ACCUM8   xmm13, ymm11, 2, 3

    ; --- Half 1: bytes [8..15] -> weights w[16..31] for all 4 rows ---
    Q4_UNPACK_HALF xmm6,  r12, 8
    Q4_UNPACK_HALF xmm7,  r13, 8
    Q4_UNPACK_HALF xmm12, rsi, 8
    Q4_UNPACK_HALF xmm13, rdi, 8

    ; Chunk 2: w[16..23] sharing ymm5
    vmovups     ymm5, [r11 + 64]
    Q4_ACCUM8   xmm6,  ymm8,  0, 1
    Q4_ACCUM8   xmm7,  ymm9,  2, 3
    Q4_ACCUM8   xmm12, ymm10, 0, 1
    Q4_ACCUM8   xmm13, ymm11, 2, 3

    ; Chunk 3: w[24..31] sharing ymm5
    vmovups     ymm5, [r11 + 96]
    vpsrldq     xmm6,  xmm6,  8
    vpsrldq     xmm7,  xmm7,  8
    vpsrldq     xmm12, xmm12, 8
    vpsrldq     xmm13, xmm13, 8
    Q4_ACCUM8   xmm6,  ymm8,  0, 1
    Q4_ACCUM8   xmm7,  ymm9,  2, 3
    Q4_ACCUM8   xmm12, ymm10, 0, 1
    Q4_ACCUM8   xmm13, ymm11, 2, 3

    ; 4-wide horizontal sum: ymm8..11 -> xmm4
    AVX1_HSUM4   xmm4, xmm0, 8, 9, 10, 11
    vbroadcastss xmm1, [rbp + r8*4]
    vsubps       xmm4, xmm4, xmm1

    ; 4-wide AVX1 fp16->f32 -> xmm0
    movzx   eax, word [r12 + Q4_%1_QBYTES + r8*2]
    vmovd   xmm0, eax
    movzx   eax, word [r13 + Q4_%1_QBYTES + r8*2]
    vpinsrd xmm0, xmm0, eax, 1
    movzx   eax, word [rsi + Q4_%1_QBYTES + r8*2]
    vpinsrd xmm0, xmm0, eax, 2
    movzx   eax, word [rdi + Q4_%1_QBYTES + r8*2]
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
    jnz      %%fp16_slow
    vpslld   xmm2, xmm2, 13
    vpaddd   xmm2, xmm2, [rel i_fp16_bias]
    vpandn   xmm2, xmm6, xmm2
    vpor     xmm0, xmm2, xmm1
%%fp16_done:
    vmulps   xmm4, xmm4, xmm0
    vaddps   xmm15, xmm15, xmm4

    inc     r8d
    jmp     %%blk_lp

%%fp16_slow:
    movzx   eax, word [r12 + Q4_%1_QBYTES + r8*2]
    call    eng_fp16_to_f32
    vmovss  [rsp + 8], xmm0
    movzx   eax, word [r13 + Q4_%1_QBYTES + r8*2]
    call    eng_fp16_to_f32
    vmovss  [rsp + 12], xmm0
    movzx   eax, word [rsi + Q4_%1_QBYTES + r8*2]
    call    eng_fp16_to_f32
    vmovss  [rsp + 16], xmm0
    movzx   eax, word [rdi + Q4_%1_QBYTES + r8*2]
    call    eng_fp16_to_f32
    vmovss  [rsp + 20], xmm0
    vmovups xmm0, [rsp + 8]
    jmp     %%fp16_done

%%blk_done:
%endmacro

; 2-row Q4_0 tail chunk (8 weights for 2 rows sharing ymm5 = [r11 + %3]):
;   %1 = row0 xmm, %2 = row1 xmm, %3 = x_off, %4 = do_shift (0 or 1)
%macro Q4_2ROW_CHUNK 4
    vmovups     ymm5, [r11 + %3]
%if %4
    vpsrldq     %1, %1, 8
    vpsrldq     %2, %2, 8
%endif
    vpmovzxbd   xmm0, %1
    vpsrldq     xmm1, %1, 4
    vpmovzxbd   xmm1, xmm1
    vpmovzxbd   xmm2, %2
    vpsrldq     xmm3, %2, 4
    vpmovzxbd   xmm3, xmm3
    vinsertf128 ymm0, ymm0, xmm1, 1
    vinsertf128 ymm2, ymm2, xmm3, 1
    vcvtdq2ps   ymm0, ymm0
    vcvtdq2ps   ymm2, ymm2
    vmulps      ymm0, ymm0, ymm5
    vmulps      ymm2, ymm2, ymm5
    vaddps      ymm8, ymm8, ymm0
    vaddps      ymm9, ymm9, ymm2
%endmacro

; Unified 2-row Q4_0 tail block loop shared by eng_q4_gu_range (GU) and eng_q4_dn_range (DN):
;   %1 = GU or DN (expands Q4_%1_NB, Q4_%1_QBYTES)
; Uses r12/r13 = 2 row ptrs, r14 = x/h, rbp = xsum/hsum, xmm10 = b_mask0f,
; r8d = 0 on entry, accumulates into xmm14/xmm15.
%macro Q4_BLK_2ROW 1
%%blk_lp:
    cmp         r8d, Q4_%1_NB
    jae         %%blk_done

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

    Q4_2ROW_CHUNK xmm6,  xmm7,  0,  0
    Q4_2ROW_CHUNK xmm6,  xmm7,  32, 1
    Q4_2ROW_CHUNK xmm11, xmm12, 64, 0
    Q4_2ROW_CHUNK xmm11, xmm12, 96, 1

    AVX1_HSUM1_SCALE_ACCUM 8, r12, Q4_%1_QBYTES, xmm14
    AVX1_HSUM1_SCALE_ACCUM 9, r13, Q4_%1_QBYTES, xmm15

    inc         r8d
    jmp         %%blk_lp
%%blk_done:
%endmacro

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

    Q4_DOT8_CHUNK xmm4, 0,  0           ; Chunk 0: w[0..7]
    Q4_DOT8_CHUNK xmm4, 32, 1           ; Chunk 1: w[8..15]
    Q4_DOT8_CHUNK xmm5, 64, 0           ; Chunk 2: w[16..23]
    Q4_DOT8_CHUNK xmm5, 96, 1           ; Chunk 3: w[24..31]

    AVX1_HSUM4  xmm2, xmm0, 8,  9,  10, 11  ; xmm2 = [s0, s1, s2, s3]
    AVX1_HSUM4  xmm3, xmm0, 12, 13, 14, 15  ; xmm3 = [s4, s5, s6, s7]
    vinsertf128 ymm2, ymm2, xmm3, 1         ; ymm2 = [s0..s7]

    ; Convert fp16 block scale ONCE and broadcast to all 8 lanes of ymm1
    movzx       eax, word [rbx + r8*2]
    call        eng_fp16_to_f32         ; xmm0 = d (clobbers eax, ecx, edx, r10d, xmm0)
    vshufps     xmm1, xmm0, xmm0, 0
    vinsertf128 ymm1, ymm1, xmm1, 1     ; ymm1 = [d x 8]

    ; Gather xsum[0..7][bi] into ymm0
    AVX1_GATHER4_XSUM xmm0, rbp, 0,  r8
    AVX1_GATHER4_XSUM xmm3, rbp, 32, r8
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

    Q4_DOT4_CHUNK xmm6, 0,  0           ; Chunk 0: w[0..7]
    Q4_DOT4_CHUNK xmm6, 32, 1           ; Chunk 1: w[8..15]
    Q4_DOT4_CHUNK xmm8, 64, 0           ; Chunk 2: w[16..23]
    Q4_DOT4_CHUNK xmm8, 96, 1           ; Chunk 3: w[24..31]

    AVX1_HSUM4  xmm2, xmm0, 2, 3, 4, 5  ; xmm2 = [sum0, sum1, sum2, sum3]

    ; Convert fp16 block scale ONCE and broadcast to all 4 lanes of xmm15
    movzx       eax, word [rbx + r8*2]
    call        eng_fp16_to_f32         ; xmm0 = d (clobbers eax, ecx, edx, r10d, xmm0)
    vshufps     xmm15, xmm0, xmm0, 0

    AVX1_GATHER4_XSUM xmm0, rbp, 0, r8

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

    Q4_DOT2_CHUNK xmm6, 0,  0           ; Chunk 0: w[0..7]
    Q4_DOT2_CHUNK xmm6, 32, 1           ; Chunk 1: w[8..15]
    Q4_DOT2_CHUNK xmm8, 64, 0           ; Chunk 2: w[16..23]
    Q4_DOT2_CHUNK xmm8, 96, 1           ; Chunk 3: w[24..31]

    AVX1_HSUM2  xmm2, xmm0, 2, 3        ; [sum0, sum1, sum0, sum1]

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
    ; Stack frame (1048 B -> 6*8 + 1048 + 8 = 1104, 16B aligned):
    ;   [rsp +    0 ..  511] : x_ptrs[64]
    ;   [rsp +  512 .. 1023] : xsum_ptrs[64]
    ;   [rsp + 1024]         : r1
    ;   [rsp + 1032]         : m (u64, 1..64)
    ;   [rsp + 1040]         : scratch_ptr
    sub     rsp, 1048

    mov     [rsp + 1024], r9            ; r1
    mov     eax, [rsi + ENG_GRP_M]
    mov     [rsp + 1032], rax           ; m
    mov     [rsp + 1040], rcx           ; scratch_ptr
    test    rax, rax
    jz      .gug_done

    ; Build x_ptrs[0..m_pad-1] & xsum_ptrs[0..m_pad-1] from flat moe_grp_b_idx
    mov     r14d, [rsi + ENG_GRP_CSR_OFF]
    lea     rbp, [rel moe_grp_b_idx]
    add     rbp, r14                    ; b_idx_base = &moe_grp_b_idx[csr_off]
    lea     r9,  [rax + 7]
    and     r9,  ~7                     ; m_pad = ceil(m/8)*8
    xor     r10d, r10d
.gug_prep_lp:
    cmp     r10, r9
    jae     .gug_prep_done
    mov     r11, r10
    cmp     r11, [rsp + 1032]
    jb      .gug_valid_k
    xor     r11d, r11d                  ; pad tail lanes with k = 0
.gug_valid_k:
    movzx   eax, byte [rbp + r11]
    imul    rax, rax, Q4_DIM_BYTES
    add     rax, rdx
    mov     [rsp + r10*8], rax
    imul    rax, r11, Q4_XSUM_STRIDE
    lea     rax, [rcx + rax + ENG_SCR_XSUM_OFF]
    mov     [rsp + 512 + r10*8], rax
    inc     r10
    jmp     .gug_prep_lp
.gug_prep_done:

    imul    rax, r8, Q4_GU_ROW_B
    lea     r12, [rdi + rax]            ; g_row_ptr = expert_ptr + r0 * 1152
    lea     r13, [r12 + Q4_GU_HALF_B]   ; u_row_ptr = g_row_ptr + 512 * 1152
    mov     rbx, r8                     ; r = r0 .. r1 - 1
    mov     r15, [rsp + 1040]           ; scratch_ptr

.gug_row_lp:
    cmp     rbx, [rsp + 1024]
    jae     .gug_done

    ; Compute prefetch offset for next g_row / u_row (clamp at last row)
    lea     rax, [rbx + 1]
    xor     ebp, ebp
    cmp     rax, [rsp + 1024]
    jae     .gug_pf_zero
    mov     ebp, Q4_GU_ROW_B
.gug_pf_zero:
    ; Each 1152 B row is read ONCE from DDR3 into L1d and reused across all M<=64 tokens
    Q4_GUG_ROW_DISPATCH r12, ENG_SCR_G_OFF
    Q4_GUG_ROW_DISPATCH r13, ENG_SCR_U_OFF

    add     r12, Q4_GU_ROW_B
    add     r13, Q4_GU_ROW_B
    inc     rbx
    jmp     .gug_row_lp

.gug_done:
    vzeroupper
    add     rsp, 1048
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
; Reads each down row (288 B) ONCE from DDR3 into L1d, evaluates all m<=64
; vectors in tiles of up to 8 inside the row loop, scales by flat moe_grp_w,
; and accumulates into y_base_ptr[b_idx[k]][r].
; ============================================================================
eng_q4_dn_range_grp:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Stack frame (1576 B -> 6*8 + 1576 + 8 = 1632, 16B aligned):
    ;   [rsp +    0 ..  511] : h_ptrs[64]
    ;   [rsp +  512 .. 1023] : hsum_ptrs[64]
    ;   [rsp + 1024 .. 1535] : y_ptrs[64]
    ;   [rsp + 1536]         : r1
    ;   [rsp + 1544]         : m (u64, 1..64)
    ;   [rsp + 1552]         : w_base_ptr (&moe_grp_w[csr_off])
    sub     rsp, 1576

    mov     [rsp + 1536], r9            ; r1
    mov     eax, [rsi + ENG_GRP_M]
    mov     [rsp + 1544], rax           ; m
    test    rax, rax
    jz      .dng_done

    mov     r14d, [rsi + ENG_GRP_CSR_OFF]
    lea     rbp, [rel moe_grp_b_idx]
    add     rbp, r14                    ; b_idx_base = &moe_grp_b_idx[csr_off]
    lea     r13, [rel moe_grp_w]
    lea     r13, [r13 + r14*4]
    mov     [rsp + 1552], r13           ; w_base_ptr = &moe_grp_w[csr_off]

    ; Build h_ptrs[0..m_pad-1], hsum_ptrs[0..m_pad-1], y_ptrs[0..m_pad-1]
    lea     r9,  [rax + 7]
    and     r9,  ~7                     ; m_pad = ceil(m/8)*8
    xor     r10d, r10d
.dng_prep_lp:
    cmp     r10, r9
    jae     .dng_prep_done
    mov     r11, r10
    cmp     r11, [rsp + 1544]
    jb      .dng_valid_k
    xor     r11d, r11d
.dng_valid_k:
    imul    rax, r11, Q4_FFN_BYTES
    lea     rax, [rdx + rax + ENG_SCR_H_OFF]
    mov     [rsp + r10*8], rax
    imul    rax, r11, Q4_XSUM_STRIDE
    lea     rax, [rdx + rax + ENG_SCR_XSUM_OFF]
    mov     [rsp + 512 + r10*8], rax
    movzx   eax, byte [rbp + r11]
    imul    rax, rax, Q4_DIM_BYTES
    add     rax, rcx
    mov     [rsp + 1024 + r10*8], rax
    inc     r10
    jmp     .dng_prep_lp
.dng_prep_done:

    imul    rax, r8, Q4_DN_ROW_B
    lea     r12, [rdi + Q4_GU_TOTAL_B]
    add     r12, rax                    ; dn_row_ptr = down + r0 * 288
    mov     r13, [rsp + 1552]           ; w_base_ptr
    mov     r15, [rsp + 1544]           ; m
    mov     rbx, r8                     ; r = r0 .. r1 - 1

.dng_row_lp:
    cmp     rbx, [rsp + 1536]
    jae     .dng_done

    lea     rax, [rbx + 1]
    xor     ebp, ebp
    cmp     rax, [rsp + 1536]
    jae     .dng_pf_zero
    mov     ebp, Q4_DN_ROW_B
.dng_pf_zero:
    ; Iterate tiles t = 0, 8, 16, ... < m while dn_row (288 B) stays hot in L1d
    xor     r14d, r14d
.dng_tile_lp:
    mov     rax, r15
    sub     rax, r14                    ; rem = m - t (>= 1)
    mov     rdi, r12
    lea     rsi, [rsp + r14*8]
    lea     rdx, [rsp + 512 + r14*8]
    mov     ecx, Q4_DN_NB
    mov     r8d, Q4_DN_QBYTES
    lea     r9,  [r12 + rbp]
    cmp     rax, 4
    ja      .dng_dot8
    cmp     rax, 2
    jbe     .dng_t0_dot2
    call    eng_q4_row_dot4
    jmp     .dng_t0_accum
.dng_t0_dot2:
    call    eng_q4_row_dot2
.dng_t0_accum:
    vmovups xmm4, [r13 + r14*4]
    vmulps  xmm0, xmm0, xmm4
    mov     rdx, r15
    sub     rdx, r14                    ; rem (1..4)
    lea     rcx, [rsp + 1024 + r14*8]
    mov     rax, [rcx + 0]
    vaddss  xmm1, xmm0, [rax + rbx*4]
    vmovss  [rax + rbx*4], xmm1
    cmp     rdx, 2
    jb      .dng_next_row
    vshufps xmm2, xmm0, xmm0, 1
    mov     rax, [rcx + 8]
    vaddss  xmm1, xmm2, [rax + rbx*4]
    vmovss  [rax + rbx*4], xmm1
    cmp     rdx, 3
    jb      .dng_next_row
    vshufps xmm2, xmm0, xmm0, 2
    mov     rax, [rcx + 16]
    vaddss  xmm1, xmm2, [rax + rbx*4]
    vmovss  [rax + rbx*4], xmm1
    cmp     rdx, 4
    jb      .dng_next_row
    vshufps xmm2, xmm0, xmm0, 3
    mov     rax, [rcx + 24]
    vaddss  xmm1, xmm2, [rax + rbx*4]
    vmovss  [rax + rbx*4], xmm1
    jmp     .dng_next_row

.dng_dot8:
    call    eng_q4_row_dot8
    vextractf128 xmm3, ymm0, 1
    vmovups xmm4, [r13 + r14*4]
    vmulps  xmm0, xmm0, xmm4
    lea     rcx, [rsp + 1024 + r14*8]
    mov     rax, [rcx + 0]
    vaddss  xmm1, xmm0, [rax + rbx*4]
    vmovss  [rax + rbx*4], xmm1
    vshufps xmm2, xmm0, xmm0, 1
    mov     rax, [rcx + 8]
    vaddss  xmm1, xmm2, [rax + rbx*4]
    vmovss  [rax + rbx*4], xmm1
    vshufps xmm2, xmm0, xmm0, 2
    mov     rax, [rcx + 16]
    vaddss  xmm1, xmm2, [rax + rbx*4]
    vmovss  [rax + rbx*4], xmm1
    vshufps xmm2, xmm0, xmm0, 3
    mov     rax, [rcx + 24]
    vaddss  xmm1, xmm2, [rax + rbx*4]
    vmovss  [rax + rbx*4], xmm1

    vmovups xmm4, [r13 + r14*4 + 16]
    vmulps  xmm0, xmm3, xmm4
    mov     rdx, r15
    sub     rdx, r14                    ; rem (>= 5)
    add     rcx, 32
    mov     rax, [rcx + 0]
    vaddss  xmm1, xmm0, [rax + rbx*4]
    vmovss  [rax + rbx*4], xmm1
    cmp     rdx, 6
    jb      .dng_tile_next
    vshufps xmm2, xmm0, xmm0, 1
    mov     rax, [rcx + 8]
    vaddss  xmm1, xmm2, [rax + rbx*4]
    vmovss  [rax + rbx*4], xmm1
    cmp     rdx, 7
    jb      .dng_tile_next
    vshufps xmm2, xmm0, xmm0, 2
    mov     rax, [rcx + 16]
    vaddss  xmm1, xmm2, [rax + rbx*4]
    vmovss  [rax + rbx*4], xmm1
    cmp     rdx, 8
    jb      .dng_tile_next
    vshufps xmm2, xmm0, xmm0, 3
    mov     rax, [rcx + 24]
    vaddss  xmm1, xmm2, [rax + rbx*4]
    vmovss  [rax + rbx*4], xmm1

.dng_tile_next:
    add     r14, 8
    cmp     r14, r15
    jb      .dng_tile_lp

.dng_next_row:
    add     r12, Q4_DN_ROW_B
    inc     rbx
    jmp     .dng_row_lp

.dng_done:
    vzeroupper
    add     rsp, 1576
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

    Q4_BLK_4ROW GU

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

    Q4_BLK_2ROW GU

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

    Q4_BLK_4ROW DN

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

    Q4_BLK_2ROW DN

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



; ============================================================================
; void eng_cpu_q4_embed_lookup(const void *emb_q4 [rdi], const uint32 *tok_ids [rsi],
;                              uint32 B [edx], float *dst_f32 [rcx], uint32 dim [r8d])
; Dequantizes B rows of row-wise Q4_0 [dim/2 nibbles][dim/32 fp16 scales]
; into FP32 [B, dim]. Strictly AVX1 (zero AVX2, zero F16C).
; ============================================================================
eng_cpu_q4_embed_lookup:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                     ; 6 pushes + 24 + 8 = 80 -> 16B aligned

    mov     r12, rdi                    ; emb_q4
    mov     r13, rsi                    ; tok_ids
    mov     r14d, edx                   ; B
    mov     r15, rcx                    ; dst_f32
    mov     ebp, r8d                    ; dim (mult of 32)
    mov     eax, ebp
    shr     eax, 5                      ; nb = dim / 32
    mov     [rsp + 0], eax              ; nb
    mov     ecx, ebp
    shr     ecx, 1                      ; qbytes = dim / 2
    mov     [rsp + 4], ecx              ; qbytes
    imul    eax, 18                     ; row_bytes = nb * 18
    mov     [rsp + 8], rax              ; row_bytes (u64)

    xor     ebx, ebx                    ; b = 0..B-1
.tok_lp:
    cmp     ebx, r14d
    jae     .done
    mov     eax, [r13 + rbx * 4]        ; tok_id
    imul    rax, [rsp + 8]
    lea     rdi, [r12 + rax]            ; row_ptr
    mov     ecx, [rsp + 4]
    lea     rsi, [rdi + rcx]            ; sc_ptr (fp16[nb])

    mov     rax, rbx
    imul    rax, rbp
    lea     rax, [r15 + rax * 4]        ; out_ptr
    mov     [rsp + 16], rax             ; save out_ptr across eng_fp16_to_f32 (clobbers ecx)

    xor     r8d, r8d                    ; bi = 0..nb-1
.blk_lp:
    cmp     r8d, [rsp + 0]
    jae     .next_tok

    ; scale = fp16_to_f32(sc_ptr[bi])
    movzx   eax, word [rsi + r8 * 2]
    call    eng_fp16_to_f32             ; xmm0 = scale (clobbers eax, ecx, edx, r10d; preserves rdi, rsi, r8)
    vshufps xmm0, xmm0, xmm0, 0         ; xmm0 = [sc, sc, sc, sc]

    ; 16 packed bytes -> 32 floats in 8 groups of 2 bytes (4 floats)
    mov     r9, r8
    shl     r9, 4                       ; bi * 16 bytes
    add     r9, rdi                     ; blk_q_ptr
    mov     r11, r8
    shl     r11, 7                      ; bi * 128 bytes (32 floats)
    add     r11, [rsp + 16]             ; blk_out_ptr
    xor     edx, edx                    ; j = 0..15 (step 2)
.byte_lp:
    movzx   eax, byte [r9 + rdx]
    mov     r10d, eax
    and     eax, 15
    sub     eax, 8
    vcvtsi2ss xmm1, xmm1, eax
    shr     r10d, 4
    sub     r10d, 8
    vcvtsi2ss xmm2, xmm2, r10d
    vinsertps xmm1, xmm1, xmm2, 0x10

    movzx   eax, byte [r9 + rdx + 1]
    mov     r10d, eax
    and     eax, 15
    sub     eax, 8
    vcvtsi2ss xmm2, xmm2, eax
    vinsertps xmm1, xmm1, xmm2, 0x20
    shr     r10d, 4
    sub     r10d, 8
    vcvtsi2ss xmm2, xmm2, r10d
    vinsertps xmm1, xmm1, xmm2, 0x30

    vmulps  xmm1, xmm1, xmm0
    vmovups [r11 + rdx * 8], xmm1
    add     edx, 2
    cmp     edx, 16
    jb      .byte_lp

    inc     r8d
    jmp     .blk_lp
.next_tok:
    inc     ebx
    jmp     .tok_lp
.done:
    vzeroupper
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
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
