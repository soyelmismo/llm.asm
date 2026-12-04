; ============================================================================
; bf16_embed.asm — Shared Pure AVX1 BF16 Embedding Lookup & Math Utilities
;   - eng_cpu_bf16_embed_lookup(embd_bf16, tok_ids, B, out_f32, dim)
;   - eng_fp16_to_f32(eax = uint16 h) -> xmm0
;   - eng_expf_avx1(ymm0) -> ymm0
;   - eng_cpu_vec_add(dst, a, b, n)
; Strictly AVX1 profile (zero AVX2, zero FMA, zero F16C, zero LUTs)
; ============================================================================

bits 64
default rel

global eng_cpu_bf16_embed_lookup
global eng_fp16_to_f32
global eng_expf_avx1
global eng_cpu_vec_add

section .text

; ============================================================================
; void eng_cpu_bf16_embed_lookup(
;     rdi = ptr_token_embd_bf16,
;     rsi = ptr_tok_ids_u32,
;     rdx = B,
;     rcx = ptr_out_f32,
;     r8  = dim   (must be multiple of 16, e.g. 2048 or 2304)
; )
; ============================================================================
eng_cpu_bf16_embed_lookup:
    test        rdx, rdx
    jz          .done
    push        rbx
    push        r12

    mov         r11, r8
    shl         r11, 1                  ; embd_row_b = dim * 2
    mov         rbx, r8
    shl         rbx, 2                  ; dim_bytes  = dim * 4

    vpxor       xmm4, xmm4, xmm4        ; zero register for vpunpcklwd/hwd
    xor         r12d, r12d              ; b = 0
.batch_lp:
    cmp         r12, rdx
    jae         .done_pop

    mov         eax, [rsi + r12*4]      ; tok_id (zero-extended)
    imul        rax, r11                ; tok * embd_row_b
    lea         r9,  [rdi + rax]        ; src row ptr

    mov         rax, r12
    imul        rax, rbx                ; b * dim_bytes
    lea         r10, [rcx + rax]        ; dst row ptr

    xor         eax, eax                ; byte offset into BF16 row
.row_lp:
    cmp         rax, r11
    jae         .next_b

    ; 16 BF16 -> 16 F32 per iteration using strictly VEX-128 AVX1 ops
    vmovdqu     xmm0, [r9 + rax]        ; 8 BF16 [0..7]
    vmovdqu     xmm1, [r9 + rax + 16]   ; 8 BF16 [8..15]

    vpunpcklwd  xmm2, xmm4, xmm0        ; [0..3] << 16
    vpunpckhwd  xmm3, xmm4, xmm0        ; [4..7] << 16
    vmovups     [r10 + rax*2],      xmm2
    vmovups     [r10 + rax*2 + 16], xmm3

    vpunpcklwd  xmm2, xmm4, xmm1        ; [8..11] << 16
    vpunpckhwd  xmm3, xmm4, xmm1        ; [12..15] << 16
    vmovups     [r10 + rax*2 + 32], xmm2
    vmovups     [r10 + rax*2 + 48], xmm3

    add         rax, 32
    jmp         .row_lp

.next_b:
    inc         r12
    jmp         .batch_lp

.done_pop:
    pop         r12
    pop         rbx
.done:
    ret

; ============================================================================
; eng_fp16_to_f32(eax = uint16 h) -> xmm0 = float32 (lane 0)
; Pure scalar x86-64 IEEE-754 binary16 -> binary32 (zero F16C, zero LUTs).
; Clobbers ONLY eax, ecx, edx, r10d, xmm0.
; ============================================================================
eng_fp16_to_f32:
    mov         r10d, eax
    and         r10d, 0x8000
    shl         r10d, 16                ; sign bit -> bit 31
    mov         ecx, eax
    shr         ecx, 10
    and         ecx, 0x1F               ; exp5
    mov         edx, eax
    and         edx, 0x03FF             ; mant10

    test        ecx, ecx
    jz          .zero_or_sub
    cmp         ecx, 31
    je          .inf_or_nan

    ; Normal fp16: f32 = sign | ((exp5 + 112) << 23) | (mant10 << 13)
    add         ecx, 112
    shl         ecx, 23
    shl         edx, 13
    or          ecx, edx
    or          ecx, r10d
    vmovd       xmm0, ecx
    ret

.zero_or_sub:
    test        edx, edx
    jnz         .subnormal
    vmovd       xmm0, r10d              ; +/- 0.0f
    ret
.subnormal:
    bsr         ecx, edx                ; bit index 0..9
    mov         eax, 10
    sub         eax, ecx                ; shift = 10 - msb
    mov         ecx, eax
    shl         edx, cl
    and         edx, 0x03FF
    shl         edx, 13
    mov         ecx, 113
    sub         ecx, eax
    shl         ecx, 23
    or          ecx, edx
    or          ecx, r10d
    vmovd       xmm0, ecx
    ret

.inf_or_nan:
    shl         edx, 13
    or          edx, 0x7F800000
    or          edx, r10d
    vmovd       xmm0, edx
    ret

; ============================================================================
; ymm0 = eng_expf_avx1(ymm0)
; Strictly AVX1 8-wide float32 exp(x) (~2e-7 rel error, overflow/underflow safe).
; Clobbers ONLY ymm0..ymm5 (ymm6..ymm15 preserved).
; ============================================================================
eng_expf_avx1:
    vbroadcastss ymm4, [rel f_exp_lo]
    vcmpps      ymm5, ymm0, ymm4, 13    ; _CMP_GE_OS: mask = (x >= exp_lo)
    vmaxps      ymm0, ymm0, ymm4
    vbroadcastss ymm4, [rel f_exp_hi]
    vminps      ymm0, ymm0, ymm4

    ; n = round(x * log2(e))
    vbroadcastss ymm1, [rel f_log2e]
    vmulps      ymm1, ymm0, ymm1
    vroundps    ymm1, ymm1, 0           ; n as float32
    vcvtps2dq   ymm2, ymm1              ; n as int32

    ; r = x - n*ln2_hi - n*ln2_lo
    vbroadcastss ymm3, [rel f_ln2_hi]
    vmulps      ymm3, ymm1, ymm3
    vsubps      ymm0, ymm0, ymm3
    vbroadcastss ymm3, [rel f_ln2_lo]
    vmulps      ymm3, ymm1, ymm3
    vsubps      ymm0, ymm0, ymm3        ; ymm0 = r in [-ln2/2, ln2/2]

    ; Horner: p = 1 + r*(1 + r*(c2 + r*(c3 + r*(c4 + r*(c5 + r*c6)))))
    vbroadcastss ymm1, [rel f_exp_c6]
    vmulps      ymm1, ymm1, ymm0
    vbroadcastss ymm3, [rel f_exp_c5]
    vaddps      ymm1, ymm1, ymm3
    vmulps      ymm1, ymm1, ymm0
    vbroadcastss ymm3, [rel f_exp_c4]
    vaddps      ymm1, ymm1, ymm3
    vmulps      ymm1, ymm1, ymm0
    vbroadcastss ymm3, [rel f_exp_c3]
    vaddps      ymm1, ymm1, ymm3
    vmulps      ymm1, ymm1, ymm0
    vbroadcastss ymm3, [rel f_exp_c2]
    vaddps      ymm1, ymm1, ymm3
    vmulps      ymm1, ymm1, ymm0
    vbroadcastss ymm3, [rel f_one]
    vaddps      ymm1, ymm1, ymm3
    vmulps      ymm1, ymm1, ymm0
    vaddps      ymm1, ymm1, ymm3        ; ymm1 = exp(r)

    ; 2^n via 128-bit integer ops (strictly AVX1: zero AVX2 vpaddd/vpslld on ymm!)
    vmovdqa     xmm4, [rel i_127x4]
    vextractf128 xmm3, ymm2, 1
    vpaddd      xmm2, xmm2, xmm4
    vpslld      xmm2, xmm2, 23
    vpaddd      xmm3, xmm3, xmm4
    vpslld      xmm3, xmm3, 23
    vinsertf128 ymm2, ymm2, xmm3, 1     ; ymm2 = 2^n as float32

    vmulps      ymm0, ymm1, ymm2
    vandps      ymm0, ymm0, ymm5        ; flush underflow to 0.0
    ret

; ============================================================================
; void eng_cpu_vec_add(float *dst [rdi], const float *a [rsi],
;                      const float *b [rdx], uint64 n [rcx])
; ============================================================================
eng_cpu_vec_add:
    xor     eax, eax
.vec_lp:
    lea     r8, [rax + 8]
    cmp     r8, rcx
    ja      .tail
    vmovups ymm0, [rsi + rax * 4]
    vaddps  ymm0, ymm0, [rdx + rax * 4]
    vmovups [rdi + rax * 4], ymm0
    add     rax, 8
    jmp     .vec_lp
.tail:
    cmp     rax, rcx
    jae     .done
    vmovss  xmm0, [rsi + rax * 4]
    vaddss  xmm0, xmm0, [rdx + rax * 4]
    vmovss  [rdi + rax * 4], xmm0
    inc     rax
    jmp     .tail
.done:
    vzeroupper
    ret

section .rodata
align 32
i_127x4:        dd 127, 127, 127, 127
align 4
f_one:          dd 1.0
f_exp_hi:       dd 88.3762626647949
f_exp_lo:       dd -87.3365447504000
f_log2e:        dd 1.4426950408889634
f_ln2_hi:       dd 0.693359375
f_ln2_lo:       dd -0.000212194440
f_exp_c2:       dd 0.5
f_exp_c3:       dd 0.1666666716337204
f_exp_c4:       dd 0.0416666679084301
f_exp_c5:       dd 0.008333333767950535
f_exp_c6:       dd 0.0013888889225199819

section .note.GNU-stack noalloc noexec nowrite progbits
