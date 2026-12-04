; ============================================================================
; cpu_common.inc — Shared CPU Thread Pool & MoE Offload Structs/Constants
; Strictly AVX1 profile (zero AVX2, zero FMA, zero F16C)
; ============================================================================

%ifndef ENG_CPU_COMMON_INC
%define ENG_CPU_COMMON_INC

%define ENG_CPU_MAX_THREADS     4
%define ENG_CLONE_FLAGS         0x01310F00  ; CLONE_THREAD_FLAGS | CLONE_PARENT_SETTID | CLONE_CHILD_SETTID | CLONE_CHILD_CLEARTID
%define ENG_SPIN_WORKER         4000
%define ENG_SPIN_WAIT           8000
%define ENG_SPIN_RETRY          32

%define ENG_MAX_BATCH           8
%define ENG_MAX_MISSES          128
%define ENG_MAX_GROUPS          128

; MissJob struct (32 bytes, 8B aligned — identical across MiniCPM5 & Inkling-2)
%define ENG_MJOB_BATCH_IDX      0           ; uint32 (0..B-1)
%define ENG_MJOB_LAYER_IDX      4           ; uint32
%define ENG_MJOB_EXP_ID         8           ; uint32
%define ENG_MJOB_WEIGHT         12          ; float32
%define ENG_MJOB_EXP_OFF        16          ; uint64
%define ENG_MJOB_RESERVED       24          ; uint64
%define ENG_MJOB_SIZE           32

; MissGroup struct (64 bytes, cache-line aligned)
%define ENG_GRP_EXP_OFF         0           ; uint64
%define ENG_GRP_M               8           ; uint32 (1..8)
%define ENG_GRP_B_IDX           16          ; uint8[8]
%define ENG_GRP_WEIGHT          32          ; float32[8]
%define ENG_GRP_SIZE            64

; Unified per-thread TLS layout (sized for max of Q4_0 MC5 & Q2_0 IK2, 64B aligned)
;   Y stride   : max(8*2048*4=65536, 8*2304*4=73728) -> 73728 B
;   SCR stride : g[8][1152]=36864 + u[8][1152]=36864 + h[8][1152]=36864 + xsum[8][64]=2048 = 112640 B
%define ENG_TLS_Y_STRIDE        73728
%define ENG_TLS_SCR_STRIDE      112640
%define ENG_SCR_G_OFF           0           ; 36864 B
%define ENG_SCR_U_OFF           36864       ; 36864 B
%define ENG_SCR_H_OFF           73728       ; 36864 B
%define ENG_SCR_XSUM_OFF        110592      ; 2048 B

; EngMoeOps descriptor struct (88 bytes, read-only per model)
%define EMOE_DIM_BYTES          0           ; uint64 (8192 or 9216)
%define EMOE_FFN_BYTES          8           ; uint64 (2048 or 4608)
%define EMOE_XSUM_STRIDE        16          ; uint64 (256 or 144)
%define EMOE_GU_N               24          ; uint32 (512 or 1152)
%define EMOE_GU_N8              28          ; uint32 (gu_n / 8: 64 or 144)
%define EMOE_GU_NB              32          ; uint32 (64 or 36)
%define EMOE_DN_N               36          ; uint32 (2048 or 2304)
%define EMOE_DN_N2              40          ; uint32 (dn_n / 2: 1024 or 1152)
%define EMOE_DN_NB              44          ; uint32 (16 or 18)
%define EMOE_FN_PRECOMPUTE      48          ; void (*)(x [rdi], xsum [rsi], n_blk [edx])
%define EMOE_FN_ACT             56          ; void (*)(g [rdi], u [rsi], h [rdx], n [ecx])
%define EMOE_FN_GU_RANGE        64          ; void (*)(exp [rdi], x [rsi], scr [rdx], r0 [rcx], r1 [r8])
%define EMOE_FN_DN_RANGE        72          ; void (*)(exp [rdi], scr [rsi], y [rdx], w [xmm0], r0 [rcx], r1 [r8])
%define EMOE_FN_GU_RANGE_GRP    80          ; void (*)(exp [rdi], grp [rsi], x_in [rdx], scr [rcx], r0 [r8], r1 [r9])
%define EMOE_FN_DN_RANGE_GRP    88          ; void (*)(exp [rdi], grp [rsi], scr [rdx], y_out [rcx], r0 [r8], r1 [r9])
%define EMOE_STRUCT_SIZE        96

; ============================================================================
; Shared Pure-AVX1 Inline Reduction & Gather Macros (zero call overhead)
; ============================================================================

; Packed 4-wide horizontal sum: ymm%3..ymm%6 -> %1 = [sum0, sum1, sum2, sum3]
; Clobbers %2 (tmp xmm) and xmm%3..xmm%6.
%macro AVX1_HSUM4 6
    vextractf128 %2, ymm%3, 1
    vaddps       xmm%3, xmm%3, %2
    vextractf128 %2, ymm%4, 1
    vaddps       xmm%4, xmm%4, %2
    vextractf128 %2, ymm%5, 1
    vaddps       xmm%5, xmm%5, %2
    vextractf128 %2, ymm%6, 1
    vaddps       xmm%6, xmm%6, %2
    vhaddps      xmm%3, xmm%3, xmm%4
    vhaddps      xmm%5, xmm%5, xmm%6
    vhaddps      %1, xmm%3, xmm%5
%endmacro

; Packed 2-wide horizontal sum: ymm%3..ymm%4 -> %1 = [sum0, sum1, sum0, sum1]
; Clobbers %2 (tmp xmm) and xmm%3..xmm%4.
%macro AVX1_HSUM2 4
    vextractf128 %2, ymm%3, 1
    vaddps       xmm%3, xmm%3, %2
    vextractf128 %2, ymm%4, 1
    vaddps       xmm%4, xmm%4, %2
    vhaddps      xmm%3, xmm%3, xmm%4
    vhaddps      %1, xmm%3, xmm%3
%endmacro

; Scalar 1-wide horizontal sum of ymm%1, subtract [rbp + r8*4], multiply by
; fp16 block scale at [%2 + %3 + r8*2], and accumulate into %4.
; Clobbers xmm0, xmm4, eax, ecx, edx, r10d.
%macro AVX1_HSUM1_SCALE_ACCUM 4
    vextractf128 xmm0, ymm%1, 1
    vaddps      xmm4, xmm%1, xmm0
    vhaddps     xmm4, xmm4, xmm4
    vhaddps     xmm4, xmm4, xmm4
    vsubss      xmm4, xmm4, [rbp + r8*4]
    movzx       eax, word [%2 + %3 + r8*2]
    call        eng_fp16_to_f32
    vmulss      xmm4, xmm4, xmm0
    vaddss      %4, %4, xmm4
%endmacro

; Gather 4 float xsum values from pointer array [%2 + %3 + {0,8,16,24}] at
; element index %4 into %1. Clobbers rax.
%macro AVX1_GATHER4_XSUM 4
    mov         rax, [%2 + %3]
    vmovss      %1, [rax + %4*4]
    mov         rax, [%2 + %3 + 8]
    vinsertps   %1, %1, [rax + %4*4], 0x10
    mov         rax, [%2 + %3 + 16]
    vinsertps   %1, %1, [rax + %4*4], 0x20
    mov         rax, [%2 + %3 + 24]
    vinsertps   %1, %1, [rax + %4*4], 0x30
%endmacro


; Scale xmm0 by group weights [r13 + ENG_GRP_WEIGHT + w_off] and accumulate
; 4 scalar lanes into y_ptrs at [rsp + yptr_off + {0,8,16,24}][rbx].
; %1=w_off, %2=yptr_off, %3=m_base, %4=done_lbl, %5=checked (0=unconditional, 1=check r14 < m_base+{1,2,3})
; Clobbers rax, xmm0, xmm1, xmm2.
%macro AVX1_DNG_ACCUM4 5
    vmulps      xmm0, xmm0, [r13 + ENG_GRP_WEIGHT + (%1)]
    mov         rax, [rsp + (%2)]
    vaddss      xmm1, xmm0, [rax + rbx*4]
    vmovss      [rax + rbx*4], xmm1
%if %5
    cmp         r14, (%3) + 1
    jb          %4
%endif
    vshufps     xmm2, xmm0, xmm0, 1
    mov         rax, [rsp + (%2) + 8]
    vaddss      xmm1, xmm2, [rax + rbx*4]
    vmovss      [rax + rbx*4], xmm1
%if %5
    cmp         r14, (%3) + 2
    jb          %4
%endif
    vshufps     xmm2, xmm0, xmm0, 2
    mov         rax, [rsp + (%2) + 16]
    vaddss      xmm1, xmm2, [rax + rbx*4]
    vmovss      [rax + rbx*4], xmm1
%if %5
    cmp         r14, (%3) + 3
    jb          %4
%endif
    vshufps     xmm2, xmm0, xmm0, 3
    mov         rax, [rsp + (%2) + 24]
    vaddss      xmm1, xmm2, [rax + rbx*4]
    vmovss      [rax + rbx*4], xmm1
%endmacro

%endif ; ENG_CPU_COMMON_INC
