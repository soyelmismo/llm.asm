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

%endif ; ENG_CPU_COMMON_INC
