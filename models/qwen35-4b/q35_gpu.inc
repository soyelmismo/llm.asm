; ==========
; q35_gpu.inc - Vulkan arena / pipeline layout for Qwen3.5-4B (.q35bin v1)
; Pure x86-64 NASM (zero libc) + Vulkan 1.3, RX 470 (Polaris 10, Wave64)
; ==========

%ifndef Q35_GPU_INC
%define Q35_GPU_INC

; --- Arena layout (float offsets, 64B aligned blocks) ---
; B = max tokens in flight per dispatch (prefill chunk / decode batch)
%define Q35_MAX_B               8

; Metadata (u32 as floatBits)
%define Q35_ARENA_TOK_IDS       0           ; B u32
%define Q35_ARENA_POS_IDS       128         ; B u32
%define Q35_ARENA_SEQ_IDS       256         ; B u32
; Activations
%define Q35_ARENA_X             384         ; B * 2560
%define Q35_ARENA_XN            328064      ; B * 2560  (328064 = 384 + 128*2560 = 328064)
%define Q35_ARENA_QKV_OR_QG     655744      ; B * 8192  (GDN QKV / full Q+gate)
%define Q35_ARENA_Z_OR_KV       1704128     ; B * 4096  (GDN z gate / full KV tmp K+V = 1024)
%define Q35_ARENA_OUT           2228256     ; B * 4096  (GDN out / full attn out)
%define Q35_ARENA_BLOCK_OUT     2752576     ; B * 2560
%define Q35_ARENA_GATE_UP       3080832     ; B * 9216
%define Q35_ARENA_FFN_H         4260992     ; B * 9216
%define Q35_ARENA_AB            5441152     ; B * 64    (alpha[32] | beta[32])
%define Q35_ARENA_CONV_TMP      5449344     ; B * 8192  (conv input copy, if needed)
%define Q35_ARENA_ARGMAX_PAIRS  6498304     ; 2*(vocab/4) u32 = 124160 u32 per batch item
%define Q35_ARGMAX_PAIRS_PER_B  124160      ; 2*(248320/4)
%define Q35_ARENA_INV_FREQ      (Q35_ARENA_ARGMAX_PAIRS + Q35_MAX_B * Q35_ARGMAX_PAIRS_PER_B)  ; 64 floats (rope_dim/2 max)
%define Q35_ARENA_TOTAL_FLOATS  (Q35_ARENA_INV_FREQ + 64)

; --- Descriptor set (5 bindings) ---
%define Q35_NUM_BINDINGS        6
%define Q35_BIND_WEIGHTS        0
%define Q35_BIND_ARENA          1
%define Q35_BIND_READBACK       2
%define Q35_BIND_KV             3
%define Q35_BIND_SCRATCH        4
%define Q35_BIND_STATE          5           ; vk_deltanet.comp declares StateF at binding 5
%define Q35_PUSH_CONST_SIZE     64

; --- Readback layout (HOST_CACHED, B * vocab logits + pairs) ---
%define Q35_RB_META_IDS_B       0           ; 3 * B * 4
%define Q35_X_IO_B             4096        ; B * 2560 * 4 (embedding output)
%define Q35_RB_ARGMAX_B         4096        ; B u32
%define Q35_RB_LOGITS_B         8192        ; B * 248320 * 4
%define Q35_RB_SAFE_B           504832      ; past argmax pairs (8192 + 62080*8)
%define Q35_RB_TOTAL_BYTES      16777216

; --- State buffer: per rec layer: conv state 3*8192 | rec state 32*128*128 ---
%define Q35_GDN_CONV_FLOATS       24576       ; 3 * 8192       ; 3 * 8192
%define Q35_GDN_REC_FLOATS        524288      ; 32 * 128 * 128      ; 32 * 128 * 128
%define Q35_STATE_PER_LAYER     (Q35_GDN_CONV_FLOATS + Q35_GDN_REC_FLOATS)
%define Q35_STATE_TOTAL         (24 * Q35_STATE_PER_LAYER)

; --- Local pipeline indices (shared engine ones are ENG_PIPE_*) ---
%define P_RMSNORM               ENG_PIPE_RMSNORM
%define P_Q4_GEMM_B1            ENG_PIPE_Q4_GEMM_B1
%define P_Q4_GEMM_B4            ENG_PIPE_Q4_GEMM_B4
%define P_Q4_GEMM_B8            ENG_PIPE_Q4_GEMM_B8
%define P_LMHEAD_B1             ENG_PIPE_LMHEAD_B1
%define P_LMHEAD_B4             ENG_PIPE_LMHEAD_B4
%define P_LMHEAD_B8             ENG_PIPE_LMHEAD_B8
%define P_ARGMAX_PAIRS          ENG_PIPE_ARGMAX_PAIRS
%define P_SWIGLU                8           ; vk_swiglu (ACT_MODE=0, 16B PC)
%define P_VEC_ADD               9           ; vk_vec_add
%define P_F32_GEMV              10          ; vk_f32_gemv
%define P_GQA_ATTN              11          ; vk_gqa_attn (GQA_MODE=5)
%define P_ROPE_KV               12          ; vk_rope_kv (ROPE_MODE=3)
%define P_DELTANET              13          ; vk_deltanet
%define P_EMBED                 14          ; vk_embed_q4
%define P_COUNT                 15

; --- SPIR-V table slots (index = P_*) ---
; 0..7 shared engine blobs (see vk_shaders.asm), 8..14 model-local blobs.

; --- LayerDesc field offsets (16 u32 per layer, see q35_format.py) ---
%define Q35_LD_SIZE             64
%define Q35_LD_IS_FULL          0
%define Q35_LD_ATTN_NORM        4
%define Q35_LD_QKV              8
%define Q35_LD_QGATE            12
%define Q35_LD_OUT              20
%define Q35_LD_QNORM            24
%define Q35_LD_KNORM            32
%define Q35_LD_K                12
%define Q35_LD_V                16
%define Q35_LD_FFN_NORM         28
%define Q35_LD_POST_NORM        28
%define Q35_LD_FFN_GATE         36
%define Q35_LD_FFN_UP           40
%define Q35_LD_FFN_DOWN         44
%define Q35_LD_SSM_A            48
%define Q35_LD_SSM_ALPHA        52
%define Q35_LD_SSM_BETA         56
%define Q35_LD_SSM_CONV         60
%define Q35_LD_SSM_OUT          60           ; f[15] = ssm_out (recurrent layers)

; --- SSM side table fields (4 u32 per rec layer) ---
%define Q35_SX_SIZE             16
%define Q35_SX_DT_BIAS          0
%define Q35_SX_NORM             4
%define Q35_SX_OUT              8

%endif ; Q35_GPU_INC
