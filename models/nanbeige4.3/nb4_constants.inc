; ============================================================================
; nb4_constants.inc — Nanbeige4.3-3B Looped Transformer (.nb4bin v1)
; Pure x86-64 NASM assembly (zero C, zero libc)
; Synchronized byte-for-byte with models/nanbeige4.3/export_nanbeige43.py
; ============================================================================

%ifndef NB4_CONSTANTS_INC
%define NB4_CONSTANTS_INC

; --- .nb4bin v1 Format ---
%define NB4_MAGIC                       0x3334424E  ; "NB43" LE
%define NB4_VERSION                     1
%define NB4_HEADER_BYTES                256
%define NB4_LD_SIZE                     64
%define NB4_OFF_LAYER_TABLE             256

; --- Model Dimensions ---
%define NB4_N_LAYERS                    22
%define NB4_NUM_LOOPS                   2
%define NB4_DIM                         3072
%define NB4_FFN                         10752
%define NB4_FFN_2X                      21504       ; gate + up
%define NB4_N_HEADS                     48
%define NB4_N_KV_HEADS                  8
%define NB4_HEAD_DIM                    128
%define NB4_Q_DIM                       6144        ; 48 * 128
%define NB4_KV_DIM                      1024        ; 8 * 128
%define NB4_QKV_DIM                     8192        ; 6144 + 1024 + 1024
%define NB4_VOCAB_SIZE                  166144
%define NB4_BOS_ID                      166100      ; <|im_start|>
%define NB4_EOS_ID                      166101      ; <|im_end|>
%define NB4_EOS_ID2                     166102      ; <|endoftext|>
%define NB4_HT_BITS                     20
%define NB4_HT_SHIFT                    44          ; 64 - 20

; --- Header Field Offsets ---
%define NB4_HDR_MAGIC                   0
%define NB4_HDR_VERSION                 4
%define NB4_HDR_N_LAYERS                8
%define NB4_HDR_NUM_LOOPS               12
%define NB4_HDR_DIM                     16
%define NB4_HDR_FFN                     20
%define NB4_HDR_N_HEADS                 24
%define NB4_HDR_N_KV_HEADS              28
%define NB4_HDR_HEAD_DIM                32
%define NB4_HDR_VOCAB_SIZE              36
%define NB4_HDR_BOS_ID                  40
%define NB4_HDR_EOS_ID                  44
%define NB4_HDR_EOS_ID2                 48
%define NB4_HDR_HT_BITS                 52
%define NB4_HDR_RMS_EPS                 56          ; f32 bits
%define NB4_HDR_ROPE_THETA              60          ; f32 bits
%define NB4_HDR_OFF_LAYER_TABLE         64          ; u64
%define NB4_HDR_OFF_TOKENIZER           72          ; u64
%define NB4_HDR_TOKENIZER_BYTES         80          ; u64
%define NB4_HDR_OFF_WEIGHTS             88          ; u64
%define NB4_HDR_WEIGHTS_BYTES           96          ; u64
%define NB4_HDR_TOTAL_FILE_BYTES        104         ; u64
%define NB4_HDR_W_TOKEN_EMBD            112         ; u32
%define NB4_HDR_W_OUTPUT_NORM           116         ; u32
%define NB4_HDR_W_LM_HEAD               120         ; u32
%define NB4_HDR_SKIP_LOOP_NORM          124         ; u32

; --- Layer Descriptor Field Offsets (64B per layer) ---
%define NB4_LD_W_ATTN_NORM              0           ; u32
%define NB4_LD_W_QKV                    4           ; u32
%define NB4_LD_W_O                      8           ; u32
%define NB4_LD_W_FFN_NORM               12          ; u32
%define NB4_LD_W_GATE_UP                16          ; u32
%define NB4_LD_W_DOWN                   20          ; u32

; --- Runtime Limits ---
%define NB4_MAX_CTX                     262144      ; 256K context (1x256K or 32x8K)
%define NB4_MAX_SLOTS                   32          ; up to 32 parallel sessions
%define NB4_MAX_PREFILL_B               256         ; chunked prefill batch size (4x BM=64 tiles, arena sized for B_max=256)

; --- KV Cache Strides per Token per Layer ---
; Q2_0 (SealKV RHT 2-bit): 8 kv_heads * 2 (K,V) * 9 u32 = 144 u32 = 576 B/tok/layer
; Q4_0:                    8 kv_heads * 2 (K,V) * 18 u32 = 288 u32 = 1152 B/tok/layer
%define NB4_KV_Q2_TOK_WORDS             144
%define NB4_KV_Q2_TOK_BYTES             576
%define NB4_KV_Q4_TOK_WORDS             288
%define NB4_KV_Q4_TOK_BYTES             1152

; --- Pipeline Indices (shared 0..7 + model 8..16 + extended 21..23) ---
%define NB4_PIPE_RMSNORM                0           ; ENG_PIPE_RMSNORM
%define NB4_PIPE_Q4_GEMM_B1             1           ; ENG_PIPE_Q4_GEMM_B1
%define NB4_PIPE_Q4_GEMM_B4             2           ; ENG_PIPE_Q4_GEMM_B4
%define NB4_PIPE_Q4_GEMM_B8             3           ; ENG_PIPE_Q4_GEMM_B8
%define NB4_PIPE_LMHEAD_B1              4           ; ENG_PIPE_LMHEAD_B1
%define NB4_PIPE_LMHEAD_B4              5           ; ENG_PIPE_LMHEAD_B4
%define NB4_PIPE_LMHEAD_B8              6           ; ENG_PIPE_LMHEAD_B8
%define NB4_PIPE_ARGMAX_PAIRS           7           ; ENG_PIPE_ARGMAX_PAIRS
%define NB4_PIPE_EMBED_Q4               8
%define NB4_PIPE_SWIGLU_PACKED          9
%define NB4_PIPE_ROPE_KV                10
%define NB4_PIPE_GQA_ATTN               11
%define NB4_PIPE_FFN_SWIGLU_B1          12
%define NB4_PIPE_GQA_PREFILL            13
%define NB4_PIPE_FFN_SWIGLU_B64         14
%define NB4_PIPE_GQA_PREFILL_FA2        15
%define NB4_PIPE_FFN_SWIGLU_B128        16
%define NB4_PIPE_Q4_GEMM_B32            21          ; ENG_PIPE_Q4_GEMM_B32
%define NB4_PIPE_Q4_GEMM_B64            22          ; ENG_PIPE_Q4_GEMM_B64
%define NB4_PIPE_Q4_GEMM_B128           23          ; ENG_PIPE_Q4_GEMM_B128
%define NB4_N_PIPES                     24

; --- Arena Layout (in float32 elements, total 16M floats = 64 MiB, 0 B extra VRAM) ---
; Sized for B_max = 256 tokens (all offsets multiples of 256 floats / 1 KiB):
;   hidden:      256 * 3072  =   786,432 floats ( 3.000 MiB)
;   norm:        256 * 3072  =   786,432 floats ( 3.000 MiB)
;   qkv:         256 * 8192  = 2,097,152 floats ( 8.000 MiB)
;   att_out:     256 * 6144  = 1,572,864 floats ( 6.000 MiB)
;   ffn_gu:       32 * 21504 =   688,128 floats ( 2.625 MiB; used only for 2 <= B <= 32)
;   ffn_act:     256 * 10752 = 2,752,512 floats (10.500 MiB)
;   lmhead_pairs: 32 * 10384 =   332,288 floats ( 1.268 MiB)
;   tok_ids:             256 =       256 floats ( 0.001 MiB)
;   splitk:    7,761,152 free floats (29.606 MiB -> >4.7x headroom over worst-case B=32 6.19 MiB)
%define NB4_ARENA_HIDDEN                0
%define NB4_ARENA_NORM                  786432
%define NB4_ARENA_QKV                   1572864
%define NB4_ARENA_ATT_OUT               3670016
%define NB4_ARENA_FFN_GU                5242880
%define NB4_ARENA_FFN_ACT               5931008
%define NB4_ARENA_LMHEAD_PAIRS          8683520
%define NB4_ARENA_TOK_IDS               9015808
%define NB4_ARENA_SPLITK                9016064
%define NB4_ARENA_TOTAL_FLOATS          16777216    ; 64 MiB
%define NB4_ARENA_TOTAL_BYTES           67108864

; --- Readback Buffer Layout (u32 offsets, total 64 KiB) ---
%define NB4_RB_ARGMAX_U32               0           ; u32[128] (0..511 B)
%define NB4_RB_TOKS_U32                 256         ; u32[256] (1024..2047 B)
%define NB4_RB_POSS_U32                 512         ; u32[256] (2048..3071 B)
%define NB4_RB_SEQS_U32                 768         ; u32[256] (3072..4095 B)
%define NB4_RB_TOTAL_BYTES              65536

; --- Staging / KV Xfer Buffer ---
%define NB4_XFER_BUF_BYTES              4194304     ; 4 MiB
%define NB4_LOGITS_BUF_BYTES            (NB4_VOCAB_SIZE * 4) ; 664,576 B (~649 KiB FP32 logits)

%endif ; NB4_CONSTANTS_INC
