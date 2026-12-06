; ============================================================================
; qw4_constants.inc — Qwen4-35B-A3B (.qw4bin v1) Model, Strata Q2_0 Cache,
;                     KV Cache (c=4 x 64K, Q2_0 / Q4_0), GDN & PLE State,
;                     Arena Layout & Vulkan 1.3 Engine State Offsets
; Pure x86-64 NASM assembly (zero C, zero libc — shared/vk_constants.inc)
; Synchronized byte-for-byte with models/qwen4-35b-a3b/export_qwen4.py
; ============================================================================

%ifndef QW4_CONSTANTS_INC
%define QW4_CONSTANTS_INC

%include "vk_constants.inc"

; --- .qw4bin v1 Format & Model Dimensions (Qwen4-35B-A3B) ---
%define QW4_MAGIC                           0x42345751  ; "QW4B"
%define QW4_VERSION                         1
%define QW4_PLE_META_MAGIC                  0x4C503451  ; "Q4PL"
%define QW4_PLE_META_VERSION                1

%define QW4_HEADER_BYTES                    256
%define QW4_LD_SIZE                         96          ; 24 * u32 = 96 B x 40 = 3840 B (256 + 3840 = 4096 exact)
%define QW4_OFF_LAYER_TABLE                 0x100       ; 256
%define QW4_OFF_TOKENIZER_ALIGN             0x1000      ; 4096
%define QW4_TOK_HEADER_BYTES                64          ; <8Q>

%define QW4_N_LAYERS                        40          ; 30 GDN (linear_attention) + 10 Full-Attn (QSA)
%define QW4_N_GDN_LAYERS                    30
%define QW4_N_FULL_LAYERS                   10          ; layers 3, 7, 11, 15, 19, 23, 27, 31, 35, 39
%define QW4_DIM                             2048
%define QW4_HC_COUNT                        4
%define QW4_HC_DIM                          8192        ; 4 * 2048
%define QW4_HC_LOWRANK                      256
%define QW4_VOCAB_SIZE                      248320
%define QW4_EOS_ID                          248044

; MoE + Shared Expert
%define QW4_N_EXPERTS                       256
%define QW4_TOP_K                           8
%define QW4_MOE_FF                          512
%define QW4_SH_FF                           512
%define QW4_SH_GU_DIM                       1024        ; shared gate[512] + up[512]
%define QW4_TOTAL_EXPERTS                   10240       ; 40 * 256
%define QW4_RAM_MASK_BYTES                  10240       ; uint8[40, 256]

; Full Attention (QSA — every 4th layer)
%define QW4_FULL_HQ                         16
%define QW4_FULL_HKV                        2
%define QW4_FULL_HD                         256
%define QW4_FULL_Q_DIM                      4096        ; 16 * 256
%define QW4_FULL_Q_GATE_DIM                 8192        ; q_proj outputs [16, 512] = Q + Gate
%define QW4_FULL_KV_DIM                     512         ; 2 * 256
%define QW4_ROPE_DIM                        64          ; partial_rotary_factor (0.25) * 256
%define QW4_IDX_N_HEADS                     4
%define QW4_IDX_KV_HEADS                    1
%define QW4_IDX_HD                          128
%define QW4_IDX_QK_DIM                      640         ; (4 + 1) * 128
%define QW4_IDX_COMPRESS_RATIO              4
%define QW4_IDX_BUDGET                      2048

; GatedDeltaNet (GDN — 30 linear_attention layers)
%define QW4_GDN_HK                          16
%define QW4_GDN_HV                          32
%define QW4_GDN_HD                          128
%define QW4_GDN_KEY_DIM                     2048        ; 16 * 128
%define QW4_GDN_VAL_DIM                     4096        ; 32 * 128
%define QW4_GDN_QKV_DIM                     8192        ; 2 * 2048 + 4096
%define QW4_GDN_CONV_K                      4
%define QW4_GDN_CONV_STATE_LEN              3           ; conv_k - 1
%define QW4_GDN_CONV_STATE_FLOATS           24576       ; 3 * 8192 per GDN layer per slot
%define QW4_GDN_REC_FLOATS                  524288      ; 32 * 128 * 128 per GDN layer per slot (2.00 MiB)

; PLE (Per-Layer Embedding at layer 1, 1-based layer 2)
%define QW4_PLE_LAYER_IDX                   1
%define QW4_PLE_EMBED_DIM                   2048        ; 16 heads * 128 dim
%define QW4_PLE_ROW_DIM                     128
%define QW4_PLE_NGRAM_SIZE                  3
%define QW4_PLE_HEADS_PER_NGRAM             8
%define QW4_PLE_TOTAL_HEADS                 16          ; (3 - 1) * 8
%define QW4_PLE_CONV_K                      4
%define QW4_PLE_CONV_DILATION               3
%define QW4_PLE_CONV_STATE_LEN              9           ; (4 - 1) * 3
%define QW4_PLE_CONV_STATE_FLOATS           73728       ; 9 * 8192 per slot (288 KiB)

; Concurrency, Context & Tokenizer
%define QW4_MAX_SLOTS                       4           ; c=4 concurrent 64K streams
%define QW4_MAX_BATCH                       4
%define QW4_MAX_PREFILL_BATCH               512
%define QW4_MAX_CTX                         65536       ; 64K context per slot (c=4 x 64K)
%define QW4_HT_BITS                         20
%define QW4_HT_SIZE                         1048576     ; 1 << 20
%define QW4_HT_MASK                         1048575

; Host RAM token_embd (Q4_0, block=32, 18 B/block)
%define QW4_Q4_0_BLOCK_ELEMS                32
%define QW4_Q4_0_BLOCK_BYTES                18
%define QW4_EMBD_ROW_BYTES                  1152        ; (2048 / 32) * 18
%define QW4_TOKEN_EMBD_BYTES                286064640   ; 248320 * 1152 B (~272.81 MiB)

; --- .qw4bin v1 Header Offsets (256 B, struct "<20I4f13Q10I" = 240 B + 16 B zero pad) ---
%define QW4_HDR_MAGIC                       0           ; uint32 ("QW4B" = 0x42345751)
%define QW4_HDR_VERSION                     4           ; uint32 (1)
%define QW4_HDR_N_LAYERS                    8           ; uint32 (40)
%define QW4_HDR_HIDDEN_SIZE                 12          ; uint32 (2048)
%define QW4_HDR_HC_COUNT                    16          ; uint32 (4)
%define QW4_HDR_HC_LOWRANK                  20          ; uint32 (256)
%define QW4_HDR_VOCAB_SIZE                  24          ; uint32 (248320)
%define QW4_HDR_N_EXPERTS                   28          ; uint32 (256)
%define QW4_HDR_TOP_K                       32          ; uint32 (8)
%define QW4_HDR_MOE_FF                      36          ; uint32 (512)
%define QW4_HDR_FULL_HQ                     40          ; uint32 (16)
%define QW4_HDR_FULL_HKV                    44          ; uint32 (2)
%define QW4_HDR_FULL_HD                     48          ; uint32 (256)
%define QW4_HDR_GDN_HK                      52          ; uint32 (16)
%define QW4_HDR_GDN_HV                      56          ; uint32 (32)
%define QW4_HDR_GDN_HD                      60          ; uint32 (128)
%define QW4_HDR_PLE_LAYER_IDX               64          ; uint32 (1)
%define QW4_HDR_EOS_ID                      68          ; uint32 (248044)
%define QW4_HDR_FLAGS                       72          ; uint32 (QW4_HFLAG_*)
%define QW4_HDR_HT_BITS                     76          ; uint32 (20)
%define QW4_HDR_RMS_EPS                     80          ; float32 (1e-6)
%define QW4_HDR_ROPE_THETA                  84          ; float32 (10000000.0)
%define QW4_HDR_PARTIAL_ROTARY              88          ; float32 (0.25)
%define QW4_HDR_KQ_SCALE                    92          ; float32 (0.0625 = 1/sqrt(256))
%define QW4_HDR_OFF_LAYER_TABLE             96          ; uint64 (0x100)
%define QW4_HDR_OFF_TOKENIZER               104         ; uint64 (0x1000)
%define QW4_HDR_TOKENIZER_BYTES             112         ; uint64
%define QW4_HDR_OFF_WEIGHTS_GPU             120         ; uint64 (4096B aligned)
%define QW4_HDR_WEIGHTS_GPU_BYTES           128         ; uint64
%define QW4_HDR_OFF_PLE_NGRAM_META          136         ; uint64 (4096B aligned)
%define QW4_HDR_PLE_NGRAM_META_BYTES        144         ; uint64
%define QW4_HDR_OFF_RAM_MASK                152         ; uint64 (4096B aligned, 10240 B)
%define QW4_HDR_OFF_TOKEN_EMBD              160         ; uint64 (4096B aligned)
%define QW4_HDR_TOKEN_EMBD_BYTES            168         ; uint64 (286064640)
%define QW4_HDR_OFF_MOE_EXPERTS             176         ; uint64 (4096B aligned)
%define QW4_HDR_MOE_EXPERT_STRIDE           184         ; uint64 (884736)
%define QW4_HDR_TOTAL_FILE_BYTES            192         ; uint64
%define QW4_HDR_W_FINAL_HC_NORM             200         ; uint32 word off in weights_gpu (F32 [8192])
%define QW4_HDR_W_FINAL_HC_DOWN             204         ; uint32 word off in weights_gpu (F32 [256, 8192])
%define QW4_HDR_W_FINAL_HC_UP               208         ; uint32 word off in weights_gpu (F32 [8192, 256])
%define QW4_HDR_W_LM_HEAD                   212         ; uint32 word off in weights_gpu (Q4_0 [248320, 2048])
%define QW4_HDR_W_PLE_KEY_PROJ              216         ; uint32 word off in weights_gpu (Q4_0 [8192, 2048])
%define QW4_HDR_W_PLE_VAL_PROJ              220         ; uint32 word off in weights_gpu (Q4_0 [2048, 2048])
%define QW4_HDR_W_PLE_NORM_KEY              224         ; uint32 word off in weights_gpu (F32 [8192])
%define QW4_HDR_W_PLE_NORM_QUERY            228         ; uint32 word off in weights_gpu (F32 [8192])
%define QW4_HDR_W_PLE_NORM_CONV             232         ; uint32 word off in weights_gpu (F32 [8192])
%define QW4_HDR_W_PLE_CONV1D                236         ; uint32 word off in weights_gpu (F32 [8192, 4])
; bytes 240..255 reserved (16 B zero pad)

; Header flags (QW4_HDR_FLAGS)
%define QW4_HFLAG_HAS_SPLIT_ROUTERS         1           ; 1 << 0 (both stock & fast routers present)
%define QW4_HFLAG_HAS_RAM_MASK              2           ; 1 << 1 (split.ram_mask present for STRATA warmup)
%define QW4_HFLAG_HAS_PLE_META              4           ; 1 << 2 (ple_ngram_meta present)
%define QW4_HFLAG_EMBD_Q4_0                 8           ; 1 << 3 (token_embd is Q4_0)
%define QW4_HFLAG_EXPERTS_Q2_0              16          ; 1 << 4 (moe_experts are Q2_0)

; --- LayerDesc (96 bytes = 24 * uint32 per layer at offset 0x100 + l * 96) ---
%define QW4_LD_FLAGS                        0           ; uint32 (QW4_LFLAG_*)
%define QW4_LD_W_ATTN_HC_NORM               4           ; uint32 word off (F32 [8192])
%define QW4_LD_W_ATTN_HC_DOWN               8           ; uint32 word off (Q4_0 [256, 8192])
%define QW4_LD_W_ATTN_HC_UP                 12          ; uint32 word off (Q4_0 [8192, 256])
%define QW4_LD_W_ATTN_HC_INJ                16          ; uint32 word off (F32 [4, 8192])
%define QW4_LD_W_MLP_HC_NORM                20          ; uint32 word off (F32 [8192])
%define QW4_LD_W_MLP_HC_DOWN                24          ; uint32 word off (Q4_0 [256, 8192])
%define QW4_LD_W_MLP_HC_UP                  28          ; uint32 word off (Q4_0 [8192, 256])
%define QW4_LD_W_MLP_HC_INJ                 32          ; uint32 word off (F32 [4, 8192])

; Attention union (offsets 36..68, 9 u32 words):
;   GDN (linear_attention, LFLAG_IS_FULL == 0):
%define QW4_LD_W_GDN_QKV                    36          ; Q4_0 [8192, 2048]
%define QW4_LD_W_GDN_Z                      40          ; Q4_0 [4096, 2048]
%define QW4_LD_W_GDN_OUT                    44          ; Q4_0 [2048, 4096]
%define QW4_LD_W_GDN_A                      48          ; F32  [32, 2048]
%define QW4_LD_W_GDN_B                      52          ; F32  [32, 2048]
%define QW4_LD_W_GDN_CONV1D                 56          ; F32  [8192, 4]
%define QW4_LD_W_GDN_ALOG                   60          ; F32  [32]
%define QW4_LD_W_GDN_DT_BIAS                64          ; F32  [32]
%define QW4_LD_W_GDN_NORM                   68          ; F32  [128]
;   Full-Attn (QSA, LFLAG_IS_FULL == 1):
%define QW4_LD_W_FULL_Q                     36          ; Q4_0 [8192, 2048] (interleaved Q+Gate)
%define QW4_LD_W_FULL_K                     40          ; Q4_0 [512, 2048]
%define QW4_LD_W_FULL_V                     44          ; Q4_0 [512, 2048]
%define QW4_LD_W_FULL_O                     48          ; Q4_0 [2048, 4096]
%define QW4_LD_W_FULL_QNORM                 52          ; F32  [256]
%define QW4_LD_W_FULL_KNORM                 56          ; F32  [256]
%define QW4_LD_W_IDX_QK                     60          ; F32  [640, 2048]
%define QW4_LD_W_IDX_QNORM                  64          ; F32  [128]
%define QW4_LD_W_IDX_KNORM                  68          ; F32  [128]

; MoE & Shared Expert (offsets 72..92):
%define QW4_LD_W_ROUTER_STOCK               72          ; F32  [256, 2048]
%define QW4_LD_W_ROUTER_FAST                76          ; F32  [256, 2048]
%define QW4_LD_W_SH_GU                      80          ; Q4_0 [1024, 2048] (gate[512] + up[512])
%define QW4_LD_W_SH_DOWN                    84          ; Q4_0 [2048, 512]
%define QW4_LD_W_SH_GATE                    88          ; F32  [2048]
%define QW4_LD_RSVD0                        92          ; uint32 (0)

; Layer flags (QW4_LD_FLAGS)
%define QW4_LFLAG_IS_FULL                   1           ; 1 << 0
%define QW4_LFLAG_HAS_PLE                   2           ; 1 << 1

; --- PLE n-gram Metadata Section Header (64 B at off_ple_ngram_meta) ---
%define QW4_PLEM_MAGIC                      0           ; uint32 ("Q4PL")
%define QW4_PLEM_VERSION                    4           ; uint32 (1)
%define QW4_PLEM_NUM_ROWS                   8           ; uint64
%define QW4_PLEM_DIM                        16          ; uint32 (128)
%define QW4_PLEM_BLOCK_ROWS                 20          ; uint32 (4096)
%define QW4_PLEM_N_BUCKETS                  24          ; uint32
%define QW4_PLEM_N_LUTS                     28          ; uint32
%define QW4_PLEM_NGRAM_SIZE                 32          ; uint32 (3)
%define QW4_PLEM_HEADS_PER_NGRAM            36          ; uint32 (8)
%define QW4_PLEM_OFF_HASH_PARAMS            40          ; uint32 (rel)
%define QW4_PLEM_OFF_BUCKETS                44          ; uint32 (rel, 32 B/bucket)
%define QW4_PLEM_OFF_BUCKET_S_IN            48          ; uint32 (rel, F32 [n_buckets, 128])
%define QW4_PLEM_OFF_BUCKET_MEAN            52          ; uint32 (rel, F32 [n_buckets, 128])
%define QW4_PLEM_OFF_LUT_TABLE              56          ; uint32 (rel, 16 B/lut desc)
%define QW4_PLEM_BUCKET_STRIDE              32          ; <QQIIII> (byte_off, nbytes, rows, row_bytes, fmt_id, has_mean)
%define QW4_PLEM_LUT_DESC_STRIDE            16          ; <4I> (fmt_id, n_elems, off_f32, 0)

; --- Strata Expert Cache (Q2_0, block=64, 18 B/block, 100% compatible with vk_moe_ffn MOE_MODE==1 & moe_offload.asm) ---
%define QW4_Q2_0_BLOCK_ELEMS                64
%define QW4_Q2_0_BLOCK_BYTES                18
%define QW4_EXP_GU_ROWS                     1024        ; 0..511 gate, 512..1023 up
%define QW4_EXP_GU_ROW_B                    576         ; (2048 / 64) * 18 = 512 packed + 64 scales
%define QW4_EXP_GU_ROW_W                    144         ; 576 / 4
%define QW4_EXP_DOWN_ROWS                   2048
%define QW4_EXP_DOWN_ROW_B                  144         ; (512 / 64) * 18 = 128 packed + 16 scales
%define QW4_EXP_DOWN_ROW_W                  36          ; 144 / 4
%define QW4_EXP_GATE_UP_B                   589824      ; 1024 * 576
%define QW4_EXP_GATE_UP_W                   147456      ; 589824 / 4
%define QW4_EXP_DOWN_OFF_W                  147456      ; u32 offset of down inside expert
%define QW4_EXP_DOWN_B                      294912      ; 2048 * 144
%define QW4_EXP_DOWN_W                      73728       ; 294912 / 4
%define QW4_EXP_STRIDE_B                    884736      ; 589824 + 294912 (864 KiB/expert)
%define QW4_EXP_STRIDE_W                    221184      ; 884736 / 4
%define QW4_MOE_TOTAL_BYTES                 9059696640  ; 10240 * 884736 = 8.4375 GiB
%define QW4_MAX_STRATA_SLOTS                3072        ; up to 2.53 GiB hot experts in VRAM (1345 ram_mask = 1.11 GiB)
%define QW4_STAGING_BYTES                   33554432    ; 32 MiB WC staging bank (37 experts/wave)

; --- KV Cache Geometry (10 full-attn layers, kv_heads=2, hd=256 -> kv_dim=512 per K and per V) ---
; Q2_0 (block=64, 18 B/blk): 4 blks/head = 72 B/head -> K=144 B, V=144 B -> 288 B/tok/layer (72 u32)
;   c=4 x 64K x 10 layers: 4 * 65536 * 10 * 288 = 754,974,720 B (720.00 MiB)
; Q4_0 (block=32, 18 B/blk): 8 blks/head = 144 B/head -> K=288 B, V=288 B -> 576 B/tok/layer (144 u32)
;   c=4 x 64K x 10 layers: 4 * 65536 * 10 * 576 = 1,509,949,440 B (1,440.00 MiB = 1.41 GiB)
%define QW4_KV_MODE_Q4_0                    0
%define QW4_KV_MODE_Q2_0                    1
%define QW4_KV_Q2_HEAD_B                    72          ; 4 * 18 B
%define QW4_KV_Q2_HEAD_W                    18          ; 72 / 4
%define QW4_KV_Q2_K_B                       144         ; 2 * 72 B
%define QW4_KV_Q2_K_W                       36          ; 144 / 4
%define QW4_KV_Q2_TOK_B                     288         ; K + V per token per full layer
%define QW4_KV_Q2_TOK_W                     72          ; 288 / 4
%define QW4_KV_Q2_TOTAL_C4_64K_B            754974720   ; 720.00 MiB
%define QW4_KV_Q4_HEAD_B                    144         ; 8 * 18 B
%define QW4_KV_Q4_HEAD_W                    36          ; 144 / 4
%define QW4_KV_Q4_K_B                       288         ; 2 * 144 B
%define QW4_KV_Q4_K_W                       72          ; 288 / 4
%define QW4_KV_Q4_TOK_B                     576         ; K + V per token per full layer
%define QW4_KV_Q4_TOK_W                     144         ; 576 / 4
%define QW4_KV_Q4_TOTAL_C4_64K_B            1509949440  ; 1,440.00 MiB

; Recurrent GDN + Conv + PLE State Buffer Capacities (c=4 slots)
%define QW4_GDN_REC_TOTAL_C4_B              251658240   ; 30 * 4 * 524288 * 4 = 240.00 MiB
%define QW4_GDN_CONV_TOTAL_C4_B             11796480    ; 30 * 4 * 24576 * 4  = 11.25 MiB
%define QW4_PLE_CONV_TOTAL_C4_B             1179648     ; 1 * 4 * 73728 * 4   = 1.125 MiB

; --- Arena Layout (float32 indices into arena_buf, binding 1; 16-float = 64 B aligned, B <= 512) ---
; Phase-aliased layout across Hyper-Connection, PLE, GDN/Full-Attn, MoE, and Final Output:
;   Persistent (0..8390143):
;     TOK_IDS(512), POS_IDS(512), SEQ_IDS(512), H_STATE(512*8192=4194304), H_NORM(512*8192=4194304)
;   Shared Scratch (starting at 8390144):
;     HC_MIX_H(512*256=131072), HC_UP(512*8192=4194304), HC_INJ(512*4=2048), BLOCK_IN(512*2048=1048576)
;     -> ends at 13,766,144
;   Phase A GDN / Full-Attn (starting at 13766144):
;     QKV_OR_Q(512*8192=4194304), Z_OR_ATT(512*4096=2097152), KV_AB_TMP(512*1024=524288),
;     BLOCK_OUT(512*2048=1048576), SPLITK_SCRATCH(4*248320=993280) -> ends at 22,623,744
;   Phase B PLE (starting at 13766144):
;     PLE_EMB(512*2048=1048576), PLE_KEY(512*8192=4194304), PLE_VAL(512*2048=1048576),
;     PLE_GV(512*8192=4194304) -> ends at 24,251,904
;   Phase C MoE (starting at 13766144):
;     ROUTER_LOGITS(512*256=131072), HIT_LIST(4096*4=16384), GROUP_DESC(1536*4=6144),
;     TOK_HITS(512*9=4608), SH_GU(512*1024=524288), SH_H(512*512=262144),
;     MOE_HIDDEN(4096*512=2097152), MOE_DOWN_TMP(4096*2048=8388608), MOE_OUT(512*2048=1048576)
;     -> ends at 26,245,120
;   Phase D Final Output (starting at 13766144):
;     LOGITS(4*248320=993280), ARGMAX_PAIRS(4*16384=65536) -> ends at 14,824,960
%define QW4_ARENA_TOK_IDS                   0           ; 512 u32
%define QW4_ARENA_POS_IDS                   512         ; 512 u32
%define QW4_ARENA_SEQ_IDS                   1024        ; 512 u32
%define QW4_ARENA_H_STATE                   1536        ; 512 * 8192 = 4194304 (4-stream hyper-connection)
%define QW4_ARENA_H_NORM                    4195840     ; 512 * 8192 = 4194304
%define QW4_ARENA_HC_MIX_H                  8390144     ; 512 * 256  = 131072
%define QW4_ARENA_HC_UP                     8521216     ; 512 * 8192 = 4194304
%define QW4_ARENA_HC_INJ                    12715520    ; 512 * 4    = 2048
%define QW4_ARENA_BLOCK_IN                  12717568    ; 512 * 2048 = 1048576

; Phase A: GDN / Full Attention
%define QW4_ARENA_QKV_OR_Q                  13766144    ; 512 * 8192 = 4194304
%define QW4_ARENA_Z_OR_ATT                  17960448    ; 512 * 4096 = 2097152
%define QW4_ARENA_KV_AB_TMP                 20057600    ; 512 * 1024 = 524288 (K[512]+V[512] or a[32]+b[32]+idx[640])
%define QW4_ARENA_BLOCK_OUT                 20581888    ; 512 * 2048 = 1048576
%define QW4_ARENA_SPLITK_SCRATCH            21630464    ; 4 * 248320 = 993280

; Phase B: PLE (layer 1)
%define QW4_ARENA_PLE_EMB                   13766144    ; 512 * 2048 = 1048576
%define QW4_ARENA_PLE_KEY                   14814720    ; 512 * 8192 = 4194304
%define QW4_ARENA_PLE_VAL                   19009024    ; 512 * 2048 = 1048576
%define QW4_ARENA_PLE_GV                    20057600    ; 512 * 8192 = 4194304

; Phase C: MoE
%define QW4_ARENA_ROUTER_LOGITS             13766144    ; 512 * 256  = 131072
%define QW4_ARENA_HIT_LIST                  13897216    ; 4096 * 4   = 16384
%define QW4_ARENA_GROUP_DESC                13913600    ; 1536 * 4   = 6144
%define QW4_ARENA_TOK_HITS                  13919744    ; 512 * 9    = 4608
%define QW4_ARENA_SH_GU                     13924352    ; 512 * 1024 = 524288
%define QW4_ARENA_SH_H                      14448640    ; 512 * 512  = 262144
%define QW4_ARENA_MOE_HIDDEN                14710784    ; 4096 * 512 = 2097152
%define QW4_ARENA_MOE_DOWN_TMP              16807936    ; 4096 * 2048 = 8388608
%define QW4_ARENA_MOE_OUT                   25196544    ; 512 * 2048 = 1048576

; Phase D: Final Output
%define QW4_ARENA_LOGITS                    13766144    ; 4 * 248320 = 993280
%define QW4_ARENA_ARGMAX_PAIRS              14759424    ; 4 * 16384  = 65536

%define QW4_ARENA_TOTAL_FLOATS              26245120    ; 104,980,480 B (100.12 MiB)
%define QW4_ARENA_TOTAL_BYTES               104980480

; --- Descriptor Set (set=0, 6 bindings) ---
%define QW4_PUSH_CONST_SIZE                 64
%define QW4_NUM_BINDINGS                    6
%define QW4_BIND_WEIGHTS                    0           ; weights_gpu
%define QW4_BIND_ARENA                      1           ; arena_buf
%define QW4_BIND_READBACK                   2           ; readback_buf
%define QW4_BIND_KV                         3           ; kv_buf (10 full-attn layers, Q2_0/Q4_0)
%define QW4_BIND_EXPERT_CACHE               4           ; expert_cache_buf (STRATA Q2_0)
%define QW4_BIND_STATE                      5           ; gdn_rec + gdn_conv + ple_conv + qsa_idx

%endif ; QW4_CONSTANTS_INC
