; ============================================================================
; mc5_constants.inc — MiniCPM5-15B-A2.5B (.mc5bin v1) Model, Strata Cache,
;                     Arena Layout, Readback, KV Cache (Q4_0 / Q2_0) &
;                     Vulkan 1.3 Engine State Offsets
; Pure x86-64 NASM assembly (zero C, zero libc — shared/vk_constants.inc)
; Synchronized byte-for-byte with scripts/export_minicpm5.py
; ============================================================================

%ifndef MC5_CONSTANTS_INC
%define MC5_CONSTANTS_INC

%include "vk_constants.inc"

; --- .mc5bin v1 Format & Model Dimensions (minicpm5_moe) ---
%define MC5_MAGIC                           0x4235434D  ; "MC5B"
%define MC5_VERSION                         1
%define MC5_HEADER_BYTES                    256
%define MC5_LD_SIZE                         64          ; 16 * u32 = 64 B x 28 = 1792 B (0x100..0x800)
%define MC5_OFF_LAYER_TABLE                 0x100       ; 256
%define MC5_OFF_TOKENIZER_ALIGN             0x1000      ; 4096
%define MC5_TOK_HEADER_BYTES                64          ; <8Q>

%define MC5_N_LAYERS                        28          ; 1 dense (blk.0) + 27 MoE (blk.1..27)
%define MC5_N_MOE_LAYERS                    27
%define MC5_DIM                             2048
%define MC5_DENSE_FFN                       8192
%define MC5_MOE_FFN                         512
%define MC5_N_HEADS                         32
%define MC5_N_KV_HEADS                      2
%define MC5_HEAD_DIM                        128
%define MC5_Q_DIM                           4096        ; 32 * 128
%define MC5_KV_DIM                          256         ; 2 * 128
%define MC5_QKVG_DIM                        8704        ; Q[4096] + K[256] + V[256] + Gate[4096]
%define MC5_DENSE_GU_DIM                    16384       ; gate[8192] + up[8192]
%define MC5_SH_GU_DIM                       1024        ; shared gate[512] + up[512]

%define MC5_N_EXPERTS                       160
%define MC5_N_EXPERTS_USED                  16          ; top-16 routed + 1 shared
%define MC5_TOTAL_EXPERTS                   4320        ; 27 * 160

%define MC5_VOCAB_SIZE                      130560
%define MC5_BOS_ID                          0
%define MC5_EOS_ID                          1
%define MC5_EOS_ID2                         130073      ; <|im_end|>
%define MC5_MAX_SLOTS                       8           ; max concurrent KV slots
%define MC5_MAX_BATCH                       8           ; alias for EMO_MAX_BATCH (concurrent slots)
%define MC5_MAX_PREFILL_BATCH               1024        ; max chunked prefill batch (decoupled from slots)
%define MC5_MAX_GROUP_DESCS                 1536        ; max MoE group_desc entries (160 + floor(16384/16) = 1184 <= 1536)

%define MC5_HT_BITS                         19
%define MC5_HT_SIZE                         524288      ; 1 << 19
%define MC5_HT_MASK                         524287

%define MC5_TOKEN_EMBD_BYTES                534773760   ; 130560 * 2048 * 2 B (BF16)

; --- .mc5bin v1 Header Offsets (256 B, struct "<16I4f12Q" = 176 B + 80 B zero pad) ---
%define MC5_HDR_MAGIC                       0           ; uint32 ("MC5B" = 0x4235434D)
%define MC5_HDR_VERSION                     4           ; uint32 (1)
%define MC5_HDR_N_LAYERS                    8           ; uint32 (28)
%define MC5_HDR_DIM                         12          ; uint32 (2048)
%define MC5_HDR_DENSE_FFN                   16          ; uint32 (8192)
%define MC5_HDR_MOE_FFN                     20          ; uint32 (512)
%define MC5_HDR_HEADS                       24          ; uint32 (32)
%define MC5_HDR_KV_HEADS                    28          ; uint32 (2)
%define MC5_HDR_HD                          32          ; uint32 (128)
%define MC5_HDR_EXPS                        36          ; uint32 (160)
%define MC5_HDR_TOPK                        40          ; uint32 (16)
%define MC5_HDR_VOCAB_SIZE                  44          ; uint32 (130560)
%define MC5_HDR_BOS_ID                      48          ; uint32 (0)
%define MC5_HDR_EOS_ID                      52          ; uint32 (1)
%define MC5_HDR_EOS_ID2                     56          ; uint32 (130073)
%define MC5_HDR_FLAGS                       60          ; uint32 (0)
%define MC5_HDR_ROPE_THETA                  64          ; float32 (5000000.0)
%define MC5_HDR_RMS_EPS                     68          ; float32 (1e-6)
%define MC5_HDR_ROUTED_SCALE                72          ; float32 (3.66)
%define MC5_HDR_KQ_SCALE                    76          ; float32 (1/sqrt(128) = 0.08838834764831845)
%define MC5_HDR_OFF_LAYER_TABLE             80          ; uint64 (0x100)
%define MC5_HDR_OFF_TOKENIZER               88          ; uint64 (0x1000)
%define MC5_HDR_OFF_WEIGHTS_GPU             96          ; uint64 (4096B aligned)
%define MC5_HDR_WEIGHTS_GPU_BYTES           104         ; uint64
%define MC5_HDR_OFF_TOKEN_EMBD              112         ; uint64 (4096B aligned)
%define MC5_HDR_TOKEN_EMBD_BYTES            120         ; uint64 (534773760)
%define MC5_HDR_OFF_MOE_EXPERTS             128         ; uint64 (4096B aligned)
%define MC5_HDR_MOE_EXPERT_STRIDE           136         ; uint64 (1769472)
%define MC5_HDR_TOTAL_FILE_BYTES            144         ; uint64
%define MC5_HDR_W_OUTPUT_NORM_W             152         ; uint64 (u32 word off in weights_buf)
%define MC5_HDR_W_OUTPUT_W                  160         ; uint64 (u32 word off in weights_buf)
%define MC5_HDR_RESERVED                    168         ; uint64 (0; 176..255 = 80 B zero pad)

; --- LayerDesc (64 bytes = 16 * uint32 per layer at offset 0x100 + l * 64) ---
%define MC5_LD_FLAGS                        0           ; uint32 (0 = dense blk.0, 1 = MoE blk.1..27)
%define MC5_LD_W_ATTN_NORM                  4           ; uint32 word off (F32, 2048)
%define MC5_LD_W_QKVG                       8           ; uint32 word off (Q4_0 fused 8704 x 2048)
%define MC5_LD_W_O                          12          ; uint32 word off (Q4_0 2048 x 4096)
%define MC5_LD_W_FFN_NORM                   16          ; uint32 word off (F32, 2048)
%define MC5_LD_W_DENSE_GU                   20          ; uint32 word off (Q4_0 16384 x 2048; blk.0 only)
%define MC5_LD_W_DENSE_DOWN                 24          ; uint32 word off (Q4_0 2048 x 8192; blk.0 only)
%define MC5_LD_W_ROUTER                     28          ; uint32 word off (F32 160 x 2048; blk.1..27 only)
%define MC5_LD_W_ROUTER_B                   32          ; uint32 word off (F32 160; blk.1..27 only)
%define MC5_LD_W_SH_GU                      36          ; uint32 word off (Q4_0 1024 x 2048; blk.1..27 only)
%define MC5_LD_W_SH_DOWN                    40          ; uint32 word off (Q4_0 2048 x 512; blk.1..27 only)
%define MC5_LD_RSVD0                        44          ; uint32 (0)
%define MC5_LD_RSVD1                        48          ; uint32 (0)
%define MC5_LD_RSVD2                        52          ; uint32 (0)
%define MC5_LD_RSVD3                        56          ; uint32 (0)
%define MC5_LD_RSVD4                        60          ; uint32 (0)

%define MC5_LFLAG_DENSE                     0
%define MC5_LFLAG_MOE                       1

; --- Strata Expert Cache (Q4_0, block=32, 18 B/block, 0 LUTs) ---
%define MC5_Q4_0_BLOCK_ELEMS                32
%define MC5_Q4_0_BLOCK_BYTES                18
%define MC5_Q2_0_BLOCK_ELEMS                64          ; KV cache Q2_0 mode
%define MC5_Q2_0_BLOCK_BYTES                18
%define MC5_EXP_GU_ROWS                     1024        ; 0..511 gate, 512..1023 up
%define MC5_EXP_GU_ROW_B                    1152        ; (2048 / 32) * 18 = 1024 nibbles + 128 scales
%define MC5_EXP_GU_ROW_W                    288         ; 1152 / 4
%define MC5_EXP_DOWN_ROWS                   2048
%define MC5_EXP_DOWN_ROW_B                  288         ; (512 / 32) * 18 = 256 nibbles + 32 scales
%define MC5_EXP_DOWN_ROW_W                  72          ; 288 / 4
%define MC5_EXP_GATE_UP_B                   1179648     ; 1024 * 1152
%define MC5_EXP_GATE_UP_W                   294912      ; 1179648 / 4
%define MC5_EXP_DOWN_OFF_W                  294912      ; u32 offset of down inside expert
%define MC5_EXP_DOWN_B                      589824      ; 2048 * 288
%define MC5_EXP_DOWN_W                      147456      ; 589824 / 4
%define MC5_EXP_STRIDE_B                    1769472     ; 1179648 + 589824
%define MC5_EXP_STRIDE_W                    442368      ; 1769472 / 4
%define MC5_MOE_EXP_STRIDE                  1769472     ; alias for MC5_EXP_STRIDE_B
%define MC5_MOE_EXP_STRIDE_W                442368      ; alias for MC5_EXP_STRIDE_W
%define MC5_MAX_STRATA_SLOTS                1480
%define MC5_STAGING_BYTES                   33554432    ; 32 MiB (WC staging bank; 16 experts = 27.00 MiB)
%define MC5_PREFILL_SCRATCH_SLOTS           32          ; 2 banks x 16 experts at top of expert_cache_buf
%define MC5_PREFILL_WAVE_EXPS               16          ; experts per GPU-streamed prefill wave (27.00 MiB)

; --- KV Cache Geometry (kv_heads=2, hd=128 -> kv_dim=256 per K and per V) ---
; Q4_0: block=32, 18 B/block -> 4 blocks/head = 72 B/head (18 u32) -> K+V = 288 B/tok/layer (72 u32)
; Q2_0: block=64, 18 B/block -> 2 blocks/head = 36 B/head (9 u32)  -> K+V = 144 B/tok/layer (36 u32)
%define MC5_KV_MODE_Q4_0                    0
%define MC5_KV_MODE_Q2_0                    1
%define MC5_KV_Q4_HEAD_B                    72          ; 4 * 18 B
%define MC5_KV_Q4_HEAD_W                    18          ; 72 / 4
%define MC5_KV_Q4_K_B                       144         ; 2 * 72 B
%define MC5_KV_Q4_K_W                       36          ; 144 / 4
%define MC5_KV_Q4_TOK_B                     288         ; K + V per token per layer
%define MC5_KV_Q4_TOK_W                     72          ; 288 / 4
%define MC5_KV_Q2_HEAD_B                    36          ; 2 * 18 B
%define MC5_KV_Q2_HEAD_W                    9           ; 36 / 4
%define MC5_KV_Q2_K_B                       72          ; 2 * 36 B
%define MC5_KV_Q2_K_W                       18          ; 72 / 4
%define MC5_KV_Q2_TOK_B                     144         ; K + V per token per layer
%define MC5_KV_Q2_TOK_W                     36          ; 144 / 4

; --- Arena Layout (float32 indices into arena_buf, binding 1; 16-float = 64 B aligned, B <= 1024) ---
; Phase-aliased layout with 0 live overlaps across Attention, Dense (blk.0), MoE (blk.1..27), & Final Output:
;   Persistent (0..4197375):         TOK_IDS(1024), POS_IDS(1024), SEQ_IDS(1024), X(2097152), XN(2097152)
;   Phase A Attention (4197376..):   QKVG(8912896) + ATT_OUT(4194304) + SPLITK_SCRATCH(1044480) -> end 18,349,056
;   Phase B Dense     (4197376..):   DENSE_GU(16777216) + DENSE_H(8388608)                      -> end 29,363,200
;   Phase C MoE       (4197376..):   HIT_LIST(65536) + GROUP_DESC(6144) + TOK_HITS(17408)
;                                  + SH_GU(1048576) + SH_H(524288) + MOE_HIDDEN(8388608)
;                                  + MOE_DOWN_TMP(33554432)                                     -> end 47,802,368
;   Phase D Final Out (4197376..):   LOGITS(1044480) + ARGMAX_PAIRS(131072)                     -> end 5,372,928
%define MC5_ARENA_TOK_IDS                   0           ; 1024 u32
%define MC5_ARENA_POS_IDS                   1024        ; 1024 u32
%define MC5_ARENA_SEQ_IDS                   2048        ; 1024 u32
%define MC5_ARENA_X                         3072        ; 1024 * 2048 = 2097152
%define MC5_ARENA_XN                        2100224     ; 1024 * 2048 = 2097152

; Phase A: Attention
%define MC5_ARENA_QKVG                      4197376     ; 1024 * 8704 = 8912896 (Q[4096]+K[256]+V[256]+G[4096])
%define MC5_ARENA_ATT_OUT                   13110272    ; 1024 * 4096 = 4194304
%define MC5_ARENA_SPLITK_SCRATCH            17304576    ; 1044480 f (only used when B < 16 & n_splits > 1)

; Phase B: Dense FFN (blk.0)
%define MC5_ARENA_DENSE_GU                  4197376     ; 1024 * 16384 = 16777216
%define MC5_ARENA_DENSE_H                   20974592    ; 1024 * 8192  = 8388608

; Phase C: MoE FFN (blk.1..27) — HIT_LIST + GROUP_DESC + TOK_HITS match RB relative layout 1:1
%define MC5_ARENA_HIT_LIST                  4197376     ; 16384 * 4    = 65536   (+0x00000 B)
%define MC5_ARENA_GROUP_DESC                4262912     ; 1536  * 4    = 6144    (+0x40000 B)
%define MC5_ARENA_TOK_HITS                  4269056     ; 1024  * 17   = 17408   (+0x46000 B)
%define MC5_ARENA_SH_GU                     4286464     ; 1024  * 1024 = 1048576
%define MC5_ARENA_SH_H                      5335040     ; 1024  * 512  = 524288
%define MC5_ARENA_MOE_HIDDEN                5859328     ; 16384 * 512  = 8388608
%define MC5_ARENA_MOE_DOWN_TMP              14247936    ; 16384 * 2048 = 33554432

; Phase D: Final Output (after all 28 layers)
%define MC5_ARENA_LOGITS                    4197376     ; 8 * 130560 = 1044480
%define MC5_ARENA_ARGMAX_PAIRS              5241856     ; 8 * 16384  = 131072

%define MC5_ARENA_TOTAL_FLOATS              47802368    ; 191,209,472 B (182.35 MiB)
%define MC5_ARENA_TOTAL_BYTES               191209472

; --- Readback Buffer Layout (32.00 MiB HOST_VISIBLE | HOST_COHERENT | HOST_CACHED, binding 2) ---
%define MC5_RB_TOTAL_BYTES                  33554432    ; 32.00 MiB
%define MC5_RB_ARGMAX_W                     0           ; +0x00000: [1024] u32 argmax tokens (4 KiB -> 0x01000)
%define MC5_RB_ROUTER_IDS_W                 1024        ; +0x01000: [1024 * 16 * 2] u32 interleaved (id, w) (128 KiB -> 0x21000)
%define MC5_RB_HIT_LIST_B                   0x21000     ; 16384 * 16 B = 262144 B (256 KiB -> 0x61000)
%define MC5_RB_GROUP_DESC_B                 0x61000     ; 1536 * 16 B  = 24576 B  (24 KiB -> 0x67000)
%define MC5_RB_TOK_HITS_B                   0x67000     ; 1024 * 17 * 4 = 69632 B (-> 0x78000; total 348 KiB contiguous)
%define MC5_RB_META_IDS_B                   0x79000     ; 3 * 1024 * 4 = 12288 B  (tok_ids[1024], pos_ids[1024], seq_ids[1024] -> 0x7C000)
%define MC5_RB_WAVE_HITS_B                  0x7C000     ; 16384 * 16 B = 262144 B (miss sorted hits across waves -> 0xBC000)
%define MC5_RB_WAVE_GDESC_B                 0xBC000     ; 1536 * 16 B  = 24576 B  (miss group descs across waves -> 0xC2000)
%define MC5_RB_X_IO_B                       0x100000    ; 1024 * 2048 * 4 = 8388608 B (8 MiB -> 0x900000)
%define MC5_RB_MOE_X_CPU_B                  0x900000    ; 1024 * 2048 * 4 = 8388608 B (8 MiB -> 0x1100000)
%define MC5_RB_CPU_MISS_Y_B                 0x1100000   ; 1024 * 2048 * 4 = 8388608 B (8 MiB -> 0x1900000 = 25 MiB < 32 MiB)

; --- Mc5MissJob Struct (32 bytes, 8B aligned — CPU/GPU MoE overlap) ---
%define MC5_MJOB_BATCH_IDX                  0           ; uint32 (0..B-1)
%define MC5_MJOB_LAYER_IDX                  4           ; uint32 (1..27)
%define MC5_MJOB_EXP_ID                     8           ; uint32 (0..159)
%define MC5_MJOB_WEIGHT                     12          ; float  (router scaled weight)
%define MC5_MJOB_EXP_OFF                    16          ; uint64 (((layer-1)*160 + exp_id) * 1769472)
%define MC5_MJOB_RESERVED                   24          ; uint64 (0)
%define MC5_MJOB_SIZE                       32

; --- Descriptor Set (set=0, 5 bindings) & Compute Pipelines ---
%define MC5_PUSH_CONST_SIZE                 64
%define MC5_NUM_BINDINGS                    5

%define MC5_BIND_WEIGHTS                    0           ; weights_buf
%define MC5_BIND_ARENA                      1           ; arena_buf
%define MC5_BIND_READBACK                   2           ; readback_buf
%define MC5_BIND_KV                         3           ; kv_buf
%define MC5_BIND_EXPERT_CACHE               4           ; expert_cache_buf

%define MC5_PIPE_RMSNORM                    0
%define MC5_PIPE_Q4_GEMM_B1                 1
%define MC5_PIPE_Q4_GEMM_B4                 2
%define MC5_PIPE_Q4_GEMM_B8                 3
%define MC5_PIPE_LMHEAD_B1                  4
%define MC5_PIPE_LMHEAD_B4                  5
%define MC5_PIPE_LMHEAD_B8                  6
%define MC5_PIPE_ARGMAX_PAIRS               7
%define MC5_PIPE_SWIGLU                     8
%define MC5_PIPE_ROPE_KV_WRITE              9
%define MC5_PIPE_GQA_SPLITK                 10
%define MC5_PIPE_GQA_REDUCE                 11
%define MC5_PIPE_ROUTER_TOPK                12
%define MC5_PIPE_MOE_Q2_GU_B1               13
%define MC5_PIPE_MOE_Q2_GU_B8               14
%define MC5_PIPE_MOE_Q2_DOWN_B1             15
%define MC5_PIPE_MOE_Q2_DOWN_B8             16
%define MC5_PIPE_MOE_MERGE                  17
%define MC5_NUM_PIPELINES                   18
%define MC5_MAX_PIPELINES                   24

; --- Engine State Struct (Mc5VkState, embedded VkCtx at offset 0, 16B aligned) ---
MC5S_VKCTX                                  equ 0       ; VkCtx (VKCTX_SIZE = 608 bytes: 0..607)
MC5S_MMAP_BASE                              equ 608     ; uint64
MC5S_MMAP_SIZE                              equ 616     ; uint64
MC5S_LAYER_DESCS                            equ 624     ; uint64 (ptr to 28 * 64 B)
MC5S_GPU_SRC_PTR                            equ 632     ; uint64 (mmap + off_weights_gpu)
MC5S_GPU_BYTES                              equ 640     ; uint64
MC5S_EMB_HOST_PTR                           equ 648     ; uint64 (mmap + off_token_embd)
MC5S_EMB_HOST_BYTES                         equ 656     ; uint64
MC5S_EXP_HOST_PTR                           equ 664     ; uint64 (mmap + off_moe_experts)
MC5S_EXP_HOST_BYTES                         equ 672     ; uint64
MC5S_N_SLOTS                                equ 680     ; uint64 (max_batch: 1..8)
MC5S_TOTAL_CTX                              equ 688     ; uint64 (e.g. 32768)
MC5S_CAP_PER_SLOT                           equ 696     ; uint64 (total_ctx / n_slots)
MC5S_KV_MODE                                equ 704     ; uint64 (MC5_KV_MODE_Q4_0 or MC5_KV_MODE_Q2_0)
MC5S_KV_TOK_STRIDE_W                        equ 712     ; uint64 (72 for Q4_0, 36 for Q2_0)
MC5S_KV_SEQ_STRIDE_W                        equ 720     ; uint64 (cap_per_slot * kv_tok_stride_w)
MC5S_KV_LAYER_STRIDE_W                      equ 728     ; uint64 (n_slots * kv_seq_stride_w)
MC5S_KV_TOTAL_BYTES                         equ 736     ; uint64 (28 * kv_layer_stride_w * 4)
MC5S_ARENA_TOTAL_BYTES                      equ 744     ; uint64 (MC5_ARENA_TOTAL_BYTES)
MC5S_STRATA_SLOTS                           equ 752     ; uint64 (<= MC5_MAX_STRATA_SLOTS)
MC5S_STRATA_BYTES                           equ 760     ; uint64 (slots * MC5_EXP_STRIDE_B)
MC5S_VRAM_TOTAL_BYTES                       equ 768     ; uint64
; Vulkan resources (device/queue/pool/fence live in MC5S_VKCTX)
MC5S_DSL                                    equ 776     ; VkDescriptorSetLayout
MC5S_DPOOL                                  equ 784     ; VkDescriptorPool
MC5S_DSET                                   equ 792     ; VkDescriptorSet
MC5S_PLAYOUT                                equ 800     ; VkPipelineLayout
MC5S_WEIGHTS_BUF                            equ 808     ; VkBuffer (binding 0)
MC5S_WEIGHTS_MEM                            equ 816     ; VkDeviceMemory
MC5S_ARENA_BUF                              equ 824     ; VkBuffer (binding 1)
MC5S_ARENA_MEM                              equ 832     ; VkDeviceMemory
MC5S_READBACK_BUF                           equ 840     ; VkBuffer (binding 2)
MC5S_READBACK_MEM                           equ 848     ; VkDeviceMemory
MC5S_READBACK_PTR                           equ 856     ; void*
MC5S_KV_BUF                                 equ 864     ; VkBuffer (binding 3)
MC5S_KV_MEM                                 equ 872     ; VkDeviceMemory
MC5S_EXP_CACHE_BUF                          equ 880     ; VkBuffer (binding 4)
MC5S_EXP_CACHE_MEM                          equ 888     ; VkDeviceMemory
MC5S_STAGING_BUF                            equ 896     ; VkBuffer (32 MiB WC staging bank 0)
MC5S_STAGING_MEM                            equ 904     ; VkDeviceMemory
MC5S_STAGING_PTR                            equ 912     ; void*
MC5S_CMD_PREFILL                            equ 920     ; VkCommandBuffer (main)
MC5S_CMD_DEC_B1                             equ 928     ; VkCommandBuffer (moe)
MC5S_CMD_DEC_B4                             equ 936     ; VkCommandBuffer (post/unused)
MC5S_CMD_DEC_B8                             equ 944     ; VkCommandBuffer (aux: kv reset/fill/export/import/copy)
MC5S_REC_BATCH_PRE                          equ 952     ; uint32 (0 = unrecorded)
MC5S_REC_BATCH_DEC_B1                       equ 956     ; uint32 (0 = unrecorded)
MC5S_REC_BATCH_DEC_B4                       equ 960     ; uint32 (0 = unrecorded)
MC5S_REC_BATCH_DEC_B8                       equ 964     ; uint32 (0 = unrecorded)
MC5S_PIPELINES                              equ 968     ; 24 * 8 = 192 bytes (968..1159)
; Cached model header fields (matching export_minicpm5.py "<16I4f12Q")
MC5S_W_OUTPUT_NORM_W                        equ 1160    ; uint64
MC5S_W_OUTPUT_W                             equ 1168    ; uint64
MC5S_ROPE_THETA                             equ 1176    ; uint32 (f32 bits)
MC5S_RMS_EPS                                equ 1180    ; uint32 (f32 bits)
MC5S_ROUTED_SCALE                           equ 1184    ; uint32 (f32 bits)
MC5S_KQ_SCALE                               equ 1188    ; uint32 (f32 bits)
MC5S_BOS_ID                                 equ 1192    ; uint32
MC5S_EOS_ID                                 equ 1196    ; uint32
MC5S_EOS_ID2                                equ 1200    ; uint32
MC5S_HDR_FLAGS_CACHE                        equ 1204    ; uint32
MC5S_STAGING_BUF2                           equ 1208    ; VkBuffer (32 MiB WC staging bank 1 for GPU-streamed prefill)
MC5S_STAGING_MEM2                           equ 1216    ; VkDeviceMemory
MC5S_STAGING_PTR2                           equ 1224    ; void*
MC5S_STRUCT_SIZE                            equ 1232    ; 16B aligned

%endif ; MC5_CONSTANTS_INC
