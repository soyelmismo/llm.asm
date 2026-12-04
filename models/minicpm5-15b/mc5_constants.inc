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
%define MC5_MAX_BATCH                       8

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
%define MC5_STAGING_BYTES                   16777216    ; 16 MiB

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

; --- Arena Layout (float32 indices into arena_buf, binding 1; 16-float = 64 B aligned, B <= 8) ---
%define MC5_ARENA_TOK_IDS                   0           ; 8 u32 (padded to 16)
%define MC5_ARENA_POS_IDS                   16          ; 8 u32 (padded to 16)
%define MC5_ARENA_SEQ_IDS                   32          ; 8 u32 (padded to 16)
%define MC5_ARENA_X                         48          ; 8 * 2048 = 16384
%define MC5_ARENA_XN                        16432       ; 8 * 2048 = 16384
%define MC5_ARENA_QKVG                      32816       ; 8 * 8704 = 69632 (Q[4096]+K[256]+V[256]+G[4096])
%define MC5_ARENA_ATT_OUT                   102448      ; 8 * 4096 = 32768
%define MC5_ARENA_O_OUT                     135216      ; 8 * 2048 = 16384
%define MC5_ARENA_DENSE_GU                  151600      ; 8 * 16384 = 131072 (blk.0 fused gate+up)
%define MC5_ARENA_DENSE_H                   282672      ; 8 * 8192  = 65536  (blk.0 SwiGLU hidden)
%define MC5_ARENA_SH_GU                     348208      ; 8 * 1024  = 8192   (blk.1..27 shared gate+up)
%define MC5_ARENA_SH_H                      356400      ; 8 * 512   = 4096   (blk.1..27 shared hidden)
%define MC5_ARENA_SH_OUT                    360496      ; 8 * 2048  = 16384  (blk.1..27 shared out)
%define MC5_ARENA_MOE_ROUTER                376880      ; 8 * 160   = 1280
%define MC5_ARENA_MOE_IDS                   378160      ; 8 * 16    = 128
%define MC5_ARENA_MOE_W                     378288      ; 8 * 16    = 128
%define MC5_ARENA_MOE_HIDDEN                378416      ; 8 * 16 * 512 = 65536
%define MC5_ARENA_MOE_OUT                   443952      ; 8 * 2048  = 16384
%define MC5_ARENA_MOE_CPU_ACC               460336      ; 8 * 2048  = 16384
%define MC5_ARENA_LOGITS                    476720      ; 8 * 130560 = 1044480 (reused as Split-K / hit_list)
%define MC5_ARENA_SPLITK_SCRATCH            MC5_ARENA_LOGITS
%define MC5_ARENA_HIT_LIST                  MC5_ARENA_LOGITS
%define MC5_ARENA_ARGMAX_PAIRS              1521200     ; 8 * 16384 = 131072
%define MC5_ARENA_TOTAL_FLOATS              1652272     ; 6,609,088 B (6.30 MiB)
%define MC5_ARENA_TOTAL_BYTES               6609088

; --- Readback Buffer Layout (512 KiB HOST_VISIBLE | HOST_COHERENT, binding 2) ---
%define MC5_RB_TOTAL_BYTES                  524288      ; 512 KiB
%define MC5_RB_ARGMAX_W                     0           ; +0x00000: [8] u32 argmax tokens
%define MC5_RB_ROUTER_IDS_W                 64          ; +0x00100: [128] u32 router top-16 IDs (B<=8)
%define MC5_RB_ROUTER_W_W                   192         ; +0x00300: [128] f32 router top-16 weights (B<=8)
%define MC5_RB_HIT_LIST_B                   0x00800     ; 128 * 16 B = 2048 B hit_list entries
%define MC5_RB_META_IDS_B                   0x01000     ; 48 * 4 B = 192 B (tok_ids, pos_ids, seq_ids)
%define MC5_RB_X_IO_B                       0x02000     ; 8 * 2048 * 4 = 65536 B
%define MC5_RB_MOE_X_CPU_B                  0x12000     ; 8 * 2048 * 4 = 65536 B
%define MC5_RB_CPU_MISS_Y_B                 0x22000     ; 8 * 2048 * 4 = 65536 B
%define MC5_RB_CUR_CPU_B                    0x32000     ; 8 * 2048 * 4 = 65536 B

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
MC5S_STAGING_BUF                            equ 896     ; VkBuffer (16 MiB persistent host staging)
MC5S_STAGING_MEM                            equ 904     ; VkDeviceMemory
MC5S_STAGING_PTR                            equ 912     ; void*
MC5S_CMD_PREFILL                            equ 920     ; VkCommandBuffer (prefill)
MC5S_CMD_DEC_B1                             equ 928     ; VkCommandBuffer (decode B=1)
MC5S_CMD_DEC_B4                             equ 936     ; VkCommandBuffer (decode B=2..4)
MC5S_CMD_DEC_B8                             equ 944     ; VkCommandBuffer (decode B=5..8)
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
MC5S_STRUCT_SIZE                            equ 1216    ; 16B aligned (1208 -> 1216)

%endif ; MC5_CONSTANTS_INC
