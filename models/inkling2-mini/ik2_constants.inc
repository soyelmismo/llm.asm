; ============================================================================
; ik2_constants.inc — Inkling-2-Mini (.ik2bin v1) Model, Strata Cache,
;                     Arena Layout & Vulkan 1.3 Engine State Offsets
; Pure x86-64 NASM assembly (zero C, zero libc — shared/vk_constants.inc)
; Synchronized byte-for-byte with scripts/export_inkling2.py
; ============================================================================

%ifndef IK2_CONSTANTS_INC
%define IK2_CONSTANTS_INC

%include "vk_constants.inc"

; --- .ik2bin v1 Format & Model Dimensions (inkling2_loop) ---
%define IK2_MAGIC                           0x42324B49  ; "IK2B"
%define IK2_VERSION                         1
%define IK2_HEADER_BYTES                    256
%define IK2_LD_SIZE                         160         ; 40 * u32 = 160 B x 24 = 3840 B (256 + 3840 = 4096 exact)
%define IK2_TOK_HEADER_BYTES                64

%define IK2_DIM                             2304
%define IK2_FFN_DIM                         1152
%define IK2_N_HEADS                         24
%define IK2_N_KV_HEADS                      8
%define IK2_HEAD_DIM                        128
%define IK2_Q_DIM                           3072        ; 24 * 128
%define IK2_KV_DIM                          1024        ; 8 * 128
%define IK2_D_REL                           16
%define IK2_REL_DIM                         384         ; 24 * 16
%define IK2_REL_EXTENT                      1024

%define IK2_N_PHYS_LAYERS                   24
%define IK2_N_EFF_LAYERS                    48          ; 6 pre + 12*3 core + 6 post
%define IK2_LOOP_START                      6
%define IK2_LOOP_END                        18
%define IK2_LOOP_COUNT                      3
%define IK2_LOOP_RANK                       64

%define IK2_N_EXPERTS                       128
%define IK2_N_EXPERTS_USED                  8
%define IK2_SWA_WIN                         1024
%define IK2_SWA_CAP                         1032        ; ring safe for B <= 8
%define IK2_FULL_CAP                        65536

%define IK2_CONV_L                          4
%define IK2_CONV_STATE_CH                   6656
%define IK2_CONV_STATE_FLOATS               19968       ; (4 - 1) * 6656 per eff layer per stream

%define IK2_VOCAB_SIZE                      201024
%define IK2_VOCAB_UNPADDED                  200058
%define IK2_EOS_ID                          200006
%define IK2_MAX_BATCH                       8

; --- .ik2bin v1 Header Offsets (256 bytes, struct "<20I8f12Q" = 208 B + 48 B zero pad) ---
%define IK2_HDR_MAGIC                       0           ; uint32 ("IK2B")
%define IK2_HDR_VERSION                     4           ; uint32 (1)
%define IK2_HDR_N_PHYS_LAYERS               8           ; uint32 (24)
%define IK2_HDR_N_EFF_LAYERS                12          ; uint32 (48)
%define IK2_HDR_LOOP_START                  16          ; uint32 (6)
%define IK2_HDR_LOOP_END                    20          ; uint32 (18)
%define IK2_HDR_LOOP_COUNT                  24          ; uint32 (3)
%define IK2_HDR_DIM                         28          ; uint32 (2304)
%define IK2_HDR_FFN_DIM                     32          ; uint32 (1152)
%define IK2_HDR_N_HEADS                     36          ; uint32 (24)
%define IK2_HDR_N_KV_HEADS                  40          ; uint32 (8)
%define IK2_HDR_HEAD_DIM                    44          ; uint32 (128)
%define IK2_HDR_N_EXPERTS                   48          ; uint32 (128)
%define IK2_HDR_N_EXPERTS_USED              52          ; uint32 (8)
%define IK2_HDR_SLIDING_WINDOW              56          ; uint32 (1024)
%define IK2_HDR_SHORTCONV_L                 60          ; uint32 (4)
%define IK2_HDR_VOCAB_SIZE                  64          ; uint32 (201024)
%define IK2_HDR_VOCAB_UNPADDED              68          ; uint32 (200058)
%define IK2_HDR_EOS_ID                      72          ; uint32 (200006)
%define IK2_HDR_FLAGS                       76          ; uint32 (IK2_HFLAG_*)
%define IK2_HDR_RMS_EPS                     80          ; float32 (1e-6)
%define IK2_HDR_EXP_W_SCALE                 84          ; float32
%define IK2_HDR_SITU_BETA                   88          ; float32
%define IK2_HDR_SITU_LIN_BETA               92          ; float32
%define IK2_HDR_SOFTCAP                     96          ; float32
%define IK2_HDR_QK_CLIP                     100         ; float32
%define IK2_HDR_REL_CLIP                    104         ; float32
%define IK2_HDR_LOG_SCALE_ALPHA             108         ; float32
%define IK2_HDR_OFF_LAYER_TABLE             112         ; uint64 (file byte off = 256)
%define IK2_HDR_OFF_TOK                     120         ; uint64 (file byte off)
%define IK2_HDR_OFF_WEIGHTS_GPU             128         ; uint64 (file byte off, 4096B aligned)
%define IK2_HDR_WEIGHTS_GPU_BYTES           136         ; uint64
%define IK2_HDR_OFF_TOKEN_EMBD              144         ; uint64 (file byte off, 4096B aligned)
%define IK2_HDR_OFF_MOE_EXPERTS             152         ; uint64 (file byte off, 4096B aligned)
%define IK2_HDR_EXPERT_STRIDE_BYTES         160         ; uint64 (2239488)
%define IK2_HDR_W_TOK_EMBD_NORM             168         ; uint64 (word off in weights_buf)
%define IK2_HDR_W_OUTPUT                    176         ; uint64 (word off in weights_buf)
%define IK2_HDR_W_OUTPUT_NORM               184         ; uint64 (word off in weights_buf)
%define IK2_HDR_W_OUTPUT_RES_Q              192         ; uint64 (word off in weights_buf)
%define IK2_HDR_TOTAL_FILE_BYTES            200         ; uint64
%define IK2_HDR_RSVD0                       208         ; uint64 (zero pad)
%define IK2_HDR_RSVD1                       216         ; uint64 (zero pad)
%define IK2_HDR_RSVD2                       224         ; uint64 (zero pad)
%define IK2_HDR_RSVD3                       232         ; uint64 (zero pad)
%define IK2_HDR_RSVD4                       240         ; uint64 (zero pad)
%define IK2_HDR_RSVD5                       248         ; uint64 (zero pad)

; Header flags (IK2_HDR_FLAGS)
%define IK2_HFLAG_LOOP_CTRL_Q4              1           ; 1 << 0
%define IK2_HFLAG_EMBD_BF16                 2           ; 1 << 1
%define IK2_HFLAG_KV_Q4_DEF                 4           ; 1 << 2

; --- LayerDesc (160 bytes = 40 * uint32 per physical layer at offset 256 + l * 160) ---
%define IK2_LD_FLAGS                        0           ; uint32 (IK2_LFLAG_*)
%define IK2_LD_W_ATTN_Q                     4           ; uint32 word off (Q4_0)
%define IK2_LD_W_ATTN_K                     8           ; uint32 word off (Q4_0)
%define IK2_LD_W_ATTN_V                     12          ; uint32 word off (Q4_0)
%define IK2_LD_W_ATTN_GATE                  16          ; uint32 word off (Q4_0)
%define IK2_LD_W_ATTN_OUT                   20          ; uint32 word off (Q4_0)
%define IK2_LD_W_ATTN_REL                   24          ; uint32 word off (Q4_0)
%define IK2_LD_W_REL_BIAS                   28          ; uint32 word off (FP32)
%define IK2_LD_W_REL_CLIP                   32          ; uint32 word off (FP32)
%define IK2_LD_W_Q_CLIP                     36          ; uint32 word off (FP32)
%define IK2_LD_W_SINK_PROJ                  40          ; uint32 word off (FP32)
%define IK2_LD_W_K_CONV                     44          ; uint32 word off (FP32 [1024, 4])
%define IK2_LD_W_V_CONV                     48          ; uint32 word off (FP32 [1024, 4])
%define IK2_LD_W_ATTN_POST_C                52          ; uint32 word off (FP32 [2304, 4])
%define IK2_LD_W_FFN_POST_C                 56          ; uint32 word off (FP32 [2304, 4])
%define IK2_LD_W_ATTN_NORM                  60          ; uint32 word off (FP32, SWA only; 0 if FULL)
%define IK2_LD_W_Q_INP_NORM                 64          ; uint32 word off (FP32, FULL only; 0 if SWA)
%define IK2_LD_W_K_INP_NORM                 68          ; uint32 word off (FP32, FULL only; 0 if SWA)
%define IK2_LD_W_V_INP_NORM                 72          ; uint32 word off (FP32, FULL only; 0 if SWA)
%define IK2_LD_W_K_CONV_PROJ                76          ; uint32 word off (FP32, FULL only; 0 if SWA)
%define IK2_LD_W_V_CONV_PROJ                80          ; uint32 word off (FP32, FULL only; 0 if SWA)
%define IK2_LD_W_ATTN_RES_Q                 84          ; uint32 word off (FP32, 0 if !HAS_ATTN_RES_Q)
%define IK2_LD_W_FFN_NORM                   88          ; uint32 word off (FP32)
%define IK2_LD_W_FFN_RES_Q                  92          ; uint32 word off (FP32)
%define IK2_LD_W_ROUTER_W                   96          ; uint32 word off (FP32)
%define IK2_LD_W_ROUTER_B                   100         ; uint32 word off (FP32)
%define IK2_LD_W_LOOP_MSG_Q                 104         ; uint32 word off (FP32 [4, 2304], CORE only)
%define IK2_LD_W_Q_DOWN                     108         ; uint32 word off (Q4_0/FP32 [64, 4608], CORE only)
%define IK2_LD_W_Q_FG                       112         ; uint32 word off (Q4_0/FP32 [4608, 64], CORE only)
%define IK2_LD_W_K_DOWN                     116         ; uint32 word off (Q4_0/FP32 [64, 4608], CORE only)
%define IK2_LD_W_K_FG                       120         ; uint32 word off (Q4_0/FP32 [4608, 64], CORE only)
%define IK2_LD_W_V_DOWN                     124         ; uint32 word off (Q4_0/FP32 [64, 4608], CORE only)
%define IK2_LD_W_V_FG                       128         ; uint32 word off (Q4_0/FP32 [4608, 64], CORE only)
%define IK2_LD_W_FFN_DOWN                   132         ; uint32 word off (Q4_0/FP32 [64, 4608], CORE only)
%define IK2_LD_W_FFN_FG                     136         ; uint32 word off (Q4_0/FP32 [4608, 64], CORE only)
%define IK2_LD_RSVD0                        140         ; uint32 (reserved)
%define IK2_LD_RSVD1                        144         ; uint32 (reserved)
%define IK2_LD_RSVD2                        148         ; uint32 (reserved)
%define IK2_LD_RSVD3                        152         ; uint32 (reserved)
%define IK2_LD_RSVD4                        156         ; uint32 (reserved)

; Layer flags (IK2_LD_FLAGS)
%define IK2_LFLAG_IS_FULL                   1           ; 1 << 0
%define IK2_LFLAG_IS_CORE                   2           ; 1 << 1
%define IK2_LFLAG_HAS_ATTN_RES_Q            4           ; 1 << 2

; --- Strata Expert Cache (Q2_0, block=64, 18 B/block) ---
%define IK2_Q2_0_BLOCK_ELEMS                64
%define IK2_Q2_0_BLOCK_BYTES                18
%define IK2_EXP_GU_ROW_B                    648         ; (2304 / 64) * 18
%define IK2_EXP_DOWN_ROW_B                  324         ; (1152 / 64) * 18
%define IK2_EXP_GATE_UP_B                   1492992     ; 2 * 1152 * 648
%define IK2_EXP_DOWN_B                      746496      ; 2304 * 324
%define IK2_EXP_STRIDE_B                    2239488     ; 1492992 + 746496
%define IK2_EXP_STRIDE_W                    559872      ; 2239488 / 4
%define IK2_MAX_STRATA_SLOTS                960
%define IK2_STAGING_BYTES                   16777216    ; 16 MiB

; --- Arena Layout (float32 indices into arena_buf, binding 1; 16-float = 64 B aligned, B <= 8) ---
%define ARENA_TOK_IDS                       0           ; 8 u32 (padded to 16)
%define ARENA_POS_IDS                       16          ; 8 u32 (padded to 16)
%define ARENA_SEQ_IDS                       32          ; 8 u32 (padded to 16)
%define ARENA_X                             48          ; 8 * 2304 = 18432
%define ARENA_INPSA                         18480       ; 8 * 2304 = 18432
%define ARENA_MIX_Q                         36912       ; 8 * 2304 = 18432
%define ARENA_MIX_K                         55344       ; 8 * 2304 = 18432
%define ARENA_MIX_V                         73776       ; 8 * 2304 = 18432
%define ARENA_MIX_QKV                       ARENA_MIX_Q ; 3 * 8 * 2304 = 55296
%define ARENA_XN                            92208       ; 3 * 8 * 2304 = 55296
%define ARENA_BLOCKS                        147504      ; 5 * 8 * 2304 = 92160
%define ARENA_PRELUDE                       239664      ; 8 * 2304 = 18432
%define ARENA_BANK                          258096      ; 2 * 8 * 2304 = 36864
%define ARENA_MSGS                          294960      ; 4 * 8 * 2304 = 73728
%define ARENA_CTRL_H                        368688      ; 8 * 64 = 512
%define ARENA_CTRL_FG                       369200      ; 2 * 8 * 2304 = 36864
%define ARENA_Q                             406064      ; 8 * 3072 = 24576
%define ARENA_K                             430640      ; 8 * 1024 = 8192
%define ARENA_V                             438832      ; 8 * 1024 = 8192
%define ARENA_R                             447024      ; 8 * 384 = 3072
%define ARENA_SINKS                         450096      ; 8 * 24 = 192
%define ARENA_DYN_K                         450288      ; 8 * 32 = 256
%define ARENA_DYN_V                         450544      ; 8 * 32 = 256
%define ARENA_DYN_KV                        ARENA_DYN_K ; 2 * 8 * 32 = 512
%define ARENA_GATE                          450800      ; 8 * 3072 = 24576
%define ARENA_ATT_OUT                       475376      ; 8 * 3072 = 24576
%define ARENA_FFN_INP                       499952      ; 8 * 2304 = 18432
%define ARENA_MOE_X                         518384      ; 8 * 2304 = 18432
%define ARENA_MOE_ROUTER                    536816      ; 8 * 128 = 1024
%define ARENA_MOE_IDS                       537840      ; 8 * 8 = 64
%define ARENA_MOE_W                         537904      ; 8 * 8 = 64
%define ARENA_MOE_HIDDEN                    537968      ; 8 * 8 * 1152 = 73728
%define ARENA_MOE_OUT                       611696      ; 8 * 2304 = 18432
%define ARENA_MOE_CPU_ACC                   630128      ; 8 * 2304 = 18432
%define ARENA_LOGITS                        648560      ; 8 * 201024 = 1608192 (reused as Split-K scratch)
%define ARENA_SPLITK_SCRATCH                ARENA_LOGITS
%define ARENA_ARGMAX_PAIRS                  2256752     ; 8 * 16384 = 131072
%define ARENA_CONV_STATE                    2387824     ; tail: 48 * max_batch * 19968 floats (dynamic)

%define ARENA_BASE_FLOATS                   2387824     ; 9,551,296 B (9.11 MiB) before conv_state
%define ARENA_BASE_BYTES                    9551296
%define ARENA_CONV_FLOATS_PER_STREAM        958464      ; 48 * 19968 (3.66 MiB/stream)
%define ARENA_CONV_BYTES_PER_STREAM         3833856
%define ARENA_CONV_FLOATS_B8                7667712     ; 48 * 8 * 19968 (29.25 MiB)
%define ARENA_CONV_BYTES_B8                 30670848
%define ARENA_TOTAL_FLOATS_B8               10055536    ; 40,222,144 B (38.36 MiB)
%define ARENA_TOTAL_BYTES_B8                40222144

; --- Descriptor Set (set=0, 5 bindings) & Compute Pipelines ---
%define IK2_PUSH_CONST_SIZE                 64
%define IK2_NUM_BINDINGS                    5

%define IK2_BIND_WEIGHTS                    0           ; weights_buf
%define IK2_BIND_ARENA                      1           ; arena_buf
%define IK2_BIND_READBACK                   2           ; readback_buf
%define IK2_BIND_KV                         3           ; kv_buf
%define IK2_BIND_EXPERT_CACHE               4           ; expert_cache_buf

%define IK2_PIPE_RMSNORM                    0
%define IK2_PIPE_Q4_GEMM_B1                 1
%define IK2_PIPE_Q4_GEMM_B4                 2
%define IK2_PIPE_Q4_GEMM_B8                 3
%define IK2_PIPE_LMHEAD_B1                  4
%define IK2_PIPE_LMHEAD_B4                  5
%define IK2_PIPE_LMHEAD_B8                  6
%define IK2_PIPE_ARGMAX_PAIRS               7
%define IK2_PIPE_SWIGLU                     8
%define IK2_PIPE_ATTNRES_MIX                9
%define IK2_PIPE_LOOP_CTRL                  10
%define IK2_PIPE_SHORTCONV                  11
%define IK2_PIPE_QK_ROPE_KV                 12
%define IK2_PIPE_GQA_SPLITK                 13
%define IK2_PIPE_GQA_REDUCE                 14
%define IK2_PIPE_ROUTER_TOPK                15
%define IK2_PIPE_MOE_Q2_GU_B1               16
%define IK2_PIPE_MOE_Q2_GU_B8               17
%define IK2_PIPE_MOE_Q2_DOWN_B1             18
%define IK2_PIPE_MOE_Q2_DOWN_B8             19
%define IK2_PIPE_MOE_MERGE                  20
%define IK2_NUM_PIPELINES                   21
%define IK2_MAX_PIPELINES                   24

; --- Engine State Struct (Ik2State, embedded VkCtx at offset 0, 16B aligned) ---
IK2S_VKCTX                                  equ 0       ; VkCtx (VKCTX_SIZE = 608 bytes: 0..607)
IK2S_MMAP_BASE                              equ 608     ; uint64
IK2S_MMAP_SIZE                              equ 616     ; uint64
IK2S_LAYER_DESCS                            equ 624     ; uint64 (ptr to 24 * 160 B)
IK2S_GPU_SRC_PTR                            equ 632     ; uint64 (mmap + off_weights_gpu)
IK2S_GPU_BYTES                              equ 640     ; uint64
IK2S_EMB_HOST_PTR                           equ 648     ; uint64 (mmap + off_token_embd)
IK2S_EMB_HOST_BYTES                         equ 656     ; uint64
IK2S_EXP_HOST_PTR                           equ 664     ; uint64 (mmap + off_moe_experts)
IK2S_EXP_HOST_BYTES                         equ 672     ; uint64
IK2S_N_SLOTS                                equ 680     ; uint64 (max_batch: 1..8)
IK2S_TOTAL_CTX                              equ 688     ; uint64 (e.g. 32768)
IK2S_CAP_FULL                               equ 696     ; uint64 (total_ctx / n_slots)
IK2S_SWA_SEQ_STRIDE_W                       equ 704     ; uint64
IK2S_FULL_SEQ_STRIDE_W                      equ 712     ; uint64
IK2S_FULL_KV_BASE_W                         equ 720     ; uint64
IK2S_KV_TOTAL_BYTES                         equ 728     ; uint64
IK2S_ARENA_TOTAL_BYTES                      equ 736     ; uint64 (dynamic by n_slots)
IK2S_CONV_STATE_BYTES                       equ 744     ; uint64 (48 * n_slots * 19968 * 4)
IK2S_STRATA_SLOTS                           equ 752     ; uint64 (<= IK2_MAX_STRATA_SLOTS)
IK2S_STRATA_BYTES                           equ 760     ; uint64 (slots * IK2_EXP_STRIDE_B)
IK2S_VRAM_TOTAL_BYTES                       equ 768     ; uint64
; Vulkan resources (device/queue/pool/fence live in IK2S_VKCTX)
IK2S_DSL                                    equ 776     ; VkDescriptorSetLayout
IK2S_DPOOL                                  equ 784     ; VkDescriptorPool
IK2S_DSET                                   equ 792     ; VkDescriptorSet
IK2S_PLAYOUT                                equ 800     ; VkPipelineLayout
IK2S_WEIGHTS_BUF                            equ 808     ; VkBuffer (binding 0)
IK2S_WEIGHTS_MEM                            equ 816     ; VkDeviceMemory
IK2S_ARENA_BUF                              equ 824     ; VkBuffer (binding 1)
IK2S_ARENA_MEM                              equ 832     ; VkDeviceMemory
IK2S_READBACK_BUF                           equ 840     ; VkBuffer (binding 2)
IK2S_READBACK_MEM                           equ 848     ; VkDeviceMemory
IK2S_READBACK_PTR                           equ 856     ; void*
IK2S_KV_BUF                                 equ 864     ; VkBuffer (binding 3)
IK2S_KV_MEM                                 equ 872     ; VkDeviceMemory
IK2S_EXP_CACHE_BUF                          equ 880     ; VkBuffer (binding 4)
IK2S_EXP_CACHE_MEM                          equ 888     ; VkDeviceMemory
IK2S_STAGING_BUF                            equ 896     ; VkBuffer (16 MiB persistent host staging)
IK2S_STAGING_MEM                            equ 904     ; VkDeviceMemory
IK2S_STAGING_PTR                            equ 912     ; void*
IK2S_CMD_PREFILL                            equ 920     ; VkCommandBuffer (prefill)
IK2S_CMD_DEC_B1                             equ 928     ; VkCommandBuffer (decode B=1)
IK2S_CMD_DEC_B4                             equ 936     ; VkCommandBuffer (decode B=2..4)
IK2S_CMD_DEC_B8                             equ 944     ; VkCommandBuffer (decode B=5..8)
IK2S_REC_BATCH_PRE                          equ 952     ; uint32 (0 = unrecorded)
IK2S_REC_BATCH_DEC_B1                       equ 956     ; uint32 (0 = unrecorded)
IK2S_REC_BATCH_DEC_B4                       equ 960     ; uint32 (0 = unrecorded)
IK2S_REC_BATCH_DEC_B8                       equ 964     ; uint32 (0 = unrecorded)
IK2S_PIPELINES                              equ 968     ; 24 * 8 = 192 bytes (968..1159)
; Cached model header fields (matching export_inkling2.py "<20I8f12Q")
IK2S_W_TOK_EMBD_NORM                        equ 1160    ; uint64
IK2S_W_OUTPUT                               equ 1168    ; uint64
IK2S_W_OUTPUT_NORM                          equ 1176    ; uint64
IK2S_W_OUTPUT_RES_Q                         equ 1184    ; uint64
IK2S_RMS_EPS                                equ 1192    ; uint32 (f32 bits)
IK2S_EXP_W_SCALE                            equ 1196    ; uint32 (f32 bits)
IK2S_SITU_BETA                              equ 1200    ; uint32 (f32 bits)
IK2S_SITU_LIN_BETA                          equ 1204    ; uint32 (f32 bits)
IK2S_SOFTCAP                                equ 1208    ; uint32 (f32 bits)
IK2S_QK_CLIP                                equ 1212    ; uint32 (f32 bits)
IK2S_REL_CLIP                               equ 1216    ; uint32 (f32 bits)
IK2S_LOG_SCALE_ALPHA                        equ 1220    ; uint32 (f32 bits)
IK2S_HDR_FLAGS_CACHE                        equ 1224    ; uint32
IK2S_EOS_ID                                 equ 1228    ; uint32
IK2S_N_PHYS_LAYERS                          equ 1232    ; uint32
IK2S_N_EFF_LAYERS                           equ 1236    ; uint32
IK2S_CONV_SLOT_FLOATS                       equ 1240    ; uint32 (19968)
IK2S_STRUCT_SIZE                            equ 1248    ; 16B aligned (1244 -> 1248)

%endif ; IK2_CONSTANTS_INC
