; ============================================================================
; lfm3_constants.inc — LFM3-1.7B-Looped (.lfm3bin v1) + Vulkan 1.3 x86-64 ABI
; Pure x86-64 NASM assembly (zero C, zero libc — libvulkan.so.1 via PLT)
; ============================================================================

; --- .lfm3bin v1 Header Offsets (256 bytes) ---
%define LFM3_MAGIC                          0x334D464C  ; "LFM3"
%define LFM3_VERSION                        1
%define LFM3_HEADER_BYTES                   256

%define LHDR_MAGIC                          0           ; uint32
%define LHDR_VERSION                        4           ; uint32
%define LHDR_DIM                            8           ; uint32
%define LHDR_HIDDEN_DIM                     12          ; uint32
%define LHDR_N_LAYERS                       16          ; uint32
%define LHDR_N_HEADS                        20          ; uint32
%define LHDR_N_KV_HEADS                     24          ; uint32
%define LHDR_HEAD_DIM                       28          ; uint32
%define LHDR_VOCAB_SIZE                     32          ; uint32
%define LHDR_MAX_SEQ_LEN                    36          ; uint32
%define LHDR_CONV_KERNEL                    40          ; uint32
%define LHDR_SLIDING_WINDOW                 44          ; uint32
%define LHDR_RMS_EPS                        48          ; float32
%define LHDR_ROPE_THETA_FULL                52          ; float32
%define LHDR_ROPE_THETA_SWA                 56          ; float32
%define LHDR_PARTIAL_ROT_FULL               60          ; float32
%define LHDR_BOS_ID                         64          ; uint32
%define LHDR_EOS_1                          68          ; uint32
%define LHDR_EOS_2                          72          ; uint32
%define LHDR_HT_MASK                        76          ; uint32
%define LHDR_OFF_TOKENIZER                  80          ; uint64
%define LHDR_OFF_EMBED                      88          ; uint64
%define LHDR_OFF_FINAL_NORM                 96          ; uint64
%define LHDR_OFF_LAYER_TABLE                104         ; uint64
%define LHDR_FILE_SIZE                      112         ; uint64
%define LHDR_N_CONV_LAYERS                  120         ; uint32
%define LHDR_N_SWA_LAYERS                   124         ; uint32
%define LHDR_N_FULL_LAYERS                  128         ; uint32

; --- LayerDesc (64 bytes per layer at off_layer_table + l * 64) ---
%define LDESC_SIZE                          64
%define LDESC_TYPE                          0           ; 0=conv, 1=swa, 2=full
%define LDESC_CACHE_SLOT                    4           ; index into conv/swa/full cache
%define LDESC_W_OP_NORM                     8           ; uint32 word off in weights_buf
%define LDESC_W_POST_OP_NORM                12          ; uint32 word off
%define LDESC_W_FFN_NORM                    16          ; uint32 word off
%define LDESC_W_POST_FFN_NORM               20          ; uint32 word off
%define LDESC_W_OP_A                        24          ; conv.in_proj / attn.qkvg_proj
%define LDESC_W_OP_B                        28          ; conv.weight  / attn.q_norm
%define LDESC_W_OP_C                        32          ; conv.out_proj / attn.k_norm
%define LDESC_W_OP_D                        36          ; unused(conv) / attn.o_proj
%define LDESC_W_FFN_GATE_UP                 40          ; fused gate+up Q4
%define LDESC_W_FFN_DOWN                    44          ; down Q4

%define LFM3_LAYER_CONV                     0
%define LFM3_LAYER_SWA                      1
%define LFM3_LAYER_FULL                     2

; --- LFM3 Special Token IDs & Defaults ---
%define LFM3_TOK_BOS                        124894      ; <|startoftext|>
%define LFM3_TOK_IM_START                   124899      ; <|im_start|>
%define LFM3_TOK_IM_END                     124900      ; <|im_end|>
%define LFM3_DEFAULT_CTX                    262144      ; 256K resident VRAM context
%define LFM3_KV_Q8_WORDS_PER_HD             34          ; 128 int8 (32w) + 4 fp16 scales (2w)
%define LFM3_MAX_PROMPT_TOKS                32768
%define LFM3_MAX_GEN_TOKS                   8192

; --- Vulkan 1.3 Core Constants ---
%define VK_API_VERSION_1_3                  0x00403000
%define VK_SUCCESS                          0
%define VK_WHOLE_SIZE                       -1
%define VK_TIMEOUT_INF                      -1

; --- VkStructureType ---
%define VK_STRUCTURE_TYPE_APPLICATION_INFO                  0
%define VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO              1
%define VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO          2
%define VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO                3
%define VK_STRUCTURE_TYPE_SUBMIT_INFO                       4
%define VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO              5
%define VK_STRUCTURE_TYPE_FENCE_CREATE_INFO                 8
%define VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO                12
%define VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO         16
%define VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO 18
%define VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO      29
%define VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO       30
%define VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO 32
%define VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO       33
%define VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO      34
%define VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET              35
%define VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO          39
%define VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO      40
%define VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO         42
%define VK_STRUCTURE_TYPE_MEMORY_BARRIER                    46

; --- Flags & Enums ---
%define VK_QUEUE_GRAPHICS_BIT                       0x00000001
%define VK_QUEUE_COMPUTE_BIT                        0x00000002

; VK_KHR_global_priority
%define VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR 1000174000
%define VK_QUEUE_GLOBAL_PRIORITY_HIGH_KHR           512
%define VK_QUEUE_GLOBAL_PRIORITY_REALTIME_KHR       1024

%define VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT         0x00000001
%define VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT         0x00000002
%define VK_MEMORY_PROPERTY_HOST_COHERENT_BIT        0x00000004
%define VK_MEMORY_HOST_VIS_COH                      0x00000006

%define VK_BUFFER_USAGE_TRANSFER_SRC_BIT            0x00000001
%define VK_BUFFER_USAGE_TRANSFER_DST_BIT            0x00000002
%define VK_BUFFER_USAGE_STORAGE_BUFFER_BIT          0x00000020
%define VK_BUF_USAGE_WEIGHTS                        0x00000022  ; STORAGE | TRANSFER_DST
%define VK_BUF_USAGE_ARENA                          0x00000023  ; STORAGE | TRANSFER_DST | TRANSFER_SRC
%define VK_BUF_USAGE_READBACK                       0x00000022  ; STORAGE | TRANSFER_DST
%define VK_BUF_USAGE_KV                             0x00000023  ; STORAGE | TRANSFER_DST | TRANSFER_SRC
%define VK_BUF_USAGE_STAGING                        0x00000001  ; TRANSFER_SRC
%define VK_BUF_USAGE_XFER                           0x00000003  ; TRANSFER_SRC | TRANSFER_DST
%define LFM3_XFER_BUF_BYTES                         4194304     ; 4 MiB persistent host DMA buffer

%define VK_SHARING_MODE_EXCLUSIVE                   0
%define VK_COMMAND_POOL_CREATE_RESET_CMD_BUF_BIT    0x00000002
%define VK_COMMAND_BUFFER_LEVEL_PRIMARY             0
%define VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT 0x00000001
%define VK_DESCRIPTOR_TYPE_STORAGE_BUFFER           7
%define VK_SHADER_STAGE_COMPUTE_BIT                 0x00000020
%define VK_PIPELINE_BIND_POINT_COMPUTE              1

%define VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT        0x00000800
%define VK_PIPELINE_STAGE_TRANSFER_BIT              0x00001000
%define VK_ACCESS_SHADER_READ_BIT                   0x00000020
%define VK_ACCESS_SHADER_WRITE_BIT                  0x00000040
%define VK_ACCESS_SHADER_RW_BITS                    0x00000060
%define VK_ACCESS_TRANSFER_READ_BIT                 0x00000800
%define VK_ACCESS_TRANSFER_WRITE_BIT                0x00001000

; --- Verified Vulkan x86-64 Linux Struct Sizes & Offsets ---
%define VK_APP_INFO_SIZE                    48
%define VK_APP_INFO_STYPE                   0
%define VK_APP_INFO_API_VERSION             44

%define VK_INST_CI_SIZE                     64
%define VK_INST_CI_STYPE                    0
%define VK_INST_CI_P_APP_INFO               24

%define VK_DEV_QUEUE_CI_SIZE                40
%define VK_DEV_QUEUE_CI_STYPE               0
%define VK_DEV_QUEUE_CI_PNEXT               8
%define VK_DEV_QUEUE_CI_QF_IDX              20
%define VK_DEV_QUEUE_CI_COUNT               24
%define VK_DEV_QUEUE_CI_P_PRIORITIES        32

%define VK_DEV_Q_PRIO_CI_SIZE               24
%define VK_DEV_Q_PRIO_CI_STYPE              0
%define VK_DEV_Q_PRIO_CI_PNEXT              8
%define VK_DEV_Q_PRIO_CI_PRIORITY           16

%define VK_DEV_CI_SIZE                      72
%define VK_DEV_CI_STYPE                     0
%define VK_DEV_CI_QCI_COUNT                 20
%define VK_DEV_CI_P_QCI                     24
%define VK_DEV_CI_EXT_COUNT                 48
%define VK_DEV_CI_PP_EXT_NAMES              56

%define VK_QFP_SIZE                         24
%define VK_QFP_QUEUE_FLAGS                  0
%define VK_QFP_QUEUE_COUNT                  4

VK_PHYS_DEV_PROPS_SIZE              equ 824
VK_PHYS_DEV_PROPS_MAX_SSBO_RANGE    equ 324

%define VK_MEM_PROPS_SIZE                   520
%define VK_MEM_PROPS_TYPE_COUNT             0
%define VK_MEM_PROPS_TYPES                  4
%define VK_MEM_TYPE_FLAGS                   0

%define VK_BUF_CI_SIZE                      56
%define VK_BUF_CI_STYPE                     0
%define VK_BUF_CI_BUF_SIZE                  24
%define VK_BUF_CI_USAGE                     32
%define VK_BUF_CI_SHARING_MODE              36

%define VK_MEM_REQ_SIZE                     24
%define VK_MEM_REQ_ALLOC_SIZE               0
%define VK_MEM_REQ_TYPE_BITS                16

%define VK_MEM_ALLOC_SIZE                   32
%define VK_MEM_ALLOC_STYPE                  0
%define VK_MEM_ALLOC_ALLOC_SIZE             16
%define VK_MEM_ALLOC_TYPE_IDX               24

%define VK_CMD_POOL_CI_SIZE                 24
%define VK_CMD_POOL_CI_STYPE                0
%define VK_CMD_POOL_CI_FLAGS                16
%define VK_CMD_POOL_CI_QF_IDX               20

%define VK_CMD_BUF_AI_SIZE                  32
%define VK_CMD_BUF_AI_STYPE                 0
%define VK_CMD_BUF_AI_POOL                  16
%define VK_CMD_BUF_AI_LEVEL                 24
%define VK_CMD_BUF_AI_COUNT                 28

%define VK_CMD_BUF_BI_SIZE                  32
%define VK_CMD_BUF_BI_STYPE                 0
%define VK_CMD_BUF_BI_FLAGS                 16

%define VK_FENCE_CI_SIZE                    24
%define VK_FENCE_CI_STYPE                   0

%define VK_SUBMIT_INFO_SIZE                 72
%define VK_SUBMIT_INFO_STYPE                0
%define VK_SUBMIT_INFO_CMD_COUNT            40
%define VK_SUBMIT_INFO_P_CMDS               48

%define VK_DSL_BIND_SIZE                    24
%define VK_DSL_BIND_BINDING                 0
%define VK_DSL_BIND_TYPE                    4
%define VK_DSL_BIND_COUNT                   8
%define VK_DSL_BIND_STAGES                  12

%define VK_DSL_CI_SIZE                      32
%define VK_DSL_CI_STYPE                     0
%define VK_DSL_CI_BIND_COUNT                20
%define VK_DSL_CI_P_BINDINGS                24

%define VK_DP_SIZE_SIZE                     8
%define VK_DP_SIZE_TYPE                     0
%define VK_DP_SIZE_COUNT                    4

%define VK_DP_CI_SIZE                       40
%define VK_DP_CI_STYPE                      0
%define VK_DP_CI_MAX_SETS                   20
%define VK_DP_CI_POOL_SIZE_COUNT            24
%define VK_DP_CI_P_POOL_SIZES               32

%define VK_DS_AI_SIZE                       40
%define VK_DS_AI_STYPE                      0
%define VK_DS_AI_POOL                       16
%define VK_DS_AI_SET_COUNT                  24
%define VK_DS_AI_P_LAYOUTS                  32

%define VK_DESC_BUF_INFO_SIZE               24
%define VK_DESC_BUF_INFO_BUFFER             0
%define VK_DESC_BUF_INFO_OFFSET             8
%define VK_DESC_BUF_INFO_RANGE              16

%define VK_WRITE_DS_SIZE                    64
%define VK_WRITE_DS_STYPE                   0
%define VK_WRITE_DS_DST_SET                 16
%define VK_WRITE_DS_DST_BINDING             24
%define VK_WRITE_DS_DESC_COUNT              32
%define VK_WRITE_DS_DESC_TYPE               36
%define VK_WRITE_DS_P_BUF_INFO              48

%define VK_PC_RANGE_SIZE                    12
%define VK_PC_RANGE_STAGES                  0
%define VK_PC_RANGE_OFFSET                  4
%define VK_PC_RANGE_RANGE_SIZE              8

%define VK_PL_CI_SIZE                       48
%define VK_PL_CI_STYPE                      0
%define VK_PL_CI_SET_LAYOUT_COUNT           20
%define VK_PL_CI_P_SET_LAYOUTS              24
%define VK_PL_CI_PC_RANGE_COUNT             32
%define VK_PL_CI_P_PC_RANGES                40

%define VK_SM_CI_SIZE                       40
%define VK_SM_CI_STYPE                      0
%define VK_SM_CI_CODE_SIZE                  24
%define VK_SM_CI_P_CODE                     32

%define VK_PSTAGE_CI_SIZE                   48
%define VK_PSTAGE_CI_STYPE                  0
%define VK_PSTAGE_CI_STAGE                  20
%define VK_PSTAGE_CI_MODULE                 24
%define VK_PSTAGE_CI_P_NAME                 32

%define VK_CP_CI_SIZE                       96
%define VK_CP_CI_STYPE                      0
%define VK_CP_CI_STAGE                      24
%define VK_CP_CI_LAYOUT                     72

%define VK_MEM_BARRIER_SIZE                 24
%define VK_MEM_BARRIER_STYPE                0
%define VK_MEM_BARRIER_SRC_ACCESS           16
%define VK_MEM_BARRIER_DST_ACCESS           20

%define VK_BUF_COPY_SIZE                    24
%define VK_BUF_COPY_SRC_OFF                 0
%define VK_BUF_COPY_DST_OFF                 8
%define VK_BUF_COPY_COPY_SIZE               16

; --- Engine Configuration & 17 Compute Pipeline Indices ---
%define LFM3_STAGING_CHUNK_BYTES            67108864    ; 64 MiB
%define LFM3_PUSH_CONST_SIZE                64
%define LFM3_NUM_PIPELINES                  17
%define LFM3_NUM_BINDINGS                   4
%define LFM3_MAX_PHYS_DEVS                  16
%define LFM3_MAX_QUEUE_FAMS                 32
LFM3_GQA_MAX_SPLITS                 equ 32
LFM3_BATCH_MAX                      equ 64

%define LPIPE_EMBED_Q4                      0
%define LPIPE_RMSNORM                       1
%define LPIPE_Q4_GEMV                       2
%define LPIPE_SHORT_CONV                    3
%define LPIPE_QK_ROPE_KVQ8                  4
%define LPIPE_GQA_ATTN_Q8                   5
%define LPIPE_SWIGLU                        6
%define LPIPE_ARGMAX                        7
%define LPIPE_GQA_SPLITK                    8
%define LPIPE_GQA_REDUCE                    9
%define LPIPE_Q4_GEMM_BATCH                 10
%define LPIPE_RMSNORM_BATCH                 11
%define LPIPE_SHORT_CONV_BATCH              12
%define LPIPE_GQA_ATTN_BATCH                13
%define LPIPE_EMBED_Q4_BATCH                14
%define LPIPE_SWIGLU_BATCH                  15
%define LPIPE_QK_NORM_ROPE_BATCH            16

; --- Push Constant Layouts (64 bytes = 16 dwords) ---
; lfm3_embed_q4.spv (LocalSize 64,1,1)
%define PC_EMB_TOKEN_ID                     0
%define PC_EMB_DIM                          4
%define PC_EMB_ROW_STRIDE_W                 8
%define PC_EMB_DST_OFF                      12
%define PC_EMB_W_WORD_OFF                   16

; lfm3_rmsnorm.spv (LocalSize 256,1,1)
%define PC_RMS_SRC_OFF                      0
%define PC_RMS_DST_OFF                      4
%define PC_RMS_W_WORD_OFF                   8
%define PC_RMS_DIM                          12
%define PC_RMS_EPS                          16
%define PC_RMS_ADD_RESIDUAL                 20

; lfm3_q4_gemv.spv (LocalSize 64,4,1 -> 4 rows/workgroup)
%define PC_GEMV_W_WORD_OFF                  0
%define PC_GEMV_X_OFF                       4
%define PC_GEMV_Y_OFF                       8
%define PC_GEMV_K                           12
%define PC_GEMV_N                           16
%define PC_GEMV_ROW_STRIDE_W                20
%define PC_GEMV_ADD_RESIDUAL                24

; lfm3_short_conv.spv (LocalSize 64,1,1)
%define PC_CONV_BCX_OFF                     0
%define PC_CONV_STATE_OFF                   4
%define PC_CONV_W_WORD_OFF                  8
%define PC_CONV_OUT_OFF                     12
%define PC_CONV_DIM                         16
%define PC_CONV_KERNEL                      20

; lfm3_qk_norm_rope_kvq8.spv (LocalSize 64,1,1)
%define PC_QK_Q_OFF                         0
%define PC_QK_K_OFF                         4
%define PC_QK_V_OFF                         8
%define PC_QK_W_Q_NORM                      12
%define PC_QK_W_K_NORM                      16
%define PC_QK_INV_FREQ_OFF                  20
%define PC_QK_K_CACHE_W_OFF                 24
%define PC_QK_V_CACHE_W_OFF                 28
%define PC_QK_N_HEADS                       32
%define PC_QK_HEAD_DIM                      36
%define PC_QK_POS                           40
%define PC_QK_CACHE_LEN                     44
%define PC_QK_EPS                           48
%define PC_QK_IS_SWA                        52

; lfm3_gqa_attn_q8.spv (LocalSize 64,4,1 -> 1 WG per Q head)
%define PC_ATT_Q_OFF                        0
%define PC_ATT_K_CACHE_W_OFF                4
%define PC_ATT_V_CACHE_W_OFF                8
%define PC_ATT_OUT_OFF                      12
%define PC_ATT_GATE_OFF                     16
%define PC_ATT_HEAD_DIM                     20
%define PC_ATT_CACHE_LEN                    24
%define PC_ATT_POS                          28
%define PC_ATT_GQA_RATIO                    32
%define PC_ATT_SCALE                        36
%define PC_ATT_IS_SWA                       40

; lfm3_swiglu.spv (LocalSize 64,1,1)
%define PC_SWI_GATE_OFF                     0
%define PC_SWI_UP_OFF                       4
%define PC_SWI_HIDDEN_DIM                   8

; lfm3_argmax.spv (LocalSize 256,1,1)
%define PC_ARG_LOGITS_OFF                   0
%define PC_ARG_VOCAB_SIZE                   4

; lfm3_gqa_attn_splitk.spv (LocalSize 64,4,1 -> dispatch(n_kv_heads, n_splits, 1))
%define PC_SPLK_Q_OFF                       0
%define PC_SPLK_K_CACHE_W_OFF               4
%define PC_SPLK_V_CACHE_W_OFF               8
%define PC_SPLK_SCRATCH_OFF                 12
%define PC_SPLK_HEAD_DIM                    16
%define PC_SPLK_CACHE_LEN                   20
%define PC_SPLK_POS                         24
%define PC_SPLK_GQA_RATIO                   28
%define PC_SPLK_SCALE                       32
%define PC_SPLK_IS_SWA                      36
%define PC_SPLK_N_SPLITS                    40

; lfm3_gqa_reduce.spv (LocalSize 64,1,1 -> dispatch(n_heads, 1, 1))
%define PC_RED_SCRATCH_OFF                  0
%define PC_RED_OUT_OFF                      4
%define PC_RED_GATE_OFF                     8
%define PC_RED_N_SPLITS                     12
%define PC_RED_HEAD_DIM                     16

; Batched prefill push-constant extensions (shared offsets + batch strides)
%define PC_BEM_DST_STRIDE                   20
%define PC_BRMS_SRC_STRIDE                  24
%define PC_BRMS_DST_STRIDE                  28
%define PC_BGEMM_B                          28
%define PC_BGEMM_X_STRIDE                   32
%define PC_BGEMM_OUT_STRIDE                 36
%define PC_BCONV_B                          20
%define PC_BCONV_BCX_STRIDE                 24
%define PC_BCONV_OUT_STRIDE                 28
%define PC_BQK_Q_STRIDE                     56
%define PC_BQK_KV_STRIDE                    60
%define PC_BATT_Q_STRIDE                    44
%define PC_BATT_GATE_STRIDE                 48
%define PC_BATT_OUT_STRIDE                  52
%define PC_BSWI_STRIDE                      12

; --- Persistent LFM3 Engine State Struct (g_lfm3 in .bss) ---
%define LFM3_ST_INSTANCE                    0           ; VkInstance (8B)
%define LFM3_ST_PHYS_DEV                    8           ; VkPhysicalDevice (8B)
%define LFM3_ST_DEVICE                      16          ; VkDevice (8B)
%define LFM3_ST_QUEUE                       24          ; VkQueue (8B)
%define LFM3_ST_CMD_POOL                    32          ; VkCommandPool (8B)
%define LFM3_ST_CMD_BUF                     40          ; VkCommandBuffer (8B)
%define LFM3_ST_FENCE                       48          ; VkFence (8B)
%define LFM3_ST_DESC_LAYOUT                 56          ; VkDescriptorSetLayout (8B)
%define LFM3_ST_DESC_POOL                   64          ; VkDescriptorPool (8B)
%define LFM3_ST_DESC_SET                    72          ; VkDescriptorSet (8B)
%define LFM3_ST_PIPE_LAYOUT                 80          ; VkPipelineLayout (8B)
%define LFM3_ST_PIPELINES                   88          ; VkPipeline[17] (136B -> 88..223)

; 4 GPU Storage Buffers + tok_stage_buf + DeviceMemory + mapped ptrs
%define LFM3_ST_WEIGHTS_BUF                 224
%define LFM3_ST_WEIGHTS_MEM                 232
%define LFM3_ST_ARENA_BUF                   240
%define LFM3_ST_ARENA_MEM                   248
%define LFM3_ST_READBACK_BUF                256
%define LFM3_ST_READBACK_MEM                264
%define LFM3_ST_READBACK_MAP                272
%define LFM3_ST_KV_BUF                      280
%define LFM3_ST_KV_MEM                      288
%define LFM3_ST_TOK_STAGE_BUF               296
%define LFM3_ST_TOK_STAGE_MEM               304
%define LFM3_ST_TOK_STAGE_MAP               312

; Buffer sizes in bytes (64-bit)
%define LFM3_ST_WEIGHTS_SIZE                320
%define LFM3_ST_ARENA_SIZE                  328
%define LFM3_ST_READBACK_SIZE               336
%define LFM3_ST_KV_SIZE                     344

; Model metadata & host pointers beyond g_ctx
%define LFM3_ST_LAYER_TBL_PTR               352         ; const LayerDesc* in mmap
%define LFM3_ST_CONV_KERNEL                 360         ; uint64
%define LFM3_ST_SLIDING_WIN                 368         ; uint64
%define LFM3_ST_N_CONV_LAYERS               376         ; uint64
%define LFM3_ST_N_SWA_LAYERS                384         ; uint64
%define LFM3_ST_N_FULL_LAYERS               392         ; uint64
%define LFM3_ST_BOS_ID                      400         ; uint64
%define LFM3_ST_ROPE_THETA_FULL             408         ; float32
%define LFM3_ST_ROPE_THETA_SWA              412         ; float32
%define LFM3_ST_PARTIAL_ROT_FULL            416         ; float32
%define LFM3_ST_ATT_SCALE                   420         ; float32
%define LFM3_ST_QF_IDX                      424         ; uint32
%define LFM3_ST_GQA_RATIO                   428         ; uint32
%define LFM3_ST_FINAL_NORM_W                432         ; uint32 word off in weights_buf
%define LFM3_ST_Q4_DIM_STRIDE_W             436         ; uint32 Q4 row stride words for K=dim
%define LFM3_ST_Q4_QDIM_STRIDE_W            440         ; uint32 Q4 row stride words for K=q_dim
%define LFM3_ST_Q4_HID_STRIDE_W             444         ; uint32 Q4 row stride words for K=hidden_dim

; Arena float offsets (byte_off >> 2, uint32 each)
%define LFM3_ST_OFF_X                       448
%define LFM3_ST_OFF_XB                      452
%define LFM3_ST_OFF_OP_OUT                  456
%define LFM3_ST_OFF_Q                       460
%define LFM3_ST_OFF_K                       464
%define LFM3_ST_OFF_V                       468
%define LFM3_ST_OFF_ATTN_GATE               472
%define LFM3_ST_OFF_BCX                     476
%define LFM3_ST_OFF_ATT_OUT                 480
%define LFM3_ST_OFF_GATE                    484
%define LFM3_ST_OFF_UP                      488
%define LFM3_ST_OFF_LOGITS                  492
%define LFM3_ST_OFF_INV_FULL                496
%define LFM3_ST_OFF_INV_SWA                 500
%define LFM3_ST_OFF_CONV_STATE              504
%define LFM3_ST_OFF_SPLIT_SCRATCH           508
%define LFM3_ST_OFF_BATCH_TOK_IDS           512
%define LFM3_ST_OFF_BATCH_X                 516
%define LFM3_ST_OFF_BATCH_XB                520
%define LFM3_ST_OFF_BATCH_OP_OUT            524
%define LFM3_ST_OFF_BATCH_QKVG              528
%define LFM3_ST_OFF_BATCH_BCX               532
%define LFM3_ST_OFF_BATCH_ATT_OUT           536
%define LFM3_ST_OFF_BATCH_GATE_UP           540

%define LFM3_ST_CONV_STATE_BYTES            544         ; uint64 total conv_state bytes
%define LFM3_ST_CONV_SLOT_FLOATS            552         ; uint32 dim * (conv_kernel - 1)

; KV-cache word strides & SWA base offset (in uint32 words of kv_buf)
%define LFM3_ST_FULL_KV_LAYER_W             556         ; uint32: 2 * n_kv_heads * max_seq * 34
%define LFM3_ST_SWA_KV_BASE_W               560         ; uint32: n_full_layers * FULL_KV_LAYER_W
%define LFM3_ST_SWA_KV_LAYER_W              564         ; uint32: 2 * n_kv_heads * sliding_win * 34

; Cached VkPhysicalDeviceMemoryProperties (520B at offset 568 -> 568..1087)
%define LFM3_ST_MEM_PROPS                   568
; Prefix-cache recurrent state checkpoint offsets (2 slots: 0=sys_prefix, 1=last_turn)
%define LFM3_ST_OFF_CONV_CKPT0              1088        ; uint32 float offset in arena_buf
%define LFM3_ST_OFF_CONV_CKPT1              1092        ; uint32 float offset in arena_buf
%define LFM3_ST_SWA_CKPT0_W                 1096        ; uint32 word offset in kv_buf
%define LFM3_ST_SWA_CKPT1_W                 1100        ; uint32 word offset in kv_buf
%define LFM3_ST_SWA_KV_BYTES                1104        ; uint64 total swa_kv bytes
%define LFM3_ST_XFER_BUF                    1112        ; VkBuffer (4 MiB host-visible DMA)
%define LFM3_ST_XFER_MEM                    1120        ; VkDeviceMemory
%define LFM3_ST_XFER_MAP                    1128        ; void * persistently mapped
%define LFM3_ST_TOTAL_SIZE                  1136
