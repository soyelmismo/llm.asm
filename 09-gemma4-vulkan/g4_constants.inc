; ============================================================================
; g4_constants.inc — Gemma 4 E4B (.g4bin v1) + Vulkan 1.3 x86-64 ABI
; Pure x86-64 NASM assembly (zero C, zero libc — libvulkan.so.1 via PLT)
; ============================================================================

; --- .g4bin v1 Header Offsets (256 bytes, struct "<16I5fI14Q") ---
%define G4_MAGIC                            0x344D4547  ; "GEM4"
%define G4_VERSION                          1
%define G4_HEADER_BYTES                     256

%define G4H_MAGIC                           0           ; uint32
%define G4H_VERSION                         4           ; uint32
%define G4H_N_LAYERS                        8           ; uint32 (42)
%define G4H_DIM                             12          ; uint32 (2560)
%define G4H_HIDDEN_DIM                      16          ; uint32 (10240)
%define G4H_N_HEADS                         20          ; uint32 (8)
%define G4H_N_KV_HEADS                      24          ; uint32 (2)
%define G4H_HEAD_DIM_FULL                   28          ; uint32 (512)
%define G4H_HEAD_DIM_SWA                    32          ; uint32 (256)
%define G4H_SLIDING_WIN                     36          ; uint32 (512)
%define G4H_N_SWA_UNIQ                      40          ; uint32 (20)
%define G4H_N_FULL_UNIQ                     44          ; uint32 (4)
%define G4H_PLE_DIM                         48          ; uint32 (256)
%define G4H_VOCAB_SIZE                      52          ; uint32 (262144)
%define G4H_BOS_ID                          56          ; uint32 (2)
%define G4H_EOS_ID                          60          ; uint32 (1)
%define G4H_RMS_EPS                         64          ; float32 (1e-6)
%define G4H_ROPE_BASE_FULL                  68          ; float32 (1e6)
%define G4H_ROPE_BASE_SWA                   72          ; float32 (1e4)
%define G4H_SOFTCAP                         76          ; float32 (30.0)
%define G4H_SQRT_DIM                        80          ; float32 (50.596443)
%define G4H_HT_MASK                         84          ; uint32 (1048575)
%define G4H_OFF_TOK                         88          ; uint64
%define G4H_OFF_GPU_BASE                    96          ; uint64
%define G4H_GPU_WEIGHTS_BYTES               104         ; uint64
%define G4H_OFF_PLE_HOST                    112         ; uint64
%define G4H_PLE_HOST_BYTES                  120         ; uint64
%define G4H_W_EMB                           128         ; uint64 (word off)
%define G4H_W_PLE_PROJ                      136         ; uint64 (word off)
%define G4H_W_OUT_NORM                      144         ; uint64 (word off)
%define G4H_W_PLE_NORM                      152         ; uint64 (word off)
%define G4H_W_INV_SWA                       160         ; uint64 (word off)
%define G4H_W_INV_FULL                      168         ; uint64 (word off)
%define G4H_TOTAL_FILE_BYTES                176         ; uint64

; --- LayerDesc (96 bytes per layer at offset 256 + l * 96) ---
%define G4L_SIZE                            96
%define G4L_FLAGS                           0           ; bit0=is_swa, bit1=is_shared
%define G4L_CSLOT                           4           ; 0..19 (SWA) or 0..3 (FULL)
%define G4L_SCALE                           8           ; float32 layer_output_scale
%define G4L_W_ATTN_NORM                     12          ; uint32 word off
%define G4L_W_Q_NORM                        16          ; uint32 word off
%define G4L_W_K_NORM                        20          ; uint32 word off
%define G4L_W_POST_ATTN_NORM                24          ; uint32 word off
%define G4L_W_FFN_NORM                      28          ; uint32 word off
%define G4L_W_POST_FFW_NORM                 32          ; uint32 word off
%define G4L_W_PLE_POST_NORM                 36          ; uint32 word off
%define G4L_W_QKV                           40          ; uint32 word off
%define G4L_W_O                             44          ; uint32 word off
%define G4L_W_GATE_UP                       48          ; uint32 word off
%define G4L_W_DOWN                          52          ; uint32 word off
%define G4L_W_INP_GATE                      56          ; uint32 word off
%define G4L_W_PLE_PROJ                      60          ; uint32 word off
%define G4L_HEAD_DIM                        64          ; uint32 (256 or 512)
%define G4L_SLIDING_WIN                     68          ; uint32 (512 or 0)

%define G4_FLAG_IS_SWA                      1
%define G4_FLAG_IS_SHARED                   2

; --- Engine Dimensions & Batch Limits ---
%define G4_MAX_BATCH                        8
%define G4_DEFAULT_TOTAL_CTX                32768
%define G4_PLE_TOTAL_DIM                    10752       ; 42 * 256
%define G4_PLE_ROW_Q4_BYTES                 6048        ; 10752/2 + (10752/32)*2 = 5376 + 672
%define G4_PLE_ROW_F32_BYTES                43008       ; 10752 * 4
%define G4_XFER_BUF_BYTES                   1048576     ; 1 MiB persistent host staging buffer
%define G4_STAGING_CHUNK_BYTES              67108864    ; 64 MiB weight upload staging

; --- Arena Layout (float32 indices into arena_buf, binding 1) ---
%define ARENA_TOK_IDS                       0           ; 8 u32
%define ARENA_POS_IDS                       16          ; 8 u32
%define ARENA_SEQ_IDS                       32          ; 8 u32
%define ARENA_H                             64          ; 8 * 2560 = 20480
%define ARENA_XN                            20544       ; 8 * 2560 = 20480
%define ARENA_QKV                           41024       ; 8 * 6144 = 49152
%define ARENA_ATT_OUT                       90176       ; 8 * 4096 = 32768
%define ARENA_GATE_UP                       122944      ; 8 * 20480 = 163840
%define ARENA_FFN_ACT                       286784      ; 8 * 10240 = 81920
%define ARENA_MOD_PLE                       368704      ; 8 * 10752 = 86016
%define ARENA_TOK_PLE                       454720      ; 8 * 10752 = 86016
%define ARENA_PLE                           540736      ; 8 * 10752 = 86016
%define ARENA_PLE_G                         626752      ; 8 * 256 = 2048
%define ARENA_LOGITS                        628864      ; 8 * 262144 = 2097152
%define ARENA_TOTAL_FLOATS                  2726016     ; 10,904,064 bytes (10.4 MiB)
%define ARENA_TOTAL_BYTES                   10904064

; --- Vulkan 1.3 Core Constants ---
%define VK_API_VERSION_1_3                  0x00403000
%define VK_SUCCESS                          0
%define VK_WHOLE_SIZE                       -1
%define VK_TIMEOUT_INF                      -1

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
%define VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR 1000174000

%define VK_QUEUE_GRAPHICS_BIT                       0x00000001
%define VK_QUEUE_COMPUTE_BIT                        0x00000002
%define VK_QUEUE_GLOBAL_PRIORITY_HIGH_KHR           512
%define VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT         0x00000001
%define VK_MEMORY_HOST_VIS_COH                      0x00000006

%define VK_BUF_USAGE_WEIGHTS                        0x00000022
%define VK_BUF_USAGE_ARENA                          0x00000023
%define VK_BUF_USAGE_READBACK                       0x00000022
%define VK_BUF_USAGE_KV                             0x00000023
%define VK_BUF_USAGE_STAGING                        0x00000001
%define VK_BUF_USAGE_XFER                           0x00000003

%define VK_SHARING_MODE_EXCLUSIVE                   0
%define VK_COMMAND_POOL_CREATE_RESET_CMD_BUF_BIT    0x00000002
%define VK_COMMAND_BUFFER_LEVEL_PRIMARY             0
%define VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT 0x00000001
%define VK_DESCRIPTOR_TYPE_STORAGE_BUFFER           7
%define VK_SHADER_STAGE_COMPUTE_BIT                 0x00000020
%define VK_PIPELINE_BIND_POINT_COMPUTE              1

%define VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT        0x00000800
%define VK_PIPELINE_STAGE_TRANSFER_BIT              0x00001000
%define VK_ACCESS_SHADER_WRITE_BIT                  0x00000040
%define VK_ACCESS_SHADER_RW_BITS                    0x00000060
%define VK_ACCESS_TRANSFER_READ_BIT                 0x00000800
%define VK_ACCESS_TRANSFER_WRITE_BIT                0x00001000

; --- Verified Vulkan x86-64 Struct Sizes & Offsets ---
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
%define VK_QUEUE_GLOBAL_PRIO_CI_SIZE        24
%define VK_QUEUE_GLOBAL_PRIO_CI_STYPE       0
%define VK_QUEUE_GLOBAL_PRIO_CI_PNEXT       8
%define VK_QUEUE_GLOBAL_PRIO_CI_PRIO        16
%define VK_DEV_CI_SIZE                      72
%define VK_DEV_CI_STYPE                     0
%define VK_DEV_CI_QCI_COUNT                 20
%define VK_DEV_CI_P_QCI                     24
%define VK_DEV_CI_EXT_COUNT                 48
%define VK_DEV_CI_PP_EXT_NAMES              56
%define VK_QFP_SIZE                         24
%define VK_QFP_QUEUE_FLAGS                  0
%define VK_MEM_PROPS_SIZE                   520
%define VK_MEM_PROPS_TYPE_COUNT             0
%define VK_MEM_PROPS_TYPES                  4
%define VK_MEM_TYPE_HEAP_IDX                4
%define VK_MEM_PROPS_HEAP_COUNT             260
%define VK_MEM_PROPS_HEAPS                  264
%define VK_MEM_HEAP_SIZE                    16
%define VK_MEM_HEAP_SIZE_OFF                0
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

; --- 8 Compute Pipelines ---
%define G4_PUSH_CONST_SIZE                  64
%define G4_NUM_PIPELINES                    13
%define G4_NUM_BINDINGS                     4
%define G4_MAX_PHYS_DEVS                    16
%define G4_MAX_QUEUE_FAMS                   32

%define G4P_EMBED_Q4                        0
%define G4P_RMSNORM                         1
%define G4P_PLE_COMBINE                     2
%define G4P_Q4_GEMM                         3
%define G4P_QK_ROPE_KV                      4
%define G4P_GQA_ATTN                        5
%define G4P_GEGLU                           6
%define G4P_ARGMAX                          7
%define G4P_Q4_GEMM_B4                      8
%define G4P_Q4_GEMM_B8                      9
%define G4P_LMHEAD_B1                       10
%define G4P_LMHEAD_B4                       11
%define G4P_LMHEAD_B8                       12

; --- Engine State Struct (g_g4, 512 bytes) ---
%define G4S_MMAP_BASE                       0           ; uint64
%define G4S_MMAP_SIZE                       8           ; uint64
%define G4S_LAYER_DESCS                     16          ; uint64 (ptr to 42*96B)
%define G4S_GPU_SRC_PTR                     24          ; uint64 (mmap + off_gpu)
%define G4S_GPU_BYTES                       32          ; uint64
%define G4S_PLE_HOST_PTR                    40          ; uint64 (mmap + off_ple)
%define G4S_PLE_HOST_BYTES                  48          ; uint64
%define G4S_N_SLOTS                         56          ; uint64 (1, 4, or 8)
%define G4S_TOTAL_CTX                       64          ; uint64 (e.g. 32768)
%define G4S_CAP_FULL                        72          ; uint64 (total_ctx / n_slots)
%define G4S_SWA_SEQ_STRIDE_W                80          ; uint64 (2*2*512*68 = 139264)
%define G4S_FULL_SEQ_STRIDE_W               88          ; uint64 (2*2*cap_full*136)
%define G4S_FULL_KV_BASE_W                  96          ; uint64 (20 * n_slots * swa_seq_stride_w)
%define G4S_KV_TOTAL_BYTES                  104         ; uint64
%define G4S_VRAM_TOTAL_BYTES                112         ; uint64
; Vulkan handles
%define G4S_INSTANCE                        120
%define G4S_PHYS_DEV                        128
%define G4S_DEVICE                          136
%define G4S_QUEUE                           144
%define G4S_QF_IDX                          152
%define G4S_MEM_DEV_LOCAL                   160
%define G4S_MEM_HOST_VIS                    168
%define G4S_CMD_POOL                        176
%define G4S_CMD_BUF                         184
%define G4S_FENCE                           192
%define G4S_DSL                             200
%define G4S_DPOOL                           208
%define G4S_DSET                            216
%define G4S_PLAYOUT                         224
%define G4S_WEIGHTS_BUF                     232
%define G4S_WEIGHTS_MEM                     240
%define G4S_ARENA_BUF                       248
%define G4S_ARENA_MEM                       256
%define G4S_READBACK_BUF                    264
%define G4S_READBACK_MEM                    272
%define G4S_READBACK_PTR                    280
%define G4S_KV_BUF                          288
%define G4S_KV_MEM                          296
%define G4S_XFER_BUF                        304
%define G4S_XFER_MEM                        312
%define G4S_XFER_PTR                        320
%define G4S_PIPELINES                       328         ; 13 * 8 = 104 bytes (328..431)
; Model header cached values
%define G4S_W_EMB                           432
%define G4S_W_PLE_PROJ                      440
%define G4S_W_OUT_NORM                      448
%define G4S_W_PLE_NORM                      456
%define G4S_W_INV_SWA                       464
%define G4S_W_INV_FULL                      472
%define G4S_RMS_EPS                         480         ; uint32 (f32 bits)
%define G4S_SQRT_DIM                        484         ; uint32 (f32 bits)
%define G4S_INV_SQRT_DIM                    488         ; uint32 (f32 bits)
%define G4S_BOS_ID                          492         ; uint32
%define G4S_EOS_ID                          496         ; uint32
%define G4S_N_LAYERS                        500         ; uint32
; Static reusable command buffers (prefill + decode) and recorded batch tags
%define G4S_CMD_PREFILL                     504         ; uint64 (VkCommandBuffer)
%define G4S_CMD_DECODE                      512         ; uint64 (VkCommandBuffer)
%define G4S_REC_BATCH_PRE                   520         ; uint32 (0 = unrecorded)
%define G4S_REC_BATCH_DEC                   524         ; uint32 (0 = unrecorded)
%define G4S_STRUCT_SIZE                     576
