; ============================================================================
; vulkan_constants.inc — Vulkan 1.3 x86-64 Linux ABI constants, struct layouts,
;                        push-constant schemas, and engine state offsets
; Pure x86-64 NASM assembly (zero C, zero libc — libvulkan.so.1 via PLT)
; Verified against /usr/include/vulkan/vulkan_core.h on x86-64 Linux.
; ============================================================================

; --- Vulkan API version & core sentinel values ---
%define VK_API_VERSION_1_3                  0x00403000  ; VK_MAKE_API_VERSION(0,1,3,0)
%define VK_SUCCESS                          0
%define VK_WHOLE_SIZE                       -1          ; ~0ULL
%define VK_TIMEOUT_INF                      -1          ; UINT64_MAX

; --- VkStructureType values ---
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
%define VK_QUEUE_COMPUTE_BIT                        0x00000002

%define VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT         0x00000001
%define VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT         0x00000002
%define VK_MEMORY_PROPERTY_HOST_COHERENT_BIT        0x00000004
%define VK_MEMORY_HOST_VIS_COH                      0x00000006  ; HOST_VISIBLE | HOST_COHERENT

%define VK_BUFFER_USAGE_TRANSFER_SRC_BIT            0x00000001
%define VK_BUFFER_USAGE_TRANSFER_DST_BIT            0x00000002
%define VK_BUFFER_USAGE_STORAGE_BUFFER_BIT          0x00000020
%define VK_BUF_USAGE_WEIGHTS                        0x00000022  ; STORAGE | TRANSFER_DST
%define VK_BUF_USAGE_ARENA                          0x00000023  ; STORAGE | TRANSFER_DST | TRANSFER_SRC
%define VK_BUF_USAGE_READBACK                       0x00000022  ; STORAGE | TRANSFER_DST
%define VK_BUF_USAGE_STAGING                        0x00000001  ; TRANSFER_SRC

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
%define VK_ACCESS_SHADER_RW_BITS                    0x00000060  ; SHADER_READ | SHADER_WRITE
%define VK_ACCESS_TRANSFER_READ_BIT                 0x00000800
%define VK_ACCESS_TRANSFER_WRITE_BIT                0x00001000

; ============================================================================
; Vulkan x86-64 Linux Struct Sizes & Field Offsets
; ============================================================================

; VkApplicationInfo (48B)
%define VK_APP_INFO_SIZE                    48
%define VK_APP_INFO_STYPE                   0
%define VK_APP_INFO_API_VERSION             44          ; offsetof(VkApplicationInfo, apiVersion) = 44

; VkInstanceCreateInfo (64B)
%define VK_INST_CI_SIZE                     64
%define VK_INST_CI_STYPE                    0
%define VK_INST_CI_P_APP_INFO               24

; VkDeviceQueueCreateInfo (40B)
%define VK_DEV_QUEUE_CI_SIZE                40
%define VK_DEV_QUEUE_CI_STYPE               0
%define VK_DEV_QUEUE_CI_QF_IDX              20
%define VK_DEV_QUEUE_CI_COUNT               24
%define VK_DEV_QUEUE_CI_P_PRIORITIES        32

; VkDeviceCreateInfo (72B)
%define VK_DEV_CI_SIZE                      72
%define VK_DEV_CI_STYPE                     0
%define VK_DEV_CI_QCI_COUNT                 20
%define VK_DEV_CI_P_QCI                     24
%define VK_DEV_CI_P_ENABLED_FEATURES        64

; VkQueueFamilyProperties (24B)
%define VK_QFP_SIZE                         24
%define VK_QFP_QUEUE_FLAGS                  0
%define VK_QFP_QUEUE_COUNT                  4

; VkPhysicalDeviceProperties (824B)
VK_PHYS_DEV_PROPS_SIZE              equ 824
VK_PHYS_DEV_PROPS_MAX_SSBO_RANGE    equ 324         ; limits.maxStorageBufferRange (uint32)

; VkPhysicalDeviceMemoryProperties (520B)
%define VK_MEM_PROPS_SIZE                   520
%define VK_MEM_PROPS_TYPE_COUNT             0
%define VK_MEM_PROPS_TYPES                  4           ; 32 * 8B: { uint32 propertyFlags, uint32 heapIndex }
%define VK_MEM_TYPE_STRIDE                  8
%define VK_MEM_TYPE_FLAGS                   0
%define VK_MEM_TYPE_HEAP_IDX                4

; VkBufferCreateInfo (56B)
%define VK_BUF_CI_SIZE                      56
%define VK_BUF_CI_STYPE                     0
%define VK_BUF_CI_BUF_SIZE                  24
%define VK_BUF_CI_USAGE                     32
%define VK_BUF_CI_SHARING_MODE              36

; VkMemoryRequirements (24B)
%define VK_MEM_REQ_SIZE                     24
%define VK_MEM_REQ_ALLOC_SIZE               0
%define VK_MEM_REQ_ALIGNMENT                8
%define VK_MEM_REQ_TYPE_BITS                16

; VkMemoryAllocateInfo (32B)
%define VK_MEM_ALLOC_SIZE                   32
%define VK_MEM_ALLOC_STYPE                  0
%define VK_MEM_ALLOC_ALLOC_SIZE             16
%define VK_MEM_ALLOC_TYPE_IDX               24

; VkCommandPoolCreateInfo (24B)
%define VK_CMD_POOL_CI_SIZE                 24
%define VK_CMD_POOL_CI_STYPE                0
%define VK_CMD_POOL_CI_FLAGS                16
%define VK_CMD_POOL_CI_QF_IDX               20

; VkCommandBufferAllocateInfo (32B)
%define VK_CMD_BUF_AI_SIZE                  32
%define VK_CMD_BUF_AI_STYPE                 0
%define VK_CMD_BUF_AI_POOL                  16
%define VK_CMD_BUF_AI_LEVEL                 24
%define VK_CMD_BUF_AI_COUNT                 28

; VkCommandBufferBeginInfo (32B)
%define VK_CMD_BUF_BI_SIZE                  32
%define VK_CMD_BUF_BI_STYPE                 0
%define VK_CMD_BUF_BI_FLAGS                 16

; VkFenceCreateInfo (24B)
%define VK_FENCE_CI_SIZE                    24
%define VK_FENCE_CI_STYPE                   0

; VkSubmitInfo (72B)
%define VK_SUBMIT_INFO_SIZE                 72
%define VK_SUBMIT_INFO_STYPE                0
%define VK_SUBMIT_INFO_CMD_COUNT            40
%define VK_SUBMIT_INFO_P_CMDS               48

; VkDescriptorSetLayoutBinding (24B)
%define VK_DSL_BIND_SIZE                    24
%define VK_DSL_BIND_BINDING                 0
%define VK_DSL_BIND_TYPE                    4
%define VK_DSL_BIND_COUNT                   8
%define VK_DSL_BIND_STAGES                  12

; VkDescriptorSetLayoutCreateInfo (32B)
%define VK_DSL_CI_SIZE                      32
%define VK_DSL_CI_STYPE                     0
%define VK_DSL_CI_BIND_COUNT                20
%define VK_DSL_CI_P_BINDINGS                24

; VkDescriptorPoolSize (8B)
%define VK_DP_SIZE_SIZE                     8
%define VK_DP_SIZE_TYPE                     0
%define VK_DP_SIZE_COUNT                    4

; VkDescriptorPoolCreateInfo (40B)
%define VK_DP_CI_SIZE                       40
%define VK_DP_CI_STYPE                      0
%define VK_DP_CI_MAX_SETS                   20
%define VK_DP_CI_POOL_SIZE_COUNT            24
%define VK_DP_CI_P_POOL_SIZES               32

; VkDescriptorSetAllocateInfo (40B)
%define VK_DS_AI_SIZE                       40
%define VK_DS_AI_STYPE                      0
%define VK_DS_AI_POOL                       16
%define VK_DS_AI_SET_COUNT                  24
%define VK_DS_AI_P_LAYOUTS                  32

; VkDescriptorBufferInfo (24B)
%define VK_DESC_BUF_INFO_SIZE               24
%define VK_DESC_BUF_INFO_BUFFER             0
%define VK_DESC_BUF_INFO_OFFSET             8
%define VK_DESC_BUF_INFO_RANGE              16

; VkWriteDescriptorSet (64B)
%define VK_WRITE_DS_SIZE                    64
%define VK_WRITE_DS_STYPE                   0
%define VK_WRITE_DS_DST_SET                 16
%define VK_WRITE_DS_DST_BINDING             24
%define VK_WRITE_DS_DESC_COUNT              32
%define VK_WRITE_DS_DESC_TYPE               36
%define VK_WRITE_DS_P_BUF_INFO              48

; VkPushConstantRange (12B)
%define VK_PC_RANGE_SIZE                    12
%define VK_PC_RANGE_STAGES                  0
%define VK_PC_RANGE_OFFSET                  4
%define VK_PC_RANGE_RANGE_SIZE              8

; VkPipelineLayoutCreateInfo (48B)
%define VK_PL_CI_SIZE                       48
%define VK_PL_CI_STYPE                      0
%define VK_PL_CI_SET_LAYOUT_COUNT           20
%define VK_PL_CI_P_SET_LAYOUTS              24
%define VK_PL_CI_PC_RANGE_COUNT             32
%define VK_PL_CI_P_PC_RANGES                40

; VkShaderModuleCreateInfo (40B)
%define VK_SM_CI_SIZE                       40
%define VK_SM_CI_STYPE                      0
%define VK_SM_CI_CODE_SIZE                  24
%define VK_SM_CI_P_CODE                     32

; VkPipelineShaderStageCreateInfo (48B)
%define VK_PSTAGE_CI_SIZE                   48
%define VK_PSTAGE_CI_STYPE                  0
%define VK_PSTAGE_CI_STAGE                  20
%define VK_PSTAGE_CI_MODULE                 24
%define VK_PSTAGE_CI_P_NAME                 32

; VkComputePipelineCreateInfo (96B)
%define VK_CP_CI_SIZE                       96
%define VK_CP_CI_STYPE                      0
%define VK_CP_CI_STAGE                      24          ; embedded 48B VkPipelineShaderStageCreateInfo
%define VK_CP_CI_LAYOUT                     72

; VkMemoryBarrier (24B)
%define VK_MEM_BARRIER_SIZE                 24
%define VK_MEM_BARRIER_STYPE                0
%define VK_MEM_BARRIER_SRC_ACCESS           16
%define VK_MEM_BARRIER_DST_ACCESS           20

; VkBufferCopy (24B)
%define VK_BUF_COPY_SIZE                    24
%define VK_BUF_COPY_SRC_OFF                 0
%define VK_BUF_COPY_DST_OFF                 8
%define VK_BUF_COPY_COPY_SIZE               16

; ============================================================================
; Engine Configuration, Pipeline Indices & Push-Constant Layouts (64B)
; ============================================================================
%define VK_STAGING_CHUNK_BYTES              67108864    ; 64 MiB
%define VK_PUSH_CONST_SIZE                  64
%define VK_NUM_PIPELINES                    7
%define VK_MAX_PHYS_DEVS                    16
%define VK_MAX_QUEUE_FAMS                   32

; Pipeline table indices
%define VK_PIPE_DEQUANT                     0
%define VK_PIPE_RMSNORM                     1
%define VK_PIPE_Q8_GEMV                     2
%define VK_PIPE_QK_ROPE_KV                  3
%define VK_PIPE_GQA_ATTN                    4
%define VK_PIPE_SWIGLU                      5
%define VK_PIPE_ARGMAX                      6

; Push constants: dequant_embed.spv (LocalSize 64,1,1)
%define PC_DEQ_TOKEN_ID                     0
%define PC_DEQ_DIM                          4
%define PC_DEQ_ROW_STRIDE_W                 8
%define PC_DEQ_FP16_SCALES                  12
%define PC_DEQ_DST_OFF                      16
%define PC_DEQ_W_WORD_OFF                   20

; Push constants: rmsnorm.spv (LocalSize 256,1,1)
%define PC_RMS_SRC_OFF                      0
%define PC_RMS_DST_OFF                      4
%define PC_RMS_W_WORD_OFF                   8
%define PC_RMS_DIM                          12
%define PC_RMS_EPS                          16

; Push constants: q8_gemv.spv (LocalSize 64,4,1 -> 4 rows/workgroup)
%define PC_GEMV_W_WORD_OFF                  0
%define PC_GEMV_X_OFF                       4
%define PC_GEMV_Y_OFF                       8
%define PC_GEMV_K                           12
%define PC_GEMV_M                           16
%define PC_GEMV_ROW_STRIDE_W                20
%define PC_GEMV_FP16_SCALES                 24
%define PC_GEMV_ADD_RESIDUAL                28

; Push constants: qk_norm_rope_kv.spv (LocalSize 64,1,1)
%define PC_QK_Q_OFF                         0
%define PC_QK_K_OFF                         4
%define PC_QK_V_OFF                         8
%define PC_QK_Q_NORM_W                      12
%define PC_QK_K_NORM_W                      16
%define PC_QK_INV_FREQ_OFF                  20
%define PC_QK_K_CACHE_OFF                   24
%define PC_QK_V_CACHE_OFF                   28
%define PC_QK_N_HEADS                       32
%define PC_QK_HEAD_DIM                      36
%define PC_QK_POS                           40
%define PC_QK_MAX_SEQ                       44
%define PC_QK_EPS                           48

; Push constants: gqa_attn.spv (LocalSize 64,1,1)
%define PC_ATT_Q_OFF                        0
%define PC_ATT_K_CACHE_OFF                  4
%define PC_ATT_V_CACHE_OFF                  8
%define PC_ATT_OUT_OFF                      12
%define PC_ATT_HEAD_DIM                     16
%define PC_ATT_MAX_SEQ                      20
%define PC_ATT_POS                          24
%define PC_ATT_GQA_RATIO                    28
%define PC_ATT_SCALE                        32

; Push constants: swiglu.spv
%define PC_SWI_GATE_OFF                     0
%define PC_SWI_UP_OFF                       4
%define PC_SWI_HIDDEN_DIM                   8

; Push constants: argmax.spv
%define PC_ARG_LOGITS_OFF                   0
%define PC_ARG_VOCAB_SIZE                   4

; ============================================================================
; Persistent Engine State Struct (g_vk in .bss)
; ============================================================================
%define VK_ST_INSTANCE                      0           ; VkInstance (8B)
%define VK_ST_PHYS_DEV                      8           ; VkPhysicalDevice (8B)
%define VK_ST_DEVICE                        16          ; VkDevice (8B)
%define VK_ST_QUEUE                         24          ; VkQueue (8B)
%define VK_ST_CMD_POOL                      32          ; VkCommandPool (8B)
%define VK_ST_CMD_BUF                       40          ; VkCommandBuffer (8B)
%define VK_ST_FENCE                         48          ; VkFence (8B)
%define VK_ST_DESC_LAYOUT                   56          ; VkDescriptorSetLayout (8B)
%define VK_ST_DESC_POOL                     64          ; VkDescriptorPool (8B)
%define VK_ST_DESC_SET                      72          ; VkDescriptorSet (8B)
%define VK_ST_PIPE_LAYOUT                   80          ; VkPipelineLayout (8B)
%define VK_ST_PIPELINES                     88          ; VkPipeline[7] (56B -> 88..143)
%define VK_ST_WEIGHTS_BUF                   144         ; VkBuffer (8B)
%define VK_ST_WEIGHTS_MEM                   152         ; VkDeviceMemory (8B)
%define VK_ST_ARENA_BUF                     160         ; VkBuffer (8B)
%define VK_ST_ARENA_MEM                     168         ; VkDeviceMemory (8B)
%define VK_ST_READBACK_BUF                  176         ; VkBuffer (8B)
%define VK_ST_READBACK_MEM                  184         ; VkDeviceMemory (8B)
%define VK_ST_READBACK_MAP                  192         ; void* mapped host ptr (8B)
%define VK_ST_WEIGHTS_SIZE                  200         ; uint64 bytes (8B)
%define VK_ST_ARENA_SIZE                    208         ; uint64 bytes (8B)
%define VK_ST_READBACK_SIZE                 216         ; uint64 bytes (8B)

; Precomputed arena float offsets (byte_off >> 2, uint32 each)
%define VK_ST_OFF_X                         224
%define VK_ST_OFF_XB                        228
%define VK_ST_OFF_Q                         232
%define VK_ST_OFF_K                         236
%define VK_ST_OFF_V                         240
%define VK_ST_OFF_ATT_OUT                   244
%define VK_ST_OFF_GATE                      248
%define VK_ST_OFF_UP                        252
%define VK_ST_OFF_LOGITS                    256
%define VK_ST_OFF_INV_FREQ                  260
%define VK_ST_OFF_K_CACHE                   264
%define VK_ST_OFF_V_CACHE                   268

; Cached scalars & strides (uint32 / float32)
%define VK_ST_QF_IDX                        272         ; uint32 queueFamilyIndex
%define VK_ST_ATT_SCALE                     276         ; float32 1/sqrt(head_dim)
%define VK_ST_GQA_RATIO                     280         ; uint32 n_heads / n_kv_heads
%define VK_ST_DIM_STRIDE_W                  284         ; uint32 (dim + (dim >> scale_shift)) >> 2
%define VK_ST_Q_STRIDE_W                    288         ; uint32 (q_dim + (q_dim >> scale_shift)) >> 2
%define VK_ST_HID_STRIDE_W                  292         ; uint32 (hidden_dim + (hidden_dim >> scale_shift)) >> 2
%define VK_ST_LAYER_KV_STRIDE               296         ; uint32 kv_dim * max_seq (floats per layer)
%define VK_ST_FINAL_NORM_W                  300         ; uint32 (final_norm_ptr - emb_ptr) >> 2

; Cached physical device memory properties (520B, aligned to 8B at offset 304)
%define VK_ST_MEM_PROPS                     304         ; 304..823
%define VK_ST_TOTAL_SIZE                    832
