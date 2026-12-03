; ============================================================================
; shared/vk_constants.inc — Shared Vulkan 1.3 Linux x86-64 ABI Constants,
;                           Struct Layouts, Utility Macros & VkCtx
; Pure x86-64 NASM assembly (zero C, zero libc — libvulkan.so.1 via PLT)
; Verified against /usr/include/vulkan/vulkan_core.h on x86-64 Linux.
; ============================================================================

%ifndef SHARED_VK_CONSTANTS_INC
%define SHARED_VK_CONSTANTS_INC

; --- Vulkan API version & core sentinel values ---
VK_API_VERSION_1_3                                  equ 0x00403000  ; VK_MAKE_API_VERSION(0,1,3,0)
VK_SUCCESS                                          equ 0
VK_INCOMPLETE                                       equ 5
VK_WHOLE_SIZE                                       equ -1          ; ~0ULL
VK_TIMEOUT_INF                                      equ -1          ; UINT64_MAX

; --- VkStructureType values ---
VK_STRUCTURE_TYPE_APPLICATION_INFO                  equ 0
VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO              equ 1
VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO          equ 2
VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO                equ 3
VK_STRUCTURE_TYPE_SUBMIT_INFO                       equ 4
VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO              equ 5
VK_STRUCTURE_TYPE_FENCE_CREATE_INFO                 equ 8
VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO                equ 12
VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO         equ 16
VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO equ 18
VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO      equ 29
VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO       equ 30
VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO equ 32
VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO       equ 33
VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO      equ 34
VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET              equ 35
VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO          equ 39
VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO      equ 40
VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO         equ 42
VK_STRUCTURE_TYPE_MEMORY_BARRIER                    equ 46
VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR equ 1000174000

; --- Queue Flags & VK_KHR_global_priority ---
VK_QUEUE_GRAPHICS_BIT                               equ 0x00000001
VK_QUEUE_COMPUTE_BIT                                equ 0x00000002
VK_QUEUE_TRANSFER_BIT                               equ 0x00000004
VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR                    equ 128
VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR                 equ 256
VK_QUEUE_GLOBAL_PRIORITY_HIGH_KHR                   equ 512
VK_QUEUE_GLOBAL_PRIORITY_REALTIME_KHR               equ 1024

; --- Physical Device Types ---
VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU                equ 2

; --- Memory Properties ---
VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT                 equ 0x00000001
VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT                 equ 0x00000002
VK_MEMORY_PROPERTY_HOST_COHERENT_BIT                equ 0x00000004
VK_MEMORY_HOST_VIS_COH                              equ 0x00000006  ; HOST_VISIBLE | HOST_COHERENT

; --- Buffer Usage Flags ---
VK_BUFFER_USAGE_TRANSFER_SRC_BIT                    equ 0x00000001
VK_BUFFER_USAGE_TRANSFER_DST_BIT                    equ 0x00000002
VK_BUFFER_USAGE_STORAGE_BUFFER_BIT                  equ 0x00000020
VK_BUF_USAGE_WEIGHTS                                equ 0x00000022  ; STORAGE | TRANSFER_DST
VK_BUF_USAGE_ARENA                                  equ 0x00000023  ; STORAGE | TRANSFER_DST | TRANSFER_SRC
VK_BUF_USAGE_READBACK                               equ 0x00000022  ; STORAGE | TRANSFER_DST
VK_BUF_USAGE_KV                                     equ 0x00000023  ; STORAGE | TRANSFER_DST | TRANSFER_SRC
VK_BUF_USAGE_STAGING                                equ 0x00000001  ; TRANSFER_SRC
VK_BUF_USAGE_XFER                                   equ 0x00000003  ; TRANSFER_SRC | TRANSFER_DST

; --- Sharing, Command Pool/Buffer, Descriptor, Pipeline & Sync Enums ---
VK_SHARING_MODE_EXCLUSIVE                           equ 0
VK_COMMAND_POOL_CREATE_RESET_CMD_BUF_BIT            equ 0x00000002
VK_COMMAND_BUFFER_LEVEL_PRIMARY                     equ 0
VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT         equ 0x00000001
VK_DESCRIPTOR_TYPE_STORAGE_BUFFER                   equ 7
VK_SHADER_STAGE_COMPUTE_BIT                         equ 0x00000020
VK_PIPELINE_BIND_POINT_COMPUTE                      equ 1

VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT                equ 0x00000800
VK_PIPELINE_STAGE_TRANSFER_BIT                      equ 0x00001000
VK_ACCESS_SHADER_READ_BIT                           equ 0x00000020
VK_ACCESS_SHADER_WRITE_BIT                          equ 0x00000040
VK_ACCESS_SHADER_RW_BITS                            equ 0x00000060  ; SHADER_READ | SHADER_WRITE
VK_ACCESS_TRANSFER_READ_BIT                         equ 0x00000800
VK_ACCESS_TRANSFER_WRITE_BIT                        equ 0x00001000

; ============================================================================
; Verified Vulkan 1.3 Linux x86-64 Struct Sizes & Field Offsets (24 Structs)
; ============================================================================

; 1. VkApplicationInfo (48B)
VK_APP_INFO_SIZE                                    equ 48
VK_APP_INFO_STYPE                                   equ 0
VK_APP_INFO_API_VERSION                             equ 44

; 2. VkInstanceCreateInfo (64B)
VK_INST_CI_SIZE                                     equ 64
VK_INST_CI_STYPE                                    equ 0
VK_INST_CI_P_APP_INFO                               equ 24

; 3. VkDeviceQueueCreateInfo (40B)
VK_DEV_QUEUE_CI_SIZE                                equ 40
VK_DEV_QUEUE_CI_STYPE                               equ 0
VK_DEV_QUEUE_CI_PNEXT                               equ 8
VK_DEV_QUEUE_CI_QF_IDX                              equ 20
VK_DEV_QUEUE_CI_COUNT                               equ 24
VK_DEV_QUEUE_CI_P_PRIORITIES                        equ 32

; 4. VkDeviceQueueGlobalPriorityCreateInfoKHR (24B)
VK_DEV_Q_PRIO_CI_SIZE                               equ 24
VK_DEV_Q_PRIO_CI_STYPE                              equ 0
VK_DEV_Q_PRIO_CI_PNEXT                              equ 8
VK_DEV_Q_PRIO_CI_PRIORITY                           equ 16

; 5. VkDeviceCreateInfo (72B)
VK_DEV_CI_SIZE                                      equ 72
VK_DEV_CI_STYPE                                     equ 0
VK_DEV_CI_QCI_COUNT                                 equ 20
VK_DEV_CI_P_QCI                                     equ 24
VK_DEV_CI_EXT_COUNT                                 equ 48
VK_DEV_CI_PP_EXT_NAMES                              equ 56
VK_DEV_CI_P_ENABLED_FEATURES                        equ 64

; 6. VkQueueFamilyProperties (24B)
VK_QFP_SIZE                                         equ 24
VK_QFP_QUEUE_FLAGS                                  equ 0
VK_QFP_QUEUE_COUNT                                  equ 4

; 7. VkPhysicalDeviceProperties (824B)
VK_PHYS_DEV_PROPS_SIZE                              equ 824
VK_PHYS_DEV_PROPS_API_VERSION                       equ 0
VK_PHYS_DEV_PROPS_DEVICE_TYPE                       equ 16
VK_PHYS_DEV_PROPS_DEVICE_NAME                       equ 20
VK_PHYS_DEV_PROPS_LIMITS                            equ 296
VK_PHYS_DEV_PROPS_MAX_SSBO_RANGE                    equ 324         ; uint32

; 8. VkPhysicalDeviceMemoryProperties (520B)
VK_MEM_PROPS_SIZE                                   equ 520
VK_MEM_PROPS_TYPE_COUNT                             equ 0
VK_MEM_PROPS_TYPES                                  equ 4           ; 32 * 8B VkMemoryType
VK_MEM_TYPE_STRIDE                                  equ 8
VK_MEM_TYPE_FLAGS                                   equ 0
VK_MEM_TYPE_HEAP_IDX                                equ 4
VK_MEM_PROPS_HEAP_COUNT                             equ 260
VK_MEM_PROPS_HEAPS                                  equ 264         ; 16 * 16B VkMemoryHeap
VK_MEM_HEAP_SIZE                                    equ 16
VK_MEM_HEAP_SIZE_OFF                                equ 0
VK_MEM_HEAP_FLAGS_OFF                               equ 8

; 9. VkBufferCreateInfo (56B)
VK_BUF_CI_SIZE                                      equ 56
VK_BUF_CI_STYPE                                     equ 0
VK_BUF_CI_BUF_SIZE                                  equ 24
VK_BUF_CI_USAGE                                     equ 32
VK_BUF_CI_SHARING_MODE                              equ 36

; 10. VkMemoryRequirements (24B)
VK_MEM_REQ_SIZE                                     equ 24
VK_MEM_REQ_ALLOC_SIZE                               equ 0
VK_MEM_REQ_ALIGNMENT                                equ 8
VK_MEM_REQ_TYPE_BITS                                equ 16

; 11. VkMemoryAllocateInfo (32B)
VK_MEM_ALLOC_SIZE                                   equ 32
VK_MEM_ALLOC_STYPE                                  equ 0
VK_MEM_ALLOC_ALLOC_SIZE                             equ 16
VK_MEM_ALLOC_TYPE_IDX                               equ 24

; 12. VkCommandPoolCreateInfo (24B)
VK_CMD_POOL_CI_SIZE                                 equ 24
VK_CMD_POOL_CI_STYPE                                equ 0
VK_CMD_POOL_CI_FLAGS                                equ 16
VK_CMD_POOL_CI_QF_IDX                               equ 20

; 13. VkCommandBufferAllocateInfo (32B)
VK_CMD_BUF_AI_SIZE                                  equ 32
VK_CMD_BUF_AI_STYPE                                 equ 0
VK_CMD_BUF_AI_POOL                                  equ 16
VK_CMD_BUF_AI_LEVEL                                 equ 24
VK_CMD_BUF_AI_COUNT                                 equ 28

; 14. VkCommandBufferBeginInfo (32B)
VK_CMD_BUF_BI_SIZE                                  equ 32
VK_CMD_BUF_BI_STYPE                                 equ 0
VK_CMD_BUF_BI_FLAGS                                 equ 16

; 15. VkFenceCreateInfo (24B)
VK_FENCE_CI_SIZE                                    equ 24
VK_FENCE_CI_STYPE                                   equ 0

; 16. VkSubmitInfo (72B)
VK_SUBMIT_INFO_SIZE                                 equ 72
VK_SUBMIT_INFO_STYPE                                equ 0
VK_SUBMIT_INFO_CMD_COUNT                            equ 40
VK_SUBMIT_INFO_P_CMDS                               equ 48

; 17. VkDescriptorSetLayoutBinding (24B)
VK_DSL_BIND_SIZE                                    equ 24
VK_DSL_BIND_BINDING                                 equ 0
VK_DSL_BIND_TYPE                                    equ 4
VK_DSL_BIND_COUNT                                   equ 8
VK_DSL_BIND_STAGES                                  equ 12

; 18. VkDescriptorSetLayoutCreateInfo (32B)
VK_DSL_CI_SIZE                                      equ 32
VK_DSL_CI_STYPE                                     equ 0
VK_DSL_CI_BIND_COUNT                                equ 20
VK_DSL_CI_P_BINDINGS                                equ 24

; 19. VkDescriptorPoolSize (8B) & VkDescriptorPoolCreateInfo (40B)
VK_DP_SIZE_SIZE                                     equ 8
VK_DP_SIZE_TYPE                                     equ 0
VK_DP_SIZE_COUNT                                    equ 4
VK_DP_CI_SIZE                                       equ 40
VK_DP_CI_STYPE                                      equ 0
VK_DP_CI_MAX_SETS                                   equ 20
VK_DP_CI_POOL_SIZE_COUNT                            equ 24
VK_DP_CI_P_POOL_SIZES                               equ 32

; 20. VkDescriptorSetAllocateInfo (40B)
VK_DS_AI_SIZE                                       equ 40
VK_DS_AI_STYPE                                      equ 0
VK_DS_AI_POOL                                       equ 16
VK_DS_AI_SET_COUNT                                  equ 24
VK_DS_AI_P_LAYOUTS                                  equ 32

; 21. VkDescriptorBufferInfo (24B) & VkWriteDescriptorSet (64B)
VK_DESC_BUF_INFO_SIZE                               equ 24
VK_DESC_BUF_INFO_BUFFER                             equ 0
VK_DESC_BUF_INFO_OFFSET                             equ 8
VK_DESC_BUF_INFO_RANGE                              equ 16
VK_WRITE_DS_SIZE                                    equ 64
VK_WRITE_DS_STYPE                                   equ 0
VK_WRITE_DS_DST_SET                                 equ 16
VK_WRITE_DS_DST_BINDING                             equ 24
VK_WRITE_DS_DESC_COUNT                              equ 32
VK_WRITE_DS_DESC_TYPE                               equ 36
VK_WRITE_DS_P_BUF_INFO                              equ 48

; 22. VkPushConstantRange (12B) & VkPipelineLayoutCreateInfo (48B)
VK_PC_RANGE_SIZE                                    equ 12
VK_PC_RANGE_STAGES                                  equ 0
VK_PC_RANGE_OFFSET                                  equ 4
VK_PC_RANGE_RANGE_SIZE                              equ 8
VK_PL_CI_SIZE                                       equ 48
VK_PL_CI_STYPE                                      equ 0
VK_PL_CI_SET_LAYOUT_COUNT                           equ 20
VK_PL_CI_P_SET_LAYOUTS                              equ 24
VK_PL_CI_PC_RANGE_COUNT                             equ 32
VK_PL_CI_P_PC_RANGES                                equ 40

; 23. VkShaderModuleCreateInfo (40B), VkPipelineShaderStageCreateInfo (48B),
;     VkComputePipelineCreateInfo (96B)
VK_SM_CI_SIZE                                       equ 40
VK_SM_CI_STYPE                                      equ 0
VK_SM_CI_CODE_SIZE                                  equ 24
VK_SM_CI_P_CODE                                     equ 32
VK_PSTAGE_CI_SIZE                                   equ 48
VK_PSTAGE_CI_STYPE                                  equ 0
VK_PSTAGE_CI_STAGE                                  equ 20
VK_PSTAGE_CI_MODULE                                 equ 24
VK_PSTAGE_CI_P_NAME                                 equ 32
VK_CP_CI_SIZE                                       equ 96
VK_CP_CI_STYPE                                      equ 0
VK_CP_CI_STAGE                                      equ 24
VK_CP_CI_LAYOUT                                     equ 72

; 24. VkMemoryBarrier (24B) & VkBufferCopy (24B)
VK_MEM_BARRIER_SIZE                                 equ 24
VK_MEM_BARRIER_STYPE                                equ 0
VK_MEM_BARRIER_SRC_ACCESS                           equ 16
VK_MEM_BARRIER_DST_ACCESS                           equ 20
VK_BUF_COPY_SIZE                                    equ 24
VK_BUF_COPY_SRC_OFF                                 equ 0
VK_BUF_COPY_DST_OFF                                 equ 8
VK_BUF_COPY_COPY_SIZE                               equ 16

; ============================================================================
; Runtime Limits & Utility Macros
; ============================================================================
VK_STAGING_CHUNK_BYTES                              equ (64 * 1024 * 1024)
VK_MAX_PHYS_DEVS                                    equ 16
VK_MAX_QUEUE_FAMS                                   equ 32
VK_MAX_DESC_BINDINGS                                equ 8

; ZERO_MEM addr, byte_count — zeroes byte_count bytes at [addr] (clobbers rdi, rax, rcx)
%macro ZERO_MEM 2
    lea     rdi, [%1]
    xor     eax, eax
    mov     ecx, %2
    rep     stosb
%endmacro

; ALIGN64 reg — rounds unsigned 64-bit register up to next multiple of 64
%macro ALIGN64 1
    add     %1, 63
    and     %1, -64
%endmacro

; ============================================================================
; Shared Vulkan Runtime Context Struct: VkCtx (608 bytes)
; ============================================================================
VKCTX_INSTANCE                                      equ 0           ; VkInstance (u64)
VKCTX_PHYS_DEV                                      equ 8           ; VkPhysicalDevice (u64)
VKCTX_DEVICE                                        equ 16          ; VkDevice (u64)
VKCTX_QUEUE                                         equ 24          ; VkQueue (u64)
VKCTX_CMD_POOL                                      equ 32          ; VkCommandPool (u64)
VKCTX_FENCE                                         equ 40          ; VkFence (u64)
VKCTX_QF_IDX                                        equ 48          ; uint32 queueFamilyIndex
VKCTX_PRIO_LEVEL                                    equ 52          ; uint32 (1024=RT, 512=HIGH, 0=default)
VKCTX_MAX_SSBO_RANGE                                equ 56          ; uint64 maxStorageBufferRange
VKCTX_MEM_PROPS                                     equ 64          ; 520B VkPhysicalDeviceMemoryProperties (64..583)
VKCTX_SIZE                                          equ 608         ; padded to 64B multiple

%endif ; SHARED_VK_CONSTANTS_INC
