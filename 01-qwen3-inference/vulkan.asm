; ============================================================================
; vulkan.asm — Pure x86-64 NASM Vulkan 1.3 Compute Engine for Qwen3 Inference
; Zero C, zero libc — calls libvulkan.so.1 directly via PLT (wrt ..plt)
;
; Exports:
;   int64  vk_engine_init(void)
;   uint32 vk_transformer_forward(uint32 token_id, uint64 pos,
;                                 int compute_logits, int copy_logits_to_cpu)
;   void   vk_engine_free(void)
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "vulkan_constants.inc"

extern g_ctx

; --- Direct libvulkan.so.1 symbols (called via wrt ..plt) ---
extern vkCreateInstance
extern vkDestroyInstance
extern vkEnumeratePhysicalDevices
extern vkGetPhysicalDeviceQueueFamilyProperties
extern vkGetPhysicalDeviceProperties
extern vkGetPhysicalDeviceMemoryProperties
extern vkCreateDevice
extern vkDestroyDevice
extern vkDeviceWaitIdle
extern vkGetDeviceQueue
extern vkCreateBuffer
extern vkDestroyBuffer
extern vkGetBufferMemoryRequirements
extern vkAllocateMemory
extern vkFreeMemory
extern vkBindBufferMemory
extern vkMapMemory
extern vkUnmapMemory
extern vkCreateCommandPool
extern vkDestroyCommandPool
extern vkAllocateCommandBuffers
extern vkBeginCommandBuffer
extern vkEndCommandBuffer
extern vkResetCommandBuffer
extern vkCreateFence
extern vkDestroyFence
extern vkWaitForFences
extern vkResetFences
extern vkQueueSubmit
extern vkCreateDescriptorSetLayout
extern vkDestroyDescriptorSetLayout
extern vkCreateDescriptorPool
extern vkDestroyDescriptorPool
extern vkAllocateDescriptorSets
extern vkUpdateDescriptorSets
extern vkCreatePipelineLayout
extern vkDestroyPipelineLayout
extern vkCreateShaderModule
extern vkDestroyShaderModule
extern vkCreateComputePipelines
extern vkDestroyPipeline
extern vkCmdBindPipeline
extern vkCmdBindDescriptorSets
extern vkCmdPushConstants
extern vkCmdDispatch
extern vkCmdPipelineBarrier
extern vkCmdCopyBuffer

global vk_engine_init
global vk_transformer_forward
global vk_engine_free

; Align register up to 64 bytes (matches shared/transformer.asm)
%macro ALIGN64 1
    add     %1, 63
    and     %1, -64
%endmacro

; Zero N bytes at [base + off] (clobbers rax, rcx, rdi)
%macro ZERO_MEM 2
    lea     rdi, [%1]
    xor     eax, eax
    mov     ecx, %2
    rep     stosb
%endmacro

section .text

; ============================================================================
; Internal: int32 vk_find_mem_type(uint32 type_bits [edi], uint32 req_flags [esi])
; Scans g_vk.mem_props.memoryTypes for matching memory type index; -1 if none.
; ============================================================================
vk_find_mem_type:
    lea     r8, [rel g_vk + VK_ST_MEM_PROPS]
    mov     r9d, [r8 + VK_MEM_PROPS_TYPE_COUNT]
    lea     r10, [r8 + VK_MEM_PROPS_TYPES]
    xor     ecx, ecx
.lp:
    cmp     ecx, r9d
    jae     .not_found
    bt      edi, ecx
    jnc     .next
    mov     eax, [r10 + rcx*8 + VK_MEM_TYPE_FLAGS]
    and     eax, esi
    cmp     eax, esi
    je      .found
.next:
    inc     ecx
    jmp     .lp
.found:
    mov     eax, ecx
    ret
.not_found:
    mov     eax, -1
    ret

; ============================================================================
; Internal: int64 vk_create_buffer_and_mem(
;   uint64 size [rdi], uint32 usage [esi], uint32 mem_flags [edx],
;   uint64 *out_buf [rcx], uint64 *out_mem [r8])
; Creates VkBuffer, allocates VkDeviceMemory, binds them. Returns 0 or <0.
; ============================================================================
vk_create_buffer_and_mem:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 120                    ; 6 pushes(48) + 120 + ret(8) = 176 (16B aligned)

    mov     r12, rdi                    ; size
    mov     r13d, esi                   ; usage
    mov     r14d, edx                   ; mem_flags
    mov     r15, rcx                    ; out_buf
    mov     rbp, r8                     ; out_mem
    lea     rbx, [rel g_vk]

    mov     qword [r15], 0
    mov     qword [rbp], 0

    ; VkBufferCreateInfo at [rsp + 0..55]
    ZERO_MEM rsp, VK_BUF_CI_SIZE
    mov     dword [rsp + VK_BUF_CI_STYPE], VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO
    mov     [rsp + VK_BUF_CI_BUF_SIZE], r12
    mov     [rsp + VK_BUF_CI_USAGE], r13d
    mov     dword [rsp + VK_BUF_CI_SHARING_MODE], VK_SHARING_MODE_EXCLUSIVE

    mov     rdi, [rbx + VK_ST_DEVICE]
    mov     rsi, rsp
    xor     edx, edx
    mov     rcx, r15
    call    vkCreateBuffer wrt ..plt
    test    eax, eax
    jnz     .err_buf

    ; vkGetBufferMemoryRequirements -> [rsp + 56..79]
    mov     rdi, [rbx + VK_ST_DEVICE]
    mov     rsi, [r15]
    lea     rdx, [rsp + 56]
    call    vkGetBufferMemoryRequirements wrt ..plt

    ; Find matching memory type
    mov     edi, [rsp + 56 + VK_MEM_REQ_TYPE_BITS]
    mov     esi, r14d
    call    vk_find_mem_type
    test    eax, eax
    js      .err_mem_type

    ; VkMemoryAllocateInfo at [rsp + 80..111]
    mov     r12d, eax                   ; mem_type_idx
    ZERO_MEM rsp + 80, VK_MEM_ALLOC_SIZE
    mov     dword [rsp + 80 + VK_MEM_ALLOC_STYPE], VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO
    mov     rax, [rsp + 56 + VK_MEM_REQ_ALLOC_SIZE]
    mov     [rsp + 80 + VK_MEM_ALLOC_ALLOC_SIZE], rax
    mov     [rsp + 80 + VK_MEM_ALLOC_TYPE_IDX], r12d

    mov     rdi, [rbx + VK_ST_DEVICE]
    lea     rsi, [rsp + 80]
    xor     edx, edx
    mov     rcx, rbp
    call    vkAllocateMemory wrt ..plt
    test    eax, eax
    jnz     .err_alloc

    ; vkBindBufferMemory(device, buf, mem, 0)
    mov     rdi, [rbx + VK_ST_DEVICE]
    mov     rsi, [r15]
    mov     rdx, [rbp]
    xor     ecx, ecx
    call    vkBindBufferMemory wrt ..plt
    test    eax, eax
    jnz     .err_bind

    xor     eax, eax
    jmp     .ret

.err_bind:
    mov     rdi, [rbx + VK_ST_DEVICE]
    mov     rsi, [rbp]
    xor     edx, edx
    call    vkFreeMemory wrt ..plt
    mov     qword [rbp], 0
.err_alloc:
.err_mem_type:
    mov     rdi, [rbx + VK_ST_DEVICE]
    mov     rsi, [r15]
    xor     edx, edx
    call    vkDestroyBuffer wrt ..plt
    mov     qword [r15], 0
.err_buf:
    mov     rax, -1
.ret:
    add     rsp, 120
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Internal: int64 vk_submit_and_wait(void)
; Ends cmd_buf, submits to queue with fence, waits, resets fence & cmd_buf.
; Returns 0 on success, negative on error.
; ============================================================================
vk_submit_and_wait:
    push    rbx
    sub     rsp, 80                     ; 1 push(8) + 80 + ret(8) = 96 (16B aligned)
    lea     rbx, [rel g_vk]

    mov     rdi, [rbx + VK_ST_CMD_BUF]
    call    vkEndCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .err

    ; VkSubmitInfo at [rsp + 0..71]
    ZERO_MEM rsp, VK_SUBMIT_INFO_SIZE
    mov     dword [rsp + VK_SUBMIT_INFO_STYPE], VK_STRUCTURE_TYPE_SUBMIT_INFO
    mov     dword [rsp + VK_SUBMIT_INFO_CMD_COUNT], 1
    lea     rax, [rbx + VK_ST_CMD_BUF]
    mov     [rsp + VK_SUBMIT_INFO_P_CMDS], rax

    mov     rdi, [rbx + VK_ST_QUEUE]
    mov     esi, 1
    mov     rdx, rsp
    mov     rcx, [rbx + VK_ST_FENCE]
    call    vkQueueSubmit wrt ..plt
    test    eax, eax
    jnz     .err

    mov     rdi, [rbx + VK_ST_DEVICE]
    mov     esi, 1
    lea     rdx, [rbx + VK_ST_FENCE]
    mov     ecx, 1                      ; VK_TRUE
    mov     r8, VK_TIMEOUT_INF
    call    vkWaitForFences wrt ..plt
    test    eax, eax
    jnz     .err

    mov     rdi, [rbx + VK_ST_DEVICE]
    mov     esi, 1
    lea     rdx, [rbx + VK_ST_FENCE]
    call    vkResetFences wrt ..plt
    test    eax, eax
    jnz     .err

    mov     rdi, [rbx + VK_ST_CMD_BUF]
    xor     esi, esi
    call    vkResetCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .err

    xor     eax, eax
    jmp     .ret
.err:
    mov     rax, -1
.ret:
    add     rsp, 80
    pop     rbx
    ret

; ============================================================================
; Internal: void vk_emit_barrier(uint32 src_stage [edi], uint32 dst_stage [esi],
;                                uint32 src_access [edx], uint32 dst_access [ecx])
; Emits a single VkMemoryBarrier on g_vk.cmd_buf.
; ============================================================================
vk_emit_barrier:
    push    rbx
    sub     rsp, 64                     ; 1 push(8) + 64 + ret(8) = 80 (16B aligned)
    lea     rbx, [rel g_vk]

    ; VkMemoryBarrier at [rsp + 32..55]
    mov     dword [rsp + 32 + VK_MEM_BARRIER_STYPE], VK_STRUCTURE_TYPE_MEMORY_BARRIER
    mov     dword [rsp + 32 + 4], 0
    mov     qword [rsp + 32 + 8], 0
    mov     [rsp + 32 + VK_MEM_BARRIER_SRC_ACCESS], edx
    mov     [rsp + 32 + VK_MEM_BARRIER_DST_ACCESS], ecx

    ; Stack args 7..10 at [rsp + 0..24]
    mov     qword [rsp + 0], 0          ; bufferMemoryBarrierCount
    mov     qword [rsp + 8], 0          ; pBufferMemoryBarriers
    mov     qword [rsp + 16], 0         ; imageMemoryBarrierCount
    mov     qword [rsp + 24], 0         ; pImageMemoryBarriers

    mov     edx, esi                    ; dstStageMask
    mov     esi, edi                    ; srcStageMask
    mov     rdi, [rbx + VK_ST_CMD_BUF]
    xor     ecx, ecx                    ; dependencyFlags = 0
    mov     r8d, 1                      ; memoryBarrierCount = 1
    lea     r9, [rsp + 32]              ; pMemoryBarriers
    call    vkCmdPipelineBarrier wrt ..plt

    add     rsp, 64
    pop     rbx
    ret

; ============================================================================
; Internal: void vk_dispatch_pipe(uint32 pipe_idx [edi], const void *pc [rsi],
;                                 uint32 group_x [edx])
; Binds compute pipeline, pushes 64B constants, dispatches (group_x, 1, 1).
; ============================================================================
vk_dispatch_pipe:
    push    rbx
    push    r12
    push    r13                         ; 3 pushes(24) + ret(8) = 32 (16B aligned)

    lea     rbx, [rel g_vk]
    mov     r12, rsi                    ; pc_ptr
    mov     r13d, edx                   ; group_x

    ; vkCmdBindPipeline(cmd_buf, COMPUTE, pipelines[pipe_idx])
    mov     eax, edi
    mov     rdx, [rbx + VK_ST_PIPELINES + rax*8]
    mov     rdi, [rbx + VK_ST_CMD_BUF]
    mov     esi, VK_PIPELINE_BIND_POINT_COMPUTE
    call    vkCmdBindPipeline wrt ..plt

    ; vkCmdPushConstants(cmd_buf, pipe_layout, COMPUTE, 0, 64, pc_ptr)
    mov     rdi, [rbx + VK_ST_CMD_BUF]
    mov     rsi, [rbx + VK_ST_PIPE_LAYOUT]
    mov     edx, VK_SHADER_STAGE_COMPUTE_BIT
    xor     ecx, ecx                    ; offset = 0
    mov     r8d, VK_PUSH_CONST_SIZE     ; size = 64
    mov     r9, r12
    call    vkCmdPushConstants wrt ..plt

    ; vkCmdDispatch(cmd_buf, group_x, 1, 1)
    mov     rdi, [rbx + VK_ST_CMD_BUF]
    mov     esi, r13d
    mov     edx, 1
    mov     ecx, 1
    call    vkCmdDispatch wrt ..plt

    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; int64 vk_engine_init(void)
; Initializes Vulkan 1.3 compute engine, allocates & uploads weights/arena/
; inv_freq, creates descriptor set & 7 compute pipelines.
; Returns 0 on success, negative error code on failure.
; ============================================================================
vk_engine_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 1032                   ; 6 pushes(48) + 1032 + ret(8) = 1088 (16B aligned)
    cld

    ; Clear g_vk state
    ZERO_MEM rel g_vk, VK_ST_TOTAL_SIZE

    lea     rbx, [rel g_vk]
    lea     rbp, [rel g_ctx]

    ; --- 1. Validate model dimensions ---
    mov     rax, [rbp + CTX_DIM]
    test    rax, rax
    jz      .err_dim
    test    rax, 63
    jnz     .err_dim

    mov     rax, [rbp + CTX_Q_DIM]
    test    rax, rax
    jz      .err_dim
    test    rax, 63
    jnz     .err_dim

    mov     rax, [rbp + CTX_HIDDEN_DIM]
    test    rax, rax
    jz      .err_dim
    test    rax, 63
    jnz     .err_dim

    mov     rax, [rbp + CTX_HEAD_DIM]
    test    rax, rax
    jz      .err_dim
    cmp     rax, 128
    ja      .err_dim

    ; Precompute cached scalars: att_scale = 1.0f / sqrt(head_dim)
    cvtsi2ss xmm0, rax
    sqrtss  xmm0, xmm0
    movss   xmm1, [rel vk_f_one]
    divss   xmm1, xmm0
    movss   [rbx + VK_ST_ATT_SCALE], xmm1

    ; gqa_ratio = n_heads / n_kv_heads
    mov     rax, [rbp + CTX_N_HEADS]
    xor     edx, edx
    div     qword [rbp + CTX_N_KV_HEADS]
    mov     [rbx + VK_ST_GQA_RATIO], eax

    ; Row strides in 32-bit words: (K + (K >> scale_shift)) >> 2
    mov     ecx, [rbp + CTX_SCALE_SHIFT]
    mov     rax, [rbp + CTX_DIM]
    mov     rdx, rax
    shr     rdx, cl
    add     rax, rdx
    shr     rax, 2
    mov     [rbx + VK_ST_DIM_STRIDE_W], eax

    mov     rax, [rbp + CTX_Q_DIM]
    mov     rdx, rax
    shr     rdx, cl
    add     rax, rdx
    shr     rax, 2
    mov     [rbx + VK_ST_Q_STRIDE_W], eax

    mov     rax, [rbp + CTX_HIDDEN_DIM]
    mov     rdx, rax
    shr     rdx, cl
    add     rax, rdx
    shr     rax, 2
    mov     [rbx + VK_ST_HID_STRIDE_W], eax

    ; layer_kv_stride = kv_dim * max_seq (in floats, must fit uint32)
    mov     rax, [rbp + CTX_KV_DIM]
    imul    rax, [rbp + CTX_MAX_SEQ]
    mov     rdx, 0xFFFFFFFF
    cmp     rax, rdx
    ja      .err_bufs
    mov     [rbx + VK_ST_LAYER_KV_STRIDE], eax

    ; final_norm word offset relative to CTX_EMB_PTR
    mov     rax, [rbp + CTX_FINAL_NORM_PTR]
    sub     rax, [rbp + CTX_EMB_PTR]
    shr     rax, 2
    mov     [rbx + VK_ST_FINAL_NORM_W], eax

    ; --- 2. vkCreateInstance (Vulkan 1.3) ---
    ; VkApplicationInfo at [rsp + 0..47], VkInstanceCreateInfo at [rsp + 48..111]
    ZERO_MEM rsp, VK_APP_INFO_SIZE + VK_INST_CI_SIZE
    mov     dword [rsp + VK_APP_INFO_STYPE], VK_STRUCTURE_TYPE_APPLICATION_INFO
    mov     dword [rsp + VK_APP_INFO_API_VERSION], VK_API_VERSION_1_3

    mov     dword [rsp + 48 + VK_INST_CI_STYPE], VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO
    mov     [rsp + 48 + VK_INST_CI_P_APP_INFO], rsp

    lea     rdi, [rsp + 48]
    xor     esi, esi
    lea     rdx, [rbx + VK_ST_INSTANCE]
    call    vkCreateInstance wrt ..plt
    test    eax, eax
    jnz     .err_inst

    ; --- 3. vkEnumeratePhysicalDevices ---
    ; [rsp + 0] = count (uint32), [rsp + 16..143] = VkPhysicalDevice[16]
    mov     dword [rsp + 0], 0
    mov     rdi, [rbx + VK_ST_INSTANCE]
    mov     rsi, rsp
    xor     edx, edx
    call    vkEnumeratePhysicalDevices wrt ..plt
    test    eax, eax
    jnz     .err_phys
    mov     eax, [rsp + 0]
    test    eax, eax
    jz      .err_phys
    cmp     eax, VK_MAX_PHYS_DEVS
    jbe     .phys_cnt_ok
    mov     dword [rsp + 0], VK_MAX_PHYS_DEVS
.phys_cnt_ok:
    mov     rdi, [rbx + VK_ST_INSTANCE]
    mov     rsi, rsp
    lea     rdx, [rsp + 16]
    call    vkEnumeratePhysicalDevices wrt ..plt
    cmp     eax, 0
    jl      .err_phys                   ; allow VK_INCOMPLETE (5) if >16 GPUs

    mov     rax, [rsp + 16]             ; pick physical device 0
    mov     [rbx + VK_ST_PHYS_DEV], rax

    ; Query limits.maxStorageBufferRange into [rsp + 1024] (64-bit zero-extended)
    mov     rdi, rax
    mov     rsi, rsp                    ; 824B VkPhysicalDeviceProperties fits in [rsp+0..823]
    call    vkGetPhysicalDeviceProperties wrt ..plt
    mov     eax, [rsp + VK_PHYS_DEV_PROPS_MAX_SSBO_RANGE]
    mov     [rsp + 1024], rax

    ; --- 4. Find compute queue family ---
    ; [rsp + 768] = qf_count, [rsp + 0..767] = VkQueueFamilyProperties[32]
    mov     dword [rsp + 768], 0
    mov     rdi, [rbx + VK_ST_PHYS_DEV]
    lea     rsi, [rsp + 768]
    xor     edx, edx
    call    vkGetPhysicalDeviceQueueFamilyProperties wrt ..plt

    mov     eax, [rsp + 768]
    test    eax, eax
    jz      .err_qf
    cmp     eax, VK_MAX_QUEUE_FAMS
    jbe     .qf_cnt_ok
    mov     dword [rsp + 768], VK_MAX_QUEUE_FAMS
.qf_cnt_ok:
    mov     rdi, [rbx + VK_ST_PHYS_DEV]
    lea     rsi, [rsp + 768]
    mov     rdx, rsp
    call    vkGetPhysicalDeviceQueueFamilyProperties wrt ..plt

    mov     r8d, [rsp + 768]
    xor     ecx, ecx
    mov     rax, rsp
.qf_lp:
    cmp     ecx, r8d
    jae     .err_qf
    test    dword [rax + VK_QFP_QUEUE_FLAGS], VK_QUEUE_COMPUTE_BIT
    jz      .qf_next
    cmp     dword [rax + VK_QFP_QUEUE_COUNT], 0
    ja      .qf_found
.qf_next:
    add     rax, VK_QFP_SIZE
    inc     ecx
    jmp     .qf_lp
.qf_found:
    mov     [rbx + VK_ST_QF_IDX], ecx

    ; --- 5. Query physical device memory properties ---
    mov     rdi, [rbx + VK_ST_PHYS_DEV]
    lea     rsi, [rbx + VK_ST_MEM_PROPS]
    call    vkGetPhysicalDeviceMemoryProperties wrt ..plt

    ; --- 6. vkCreateDevice & vkGetDeviceQueue ---
    ; [rsp + 0..39] = VkDeviceQueueCreateInfo, [rsp + 48..119] = VkDeviceCreateInfo
    ZERO_MEM rsp, 128
    mov     dword [rsp + VK_DEV_QUEUE_CI_STYPE], VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO
    mov     eax, [rbx + VK_ST_QF_IDX]
    mov     [rsp + VK_DEV_QUEUE_CI_QF_IDX], eax
    mov     dword [rsp + VK_DEV_QUEUE_CI_COUNT], 1
    lea     rax, [rel vk_f_one]
    mov     [rsp + VK_DEV_QUEUE_CI_P_PRIORITIES], rax

    mov     dword [rsp + 48 + VK_DEV_CI_STYPE], VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO
    mov     dword [rsp + 48 + VK_DEV_CI_QCI_COUNT], 1
    mov     [rsp + 48 + VK_DEV_CI_P_QCI], rsp

    mov     rdi, [rbx + VK_ST_PHYS_DEV]
    lea     rsi, [rsp + 48]
    xor     edx, edx
    lea     rcx, [rbx + VK_ST_DEVICE]
    call    vkCreateDevice wrt ..plt
    test    eax, eax
    jnz     .err_dev

    mov     rdi, [rbx + VK_ST_DEVICE]
    mov     esi, [rbx + VK_ST_QF_IDX]
    xor     edx, edx
    lea     rcx, [rbx + VK_ST_QUEUE]
    call    vkGetDeviceQueue wrt ..plt

    ; --- 7. Create CommandPool, allocate CommandBuffer, create Fence ---
    ZERO_MEM rsp, 96
    mov     dword [rsp + VK_CMD_POOL_CI_STYPE], VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO
    mov     dword [rsp + VK_CMD_POOL_CI_FLAGS], VK_COMMAND_POOL_CREATE_RESET_CMD_BUF_BIT
    mov     eax, [rbx + VK_ST_QF_IDX]
    mov     [rsp + VK_CMD_POOL_CI_QF_IDX], eax

    mov     rdi, [rbx + VK_ST_DEVICE]
    mov     rsi, rsp
    xor     edx, edx
    lea     rcx, [rbx + VK_ST_CMD_POOL]
    call    vkCreateCommandPool wrt ..plt
    test    eax, eax
    jnz     .err_cmd

    ZERO_MEM rsp, VK_CMD_BUF_AI_SIZE
    mov     dword [rsp + VK_CMD_BUF_AI_STYPE], VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO
    mov     rax, [rbx + VK_ST_CMD_POOL]
    mov     [rsp + VK_CMD_BUF_AI_POOL], rax
    mov     dword [rsp + VK_CMD_BUF_AI_LEVEL], VK_COMMAND_BUFFER_LEVEL_PRIMARY
    mov     dword [rsp + VK_CMD_BUF_AI_COUNT], 1

    mov     rdi, [rbx + VK_ST_DEVICE]
    mov     rsi, rsp
    lea     rdx, [rbx + VK_ST_CMD_BUF]
    call    vkAllocateCommandBuffers wrt ..plt
    test    eax, eax
    jnz     .err_cmd

    ZERO_MEM rsp, VK_FENCE_CI_SIZE
    mov     dword [rsp + VK_FENCE_CI_STYPE], VK_STRUCTURE_TYPE_FENCE_CREATE_INFO
    mov     rdi, [rbx + VK_ST_DEVICE]
    mov     rsi, rsp
    xor     edx, edx
    lea     rcx, [rbx + VK_ST_FENCE]
    call    vkCreateFence wrt ..plt
    test    eax, eax
    jnz     .err_cmd

    ; --- 8. Compute GPU arena_buf layout (64B aligned, stored as float offsets) ---
    xor     r12, r12                    ; running byte offset

    ; x: dim * 4
    mov     rax, r12
    shr     rax, 2
    mov     [rbx + VK_ST_OFF_X], eax
    mov     rcx, [rbp + CTX_DIM]
    shl     rcx, 2
    add     r12, rcx
    ALIGN64 r12

    ; xb: dim * 4
    mov     rax, r12
    shr     rax, 2
    mov     [rbx + VK_ST_OFF_XB], eax
    add     r12, rcx
    ALIGN64 r12

    ; q, k, v: CONTIGUOUS for fused Q+K+V GEMV!
    mov     rax, r12
    shr     rax, 2
    mov     [rbx + VK_ST_OFF_Q], eax
    mov     rcx, [rbp + CTX_Q_DIM]
    shl     rcx, 2
    add     r12, rcx

    mov     rax, r12
    shr     rax, 2
    mov     [rbx + VK_ST_OFF_K], eax
    mov     rdx, [rbp + CTX_KV_DIM]
    shl     rdx, 2
    add     r12, rdx

    mov     rax, r12
    shr     rax, 2
    mov     [rbx + VK_ST_OFF_V], eax
    add     r12, rdx
    ALIGN64 r12

    ; att_out: q_dim * 4
    mov     rax, r12
    shr     rax, 2
    mov     [rbx + VK_ST_OFF_ATT_OUT], eax
    add     r12, rcx
    ALIGN64 r12

    ; gate, up: CONTIGUOUS for fused Gate+Up GEMV!
    mov     rax, r12
    shr     rax, 2
    mov     [rbx + VK_ST_OFF_GATE], eax
    mov     rcx, [rbp + CTX_HIDDEN_DIM]
    shl     rcx, 2
    add     r12, rcx

    mov     rax, r12
    shr     rax, 2
    mov     [rbx + VK_ST_OFF_UP], eax
    add     r12, rcx
    ALIGN64 r12

    ; logits: vocab_size * 4
    mov     rax, r12
    shr     rax, 2
    mov     [rbx + VK_ST_OFF_LOGITS], eax
    mov     rcx, [rbp + CTX_VOCAB_SIZE]
    shl     rcx, 2
    add     r12, rcx
    ALIGN64 r12

    ; inv_freq: (head_dim / 2) * 4
    mov     rax, r12
    shr     rax, 2
    mov     [rbx + VK_ST_OFF_INV_FREQ], eax
    mov     rcx, [rbp + CTX_HEAD_DIM]
    shl     rcx, 1                      ; (head_dim / 2) * 4
    add     r12, rcx
    ALIGN64 r12

    ; k_cache & v_cache: n_layers * kv_dim * max_seq * 4 each
    ; Compute 64-bit offsets and validate against 32-bit float index limit BEFORE truncating
    mov     r13, r12                    ; k_cache_byte_off (64-bit)
    mov     rcx, [rbp + CTX_KV_DIM]
    imul    rcx, [rbp + CTX_MAX_SEQ]    ; kv_dim * max_seq (floats/layer)
    mov     rdx, 0xFFFFFFFF
    cmp     rcx, rdx
    ja      .err_bufs
    imul    rcx, [rbp + CTX_N_LAYERS]   ; total KV floats per cache (k or v)
    mov     r14, rcx
    shl     r14, 2                      ; total KV bytes per cache
    add     r12, r14
    ALIGN64 r12
    mov     r15, r12                    ; v_cache_byte_off (64-bit)
    add     r12, r14
    ALIGN64 r12                         ; r12 = arena_size (64-bit)

    ; Validate v_cache end float offset: (v_cache_off_f32 + n_layers * kv_dim * max_seq) <= 0xFFFFFFFF
    mov     rax, r15
    shr     rax, 2
    add     rax, rcx
    cmp     rax, rdx
    ja      .err_bufs

    ; Validate arena_size > 0, (arena_size >> 2) <= 0xFFFFFFFF, arena_size <= maxStorageBufferRange
    test    r12, r12
    jz      .err_bufs
    mov     rax, r12
    shr     rax, 2
    cmp     rax, rdx
    ja      .err_bufs
    cmp     r12, [rsp + 1024]
    ja      .err_bufs

    ; Safe to store 32-bit k_cache / v_cache float offsets and 64-bit arena_size
    mov     rax, r13
    shr     rax, 2
    mov     [rbx + VK_ST_OFF_K_CACHE], eax
    mov     rax, r15
    shr     rax, 2
    mov     [rbx + VK_ST_OFF_V_CACHE], eax
    mov     [rbx + VK_ST_ARENA_SIZE], r12

    ; weights_size = CTX_MMAP_BASE + CTX_MMAP_SIZE - CTX_EMB_PTR
    mov     rax, [rbp + CTX_MMAP_BASE]
    add     rax, [rbp + CTX_MMAP_SIZE]
    cmp     rax, [rbp + CTX_EMB_PTR]
    jbe     .err_bufs                   ; weights_size <= 0
    sub     rax, [rbp + CTX_EMB_PTR]
    mov     rcx, rax
    shr     rcx, 2
    cmp     rcx, rdx                    ; (weights_size >> 2) <= 0xFFFFFFFF
    ja      .err_bufs
    cmp     rax, [rsp + 1024]           ; weights_size <= maxStorageBufferRange
    ja      .err_bufs
    mov     [rbx + VK_ST_WEIGHTS_SIZE], rax

    ; readback_size = max(64, vocab_size * 4)
    mov     rax, [rbp + CTX_VOCAB_SIZE]
    shl     rax, 2
    cmp     rax, 64
    jae     .rb_sz_ok
    mov     eax, 64
.rb_sz_ok:
    test    rax, rax
    jz      .err_bufs
    cmp     rax, [rsp + 1024]           ; readback_size <= maxStorageBufferRange
    ja      .err_bufs
    mov     [rbx + VK_ST_READBACK_SIZE], rax

    ; --- 9. Create permanent GPU buffers (weights, arena, readback) ---
    mov     rdi, [rbx + VK_ST_WEIGHTS_SIZE]
    mov     esi, VK_BUF_USAGE_WEIGHTS
    mov     edx, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
    lea     rcx, [rbx + VK_ST_WEIGHTS_BUF]
    lea     r8,  [rbx + VK_ST_WEIGHTS_MEM]
    call    vk_create_buffer_and_mem
    test    rax, rax
    jnz     .err_bufs

    mov     rdi, [rbx + VK_ST_ARENA_SIZE]
    mov     esi, VK_BUF_USAGE_ARENA
    mov     edx, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
    lea     rcx, [rbx + VK_ST_ARENA_BUF]
    lea     r8,  [rbx + VK_ST_ARENA_MEM]
    call    vk_create_buffer_and_mem
    test    rax, rax
    jnz     .err_bufs

    mov     rdi, [rbx + VK_ST_READBACK_SIZE]
    mov     esi, VK_BUF_USAGE_READBACK
    mov     edx, VK_MEMORY_HOST_VIS_COH
    lea     rcx, [rbx + VK_ST_READBACK_BUF]
    lea     r8,  [rbx + VK_ST_READBACK_MEM]
    call    vk_create_buffer_and_mem
    test    rax, rax
    jnz     .err_bufs

    ; Persistently map readback_buf
    mov     rdi, [rbx + VK_ST_DEVICE]
    mov     rsi, [rbx + VK_ST_READBACK_MEM]
    xor     edx, edx                    ; offset = 0
    mov     rcx, VK_WHOLE_SIZE
    xor     r8d, r8d                    ; flags = 0
    lea     r9,  [rbx + VK_ST_READBACK_MAP]
    call    vkMapMemory wrt ..plt
    test    eax, eax
    jnz     .err_bufs

    ; --- 10. Upload weights (64 MiB chunks) & inv_freq via temporary staging buffer ---
    ; Stack locals for staging:
    ;   [rsp + 0]   = staging_buf
    ;   [rsp + 8]   = staging_mem
    ;   [rsp + 16]  = staging_map
    ;   [rsp + 24]  = staging_size
    ;   [rsp + 32..63] = VkCommandBufferBeginInfo (32B)
    ;   [rsp + 64..87] = VkBufferCopy (24B)
    mov     qword [rsp + 0], 0
    mov     qword [rsp + 8], 0
    mov     qword [rsp + 16], 0

    mov     rax, [rbx + VK_ST_WEIGHTS_SIZE]
    mov     rcx, VK_STAGING_CHUNK_BYTES
    cmp     rax, rcx
    jbe     .stg_le_64m
    mov     rax, rcx
.stg_le_64m:
    cmp     rax, 4096
    jae     .stg_sz_ok
    mov     eax, 4096
.stg_sz_ok:
    mov     [rsp + 24], rax             ; staging_size

    mov     rdi, rax
    mov     esi, VK_BUF_USAGE_STAGING
    mov     edx, VK_MEMORY_HOST_VIS_COH
    lea     rcx, [rsp + 0]
    lea     r8,  [rsp + 8]
    call    vk_create_buffer_and_mem
    test    rax, rax
    jnz     .err_bufs

    mov     rdi, [rbx + VK_ST_DEVICE]
    mov     rsi, [rsp + 8]
    xor     edx, edx
    mov     rcx, VK_WHOLE_SIZE
    xor     r8d, r8d
    lea     r9,  [rsp + 16]
    call    vkMapMemory wrt ..plt
    test    eax, eax
    jnz     .err_staging

    ; Prepare reusable VkCommandBufferBeginInfo at [rsp + 32]
    ZERO_MEM rsp + 32, VK_CMD_BUF_BI_SIZE
    mov     dword [rsp + 32 + VK_CMD_BUF_BI_STYPE], VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
    mov     dword [rsp + 32 + VK_CMD_BUF_BI_FLAGS], VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT

    ; Chunked upload of weights_buf from CTX_EMB_PTR
    xor     r12, r12                    ; offset = 0
    mov     r13, [rbx + VK_ST_WEIGHTS_SIZE]
.upload_lp:
    cmp     r12, r13
    jae     .upload_inv_freq

    mov     r14, r13
    sub     r14, r12                    ; remaining
    cmp     r14, [rsp + 24]
    jbe     .chunk_ok
    mov     r14, [rsp + 24]
.chunk_ok:
    ; Copy r14 bytes: CTX_EMB_PTR + r12 -> staging_map
    mov     rdi, [rsp + 16]
    mov     rsi, [rbp + CTX_EMB_PTR]
    add     rsi, r12
    mov     rcx, r14
    rep     movsb

    ; Record copy command & submit
    mov     rdi, [rbx + VK_ST_CMD_BUF]
    lea     rsi, [rsp + 32]
    call    vkBeginCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .err_staging

    mov     qword [rsp + 64 + VK_BUF_COPY_SRC_OFF], 0
    mov     [rsp + 64 + VK_BUF_COPY_DST_OFF], r12
    mov     [rsp + 64 + VK_BUF_COPY_COPY_SIZE], r14

    mov     rdi, [rbx + VK_ST_CMD_BUF]
    mov     rsi, [rsp + 0]              ; staging_buf
    mov     rdx, [rbx + VK_ST_WEIGHTS_BUF]
    mov     ecx, 1
    lea     r8,  [rsp + 64]
    call    vkCmdCopyBuffer wrt ..plt

    call    vk_submit_and_wait
    test    rax, rax
    jnz     .err_staging

    add     r12, r14
    jmp     .upload_lp

.upload_inv_freq:
    ; Convert half_dim FP64 values in CTX_BUF_INV_FREQ -> FP32 in staging_map
    mov     rsi, [rbp + CTX_BUF_INV_FREQ]
    mov     rdi, [rsp + 16]
    mov     rcx, [rbp + CTX_HEAD_DIM]
    shr     rcx, 1                      ; half_dim
    mov     r14, rcx
    shl     r14, 2                      ; half_dim * 4 bytes
    xor     eax, eax
.conv_inv_lp:
    cmp     rax, rcx
    jae     .conv_inv_done
    movsd   xmm0, [rsi + rax*8]
    cvtsd2ss xmm0, xmm0
    movss   [rdi + rax*4], xmm0
    inc     rax
    jmp     .conv_inv_lp
.conv_inv_done:
    mov     rdi, [rbx + VK_ST_CMD_BUF]
    lea     rsi, [rsp + 32]
    call    vkBeginCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .err_staging

    mov     qword [rsp + 64 + VK_BUF_COPY_SRC_OFF], 0
    mov     eax, [rbx + VK_ST_OFF_INV_FREQ]
    shl     rax, 2                      ; byte offset in arena_buf
    mov     [rsp + 64 + VK_BUF_COPY_DST_OFF], rax
    mov     [rsp + 64 + VK_BUF_COPY_COPY_SIZE], r14

    mov     rdi, [rbx + VK_ST_CMD_BUF]
    mov     rsi, [rsp + 0]              ; staging_buf
    mov     rdx, [rbx + VK_ST_ARENA_BUF]
    mov     ecx, 1
    lea     r8,  [rsp + 64]
    call    vkCmdCopyBuffer wrt ..plt

    call    vk_submit_and_wait
    test    rax, rax
    jnz     .err_staging

    ; Destroy temporary staging buffer & free its memory
    mov     rdi, [rbx + VK_ST_DEVICE]
    mov     rsi, [rsp + 8]
    call    vkUnmapMemory wrt ..plt

    mov     rdi, [rbx + VK_ST_DEVICE]
    mov     rsi, [rsp + 0]
    xor     edx, edx
    call    vkDestroyBuffer wrt ..plt

    mov     rdi, [rbx + VK_ST_DEVICE]
    mov     rsi, [rsp + 8]
    xor     edx, edx
    call    vkFreeMemory wrt ..plt

    ; --- 11. Descriptor Set Layout (3 STORAGE_BUFFER bindings: 0, 1, 2) ---
    ; [rsp + 0..71] = 3 * VkDescriptorSetLayoutBinding (24B each)
    ; [rsp + 72..103] = VkDescriptorSetLayoutCreateInfo (32B)
    ZERO_MEM rsp, 112
    xor     ecx, ecx
    mov     rax, rsp
.dsl_b_lp:
    mov     [rax + VK_DSL_BIND_BINDING], ecx
    mov     dword [rax + VK_DSL_BIND_TYPE], VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
    mov     dword [rax + VK_DSL_BIND_COUNT], 1
    mov     dword [rax + VK_DSL_BIND_STAGES], VK_SHADER_STAGE_COMPUTE_BIT
    add     rax, VK_DSL_BIND_SIZE
    inc     ecx
    cmp     ecx, 3
    jb      .dsl_b_lp

    mov     dword [rsp + 72 + VK_DSL_CI_STYPE], VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO
    mov     dword [rsp + 72 + VK_DSL_CI_BIND_COUNT], 3
    mov     [rsp + 72 + VK_DSL_CI_P_BINDINGS], rsp

    mov     rdi, [rbx + VK_ST_DEVICE]
    lea     rsi, [rsp + 72]
    xor     edx, edx
    lea     rcx, [rbx + VK_ST_DESC_LAYOUT]
    call    vkCreateDescriptorSetLayout wrt ..plt
    test    eax, eax
    jnz     .err_desc

    ; --- 12. Descriptor Pool & Descriptor Set ---
    ; [rsp + 0..7] = VkDescriptorPoolSize, [rsp + 16..55] = VkDescriptorPoolCreateInfo
    ZERO_MEM rsp, 64
    mov     dword [rsp + VK_DP_SIZE_TYPE], VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
    mov     dword [rsp + VK_DP_SIZE_COUNT], 3

    mov     dword [rsp + 16 + VK_DP_CI_STYPE], VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO
    mov     dword [rsp + 16 + VK_DP_CI_MAX_SETS], 1
    mov     dword [rsp + 16 + VK_DP_CI_POOL_SIZE_COUNT], 1
    mov     [rsp + 16 + VK_DP_CI_P_POOL_SIZES], rsp

    mov     rdi, [rbx + VK_ST_DEVICE]
    lea     rsi, [rsp + 16]
    xor     edx, edx
    lea     rcx, [rbx + VK_ST_DESC_POOL]
    call    vkCreateDescriptorPool wrt ..plt
    test    eax, eax
    jnz     .err_desc

    ZERO_MEM rsp, VK_DS_AI_SIZE
    mov     dword [rsp + VK_DS_AI_STYPE], VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO
    mov     rax, [rbx + VK_ST_DESC_POOL]
    mov     [rsp + VK_DS_AI_POOL], rax
    mov     dword [rsp + VK_DS_AI_SET_COUNT], 1
    lea     rax, [rbx + VK_ST_DESC_LAYOUT]
    mov     [rsp + VK_DS_AI_P_LAYOUTS], rax

    mov     rdi, [rbx + VK_ST_DEVICE]
    mov     rsi, rsp
    lea     rdx, [rbx + VK_ST_DESC_SET]
    call    vkAllocateDescriptorSets wrt ..plt
    test    eax, eax
    jnz     .err_desc

    ; Update 3 descriptor bindings: 0=weights, 1=arena, 2=readback
    ; [rsp + 0..71]   = 3 * VkDescriptorBufferInfo (24B each)
    ; [rsp + 72..263] = 3 * VkWriteDescriptorSet (64B each)
    ZERO_MEM rsp, 264

    mov     rax, [rbx + VK_ST_WEIGHTS_BUF]
    mov     [rsp + 0  + VK_DESC_BUF_INFO_BUFFER], rax
    mov     qword [rsp + 0  + VK_DESC_BUF_INFO_RANGE], VK_WHOLE_SIZE

    mov     rax, [rbx + VK_ST_ARENA_BUF]
    mov     [rsp + 24 + VK_DESC_BUF_INFO_BUFFER], rax
    mov     qword [rsp + 24 + VK_DESC_BUF_INFO_RANGE], VK_WHOLE_SIZE

    mov     rax, [rbx + VK_ST_READBACK_BUF]
    mov     [rsp + 48 + VK_DESC_BUF_INFO_BUFFER], rax
    mov     qword [rsp + 48 + VK_DESC_BUF_INFO_RANGE], VK_WHOLE_SIZE

    xor     ecx, ecx
    lea     rax, [rsp + 72]             ; VkWriteDescriptorSet*
    mov     rdx, rsp                    ; VkDescriptorBufferInfo*
    mov     r8, [rbx + VK_ST_DESC_SET]
.wds_lp:
    mov     dword [rax + VK_WRITE_DS_STYPE], VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET
    mov     [rax + VK_WRITE_DS_DST_SET], r8
    mov     [rax + VK_WRITE_DS_DST_BINDING], ecx
    mov     dword [rax + VK_WRITE_DS_DESC_COUNT], 1
    mov     dword [rax + VK_WRITE_DS_DESC_TYPE], VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
    mov     [rax + VK_WRITE_DS_P_BUF_INFO], rdx
    add     rax, VK_WRITE_DS_SIZE
    add     rdx, VK_DESC_BUF_INFO_SIZE
    inc     ecx
    cmp     ecx, 3
    jb      .wds_lp

    mov     rdi, [rbx + VK_ST_DEVICE]
    mov     esi, 3
    lea     rdx, [rsp + 72]
    xor     ecx, ecx
    xor     r8d, r8d
    call    vkUpdateDescriptorSets wrt ..plt

    ; --- 13. Pipeline Layout (1 descriptor set + 64B push constants) ---
    ; [rsp + 0..11] = VkPushConstantRange, [rsp + 16..63] = VkPipelineLayoutCreateInfo
    ZERO_MEM rsp, 64
    mov     dword [rsp + VK_PC_RANGE_STAGES], VK_SHADER_STAGE_COMPUTE_BIT
    mov     dword [rsp + VK_PC_RANGE_OFFSET], 0
    mov     dword [rsp + VK_PC_RANGE_RANGE_SIZE], VK_PUSH_CONST_SIZE

    mov     dword [rsp + 16 + VK_PL_CI_STYPE], VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO
    mov     dword [rsp + 16 + VK_PL_CI_SET_LAYOUT_COUNT], 1
    lea     rax, [rbx + VK_ST_DESC_LAYOUT]
    mov     [rsp + 16 + VK_PL_CI_P_SET_LAYOUTS], rax
    mov     dword [rsp + 16 + VK_PL_CI_PC_RANGE_COUNT], 1
    mov     [rsp + 16 + VK_PL_CI_P_PC_RANGES], rsp

    mov     rdi, [rbx + VK_ST_DEVICE]
    lea     rsi, [rsp + 16]
    xor     edx, edx
    lea     rcx, [rbx + VK_ST_PIPE_LAYOUT]
    call    vkCreatePipelineLayout wrt ..plt
    test    eax, eax
    jnz     .err_pipe

    ; --- 14. Create all 7 Compute Pipelines from embedded SPIR-V ---
    ; [rsp + 0..39]   = VkShaderModuleCreateInfo
    ; [rsp + 48..143] = VkComputePipelineCreateInfo (96B)
    ; [rsp + 144]     = VkShaderModule temp handle
    xor     r12d, r12d                  ; pipeline index 0..6
    lea     r13, [rel spv_table]
.pipe_lp:
    cmp     r12d, VK_NUM_PIPELINES
    jae     .init_ok

    ZERO_MEM rsp, 152
    mov     dword [rsp + VK_SM_CI_STYPE], VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO
    mov     rax, r12
    shl     rax, 4
    mov     rcx, [r13 + rax + 0]        ; relative offset from spv_table
    add     rcx, r13                    ; pCode (position-independent)
    mov     rdx, [r13 + rax + 8]        ; codeSize
    mov     [rsp + VK_SM_CI_CODE_SIZE], rdx
    mov     [rsp + VK_SM_CI_P_CODE], rcx

    mov     rdi, [rbx + VK_ST_DEVICE]
    mov     rsi, rsp
    xor     edx, edx
    lea     rcx, [rsp + 144]
    call    vkCreateShaderModule wrt ..plt
    test    eax, eax
    jnz     .err_pipe

    ; Fill VkComputePipelineCreateInfo at [rsp + 48]
    mov     dword [rsp + 48 + VK_CP_CI_STYPE], VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO
    mov     dword [rsp + 48 + VK_CP_CI_STAGE + VK_PSTAGE_CI_STYPE], VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO
    mov     dword [rsp + 48 + VK_CP_CI_STAGE + VK_PSTAGE_CI_STAGE], VK_SHADER_STAGE_COMPUTE_BIT
    mov     rax, [rsp + 144]
    mov     [rsp + 48 + VK_CP_CI_STAGE + VK_PSTAGE_CI_MODULE], rax
    lea     rax, [rel vk_entry_main]
    mov     [rsp + 48 + VK_CP_CI_STAGE + VK_PSTAGE_CI_P_NAME], rax
    mov     rax, [rbx + VK_ST_PIPE_LAYOUT]
    mov     [rsp + 48 + VK_CP_CI_LAYOUT], rax

    mov     rdi, [rbx + VK_ST_DEVICE]
    xor     esi, esi                    ; pipelineCache = NULL
    mov     edx, 1
    lea     rcx, [rsp + 48]
    xor     r8d, r8d                    ; pAllocator = NULL
    lea     r9,  [rbx + VK_ST_PIPELINES + r12*8]
    call    vkCreateComputePipelines wrt ..plt
    mov     r14d, eax                   ; save result

    ; Destroy temporary shader module immediately
    mov     rdi, [rbx + VK_ST_DEVICE]
    mov     rsi, [rsp + 144]
    xor     edx, edx
    call    vkDestroyShaderModule wrt ..plt

    test    r14d, r14d
    jnz     .err_pipe

    inc     r12d
    jmp     .pipe_lp

.init_ok:
    xor     eax, eax
    jmp     .ret

.err_staging:
    cmp     qword [rsp + 16], 0
    je      .stg_no_unmap
    mov     rdi, [rbx + VK_ST_DEVICE]
    mov     rsi, [rsp + 8]
    call    vkUnmapMemory wrt ..plt
.stg_no_unmap:
    cmp     qword [rsp + 0], 0
    je      .stg_no_buf
    mov     rdi, [rbx + VK_ST_DEVICE]
    mov     rsi, [rsp + 0]
    xor     edx, edx
    call    vkDestroyBuffer wrt ..plt
.stg_no_buf:
    cmp     qword [rsp + 8], 0
    je      .err_bufs
    mov     rdi, [rbx + VK_ST_DEVICE]
    mov     rsi, [rsp + 8]
    xor     edx, edx
    call    vkFreeMemory wrt ..plt
    jmp     .err_bufs

.err_dim:
    mov     r15, -1
    jmp     .ret_err
.err_inst:
    mov     r15, -2
    jmp     .fail_cleanup
.err_phys:
    mov     r15, -3
    jmp     .fail_cleanup
.err_qf:
    mov     r15, -4
    jmp     .fail_cleanup
.err_dev:
    mov     r15, -5
    jmp     .fail_cleanup
.err_cmd:
    mov     r15, -6
    jmp     .fail_cleanup
.err_bufs:
    mov     r15, -7
    jmp     .fail_cleanup
.err_desc:
    mov     r15, -8
    jmp     .fail_cleanup
.err_pipe:
    mov     r15, -9
.fail_cleanup:
    call    vk_engine_free
.ret_err:
    mov     rax, r15
.ret:
    add     rsp, 1032
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; uint32 vk_transformer_forward(uint32 token_id [edi], uint64 pos [rsi],
;                               int compute_logits [edx], int copy_logits_to_cpu [ecx])
; Records the entire Qwen3 forward pass into 1 command buffer, submits & waits.
; Returns argmax token_id if compute_logits && !copy_logits_to_cpu, else 0.
; ============================================================================
vk_transformer_forward:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 248                    ; 6 pushes(48) + 248 + ret(8) = 304 (16B aligned)
    cld

    ; Stack frame layout:
    ;   [rsp + 0..15]   = stack args for vkCmdBindDescriptorSets (0, NULL)
    ;   [rsp + 16..79]  = 64B push-constant buffer
    ;   [rsp + 80..111] = VkCommandBufferBeginInfo (32B) / VkBufferCopy (24B)
    ;   [rsp + 112]     = token_id (uint64)
    ;   [rsp + 120]     = pos (uint64)
    ;   [rsp + 128]     = compute_logits (uint64)
    ;   [rsp + 136]     = copy_logits_to_cpu (uint64)
    ;   [rsp + 144]     = layer_idx l (uint64)
    ;   [rsp + 152]     = w_in_norm (u32),  [rsp + 156] = w_q_norm (u32)
    ;   [rsp + 160]     = w_k_norm (u32),   [rsp + 164] = w_post_norm (u32)
    ;   [rsp + 168]     = w_q_proj (u32),   [rsp + 172] = w_o_proj (u32)
    ;   [rsp + 176]     = w_gate_proj (u32),[rsp + 180] = w_down_proj (u32)
    ;   [rsp + 184]     = k_cache_layer_off (u32)
    ;   [rsp + 188]     = v_cache_layer_off (u32)
    ;   [rsp + 192]     = dim_stride_bytes (u64)
    ;   [rsp + 200]     = q_stride_bytes (u64)

    mov     eax, edi
    mov     [rsp + 112], rax            ; token_id
    mov     [rsp + 120], rsi            ; pos
    mov     eax, edx
    mov     [rsp + 128], rax            ; compute_logits
    mov     eax, ecx
    mov     [rsp + 136], rax            ; copy_logits_to_cpu

    lea     rbx, [rel g_vk]
    lea     rbp, [rel g_ctx]

    ; Precompute byte row strides matching transformer.asm
    mov     ecx, [rbp + CTX_SCALE_SHIFT]
    mov     rax, [rbp + CTX_DIM]
    mov     rdx, rax
    shr     rdx, cl
    add     rax, rdx
    mov     [rsp + 192], rax            ; dim_stride_bytes

    mov     rax, [rbp + CTX_Q_DIM]
    mov     rdx, rax
    shr     rdx, cl
    add     rax, rdx
    mov     [rsp + 200], rax            ; q_stride_bytes

    ; --- 1. vkBeginCommandBuffer (ONE_TIME_SUBMIT) ---
    ZERO_MEM rsp + 80, VK_CMD_BUF_BI_SIZE
    mov     dword [rsp + 80 + VK_CMD_BUF_BI_STYPE], VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
    mov     dword [rsp + 80 + VK_CMD_BUF_BI_FLAGS], VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT

    mov     rdi, [rbx + VK_ST_CMD_BUF]
    lea     rsi, [rsp + 80]
    call    vkBeginCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .err_fwd

    ; --- 2. vkCmdBindDescriptorSets ONCE for the entire forward pass ---
    mov     qword [rsp + 0], 0          ; dynamicOffsetCount = 0
    mov     qword [rsp + 8], 0          ; pDynamicOffsets = NULL
    mov     rdi, [rbx + VK_ST_CMD_BUF]
    mov     esi, VK_PIPELINE_BIND_POINT_COMPUTE
    mov     rdx, [rbx + VK_ST_PIPE_LAYOUT]
    xor     ecx, ecx                    ; firstSet = 0
    mov     r8d, 1                      ; descriptorSetCount = 1
    lea     r9,  [rbx + VK_ST_DESC_SET]
    call    vkCmdBindDescriptorSets wrt ..plt

    ; --- 3. dequant_embed(token_id -> x) ---
    ZERO_MEM rsp + 16, VK_PUSH_CONST_SIZE
    mov     dword [rsp + 16 + PC_DEQ_W_WORD_OFF], 0
    mov     eax, [rbx + VK_ST_OFF_X]
    mov     [rsp + 16 + PC_DEQ_DST_OFF], eax
    mov     eax, [rsp + 112]            ; token_id
    mov     [rsp + 16 + PC_DEQ_TOKEN_ID], eax
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_DEQ_DIM], eax
    mov     ecx, [rbx + VK_ST_DIM_STRIDE_W]
    mov     [rsp + 16 + PC_DEQ_ROW_STRIDE_W], ecx
    mov     ecx, [rbp + CTX_FP16_SCALES]
    mov     [rsp + 16 + PC_DEQ_FP16_SCALES], ecx

    mov     edx, eax
    add     edx, 63
    shr     edx, 6                      ; (dim + 63) / 64
    mov     edi, VK_PIPE_DEQUANT
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_RW_BITS
    call    vk_emit_barrier

    ; --- 4. Transformer Layer Loop (l = 0 .. n_layers - 1) ---
    mov     qword [rsp + 144], 0
.layer_lp:
    mov     r12, [rsp + 144]            ; l
    cmp     r12, [rbp + CTX_N_LAYERS]
    jae     .layers_done

    ; Compute all 11 tensor word offsets relative to CTX_EMB_PTR (100% matching transformer.asm)
    mov     r15, [rbp + CTX_EMB_PTR]
    mov     rax, r12
    imul    rax, [rbp + CTX_LAYER_STRIDE]
    add     rax, [rbp + CTX_LAYERS_PTR]

    ; 1) in_norm
    mov     rdx, rax
    sub     rdx, r15
    shr     rdx, 2
    mov     [rsp + 152], edx
    mov     rcx, [rbp + CTX_DIM]
    shl     rcx, 2
    add     rax, rcx

    ; 2) q_norm
    mov     rdx, rax
    sub     rdx, r15
    shr     rdx, 2
    mov     [rsp + 156], edx
    mov     rcx, [rbp + CTX_HEAD_DIM]
    shl     rcx, 2
    add     rax, rcx

    ; 3) k_norm
    mov     rdx, rax
    sub     rdx, r15
    shr     rdx, 2
    mov     [rsp + 160], edx
    add     rax, rcx

    ; 4) post_norm
    mov     rdx, rax
    sub     rdx, r15
    shr     rdx, 2
    mov     [rsp + 164], edx
    mov     rcx, [rbp + CTX_DIM]
    shl     rcx, 2
    add     rax, rcx

    ; 5) q_proj [q_dim, dim]
    mov     r13, [rsp + 192]            ; dim_stride_bytes
    ALIGN64 rax
    mov     rdx, rax
    sub     rdx, r15
    shr     rdx, 2
    mov     [rsp + 168], edx            ; w_q_proj (contiguous with k_proj, v_proj)
    mov     rcx, [rbp + CTX_Q_DIM]
    imul    rcx, r13
    add     rax, rcx

    ; 6) k_proj [kv_dim, dim]
    ALIGN64 rax
    mov     rcx, [rbp + CTX_KV_DIM]
    imul    rcx, r13
    add     rax, rcx

    ; 7) v_proj [kv_dim, dim]
    ALIGN64 rax
    add     rax, rcx

    ; 8) o_proj [dim, q_dim]
    ALIGN64 rax
    mov     rdx, rax
    sub     rdx, r15
    shr     rdx, 2
    mov     [rsp + 172], edx            ; w_o_proj
    mov     rcx, [rsp + 200]            ; q_stride_bytes
    imul    rcx, [rbp + CTX_DIM]
    add     rax, rcx

    ; 9) gate_proj [hidden_dim, dim]
    ALIGN64 rax
    mov     rdx, rax
    sub     rdx, r15
    shr     rdx, 2
    mov     [rsp + 176], edx            ; w_gate_proj (contiguous with up_proj)
    mov     rcx, [rbp + CTX_HIDDEN_DIM]
    imul    rcx, r13
    add     rax, rcx

    ; 10) up_proj [hidden_dim, dim]
    ALIGN64 rax
    add     rax, rcx

    ; 11) down_proj [dim, hidden_dim]
    ALIGN64 rax
    mov     rdx, rax
    sub     rdx, r15
    shr     rdx, 2
    mov     [rsp + 180], edx            ; w_down_proj

    ; Per-layer KV cache float offsets
    mov     eax, [rbx + VK_ST_LAYER_KV_STRIDE]
    imul    eax, r12d
    mov     ecx, [rbx + VK_ST_OFF_K_CACHE]
    add     ecx, eax
    mov     [rsp + 184], ecx            ; k_cache_layer_off
    mov     ecx, [rbx + VK_ST_OFF_V_CACHE]
    add     ecx, eax
    mov     [rsp + 188], ecx            ; v_cache_layer_off

    ; --- Dispatch 4.1: rmsnorm(in_norm: x -> xb) ---
    ZERO_MEM rsp + 16, VK_PUSH_CONST_SIZE
    mov     eax, [rbx + VK_ST_OFF_X]
    mov     [rsp + 16 + PC_RMS_SRC_OFF], eax
    mov     eax, [rbx + VK_ST_OFF_XB]
    mov     [rsp + 16 + PC_RMS_DST_OFF], eax
    mov     eax, [rsp + 152]            ; w_in_norm
    mov     [rsp + 16 + PC_RMS_W_WORD_OFF], eax
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_RMS_DIM], eax
    mov     eax, [rbp + CTX_RMS_EPS]
    mov     [rsp + 16 + PC_RMS_EPS], eax

    mov     edi, VK_PIPE_RMSNORM
    lea     rsi, [rsp + 16]
    mov     edx, 1
    call    vk_dispatch_pipe

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_RW_BITS
    call    vk_emit_barrier

    ; --- Dispatch 4.2: q8_gemv(Q+K+V fused: xb -> q|k|v) ---
    ZERO_MEM rsp + 16, VK_PUSH_CONST_SIZE
    mov     eax, [rsp + 168]            ; w_q_proj
    mov     [rsp + 16 + PC_GEMV_W_WORD_OFF], eax
    mov     eax, [rbx + VK_ST_OFF_XB]
    mov     [rsp + 16 + PC_GEMV_X_OFF], eax
    mov     eax, [rbx + VK_ST_OFF_Q]
    mov     [rsp + 16 + PC_GEMV_Y_OFF], eax
    mov     edx, [rbp + CTX_Q_DIM]
    mov     eax, [rbp + CTX_KV_DIM]
    lea     edx, [rdx + rax*2]          ; M = q_dim + 2 * kv_dim
    mov     [rsp + 16 + PC_GEMV_M], edx
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_GEMV_K], eax
    mov     eax, [rbx + VK_ST_DIM_STRIDE_W]
    mov     [rsp + 16 + PC_GEMV_ROW_STRIDE_W], eax
    mov     eax, [rbp + CTX_FP16_SCALES]
    mov     [rsp + 16 + PC_GEMV_FP16_SCALES], eax
    mov     dword [rsp + 16 + PC_GEMV_ADD_RESIDUAL], 0

    add     edx, 3
    shr     edx, 2                      ; (M + 3) / 4
    mov     edi, VK_PIPE_Q8_GEMV
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_RW_BITS
    call    vk_emit_barrier

    ; --- Dispatch 4.3: qk_norm_rope_kv ---
    ZERO_MEM rsp + 16, VK_PUSH_CONST_SIZE
    mov     eax, [rbx + VK_ST_OFF_Q]
    mov     [rsp + 16 + PC_QK_Q_OFF], eax
    mov     eax, [rbx + VK_ST_OFF_K]
    mov     [rsp + 16 + PC_QK_K_OFF], eax
    mov     eax, [rbx + VK_ST_OFF_V]
    mov     [rsp + 16 + PC_QK_V_OFF], eax
    mov     eax, [rbx + VK_ST_OFF_INV_FREQ]
    mov     [rsp + 16 + PC_QK_INV_FREQ_OFF], eax
    mov     eax, [rsp + 184]
    mov     [rsp + 16 + PC_QK_K_CACHE_OFF], eax
    mov     eax, [rsp + 188]
    mov     [rsp + 16 + PC_QK_V_CACHE_OFF], eax
    mov     eax, [rsp + 156]            ; w_q_norm
    mov     [rsp + 16 + PC_QK_Q_NORM_W], eax
    mov     eax, [rsp + 160]            ; w_k_norm
    mov     [rsp + 16 + PC_QK_K_NORM_W], eax
    mov     edx, [rbp + CTX_N_HEADS]
    mov     [rsp + 16 + PC_QK_N_HEADS], edx
    add     edx, [rbp + CTX_N_KV_HEADS] ; gx = n_heads + n_kv_heads
    mov     eax, [rbp + CTX_HEAD_DIM]
    mov     [rsp + 16 + PC_QK_HEAD_DIM], eax
    mov     eax, [rsp + 120]            ; pos
    mov     [rsp + 16 + PC_QK_POS], eax
    mov     eax, [rbp + CTX_MAX_SEQ]
    mov     [rsp + 16 + PC_QK_MAX_SEQ], eax
    mov     eax, [rbp + CTX_RMS_EPS]
    mov     [rsp + 16 + PC_QK_EPS], eax

    mov     edi, VK_PIPE_QK_ROPE_KV
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe            ; edx = n_heads + n_kv_heads

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_RW_BITS
    call    vk_emit_barrier

    ; --- Dispatch 4.4: gqa_attn ---
    ZERO_MEM rsp + 16, VK_PUSH_CONST_SIZE
    mov     eax, [rbx + VK_ST_OFF_Q]
    mov     [rsp + 16 + PC_ATT_Q_OFF], eax
    mov     eax, [rsp + 184]
    mov     [rsp + 16 + PC_ATT_K_CACHE_OFF], eax
    mov     eax, [rsp + 188]
    mov     [rsp + 16 + PC_ATT_V_CACHE_OFF], eax
    mov     eax, [rbx + VK_ST_OFF_ATT_OUT]
    mov     [rsp + 16 + PC_ATT_OUT_OFF], eax
    mov     edx, [rbp + CTX_N_HEADS]    ; gx = n_heads
    mov     eax, [rbp + CTX_HEAD_DIM]
    mov     [rsp + 16 + PC_ATT_HEAD_DIM], eax
    mov     eax, [rsp + 120]            ; pos
    mov     [rsp + 16 + PC_ATT_POS], eax
    mov     eax, [rbp + CTX_MAX_SEQ]
    mov     [rsp + 16 + PC_ATT_MAX_SEQ], eax
    mov     eax, [rbx + VK_ST_ATT_SCALE]
    mov     [rsp + 16 + PC_ATT_SCALE], eax
    mov     eax, [rbx + VK_ST_GQA_RATIO]
    mov     [rsp + 16 + PC_ATT_GQA_RATIO], eax

    mov     edi, VK_PIPE_GQA_ATTN
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe            ; edx = n_heads

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_RW_BITS
    call    vk_emit_barrier

    ; --- Dispatch 4.5: q8_gemv(O-proj, add_residual=1: att_out -> x += ...) ---
    ZERO_MEM rsp + 16, VK_PUSH_CONST_SIZE
    mov     eax, [rsp + 172]            ; w_o_proj
    mov     [rsp + 16 + PC_GEMV_W_WORD_OFF], eax
    mov     eax, [rbx + VK_ST_OFF_ATT_OUT]
    mov     [rsp + 16 + PC_GEMV_X_OFF], eax
    mov     eax, [rbx + VK_ST_OFF_X]
    mov     [rsp + 16 + PC_GEMV_Y_OFF], eax
    mov     edx, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_GEMV_M], edx
    mov     eax, [rbp + CTX_Q_DIM]
    mov     [rsp + 16 + PC_GEMV_K], eax
    mov     eax, [rbx + VK_ST_Q_STRIDE_W]
    mov     [rsp + 16 + PC_GEMV_ROW_STRIDE_W], eax
    mov     eax, [rbp + CTX_FP16_SCALES]
    mov     [rsp + 16 + PC_GEMV_FP16_SCALES], eax
    mov     dword [rsp + 16 + PC_GEMV_ADD_RESIDUAL], 1

    add     edx, 3
    shr     edx, 2                      ; (dim + 3) / 4
    mov     edi, VK_PIPE_Q8_GEMV
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_RW_BITS
    call    vk_emit_barrier

    ; --- Dispatch 4.6: rmsnorm(post_norm: x -> xb) ---
    ZERO_MEM rsp + 16, VK_PUSH_CONST_SIZE
    mov     eax, [rbx + VK_ST_OFF_X]
    mov     [rsp + 16 + PC_RMS_SRC_OFF], eax
    mov     eax, [rbx + VK_ST_OFF_XB]
    mov     [rsp + 16 + PC_RMS_DST_OFF], eax
    mov     eax, [rsp + 164]            ; w_post_norm
    mov     [rsp + 16 + PC_RMS_W_WORD_OFF], eax
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_RMS_DIM], eax
    mov     eax, [rbp + CTX_RMS_EPS]
    mov     [rsp + 16 + PC_RMS_EPS], eax

    mov     edi, VK_PIPE_RMSNORM
    lea     rsi, [rsp + 16]
    mov     edx, 1
    call    vk_dispatch_pipe

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_RW_BITS
    call    vk_emit_barrier

    ; --- Dispatch 4.7: q8_gemv(Gate+Up fused: xb -> gate|up) ---
    ZERO_MEM rsp + 16, VK_PUSH_CONST_SIZE
    mov     eax, [rsp + 176]            ; w_gate_proj
    mov     [rsp + 16 + PC_GEMV_W_WORD_OFF], eax
    mov     eax, [rbx + VK_ST_OFF_XB]
    mov     [rsp + 16 + PC_GEMV_X_OFF], eax
    mov     eax, [rbx + VK_ST_OFF_GATE]
    mov     [rsp + 16 + PC_GEMV_Y_OFF], eax
    mov     edx, [rbp + CTX_HIDDEN_DIM]
    add     edx, edx                    ; M = 2 * hidden_dim
    mov     [rsp + 16 + PC_GEMV_M], edx
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_GEMV_K], eax
    mov     eax, [rbx + VK_ST_DIM_STRIDE_W]
    mov     [rsp + 16 + PC_GEMV_ROW_STRIDE_W], eax
    mov     eax, [rbp + CTX_FP16_SCALES]
    mov     [rsp + 16 + PC_GEMV_FP16_SCALES], eax
    mov     dword [rsp + 16 + PC_GEMV_ADD_RESIDUAL], 0

    add     edx, 3
    shr     edx, 2                      ; (2*hidden_dim + 3) / 4
    mov     edi, VK_PIPE_Q8_GEMV
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_RW_BITS
    call    vk_emit_barrier

    ; --- Dispatch 4.8: swiglu(gate, up -> gate) ---
    ZERO_MEM rsp + 16, VK_PUSH_CONST_SIZE
    mov     eax, [rbx + VK_ST_OFF_GATE]
    mov     [rsp + 16 + PC_SWI_GATE_OFF], eax
    mov     eax, [rbx + VK_ST_OFF_UP]
    mov     [rsp + 16 + PC_SWI_UP_OFF], eax
    mov     edx, [rbp + CTX_HIDDEN_DIM]
    mov     [rsp + 16 + PC_SWI_HIDDEN_DIM], edx

    add     edx, 63
    shr     edx, 6                      ; (hidden_dim + 63) / 64
    mov     edi, VK_PIPE_SWIGLU
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_RW_BITS
    call    vk_emit_barrier

    ; --- Dispatch 4.9: q8_gemv(Down-proj, add_residual=1: gate -> x += ...) ---
    ZERO_MEM rsp + 16, VK_PUSH_CONST_SIZE
    mov     eax, [rsp + 180]            ; w_down_proj
    mov     [rsp + 16 + PC_GEMV_W_WORD_OFF], eax
    mov     eax, [rbx + VK_ST_OFF_GATE]
    mov     [rsp + 16 + PC_GEMV_X_OFF], eax
    mov     eax, [rbx + VK_ST_OFF_X]
    mov     [rsp + 16 + PC_GEMV_Y_OFF], eax
    mov     edx, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_GEMV_M], edx
    mov     eax, [rbp + CTX_HIDDEN_DIM]
    mov     [rsp + 16 + PC_GEMV_K], eax
    mov     eax, [rbx + VK_ST_HID_STRIDE_W]
    mov     [rsp + 16 + PC_GEMV_ROW_STRIDE_W], eax
    mov     eax, [rbp + CTX_FP16_SCALES]
    mov     [rsp + 16 + PC_GEMV_FP16_SCALES], eax
    mov     dword [rsp + 16 + PC_GEMV_ADD_RESIDUAL], 1

    add     edx, 3
    shr     edx, 2                      ; (dim + 3) / 4
    mov     edi, VK_PIPE_Q8_GEMV
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_RW_BITS
    call    vk_emit_barrier

    inc     qword [rsp + 144]
    jmp     .layer_lp

.layers_done:
    cmp     qword [rsp + 128], 0        ; compute_logits == 0?
    je      .submit

    ; --- 5. Final RMSNorm (x -> x, in-place) ---
    ZERO_MEM rsp + 16, VK_PUSH_CONST_SIZE
    mov     eax, [rbx + VK_ST_OFF_X]
    mov     [rsp + 16 + PC_RMS_SRC_OFF], eax
    mov     [rsp + 16 + PC_RMS_DST_OFF], eax
    mov     eax, [rbx + VK_ST_FINAL_NORM_W]
    mov     [rsp + 16 + PC_RMS_W_WORD_OFF], eax
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_RMS_DIM], eax
    mov     eax, [rbp + CTX_RMS_EPS]
    mov     [rsp + 16 + PC_RMS_EPS], eax

    mov     edi, VK_PIPE_RMSNORM
    lea     rsi, [rsp + 16]
    mov     edx, 1
    call    vk_dispatch_pipe

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_RW_BITS
    call    vk_emit_barrier

    ; --- 6. Tied LM-head GEMV (emb_ptr @ x -> logits) ---
    ZERO_MEM rsp + 16, VK_PUSH_CONST_SIZE
    mov     dword [rsp + 16 + PC_GEMV_W_WORD_OFF], 0
    mov     eax, [rbx + VK_ST_OFF_X]
    mov     [rsp + 16 + PC_GEMV_X_OFF], eax
    mov     eax, [rbx + VK_ST_OFF_LOGITS]
    mov     [rsp + 16 + PC_GEMV_Y_OFF], eax
    mov     edx, [rbp + CTX_VOCAB_SIZE]
    mov     [rsp + 16 + PC_GEMV_M], edx
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_GEMV_K], eax
    mov     eax, [rbx + VK_ST_DIM_STRIDE_W]
    mov     [rsp + 16 + PC_GEMV_ROW_STRIDE_W], eax
    mov     eax, [rbp + CTX_FP16_SCALES]
    mov     [rsp + 16 + PC_GEMV_FP16_SCALES], eax
    mov     dword [rsp + 16 + PC_GEMV_ADD_RESIDUAL], 0

    add     edx, 3
    shr     edx, 2                      ; (vocab_size + 3) / 4
    mov     edi, VK_PIPE_Q8_GEMV
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe

    cmp     qword [rsp + 136], 0        ; copy_logits_to_cpu != 0?
    je      .do_argmax

    ; Copy logits from arena_buf -> readback_buf
    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_TRANSFER_READ_BIT
    call    vk_emit_barrier

    mov     eax, [rbx + VK_ST_OFF_LOGITS]
    shl     rax, 2
    mov     [rsp + 80 + VK_BUF_COPY_SRC_OFF], rax
    mov     qword [rsp + 80 + VK_BUF_COPY_DST_OFF], 0
    mov     rax, [rbp + CTX_VOCAB_SIZE]
    shl     rax, 2
    mov     [rsp + 80 + VK_BUF_COPY_COPY_SIZE], rax

    mov     rdi, [rbx + VK_ST_CMD_BUF]
    mov     rsi, [rbx + VK_ST_ARENA_BUF]
    mov     rdx, [rbx + VK_ST_READBACK_BUF]
    mov     ecx, 1
    lea     r8,  [rsp + 80]
    call    vkCmdCopyBuffer wrt ..plt
    jmp     .submit

.do_argmax:
    ; Barrier SHADER_WRITE -> SHADER_READ, then dispatch argmax -> readback_buf[0]
    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_READ_BIT
    call    vk_emit_barrier

    ZERO_MEM rsp + 16, VK_PUSH_CONST_SIZE
    mov     eax, [rbx + VK_ST_OFF_LOGITS]
    mov     [rsp + 16 + PC_ARG_LOGITS_OFF], eax
    mov     eax, [rbp + CTX_VOCAB_SIZE]
    mov     [rsp + 16 + PC_ARG_VOCAB_SIZE], eax

    mov     edi, VK_PIPE_ARGMAX
    lea     rsi, [rsp + 16]
    mov     edx, 1
    call    vk_dispatch_pipe

.submit:
    ; --- 7. End command buffer, submit, wait, reset ---
    call    vk_submit_and_wait
    test    rax, rax
    jnz     .err_fwd

    ; --- 8. Readback / return ---
    cmp     qword [rsp + 128], 0        ; compute_logits == 0 -> return 0
    je      .ret_zero

    cmp     qword [rsp + 136], 0        ; copy_logits_to_cpu != 0?
    je      .ret_argmax

    ; Copy vocab_size * 4 bytes from readback_mapped -> [g_ctx + CTX_BUF_LOGITS]
    mov     rdi, [rbp + CTX_BUF_LOGITS]
    mov     rsi, [rbx + VK_ST_READBACK_MAP]
    mov     rcx, [rbp + CTX_VOCAB_SIZE]
    shl     rcx, 2
    rep     movsb
.ret_zero:
    xor     eax, eax
    jmp     .ret

.ret_argmax:
    mov     rax, [rbx + VK_ST_READBACK_MAP]
    mov     eax, [rax]                  ; uint32 winning token_id
    jmp     .ret

.err_fwd:
    mov     eax, 0xFFFFFFFF             ; error sentinel (-1)

.ret:
    add     rsp, 248
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; void vk_engine_free(void)
; Waits for device idle and destroys/frees all Vulkan objects in reverse order.
; ============================================================================
vk_engine_free:
    push    rbx
    push    r12
    push    r13                         ; 3 pushes(24) + ret(8) = 32 (16B aligned)
    cld

    lea     rbx, [rel g_vk]
    mov     r12, [rbx + VK_ST_DEVICE]
    test    r12, r12
    jz      .destroy_inst

    mov     rdi, r12
    call    vkDeviceWaitIdle wrt ..plt

    ; Destroy 7 compute pipelines
    xor     r13d, r13d
.free_pipe_lp:
    cmp     r13d, VK_NUM_PIPELINES
    jae     .free_pipe_layout
    mov     rsi, [rbx + VK_ST_PIPELINES + r13*8]
    test    rsi, rsi
    jz      .free_pipe_next
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyPipeline wrt ..plt
.free_pipe_next:
    inc     r13d
    jmp     .free_pipe_lp

.free_pipe_layout:
    mov     rsi, [rbx + VK_ST_PIPE_LAYOUT]
    test    rsi, rsi
    jz      .free_desc_pool
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyPipelineLayout wrt ..plt

.free_desc_pool:
    mov     rsi, [rbx + VK_ST_DESC_POOL]
    test    rsi, rsi
    jz      .free_desc_layout
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyDescriptorPool wrt ..plt

.free_desc_layout:
    mov     rsi, [rbx + VK_ST_DESC_LAYOUT]
    test    rsi, rsi
    jz      .free_readback
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyDescriptorSetLayout wrt ..plt

.free_readback:
    cmp     qword [rbx + VK_ST_READBACK_MAP], 0
    je      .free_rb_buf
    mov     rsi, [rbx + VK_ST_READBACK_MEM]
    test    rsi, rsi
    jz      .free_rb_buf
    mov     rdi, r12
    call    vkUnmapMemory wrt ..plt
.free_rb_buf:
    mov     rsi, [rbx + VK_ST_READBACK_BUF]
    test    rsi, rsi
    jz      .free_rb_mem
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyBuffer wrt ..plt
.free_rb_mem:
    mov     rsi, [rbx + VK_ST_READBACK_MEM]
    test    rsi, rsi
    jz      .free_arena
    mov     rdi, r12
    xor     edx, edx
    call    vkFreeMemory wrt ..plt

.free_arena:
    mov     rsi, [rbx + VK_ST_ARENA_BUF]
    test    rsi, rsi
    jz      .free_arena_mem
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyBuffer wrt ..plt
.free_arena_mem:
    mov     rsi, [rbx + VK_ST_ARENA_MEM]
    test    rsi, rsi
    jz      .free_weights
    mov     rdi, r12
    xor     edx, edx
    call    vkFreeMemory wrt ..plt

.free_weights:
    mov     rsi, [rbx + VK_ST_WEIGHTS_BUF]
    test    rsi, rsi
    jz      .free_weights_mem
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyBuffer wrt ..plt
.free_weights_mem:
    mov     rsi, [rbx + VK_ST_WEIGHTS_MEM]
    test    rsi, rsi
    jz      .free_fence
    mov     rdi, r12
    xor     edx, edx
    call    vkFreeMemory wrt ..plt

.free_fence:
    mov     rsi, [rbx + VK_ST_FENCE]
    test    rsi, rsi
    jz      .free_cmd_pool
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyFence wrt ..plt

.free_cmd_pool:
    mov     rsi, [rbx + VK_ST_CMD_POOL]
    test    rsi, rsi
    jz      .free_dev
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyCommandPool wrt ..plt

.free_dev:
    mov     rdi, r12
    xor     esi, esi
    call    vkDestroyDevice wrt ..plt

.destroy_inst:
    mov     rdi, [rbx + VK_ST_INSTANCE]
    test    rdi, rdi
    jz      .clear_state
    xor     esi, esi
    call    vkDestroyInstance wrt ..plt

.clear_state:
    ZERO_MEM rel g_vk, VK_ST_TOTAL_SIZE

    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; Read-only data: scalar constants & 7 embedded SPIR-V shaders (4B aligned)
; ============================================================================
section .rodata

align 4
vk_f_one:       dd 1.0
vk_entry_main:  db "main", 0

align 4
spv_dequant_embed:
    incbin "dequant_embed.spv"
spv_dequant_embed_end:

align 4
spv_rmsnorm:
    incbin "rmsnorm.spv"
spv_rmsnorm_end:

align 4
spv_q8_gemv:
    incbin "q8_gemv.spv"
spv_q8_gemv_end:

align 4
spv_qk_norm_rope_kv:
    incbin "qk_norm_rope_kv.spv"
spv_qk_norm_rope_kv_end:

align 4
spv_gqa_attn:
    incbin "gqa_attn.spv"
spv_gqa_attn_end:

align 4
spv_swiglu:
    incbin "swiglu.spv"
spv_swiglu_end:

align 4
spv_argmax:
    incbin "argmax.spv"
spv_argmax_end:

align 8
spv_table:
    dq spv_dequant_embed   - spv_table, spv_dequant_embed_end   - spv_dequant_embed
    dq spv_rmsnorm         - spv_table, spv_rmsnorm_end         - spv_rmsnorm
    dq spv_q8_gemv         - spv_table, spv_q8_gemv_end         - spv_q8_gemv
    dq spv_qk_norm_rope_kv - spv_table, spv_qk_norm_rope_kv_end - spv_qk_norm_rope_kv
    dq spv_gqa_attn        - spv_table, spv_gqa_attn_end        - spv_gqa_attn
    dq spv_swiglu          - spv_table, spv_swiglu_end          - spv_swiglu
    dq spv_argmax          - spv_table, spv_argmax_end          - spv_argmax

; ============================================================================
; Uninitialized persistent engine state (.bss)
; ============================================================================
section .bss
alignb 64
g_vk:   resb VK_ST_TOTAL_SIZE
