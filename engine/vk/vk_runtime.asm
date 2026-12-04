; ============================================================================
; shared/vk_runtime.asm — Shared Vulkan 1.3 Compute Runtime (Pure x86-64 NASM)
; Zero C, zero libc — libvulkan.so.1 via PLT, 100% AVX1-safe (baseline x86-64)
; SysV AMD64 ABI compliant (16B stack alignment before every call)
; ============================================================================

bits 64
default rel

%include "vk_constants.inc"

extern vkCreateInstance
extern vkDestroyInstance
extern vkEnumeratePhysicalDevices
extern vkGetPhysicalDeviceProperties
extern vkGetPhysicalDeviceQueueFamilyProperties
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
extern vkCmdPipelineBarrier
extern vkCmdCopyBuffer

global vkrt_init
global vkrt_free
global vkrt_find_mem_type
global vkrt_create_buffer
global vkrt_create_mapped_buffer
global vkrt_destroy_buffer
global vkrt_alloc_cmd_bufs
global vkrt_submit_wait
global vkrt_end_submit_reset
global vkrt_upload_chunked
global vkrt_barrier
global vkrt_barrier_compute
global vkrt_setup_descriptors
global vkrt_create_pipeline_layout
global vkrt_create_pipelines
global vkrt_destroy_pipelines
global vkrt_destroy_compute_resources
global vkrt_create_cached_mapped_buffer
global vkrt_setup_compute_pipelines
global vkrt_copy_oneshot

; Local constants for cached mapped buffer (VkBuf layout: +0=buf, +8=mem, +16=mapped)
VK_MEMORY_HOST_VIS_COH_CACHED   equ 0x0000000E  ; HOST_VISIBLE | HOST_COHERENT | HOST_CACHED
VKBUF_BUF                       equ 0
VKBUF_MEM                       equ 8
VKBUF_MAPPED                    equ 16

section .text

; ============================================================================
; int64 vkrt_init(VkCtx *ctx [rdi])
; Initializes Vulkan 1.3 Instance, PhysicalDevice (prefer discrete GPU),
; Async Compute Queue Family (COMPUTE && !GRAPHICS && queueCount > 0),
; Device with VK_KHR_global_priority cascade (1024 -> 512 -> normal),
; Queue, CommandPool (RESET_CMD_BUF_BIT), and Fence.
; Cleans up partial resources on failure and returns -1.
; ============================================================================
vkrt_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 1024 + 8               ; 6 pushes + 1032B -> 16B aligned

    test    rdi, rdi
    jz      .err_null
    mov     rbx, rdi                    ; rbx = VkCtx *ctx

    ; Zero entire VkCtx so partial cleanup on failure is always safe
    ZERO_MEM rbx, VKCTX_SIZE

    ; 1. vkCreateInstance (API 1.3)
    ZERO_MEM rsp, VK_APP_INFO_SIZE
    mov     dword [rsp + VK_APP_INFO_STYPE], VK_STRUCTURE_TYPE_APPLICATION_INFO
    mov     dword [rsp + VK_APP_INFO_API_VERSION], VK_API_VERSION_1_3

    ZERO_MEM rsp + 64, VK_INST_CI_SIZE
    mov     dword [rsp + 64 + VK_INST_CI_STYPE], VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO
    mov     [rsp + 64 + VK_INST_CI_P_APP_INFO], rsp

    lea     rdi, [rsp + 64]
    xor     esi, esi
    lea     rdx, [rbx + VKCTX_INSTANCE]
    call    vkCreateInstance wrt ..plt
    test    eax, eax
    jnz     .fail

    ; 2. 2-pass vkEnumeratePhysicalDevices (safe with VK_INCOMPLETE)
    mov     dword [rsp + 0], 0          ; count = 0
    mov     rdi, [rbx + VKCTX_INSTANCE]
    lea     rsi, [rsp + 0]
    xor     edx, edx                    ; pPhysicalDevices = NULL
    call    vkEnumeratePhysicalDevices wrt ..plt
    test    eax, eax
    jnz     .fail
    mov     eax, [rsp + 0]
    test    eax, eax
    jz      .fail
    cmp     eax, VK_MAX_PHYS_DEVS
    jbe     .pd_cnt_ok
    mov     eax, VK_MAX_PHYS_DEVS
.pd_cnt_ok:
    mov     [rsp + 0], eax

    ; Second pass: fill devs[0..count-1] at rsp + 848 (16 * 8 = 128B -> 848..975)
    mov     rdi, [rbx + VKCTX_INSTANCE]
    lea     rsi, [rsp + 0]
    lea     rdx, [rsp + 848]
    call    vkEnumeratePhysicalDevices wrt ..plt
    test    eax, eax
    jz      .pd_enum_ok
    cmp     eax, VK_INCOMPLETE
    jne     .fail
.pd_enum_ok:
    mov     r13d, [rsp + 0]             ; actual count
    test    r13d, r13d
    jz      .fail

    ; Select first DISCRETE_GPU, fallback to device 0; cache maxStorageBufferRange
    mov     r14, [rsp + 848]            ; default = devs[0]
    xor     r15d, r15d                  ; best_max_ssbo
    xor     r12d, r12d                  ; idx = 0
.pd_scan:
    cmp     r12d, r13d
    jae     .pd_picked
    mov     rdi, [rsp + 848 + r12 * 8]
    lea     rsi, [rsp + 16]             ; VkPhysicalDeviceProperties (824B: 16..839)
    call    vkGetPhysicalDeviceProperties wrt ..plt
    mov     eax, [rsp + 16 + VK_PHYS_DEV_PROPS_MAX_SSBO_RANGE]
    test    r12d, r12d
    jnz     .pd_check_disc
    mov     r15d, eax                   ; remember device 0's maxStorageBufferRange
.pd_check_disc:
    cmp     dword [rsp + 16 + VK_PHYS_DEV_PROPS_DEVICE_TYPE], VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
    jne     .pd_next
    mov     r14, [rsp + 848 + r12 * 8]
    mov     r15d, eax
    jmp     .pd_picked
.pd_next:
    inc     r12d
    jmp     .pd_scan
.pd_picked:
    mov     [rbx + VKCTX_PHYS_DEV], r14
    mov     [rbx + VKCTX_MAX_SSBO_RANGE], r15  ; zero-extended uint64

    ; 3. Query physical device memory properties directly into ctx->mem_props
    mov     rdi, r14
    lea     rsi, [rbx + VKCTX_MEM_PROPS]
    call    vkGetPhysicalDeviceMemoryProperties wrt ..plt

    ; 4. 2-pass vkGetPhysicalDeviceQueueFamilyProperties
    mov     dword [rsp + 0], 0
    mov     rdi, r14
    lea     rsi, [rsp + 0]
    xor     edx, edx
    call    vkGetPhysicalDeviceQueueFamilyProperties wrt ..plt
    mov     eax, [rsp + 0]
    test    eax, eax
    jz      .fail
    cmp     eax, VK_MAX_QUEUE_FAMS
    jbe     .qf_cnt_ok
    mov     eax, VK_MAX_QUEUE_FAMS
.qf_cnt_ok:
    mov     [rsp + 0], eax

    mov     rdi, r14
    lea     rsi, [rsp + 0]
    lea     rdx, [rsp + 16]             ; 32 * 24B = 768B (16..783)
    call    vkGetPhysicalDeviceQueueFamilyProperties wrt ..plt

    ; Prefer dedicated Async Compute (COMPUTE && !GRAPHICS && queueCount > 0),
    ; fallback to first COMPUTE && queueCount > 0.
    mov     ecx, [rsp + 0]
    xor     eax, eax
    mov     r12d, -1                    ; fallback compute family
.qf_loop:
    cmp     eax, ecx
    jge     .qf_done
    imul    rdx, rax, VK_QFP_SIZE
    cmp     dword [rsp + 16 + rdx + VK_QFP_QUEUE_COUNT], 0
    je      .qf_next
    mov     edx, [rsp + 16 + rdx + VK_QFP_QUEUE_FLAGS]
    test    edx, VK_QUEUE_COMPUTE_BIT
    jz      .qf_next
    cmp     r12d, -1
    jne     .qf_check_ace
    mov     r12d, eax
.qf_check_ace:
    test    edx, VK_QUEUE_GRAPHICS_BIT
    jz      .qf_found
.qf_next:
    inc     eax
    jmp     .qf_loop
.qf_done:
    test    r12d, r12d
    js      .fail
    mov     eax, r12d
.qf_found:
    mov     [rbx + VKCTX_QF_IDX], eax

    ; 5. vkCreateDevice with VK_KHR_global_priority cascade: REALTIME(1024) -> HIGH(512) -> none(0)
    mov     dword [rsp + 0], 0x3F800000 ; queuePriority = 1.0f
    lea     rax, [str_ext_global_prio]
    mov     [rsp + 8], rax              ; ppEnabledExtensionNames[0]

    ZERO_MEM rsp + 144, VK_DEV_Q_PRIO_CI_SIZE
    mov     dword [rsp + 144 + VK_DEV_Q_PRIO_CI_STYPE], VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR
    mov     dword [rsp + 144 + VK_DEV_Q_PRIO_CI_PRIORITY], VK_QUEUE_GLOBAL_PRIORITY_REALTIME_KHR

    ZERO_MEM rsp + 16, VK_DEV_QUEUE_CI_SIZE
    mov     dword [rsp + 16 + VK_DEV_QUEUE_CI_STYPE], VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO
    lea     rax, [rsp + 144]
    mov     [rsp + 16 + VK_DEV_QUEUE_CI_PNEXT], rax
    mov     eax, [rbx + VKCTX_QF_IDX]
    mov     [rsp + 16 + VK_DEV_QUEUE_CI_QF_IDX], eax
    mov     dword [rsp + 16 + VK_DEV_QUEUE_CI_COUNT], 1
    mov     [rsp + 16 + VK_DEV_QUEUE_CI_P_PRIORITIES], rsp

    ZERO_MEM rsp + 64, VK_DEV_CI_SIZE
    mov     dword [rsp + 64 + VK_DEV_CI_STYPE], VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO
    mov     dword [rsp + 64 + VK_DEV_CI_QCI_COUNT], 1
    lea     rax, [rsp + 16]
    mov     [rsp + 64 + VK_DEV_CI_P_QCI], rax
    mov     dword [rsp + 64 + VK_DEV_CI_EXT_COUNT], 1
    lea     rax, [rsp + 8]
    mov     [rsp + 64 + VK_DEV_CI_PP_EXT_NAMES], rax

    ; Attempt 1: REALTIME (1024)
    mov     rdi, r14
    lea     rsi, [rsp + 64]
    xor     edx, edx
    lea     rcx, [rbx + VKCTX_DEVICE]
    call    vkCreateDevice wrt ..plt
    test    eax, eax
    jnz     .try_high_prio
    mov     dword [rbx + VKCTX_PRIO_LEVEL], VK_QUEUE_GLOBAL_PRIORITY_REALTIME_KHR
    jmp     .dev_ok

.try_high_prio:
    ; Attempt 2: HIGH (512)
    mov     qword [rbx + VKCTX_DEVICE], 0
    mov     dword [rsp + 144 + VK_DEV_Q_PRIO_CI_PRIORITY], VK_QUEUE_GLOBAL_PRIORITY_HIGH_KHR
    mov     rdi, r14
    lea     rsi, [rsp + 64]
    xor     edx, edx
    lea     rcx, [rbx + VKCTX_DEVICE]
    call    vkCreateDevice wrt ..plt
    test    eax, eax
    jnz     .try_no_prio
    mov     dword [rbx + VKCTX_PRIO_LEVEL], VK_QUEUE_GLOBAL_PRIORITY_HIGH_KHR
    jmp     .dev_ok

.try_no_prio:
    ; Attempt 3: Normal priority without VK_KHR_global_priority
    mov     qword [rbx + VKCTX_DEVICE], 0
    mov     qword [rsp + 16 + VK_DEV_QUEUE_CI_PNEXT], 0
    mov     dword [rsp + 64 + VK_DEV_CI_EXT_COUNT], 0
    mov     qword [rsp + 64 + VK_DEV_CI_PP_EXT_NAMES], 0
    mov     rdi, r14
    lea     rsi, [rsp + 64]
    xor     edx, edx
    lea     rcx, [rbx + VKCTX_DEVICE]
    call    vkCreateDevice wrt ..plt
    test    eax, eax
    jnz     .fail
    mov     dword [rbx + VKCTX_PRIO_LEVEL], 0

.dev_ok:
    ; 6. vkGetDeviceQueue
    mov     rdi, [rbx + VKCTX_DEVICE]
    mov     esi, [rbx + VKCTX_QF_IDX]
    xor     edx, edx
    lea     rcx, [rbx + VKCTX_QUEUE]
    call    vkGetDeviceQueue wrt ..plt

    ; 7. vkCreateCommandPool (RESET_CMD_BUF_BIT)
    ZERO_MEM rsp, VK_CMD_POOL_CI_SIZE
    mov     dword [rsp + VK_CMD_POOL_CI_STYPE], VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO
    mov     dword [rsp + VK_CMD_POOL_CI_FLAGS], VK_COMMAND_POOL_CREATE_RESET_CMD_BUF_BIT
    mov     eax, [rbx + VKCTX_QF_IDX]
    mov     [rsp + VK_CMD_POOL_CI_QF_IDX], eax

    mov     rdi, [rbx + VKCTX_DEVICE]
    mov     rsi, rsp
    xor     edx, edx
    lea     rcx, [rbx + VKCTX_CMD_POOL]
    call    vkCreateCommandPool wrt ..plt
    test    eax, eax
    jnz     .fail

    ; 8. vkCreateFence
    ZERO_MEM rsp, VK_FENCE_CI_SIZE
    mov     dword [rsp + VK_FENCE_CI_STYPE], VK_STRUCTURE_TYPE_FENCE_CREATE_INFO
    mov     rdi, [rbx + VKCTX_DEVICE]
    mov     rsi, rsp
    xor     edx, edx
    lea     rcx, [rbx + VKCTX_FENCE]
    call    vkCreateFence wrt ..plt
    test    eax, eax
    jnz     .fail

    xor     eax, eax
    jmp     .done

.fail:
    mov     rdi, rbx
    call    vkrt_free
.err_null:
    mov     rax, -1
.done:
    add     rsp, 1024 + 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; void vkrt_free(VkCtx *ctx [rdi])
; Destroys fence, cmd_pool, device, instance in reverse order and zeroes ctx.
; ============================================================================
vkrt_free:
    test    rdi, rdi
    jz      .ret_null
    push    rbx
    push    r12
    sub     rsp, 8                      ; 2 pushes + 8B -> 16B aligned

    mov     rbx, rdi
    mov     r12, [rbx + VKCTX_DEVICE]
    test    r12, r12
    jz      .destroy_inst

    mov     rdi, r12
    call    vkDeviceWaitIdle wrt ..plt

    mov     rsi, [rbx + VKCTX_FENCE]
    test    rsi, rsi
    jz      .no_fence
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyFence wrt ..plt
.no_fence:

    mov     rsi, [rbx + VKCTX_CMD_POOL]
    test    rsi, rsi
    jz      .no_pool
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyCommandPool wrt ..plt
.no_pool:

    mov     rdi, r12
    xor     esi, esi
    call    vkDestroyDevice wrt ..plt

.destroy_inst:
    mov     rdi, [rbx + VKCTX_INSTANCE]
    test    rdi, rdi
    jz      .zero_ctx
    xor     esi, esi
    call    vkDestroyInstance wrt ..plt

.zero_ctx:
    ZERO_MEM rbx, VKCTX_SIZE

    add     rsp, 8
    pop     r12
    pop     rbx
.ret_null:
    ret

; ============================================================================
; int32 vkrt_find_mem_type(const VkCtx *ctx [rdi], uint32 type_bits [esi],
;                          uint32 req_flags [edx], uint64 alloc_size [rcx])
; Returns matching memory type index >= 0 with heapSize >= alloc_size, or -1.
; ============================================================================
vkrt_find_mem_type:
    mov     r8d, [rdi + VKCTX_MEM_PROPS + VK_MEM_PROPS_TYPE_COUNT]
    mov     r9d, [rdi + VKCTX_MEM_PROPS + VK_MEM_PROPS_HEAP_COUNT]
    xor     eax, eax
.loop:
    cmp     eax, r8d
    jae     .not_found
    bt      esi, eax
    jnc     .next
    mov     r10d, [rdi + VKCTX_MEM_PROPS + VK_MEM_PROPS_TYPES + rax * 8 + VK_MEM_TYPE_FLAGS]
    and     r10d, edx
    cmp     r10d, edx
    jne     .next
    mov     r11d, [rdi + VKCTX_MEM_PROPS + VK_MEM_PROPS_TYPES + rax * 8 + VK_MEM_TYPE_HEAP_IDX]
    cmp     r11d, r9d
    jae     .next
    shl     r11, 4                      ; heap_idx * VK_MEM_HEAP_SIZE (16)
    cmp     [rdi + VKCTX_MEM_PROPS + VK_MEM_PROPS_HEAPS + r11 + VK_MEM_HEAP_SIZE_OFF], rcx
    jb      .next
    ret
.next:
    inc     eax
    jmp     .loop
.not_found:
    mov     eax, -1
    ret

; ============================================================================
; int64 vkrt_create_buffer(const VkCtx *ctx [rdi], uint64 size [rsi],
;                          uint32 usage [edx], uint32 mem_flags [ecx],
;                          VkBuffer *out_buf [r8], VkDeviceMemory *out_mem [r9])
; Creates, allocates, and binds a VkBuffer. Rolls back partial resources on error.
; ============================================================================
vkrt_create_buffer:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 136                    ; 56(buf_ci) + 24(mem_req) + 32(mem_alloc) + 24 pad -> 16B aligned

    mov     rbx, rdi                    ; ctx
    mov     r12, rsi                    ; size
    mov     r13d, edx                   ; usage
    mov     r14d, ecx                   ; mem_flags
    mov     r15, r8                     ; out_buf
    mov     rbp, r9                     ; out_mem

    mov     qword [r15], 0
    mov     qword [rbp], 0

    ; VkBufferCreateInfo at rsp + 0
    ZERO_MEM rsp, VK_BUF_CI_SIZE
    mov     dword [rsp + VK_BUF_CI_STYPE], VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO
    mov     [rsp + VK_BUF_CI_BUF_SIZE], r12
    mov     [rsp + VK_BUF_CI_USAGE], r13d
    mov     dword [rsp + VK_BUF_CI_SHARING_MODE], VK_SHARING_MODE_EXCLUSIVE

    mov     rdi, [rbx + VKCTX_DEVICE]
    mov     rsi, rsp
    xor     edx, edx
    mov     rcx, r15
    call    vkCreateBuffer wrt ..plt
    test    eax, eax
    jnz     .fail

    ; vkGetBufferMemoryRequirements -> rsp + 64
    mov     rdi, [rbx + VKCTX_DEVICE]
    mov     rsi, [r15]
    lea     rdx, [rsp + 64]
    call    vkGetBufferMemoryRequirements wrt ..plt

    ; vkrt_find_mem_type(ctx, req.memoryTypeBits, mem_flags, req.size)
    mov     rdi, rbx
    mov     esi, [rsp + 64 + VK_MEM_REQ_TYPE_BITS]
    mov     edx, r14d
    mov     rcx, [rsp + 64 + VK_MEM_REQ_ALLOC_SIZE]
    call    vkrt_find_mem_type
    test    eax, eax
    js      .fail
    mov     r13d, eax                   ; mem_type_idx

    ; VkMemoryAllocateInfo at rsp + 96
    ZERO_MEM rsp + 96, VK_MEM_ALLOC_SIZE
    mov     dword [rsp + 96 + VK_MEM_ALLOC_STYPE], VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO
    mov     rax, [rsp + 64 + VK_MEM_REQ_ALLOC_SIZE]
    mov     [rsp + 96 + VK_MEM_ALLOC_ALLOC_SIZE], rax
    mov     [rsp + 96 + VK_MEM_ALLOC_TYPE_IDX], r13d

    mov     rdi, [rbx + VKCTX_DEVICE]
    lea     rsi, [rsp + 96]
    xor     edx, edx
    mov     rcx, rbp
    call    vkAllocateMemory wrt ..plt
    test    eax, eax
    jnz     .fail

    ; vkBindBufferMemory
    mov     rdi, [rbx + VKCTX_DEVICE]
    mov     rsi, [r15]
    mov     rdx, [rbp]
    xor     ecx, ecx
    call    vkBindBufferMemory wrt ..plt
    test    eax, eax
    jnz     .fail

    xor     eax, eax
    jmp     .done

.fail:
    mov     rsi, [r15]
    test    rsi, rsi
    jz      .fail_mem
    mov     rdi, [rbx + VKCTX_DEVICE]
    xor     edx, edx
    call    vkDestroyBuffer wrt ..plt
    mov     qword [r15], 0
.fail_mem:
    mov     rsi, [rbp]
    test    rsi, rsi
    jz      .fail_ret
    mov     rdi, [rbx + VKCTX_DEVICE]
    xor     edx, edx
    call    vkFreeMemory wrt ..plt
    mov     qword [rbp], 0
.fail_ret:
    mov     rax, -1
.done:
    add     rsp, 136
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; int64 vkrt_create_mapped_buffer(const VkCtx *ctx [rdi], uint64 size [rsi],
;                                 uint32 usage [edx], VkBuffer *out_buf [rcx],
;                                 VkDeviceMemory *out_mem [r8], void **out_map [r9])
; Creates a HOST_VISIBLE | HOST_COHERENT buffer and maps VK_WHOLE_SIZE.
; ============================================================================
vkrt_create_mapped_buffer:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15                         ; 5 pushes -> 16B aligned

    mov     rbx, rdi                    ; ctx
    mov     r12, rcx                    ; out_buf
    mov     r13, r8                     ; out_mem
    mov     r14, r9                     ; out_map

    mov     qword [r14], 0

    ; vkrt_create_buffer(ctx, size, usage, VK_MEMORY_HOST_VIS_COH, out_buf, out_mem)
    mov     ecx, VK_MEMORY_HOST_VIS_COH
    mov     r8, r12
    mov     r9, r13
    call    vkrt_create_buffer
    test    rax, rax
    js      .fail_ret

    ; vkMapMemory(dev, *out_mem, 0, VK_WHOLE_SIZE, 0, out_map)
    mov     rdi, [rbx + VKCTX_DEVICE]
    mov     rsi, [r13]
    xor     edx, edx
    mov     rcx, VK_WHOLE_SIZE
    xor     r8d, r8d
    mov     r9, r14
    call    vkMapMemory wrt ..plt
    test    eax, eax
    jnz     .fail_cleanup

    xor     eax, eax
    jmp     .done

.fail_cleanup:
    mov     rdi, rbx
    mov     rsi, r12
    mov     rdx, r13
    xor     ecx, ecx
    call    vkrt_destroy_buffer
    mov     qword [r14], 0
.fail_ret:
    mov     rax, -1
.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; void vkrt_destroy_buffer(const VkCtx *ctx [rdi], VkBuffer *buf [rsi],
;                          VkDeviceMemory *mem [rdx], void **map [rcx])
; Safely unmaps (if map != NULL && *map != NULL), destroys buffer, frees memory,
; and zeroes each non-NULL handle pointer.
; ============================================================================
vkrt_destroy_buffer:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8                      ; 4 pushes + 8B -> 16B aligned

    test    rdi, rdi
    jz      .done
    mov     rbx, [rdi + VKCTX_DEVICE]
    test    rbx, rbx
    jz      .done

    mov     r12, rsi                    ; buf*
    mov     r13, rdx                    ; mem*
    mov     r14, rcx                    ; map**

    test    r14, r14
    jz      .destroy_buf
    cmp     qword [r14], 0
    je      .destroy_buf
    test    r13, r13
    jz      .zero_map
    mov     rsi, [r13]
    test    rsi, rsi
    jz      .zero_map
    mov     rdi, rbx
    call    vkUnmapMemory wrt ..plt
.zero_map:
    mov     qword [r14], 0

.destroy_buf:
    test    r12, r12
    jz      .free_mem
    mov     rsi, [r12]
    test    rsi, rsi
    jz      .free_mem
    mov     rdi, rbx
    xor     edx, edx
    call    vkDestroyBuffer wrt ..plt
    mov     qword [r12], 0

.free_mem:
    test    r13, r13
    jz      .done
    mov     rsi, [r13]
    test    rsi, rsi
    jz      .done
    mov     rdi, rbx
    xor     edx, edx
    call    vkFreeMemory wrt ..plt
    mov     qword [r13], 0

.done:
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; int64 vkrt_alloc_cmd_bufs(const VkCtx *ctx [rdi], uint32 count [esi],
;                           VkCommandBuffer *out_cmds [rdx])
; ============================================================================
vkrt_alloc_cmd_bufs:
    push    rbx
    push    r12
    push    r13                         ; 3 pushes -> 16B aligned
    sub     rsp, 32                     ; VkCommandBufferAllocateInfo (32B)

    mov     rbx, rdi
    mov     r12d, esi
    mov     r13, rdx

    ZERO_MEM rsp, VK_CMD_BUF_AI_SIZE
    mov     dword [rsp + VK_CMD_BUF_AI_STYPE], VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO
    mov     rax, [rbx + VKCTX_CMD_POOL]
    mov     [rsp + VK_CMD_BUF_AI_POOL], rax
    mov     dword [rsp + VK_CMD_BUF_AI_LEVEL], VK_COMMAND_BUFFER_LEVEL_PRIMARY
    mov     [rsp + VK_CMD_BUF_AI_COUNT], r12d

    mov     rdi, [rbx + VKCTX_DEVICE]
    mov     rsi, rsp
    mov     rdx, r13
    call    vkAllocateCommandBuffers wrt ..plt
    test    eax, eax
    jnz     .fail
    xor     eax, eax
    jmp     .done
.fail:
    mov     rax, -1
.done:
    add     rsp, 32
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; int64 vkrt_submit_wait(const VkCtx *ctx [rdi], VkCommandBuffer cmd [rsi])
; Resets fence, submits cmd, waits indefinitely. Does NOT end/reset cmd.
; ============================================================================
vkrt_submit_wait:
    push    rbx
    push    r12
    sub     rsp, 88                     ; 72B VkSubmitInfo + 8B cmd + 8B align -> 16B aligned

    mov     rbx, rdi
    mov     r12, rsi

    mov     rdi, [rbx + VKCTX_DEVICE]
    mov     esi, 1
    lea     rdx, [rbx + VKCTX_FENCE]
    call    vkResetFences wrt ..plt
    test    eax, eax
    jnz     .fail

    ZERO_MEM rsp, VK_SUBMIT_INFO_SIZE
    mov     dword [rsp + VK_SUBMIT_INFO_STYPE], VK_STRUCTURE_TYPE_SUBMIT_INFO
    mov     dword [rsp + VK_SUBMIT_INFO_CMD_COUNT], 1
    mov     [rsp + 72], r12
    lea     rax, [rsp + 72]
    mov     [rsp + VK_SUBMIT_INFO_P_CMDS], rax

    mov     rdi, [rbx + VKCTX_QUEUE]
    mov     esi, 1
    mov     rdx, rsp
    mov     rcx, [rbx + VKCTX_FENCE]
    call    vkQueueSubmit wrt ..plt
    test    eax, eax
    jnz     .fail

    mov     rdi, [rbx + VKCTX_DEVICE]
    mov     esi, 1
    lea     rdx, [rbx + VKCTX_FENCE]
    mov     ecx, 1                      ; waitAll = VK_TRUE
    mov     r8, VK_TIMEOUT_INF
    call    vkWaitForFences wrt ..plt
    test    eax, eax
    jnz     .fail

    xor     eax, eax
    jmp     .done
.fail:
    mov     rax, -1
.done:
    add     rsp, 88
    pop     r12
    pop     rbx
    ret

; ============================================================================
; int64 vkrt_end_submit_reset(const VkCtx *ctx [rdi], VkCommandBuffer cmd [rsi])
; Ends cmd, submits and waits, then resets cmd.
; ============================================================================
vkrt_end_submit_reset:
    push    rbx
    push    r12
    sub     rsp, 8                      ; 2 pushes + 8B -> 16B aligned

    mov     rbx, rdi
    mov     r12, rsi

    mov     rdi, r12
    call    vkEndCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .fail

    mov     rdi, rbx
    mov     rsi, r12
    call    vkrt_submit_wait
    test    rax, rax
    js      .fail

    mov     rdi, r12
    xor     esi, esi
    call    vkResetCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .fail

    xor     eax, eax
    jmp     .done
.fail:
    mov     rax, -1
.done:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ============================================================================
; int64 vkrt_upload_chunked(const VkCtx *ctx [rdi], VkCommandBuffer cmd [rsi],
;                           VkBuffer dst_buf [rdx], uint64 dst_off [rcx],
;                           const void *src [r8], uint64 bytes [r9])
; Uploads bytes from host src to dst_buf+dst_off via <= 64 MiB staging chunks.
; ============================================================================
vkrt_upload_chunked:
    test    r9, r9
    jz      .ret_zero

    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 120                    ; 6 pushes + 120B -> 16B aligned

    mov     rbx, rdi                    ; ctx
    mov     r12, rsi                    ; cmd
    mov     [rsp + 24], rdx             ; dst_buf
    mov     [rsp + 32], rcx             ; dst_off
    mov     r14, r8                     ; src
    mov     rbp, r9                     ; total bytes

    ; chunk_cap = min(bytes, VK_STAGING_CHUNK_BYTES)
    mov     rax, rbp
    cmp     rax, VK_STAGING_CHUNK_BYTES
    jbe     .cap_ok
    mov     rax, VK_STAGING_CHUNK_BYTES
.cap_ok:
    mov     [rsp + 40], rax             ; chunk_cap

    mov     qword [rsp + 0], 0          ; staging_buf
    mov     qword [rsp + 8], 0          ; staging_mem
    mov     qword [rsp + 16], 0         ; staging_map

    mov     rdi, rbx
    mov     rsi, rax
    mov     edx, VK_BUF_USAGE_STAGING
    lea     rcx, [rsp + 0]
    lea     r8, [rsp + 8]
    lea     r9, [rsp + 16]
    call    vkrt_create_mapped_buffer
    test    rax, rax
    js      .fail_no_stg

    xor     r13, r13                    ; copied = 0
.chunk_loop:
    cmp     r13, rbp
    jae     .upload_ok

    mov     r15, rbp
    sub     r15, r13                    ; remaining
    cmp     r15, [rsp + 40]
    jbe     .sz_ok
    mov     r15, [rsp + 40]
.sz_ok:
    ; memcpy staging_map <- src + copied (r15 bytes: qwords + tail bytes)
    mov     rdi, [rsp + 16]
    lea     rsi, [r14 + r13]
    mov     rcx, r15
    shr     rcx, 3
    rep     movsq
    mov     rcx, r15
    and     rcx, 7
    rep     movsb

    mov     rdi, r12
    xor     esi, esi
    call    vkResetCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .fail

    ZERO_MEM rsp + 48, VK_CMD_BUF_BI_SIZE
    mov     dword [rsp + 48 + VK_CMD_BUF_BI_STYPE], VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
    mov     dword [rsp + 48 + VK_CMD_BUF_BI_FLAGS], VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    mov     rdi, r12
    lea     rsi, [rsp + 48]
    call    vkBeginCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .fail

    mov     qword [rsp + 80 + VK_BUF_COPY_SRC_OFF], 0
    mov     rax, [rsp + 32]
    add     rax, r13
    mov     [rsp + 80 + VK_BUF_COPY_DST_OFF], rax
    mov     [rsp + 80 + VK_BUF_COPY_COPY_SIZE], r15

    mov     rdi, r12
    mov     rsi, [rsp + 0]              ; staging_buf
    mov     rdx, [rsp + 24]             ; dst_buf
    mov     ecx, 1
    lea     r8, [rsp + 80]
    call    vkCmdCopyBuffer wrt ..plt

    mov     rdi, rbx
    mov     rsi, r12
    call    vkrt_end_submit_reset
    test    rax, rax
    js      .fail

    add     r13, r15
    jmp     .chunk_loop

.upload_ok:
    xor     r15, r15                    ; return 0
    jmp     .cleanup
.fail:
    mov     r15, -1                     ; return -1
.cleanup:
    mov     rdi, rbx
    lea     rsi, [rsp + 0]
    lea     rdx, [rsp + 8]
    lea     rcx, [rsp + 16]
    call    vkrt_destroy_buffer
    mov     rax, r15
    jmp     .done
.fail_no_stg:
    mov     rax, -1
.done:
    add     rsp, 120
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.ret_zero:
    xor     eax, eax
    ret

; ============================================================================
; void vkrt_barrier(VkCommandBuffer cmd [rdi], uint32 src_stage [esi],
;                   uint32 dst_stage [edx], uint32 src_access [ecx],
;                   uint32 dst_access [r8d])
; ============================================================================
vkrt_barrier:
    sub     rsp, 72                     ; 32B stack args + 24B barrier + 16B align -> 16B aligned
    mov     dword [rsp + 32 + VK_MEM_BARRIER_STYPE], VK_STRUCTURE_TYPE_MEMORY_BARRIER
    mov     qword [rsp + 32 + 8], 0
    mov     [rsp + 32 + VK_MEM_BARRIER_SRC_ACCESS], ecx
    mov     [rsp + 32 + VK_MEM_BARRIER_DST_ACCESS], r8d

    xor     ecx, ecx                    ; dependencyFlags = 0
    mov     r8d, 1                      ; memoryBarrierCount = 1
    lea     r9, [rsp + 32]              ; pMemoryBarriers
    mov     qword [rsp + 0], 0          ; bufferMemoryBarrierCount
    mov     qword [rsp + 8], 0          ; pBufferMemoryBarriers
    mov     qword [rsp + 16], 0         ; imageMemoryBarrierCount
    mov     qword [rsp + 24], 0         ; pImageMemoryBarriers
    call    vkCmdPipelineBarrier wrt ..plt
    add     rsp, 72
    ret

; ============================================================================
; void vkrt_barrier_compute(VkCommandBuffer cmd [rdi])
; Tail-call to vkrt_barrier(cmd, COMPUTE, COMPUTE, SHADER_WRITE, SHADER_RW)
; ============================================================================
vkrt_barrier_compute:
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     ecx, VK_ACCESS_SHADER_WRITE_BIT
    mov     r8d, VK_ACCESS_SHADER_RW_BITS
    jmp     vkrt_barrier

; ============================================================================
; int64 vkrt_setup_descriptors(const VkCtx *ctx [rdi], const VkBuffer *bufs [rsi],
;                              uint32 n_bindings [edx], VkDescriptorSetLayout *out_dsl [rcx],
;                              VkDescriptorPool *out_pool [r8], VkDescriptorSet *out_set [r9])
; Supports n_bindings in 1..8. Rolls back partial resources on error.
; ============================================================================
vkrt_setup_descriptors:
    test    edx, edx
    jz      .err_args
    cmp     edx, VK_MAX_DESC_BINDINGS
    ja      .err_args

    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 776                    ; 192B(bindings/buf_infos) + 512B(writes) + 64B(ci) + 8B align

    mov     rbx, rdi                    ; ctx
    mov     r12, rsi                    ; bufs*
    mov     r13d, edx                   ; n_bindings (1..8)
    mov     r14, rcx                    ; out_dsl
    mov     r15, r8                     ; out_pool
    mov     rbp, r9                     ; out_set

    mov     qword [r14], 0
    mov     qword [r15], 0
    mov     qword [rbp], 0

    ; 1. VkDescriptorSetLayoutBinding[0..n_bindings-1] at rsp + 0
    ZERO_MEM rsp, VK_MAX_DESC_BINDINGS * VK_DSL_BIND_SIZE
    xor     ecx, ecx
.dsl_loop:
    imul    rax, rcx, VK_DSL_BIND_SIZE
    mov     [rsp + rax + VK_DSL_BIND_BINDING], ecx
    mov     dword [rsp + rax + VK_DSL_BIND_TYPE], VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
    mov     dword [rsp + rax + VK_DSL_BIND_COUNT], 1
    mov     dword [rsp + rax + VK_DSL_BIND_STAGES], VK_SHADER_STAGE_COMPUTE_BIT
    inc     ecx
    cmp     ecx, r13d
    jb      .dsl_loop

    ZERO_MEM rsp + 704, VK_DSL_CI_SIZE
    mov     dword [rsp + 704 + VK_DSL_CI_STYPE], VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO
    mov     [rsp + 704 + VK_DSL_CI_BIND_COUNT], r13d
    mov     [rsp + 704 + VK_DSL_CI_P_BINDINGS], rsp

    mov     rdi, [rbx + VKCTX_DEVICE]
    lea     rsi, [rsp + 704]
    xor     edx, edx
    mov     rcx, r14
    call    vkCreateDescriptorSetLayout wrt ..plt
    test    eax, eax
    jnz     .fail

    ; 2. VkDescriptorPoolCreateInfo
    mov     dword [rsp + 752 + VK_DP_SIZE_TYPE], VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
    mov     [rsp + 752 + VK_DP_SIZE_COUNT], r13d

    ZERO_MEM rsp + 704, VK_DP_CI_SIZE
    mov     dword [rsp + 704 + VK_DP_CI_STYPE], VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO
    mov     dword [rsp + 704 + VK_DP_CI_MAX_SETS], 1
    mov     dword [rsp + 704 + VK_DP_CI_POOL_SIZE_COUNT], 1
    lea     rax, [rsp + 752]
    mov     [rsp + 704 + VK_DP_CI_P_POOL_SIZES], rax

    mov     rdi, [rbx + VKCTX_DEVICE]
    lea     rsi, [rsp + 704]
    xor     edx, edx
    mov     rcx, r15
    call    vkCreateDescriptorPool wrt ..plt
    test    eax, eax
    jnz     .fail

    ; 3. VkDescriptorSetAllocateInfo
    ZERO_MEM rsp + 704, VK_DS_AI_SIZE
    mov     dword [rsp + 704 + VK_DS_AI_STYPE], VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO
    mov     rax, [r15]
    mov     [rsp + 704 + VK_DS_AI_POOL], rax
    mov     dword [rsp + 704 + VK_DS_AI_SET_COUNT], 1
    mov     [rsp + 704 + VK_DS_AI_P_LAYOUTS], r14

    mov     rdi, [rbx + VKCTX_DEVICE]
    lea     rsi, [rsp + 704]
    mov     rdx, rbp
    call    vkAllocateDescriptorSets wrt ..plt
    test    eax, eax
    jnz     .fail

    ; 4. VkDescriptorBufferInfo[0..n-1] at rsp + 0 and VkWriteDescriptorSet[0..n-1] at rsp + 192
    ZERO_MEM rsp + 192, VK_MAX_DESC_BINDINGS * VK_WRITE_DS_SIZE
    xor     ecx, ecx
.wds_loop:
    imul    rax, rcx, VK_DESC_BUF_INFO_SIZE
    mov     rdx, [r12 + rcx * 8]        ; bufs[i]
    mov     [rsp + rax + VK_DESC_BUF_INFO_BUFFER], rdx
    mov     qword [rsp + rax + VK_DESC_BUF_INFO_OFFSET], 0
    mov     qword [rsp + rax + VK_DESC_BUF_INFO_RANGE], VK_WHOLE_SIZE
    lea     r8, [rsp + rax]             ; &buf_infos[i]

    imul    rax, rcx, VK_WRITE_DS_SIZE
    add     rax, 192
    mov     dword [rsp + rax + VK_WRITE_DS_STYPE], VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET
    mov     rdx, [rbp]                  ; *out_set
    mov     [rsp + rax + VK_WRITE_DS_DST_SET], rdx
    mov     [rsp + rax + VK_WRITE_DS_DST_BINDING], ecx
    mov     dword [rsp + rax + VK_WRITE_DS_DESC_COUNT], 1
    mov     dword [rsp + rax + VK_WRITE_DS_DESC_TYPE], VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
    mov     [rsp + rax + VK_WRITE_DS_P_BUF_INFO], r8

    inc     ecx
    cmp     ecx, r13d
    jb      .wds_loop

    mov     rdi, [rbx + VKCTX_DEVICE]
    mov     esi, r13d
    lea     rdx, [rsp + 192]
    xor     ecx, ecx
    xor     r8d, r8d
    call    vkUpdateDescriptorSets wrt ..plt

    xor     eax, eax
    jmp     .done

.fail:
    mov     rsi, [r15]
    test    rsi, rsi
    jz      .fail_dsl
    mov     rdi, [rbx + VKCTX_DEVICE]
    xor     edx, edx
    call    vkDestroyDescriptorPool wrt ..plt
    mov     qword [r15], 0
    mov     qword [rbp], 0
.fail_dsl:
    mov     rsi, [r14]
    test    rsi, rsi
    jz      .fail_ret
    mov     rdi, [rbx + VKCTX_DEVICE]
    xor     edx, edx
    call    vkDestroyDescriptorSetLayout wrt ..plt
    mov     qword [r14], 0
.fail_ret:
    mov     rax, -1
.done:
    add     rsp, 776
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.err_args:
    mov     rax, -1
    ret

; ============================================================================
; int64 vkrt_create_pipeline_layout(const VkCtx *ctx [rdi],
;                                   VkDescriptorSetLayout dsl [rsi],
;                                   uint32 pc_size [edx],
;                                   VkPipelineLayout *out_layout [rcx])
; ============================================================================
vkrt_create_pipeline_layout:
    push    rbx                         ; 1 push -> 16B aligned
    sub     rsp, 80                     ; 16B pc_range + 48B pl_ci + 8B dsl + 8B pad -> 16B aligned

    mov     rbx, rdi
    mov     [rsp + 64], rsi             ; dsl
    mov     r8, rcx                     ; out_layout
    mov     qword [r8], 0

    ZERO_MEM rsp + 16, VK_PL_CI_SIZE
    mov     dword [rsp + 16 + VK_PL_CI_STYPE], VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO
    mov     dword [rsp + 16 + VK_PL_CI_SET_LAYOUT_COUNT], 1
    lea     rax, [rsp + 64]
    mov     [rsp + 16 + VK_PL_CI_P_SET_LAYOUTS], rax

    test    edx, edx
    jz      .no_pc
    mov     dword [rsp + 0 + VK_PC_RANGE_STAGES], VK_SHADER_STAGE_COMPUTE_BIT
    mov     dword [rsp + 0 + VK_PC_RANGE_OFFSET], 0
    mov     [rsp + 0 + VK_PC_RANGE_RANGE_SIZE], edx
    mov     dword [rsp + 16 + VK_PL_CI_PC_RANGE_COUNT], 1
    mov     [rsp + 16 + VK_PL_CI_P_PC_RANGES], rsp
.no_pc:

    mov     rdi, [rbx + VKCTX_DEVICE]
    lea     rsi, [rsp + 16]
    xor     edx, edx
    mov     rcx, r8
    call    vkCreatePipelineLayout wrt ..plt
    test    eax, eax
    jnz     .fail
    xor     eax, eax
    jmp     .done
.fail:
    mov     rax, -1
.done:
    add     rsp, 80
    pop     rbx
    ret

; ============================================================================
; int64 vkrt_create_pipelines(const VkCtx *ctx [rdi], VkPipelineLayout layout [rsi],
;                             const void *spv_table [rdx], uint32 count [ecx],
;                             VkPipeline *out_pipes [r8])
; spv_table entries: { const void *spv_ptr, uint64 byte_size } (16B each).
; Rolls back all created pipelines on error.
; ============================================================================
vkrt_create_pipelines:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 168                    ; 40(sm_ci)+8 + 96(cp_ci) + 8(sm) + 8(cnt) + 8(layout) -> 16B aligned

    mov     rbx, rdi                    ; ctx
    mov     [rsp + 160], rsi            ; layout
    mov     r12, rdx                    ; spv_table
    mov     r13d, ecx                   ; count
    mov     r14, r8                     ; out_pipes

    ; Zero out_pipes[0..count-1] so partial failure cleanup is safe
    test    r13d, r13d
    jz      .ok
    xor     eax, eax
.zero_loop:
    mov     qword [r14 + rax * 8], 0
    inc     eax
    cmp     eax, r13d
    jb      .zero_loop

    xor     ebp, ebp                    ; idx = 0..count-1
.pipe_loop:
    cmp     ebp, r13d
    jae     .ok

    ; VkShaderModuleCreateInfo at rsp + 0 (zero BEFORE loading rcx/rdx)
    ZERO_MEM rsp, VK_SM_CI_SIZE
    mov     rax, rbp
    shl     rax, 4                      ; idx * 16
    mov     rcx, [r12 + rax]            ; spv_ptr
    mov     rdx, [r12 + rax + 8]        ; spv_size
    mov     dword [rsp + VK_SM_CI_STYPE], VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO
    mov     [rsp + VK_SM_CI_CODE_SIZE], rdx
    mov     [rsp + VK_SM_CI_P_CODE], rcx

    mov     rdi, [rbx + VKCTX_DEVICE]
    mov     rsi, rsp
    xor     edx, edx
    lea     rcx, [rsp + 144]            ; shader_module
    call    vkCreateShaderModule wrt ..plt
    test    eax, eax
    jnz     .fail

    ; VkComputePipelineCreateInfo at rsp + 48
    ZERO_MEM rsp + 48, VK_CP_CI_SIZE
    mov     dword [rsp + 48 + VK_CP_CI_STYPE], VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO
    mov     dword [rsp + 48 + VK_CP_CI_STAGE + VK_PSTAGE_CI_STYPE], VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO
    mov     dword [rsp + 48 + VK_CP_CI_STAGE + VK_PSTAGE_CI_STAGE], VK_SHADER_STAGE_COMPUTE_BIT
    mov     rax, [rsp + 144]
    mov     [rsp + 48 + VK_CP_CI_STAGE + VK_PSTAGE_CI_MODULE], rax
    lea     rax, [str_main]
    mov     [rsp + 48 + VK_CP_CI_STAGE + VK_PSTAGE_CI_P_NAME], rax
    mov     rax, [rsp + 160]
    mov     [rsp + 48 + VK_CP_CI_LAYOUT], rax

    mov     rdi, [rbx + VKCTX_DEVICE]
    xor     esi, esi                    ; pipelineCache = NULL
    mov     edx, 1
    lea     rcx, [rsp + 48]
    xor     r8d, r8d                    ; pAllocator = NULL
    lea     r9, [r14 + rbp * 8]
    call    vkCreateComputePipelines wrt ..plt
    mov     r15d, eax                   ; save create result

    ; Always destroy temporary shader module
    mov     rdi, [rbx + VKCTX_DEVICE]
    mov     rsi, [rsp + 144]
    xor     edx, edx
    call    vkDestroyShaderModule wrt ..plt

    test    r15d, r15d
    jnz     .fail

    inc     ebp
    jmp     .pipe_loop

.ok:
    xor     eax, eax
    jmp     .done

.fail:
    mov     rdi, rbx
    mov     rsi, r14
    mov     edx, r13d
    call    vkrt_destroy_pipelines
    mov     rax, -1

.done:
    add     rsp, 168
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; void vkrt_destroy_pipelines(const VkCtx *ctx [rdi], VkPipeline *pipes [rsi],
;                             uint32 count [edx])
; Destroys all non-NULL pipelines in pipes[0..count-1] and zeroes them.
; ============================================================================
vkrt_destroy_pipelines:
    test    rdi, rdi
    jz      .ret_fast
    test    rsi, rsi
    jz      .ret_fast
    test    edx, edx
    jz      .ret_fast

    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8                      ; 4 pushes + 8B -> 16B aligned

    mov     rbx, [rdi + VKCTX_DEVICE]
    test    rbx, rbx
    jz      .done
    mov     r12, rsi                    ; pipes
    mov     r13d, edx                   ; count
    xor     r14d, r14d                  ; i = 0
.loop:
    mov     rsi, [r12 + r14 * 8]
    test    rsi, rsi
    jz      .next
    mov     rdi, rbx
    xor     edx, edx
    call    vkDestroyPipeline wrt ..plt
    mov     qword [r12 + r14 * 8], 0
.next:
    inc     r14d
    cmp     r14d, r13d
    jb      .loop

.done:
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
.ret_fast:
    ret


; ============================================================================
; void vkrt_destroy_compute_resources(VkCtx *ctx [rdi], VkPipeline *pipes [rsi],
;                                     uint32 n_pipes [edx], uint64 *dsl_block [rcx])
; dsl_block points to 4 contiguous qwords: [+0=DSL, +8=DPOOL, +16=DSET, +24=PLAYOUT].
; Calls vkDeviceWaitIdle (if device != 0), vkrt_destroy_pipelines, and destroys/zeroes
; playout, dpool/dset, dsl (checking non-NULL before each destroy).
; ============================================================================
vkrt_destroy_compute_resources:
    test    rdi, rdi
    jz      .ret_fast
    mov     rax, [rdi + VKCTX_DEVICE]
    test    rax, rax
    jz      .ret_fast

    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15                         ; 5 pushes -> 16B aligned

    mov     rbx, rdi                    ; ctx
    mov     r12, rax                    ; device
    mov     r13, rsi                    ; pipes
    mov     r14d, edx                   ; n_pipes
    mov     r15, rcx                    ; dsl_block

    mov     rdi, r12
    call    vkDeviceWaitIdle wrt ..plt

    mov     rdi, rbx
    mov     rsi, r13
    mov     edx, r14d
    call    vkrt_destroy_pipelines

    test    r15, r15
    jz      .done

    ; Destroy pipeline layout ([dsl_block + 24])
    mov     rsi, [r15 + 24]
    test    rsi, rsi
    jz      .no_playout
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyPipelineLayout wrt ..plt
    mov     qword [r15 + 24], 0
.no_playout:

    ; Destroy descriptor pool ([dsl_block + 8]) and clear descriptor set ([dsl_block + 16])
    mov     rsi, [r15 + 8]
    test    rsi, rsi
    jz      .no_dpool
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyDescriptorPool wrt ..plt
    mov     qword [r15 + 8], 0
.no_dpool:
    mov     qword [r15 + 16], 0

    ; Destroy descriptor set layout ([dsl_block + 0])
    mov     rsi, [r15 + 0]
    test    rsi, rsi
    jz      .done
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyDescriptorSetLayout wrt ..plt
    mov     qword [r15 + 0], 0

.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
.ret_fast:
    ret

; ============================================================================
; int64 vkrt_create_cached_mapped_buffer(VkCtx *ctx [rdi], uint64 size [rsi],
;                                        uint32 usage [edx], VkBuf *out [rcx])
; VkBuf layout: [+0 = VkBuffer, +8 = VkDeviceMemory, +16 = void *mapped].
; Tries HOST_VISIBLE|HOST_COHERENT|HOST_CACHED (0x000E), falls back to
; VK_MEMORY_HOST_VIS_COH (0x0006), then vkMapMemory into out+VKBUF_MAPPED.
; Returns 0 on success, -1 on failure (with partial cleanup).
; ============================================================================
vkrt_create_cached_mapped_buffer:
    test    rdi, rdi
    jz      .err_null
    test    rcx, rcx
    jz      .err_null

    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8                      ; 4 pushes + 8B -> 16B aligned

    mov     rbx, rdi                    ; ctx
    mov     r12, rsi                    ; size
    mov     r13d, edx                   ; usage
    mov     r14, rcx                    ; out (VkBuf*)

    mov     qword [r14 + VKBUF_BUF], 0
    mov     qword [r14 + VKBUF_MEM], 0
    mov     qword [r14 + VKBUF_MAPPED], 0

    ; Attempt 1: HOST_VISIBLE | HOST_COHERENT | HOST_CACHED (0x000E)
    mov     rdi, rbx
    mov     rsi, r12
    mov     edx, r13d
    mov     ecx, VK_MEMORY_HOST_VIS_COH_CACHED
    lea     r8,  [r14 + VKBUF_BUF]
    lea     r9,  [r14 + VKBUF_MEM]
    call    vkrt_create_buffer
    test    rax, rax
    jns     .do_map

    ; Attempt 2: fallback to HOST_VISIBLE | HOST_COHERENT (0x0006)
    mov     rdi, rbx
    mov     rsi, r12
    mov     edx, r13d
    mov     ecx, VK_MEMORY_HOST_VIS_COH
    lea     r8,  [r14 + VKBUF_BUF]
    lea     r9,  [r14 + VKBUF_MEM]
    call    vkrt_create_buffer
    test    rax, rax
    js      .fail_ret

.do_map:
    mov     rdi, [rbx + VKCTX_DEVICE]
    mov     rsi, [r14 + VKBUF_MEM]
    xor     edx, edx
    mov     rcx, VK_WHOLE_SIZE
    xor     r8d, r8d
    lea     r9,  [r14 + VKBUF_MAPPED]
    call    vkMapMemory wrt ..plt
    test    eax, eax
    jnz     .fail_cleanup

    xor     eax, eax
    jmp     .done

.fail_cleanup:
    mov     rdi, rbx
    lea     rsi, [r14 + VKBUF_BUF]
    lea     rdx, [r14 + VKBUF_MEM]
    xor     ecx, ecx
    call    vkrt_destroy_buffer
    mov     qword [r14 + VKBUF_MAPPED], 0
.fail_ret:
    mov     rax, -1
.done:
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.err_null:
    mov     rax, -1
    ret

; ============================================================================
; int64 vkrt_setup_compute_pipelines(VkCtx *ctx [rdi], uint64 *dsl_block [rsi],
;                                    const VkBuffer *bufs [rdx],
;                                    uint32 n_bindings [ecx], uint32 pc_bytes [r8d],
;                                    const void *spv_table [r9],
;                                    uint32 n_pipes [rsp+8],
;                                    VkPipeline *out_pipes [rsp+16])
; Chains vkrt_setup_descriptors + vkrt_create_pipeline_layout + vkrt_create_pipelines.
; dsl_block: [+0=DSL, +8=DPOOL, +16=DSET, +24=PLAYOUT].
; Rolls back all partial resources on failure and returns -1; returns 0 on success.
; ============================================================================
vkrt_setup_compute_pipelines:
    test    rdi, rdi
    jz      .err_args
    test    rsi, rsi
    jz      .err_args

    mov     r10d, [rsp + 8]             ; n_pipes
    mov     r11,  [rsp + 16]            ; out_pipes

    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8                      ; 6 pushes + 8B -> 16B aligned

    mov     rbx, rdi                    ; ctx
    mov     rbp, rsi                    ; dsl_block
    mov     r12d, r8d                   ; pc_bytes
    mov     r13, r9                     ; spv_table
    mov     r14d, r10d                  ; n_pipes
    mov     r15, r11                    ; out_pipes

    mov     qword [rbp + 24], 0         ; playout = 0

    ; 1. vkrt_setup_descriptors(ctx, bufs, n_bindings, &dsl, &dpool, &dset)
    mov     rsi, rdx                    ; bufs (const VkBuffer*)
    mov     edx, ecx                    ; n_bindings
    mov     rdi, rbx                    ; ctx
    lea     rcx, [rbp + 0]              ; out_dsl
    lea     r8,  [rbp + 8]              ; out_pool
    lea     r9,  [rbp + 16]             ; out_set
    call    vkrt_setup_descriptors
    test    rax, rax
    js      .fail_ret

    ; 2. vkrt_create_pipeline_layout(ctx, dsl, pc_bytes, &playout)
    mov     rdi, rbx
    mov     rsi, [rbp + 0]              ; dsl
    mov     edx, r12d                   ; pc_bytes
    lea     rcx, [rbp + 24]             ; out_layout
    call    vkrt_create_pipeline_layout
    test    rax, rax
    js      .fail_cleanup

    ; 3. vkrt_create_pipelines(ctx, playout, spv_table, n_pipes, out_pipes)
    mov     rdi, rbx
    mov     rsi, [rbp + 24]             ; playout
    mov     rdx, r13                    ; spv_table
    mov     ecx, r14d                   ; n_pipes
    mov     r8,  r15                    ; out_pipes
    call    vkrt_create_pipelines
    test    rax, rax
    js      .fail_cleanup

    xor     eax, eax
    jmp     .done

.fail_cleanup:
    mov     rdi, rbx
    xor     esi, esi
    xor     edx, edx
    mov     rcx, rbp
    call    vkrt_destroy_compute_resources
.fail_ret:
    mov     rax, -1
.done:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.err_args:
    mov     rax, -1
    ret

; ============================================================================
; int64 vkrt_copy_oneshot(VkCtx *ctx [rdi], VkCommandBuffer cmd [rsi],
;                         VkBuffer src [rdx], uint64 src_off [rcx],
;                         VkBuffer dst [r8], uint64 dst_off [r9],
;                         uint64 size [rsp+8])
; Performs reset + begin(ONE_TIME_SUBMIT) + vkCmdCopyBuffer + end + submit_wait + reset.
; Returns 0 on success (or size == 0), -1 on failure.
; ============================================================================
vkrt_copy_oneshot:
    mov     r10, [rsp + 8]              ; size
    test    r10, r10
    jz      .ret_zero

    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 72                     ; 4 pushes + 72B -> 16B aligned (32B BI + 24B Copy + 16B pad)

    mov     rbx, rdi                    ; ctx
    mov     r12, rsi                    ; cmd
    mov     r13, rdx                    ; src
    mov     r14, r8                     ; dst

    mov     [rsp + 32 + VK_BUF_COPY_SRC_OFF], rcx
    mov     [rsp + 32 + VK_BUF_COPY_DST_OFF], r9
    mov     [rsp + 32 + VK_BUF_COPY_COPY_SIZE], r10

    mov     rdi, r12
    xor     esi, esi
    call    vkResetCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .fail

    ZERO_MEM rsp, VK_CMD_BUF_BI_SIZE
    mov     dword [rsp + VK_CMD_BUF_BI_STYPE], VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
    mov     dword [rsp + VK_CMD_BUF_BI_FLAGS], VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    mov     rdi, r12
    mov     rsi, rsp
    call    vkBeginCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .fail

    mov     rdi, r12
    mov     rsi, r13                    ; src
    mov     rdx, r14                    ; dst
    mov     ecx, 1                      ; regionCount
    lea     r8,  [rsp + 32]             ; pRegions
    call    vkCmdCopyBuffer wrt ..plt

    mov     rdi, rbx
    mov     rsi, r12
    call    vkrt_end_submit_reset
    test    rax, rax
    js      .fail

    xor     eax, eax
    jmp     .done
.fail:
    mov     rax, -1
.done:
    add     rsp, 72
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.ret_zero:
    xor     eax, eax
    ret

section .rodata
str_main:            db "main", 0
str_ext_global_prio: db "VK_KHR_global_priority", 0
