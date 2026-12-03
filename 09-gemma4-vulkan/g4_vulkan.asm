; ============================================================================
; g4_vulkan.asm — Pure x86-64 NASM Vulkan 1.3 Engine for Gemma 4 E4B
;                 (32K context, B=1..8 batched decode/prefill, Host-RAM PLE,
;                  Q4_0 GPU weights, Q8_0 SWA+Global KV-cache with KV sharing)
; Zero C, zero libc — libvulkan.so.1 via PLT + shared/syscalls.asm
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "g4_constants.inc"

extern sys_openat_ro
extern sys_close
extern sys_fstat
extern sys_mmap_file
extern sys_munmap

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
extern vkCmdBindPipeline
extern vkCmdBindDescriptorSets
extern vkCmdPushConstants
extern vkCmdDispatch
extern vkCmdPipelineBarrier
extern vkCmdCopyBuffer

global g_ctx
global g_g4
global g4_model_init
global g4_model_free
global g4_vk_init
global g4_vk_free
global g4_vk_step_batch

%macro ZERO_MEM 2
    lea     rdi, [%1]
    xor     eax, eax
    mov     ecx, %2
    rep     stosb
%endmacro

section .text

; ============================================================================
; int64 g4_model_init(const char *path [rdi], uint64 total_ctx [rsi], uint64 n_slots [rdx])
; ============================================================================
g4_model_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, STAT_SIZE + 8

    mov     r12, rdi                    ; path
    mov     r13, rsi                    ; total_ctx
    mov     r14, rdx                    ; n_slots
    test    r13, r13
    jnz     .ctx_ok
    mov     r13, G4_DEFAULT_TOTAL_CTX
.ctx_ok:
    test    r14, r14
    jnz     .slots_ok
    mov     r14, 1
.slots_ok:
    cmp     r14, G4_MAX_BATCH
    jbe     .slots_cap
    mov     r14, G4_MAX_BATCH
.slots_cap:

    ; Open file
    mov     rdi, r12
    call    sys_openat_ro
    test    rax, rax
    js      .err_open
    mov     ebp, eax                    ; fd

    ; fstat
    mov     edi, ebp
    mov     rsi, rsp
    call    sys_fstat
    test    rax, rax
    js      .err_close
    mov     r15, [rsp + STAT_ST_SIZE]
    cmp     r15, G4_HEADER_BYTES + 42 * G4L_SIZE
    jb      .err_close

    ; mmap(size [rdi], fd [rsi])
    mov     rdi, r15
    mov     esi, ebp
    call    sys_mmap_file
    test    rax, rax
    js      .err_close
    mov     r12, rax                    ; mmap base

    ; Close fd (mapping stays valid)
    mov     edi, ebp
    call    sys_close

    ; Validate magic & version
    cmp     dword [r12 + G4H_MAGIC], G4_MAGIC
    jne     .err_unmap
    cmp     dword [r12 + G4H_VERSION], G4_VERSION
    jne     .err_unmap

    ; Populate g_g4
    lea     rbx, [g_g4]
    mov     [rbx + G4S_MMAP_BASE], r12
    mov     [rbx + G4S_MMAP_SIZE], r15
    lea     rax, [r12 + G4_HEADER_BYTES]
    mov     [rbx + G4S_LAYER_DESCS], rax

    mov     rax, [r12 + G4H_OFF_GPU_BASE]
    add     rax, r12
    mov     [rbx + G4S_GPU_SRC_PTR], rax
    mov     rax, [r12 + G4H_GPU_WEIGHTS_BYTES]
    mov     [rbx + G4S_GPU_BYTES], rax

    mov     rax, [r12 + G4H_OFF_PLE_HOST]
    add     rax, r12
    mov     [rbx + G4S_PLE_HOST_PTR], rax
    mov     rax, [r12 + G4H_PLE_HOST_BYTES]
    mov     [rbx + G4S_PLE_HOST_BYTES], rax

    mov     [rbx + G4S_N_SLOTS], r14
    mov     [rbx + G4S_TOTAL_CTX], r13

    ; cap_full = total_ctx / n_slots
    mov     rax, r13
    xor     edx, edx
    div     r14
    mov     [rbx + G4S_CAP_FULL], rax
    mov     rcx, rax                    ; cap_full

    ; swa_seq_stride_w = 2 * 2 * 512 * 68 = 139264
    mov     rax, 139264
    mov     [rbx + G4S_SWA_SEQ_STRIDE_W], rax
    ; full_seq_stride_w = 2 * 2 * cap_full * 136 = cap_full * 544
    imul    rax, rcx, 544
    mov     [rbx + G4S_FULL_SEQ_STRIDE_W], rax
    mov     r8, rax                     ; full_seq_stride_w

    ; full_kv_base_w = 20 * n_slots * 139264
    imul    rax, r14, 20
    imul    rax, 139264
    mov     [rbx + G4S_FULL_KV_BASE_W], rax
    mov     r9, rax

    ; kv_total_words = full_kv_base_w + 4 * n_slots * full_seq_stride_w
    imul    rax, r14, 4
    imul    rax, r8
    add     rax, r9
    shl     rax, 2                      ; bytes
    mov     [rbx + G4S_KV_TOTAL_BYTES], rax

    ; Cache model header fields
    mov     rax, [r12 + G4H_W_EMB]
    mov     [rbx + G4S_W_EMB], rax
    mov     rax, [r12 + G4H_W_PLE_PROJ]
    mov     [rbx + G4S_W_PLE_PROJ], rax
    mov     rax, [r12 + G4H_W_OUT_NORM]
    mov     [rbx + G4S_W_OUT_NORM], rax
    mov     rax, [r12 + G4H_W_PLE_NORM]
    mov     [rbx + G4S_W_PLE_NORM], rax
    mov     rax, [r12 + G4H_W_INV_SWA]
    mov     [rbx + G4S_W_INV_SWA], rax
    mov     rax, [r12 + G4H_W_INV_FULL]
    mov     [rbx + G4S_W_INV_FULL], rax

    mov     eax, [r12 + G4H_RMS_EPS]
    mov     [rbx + G4S_RMS_EPS], eax
    mov     eax, [r12 + G4H_SQRT_DIM]
    mov     [rbx + G4S_SQRT_DIM], eax
    mov     dword [rbx + G4S_INV_SQRT_DIM], 0x3CA1A537  ; 1.0 / sqrt(2560)
    mov     eax, [r12 + G4H_BOS_ID]
    mov     [rbx + G4S_BOS_ID], eax
    mov     eax, [r12 + G4H_EOS_ID]
    mov     [rbx + G4S_EOS_ID], eax
    mov     eax, [r12 + G4H_N_LAYERS]
    mov     [rbx + G4S_N_LAYERS], eax

    ; Populate g_ctx for shared/tokenizer.asm
    lea     rbp, [g_ctx]
    mov     [rbp + CTX_MMAP_BASE], r12
    mov     [rbp + CTX_MMAP_SIZE], r15
    mov     eax, [r12 + G4H_VOCAB_SIZE]
    mov     [rbp + CTX_VOCAB_SIZE], rax
    mov     eax, [r12 + G4H_HT_MASK]
    mov     [rbp + CTX_HT_MASK], rax
    mov     eax, [r12 + G4H_EOS_ID]
    mov     [rbp + CTX_EOS_1], rax
    mov     qword [rbp + CTX_EOS_2], 106 ; <end_of_turn>

    mov     rax, [r12 + G4H_OFF_TOK]
    lea     r9, [r12 + rax]             ; tok_base
    mov     rcx, [r9 + TOKH_OFF_B2T]
    lea     rax, [r9 + rcx]
    mov     [rbp + CTX_B2T_PTR], rax
    mov     rcx, [r9 + TOKH_OFF_OFFSETS]
    lea     rax, [r9 + rcx]
    mov     [rbp + CTX_TOK_OFFS_PTR], rax
    mov     rcx, [r9 + TOKH_OFF_BYTES]
    lea     rax, [r9 + rcx]
    mov     [rbp + CTX_TOK_BYTES_PTR], rax
    mov     rcx, [r9 + TOKH_OFF_HT]
    lea     rax, [r9 + rcx]
    mov     [rbp + CTX_HT_PTR], rax

    xor     eax, eax
    jmp     .ret

.err_unmap:
    mov     rdi, r12
    mov     rsi, r15
    call    sys_munmap
    mov     rax, -3
    jmp     .ret
.err_close:
    mov     edi, ebp
    call    sys_close
    mov     rax, -2
    jmp     .ret
.err_open:
    mov     rax, -1
.ret:
    add     rsp, STAT_SIZE + 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; void g4_model_free(void)
; ============================================================================
g4_model_free:
    lea     rax, [g_g4]
    mov     rdi, [rax + G4S_MMAP_BASE]
    test    rdi, rdi
    jz      .done
    mov     rsi, [rax + G4S_MMAP_SIZE]
    mov     qword [rax + G4S_MMAP_BASE], 0
    jmp     sys_munmap
.done:
    ret

; ============================================================================
; Helper: g4_find_mem_type(type_bits [edi], req_flags [esi], alloc_size [rdx]) -> int32
; ============================================================================
g4_find_mem_type:
    push    rbx
    lea     rbx, [g_vk_mem_props]
    mov     ecx, [rbx + VK_MEM_PROPS_TYPE_COUNT]
    mov     r11d, [rbx + VK_MEM_PROPS_HEAP_COUNT]
    mov     r8, rdx                     ; alloc_size
    xor     eax, eax
.loop:
    cmp     eax, ecx
    jge     .not_found
    bt      edi, eax
    jnc     .next
    mov     r10d, [rbx + VK_MEM_PROPS_TYPES + rax * 8]
    and     r10d, esi
    cmp     r10d, esi
    jne     .next
    mov     r9d, [rbx + VK_MEM_PROPS_TYPES + rax * 8 + VK_MEM_TYPE_HEAP_IDX]
    cmp     r9d, r11d
    jae     .next
    shl     r9, 4                       ; heap_idx * sizeof(VkMemoryHeap)
    cmp     [rbx + VK_MEM_PROPS_HEAPS + r9 + VK_MEM_HEAP_SIZE_OFF], r8
    jb      .next
    jmp     .found
.next:
    inc     eax
    jmp     .loop
.not_found:
    mov     eax, -1
.found:
    pop     rbx
    ret

; ============================================================================
; Helper: g4_create_buffer(size [rdi], usage [esi], mem_flags [edx],
;                          out_buf [rcx], out_mem [r8]) -> int64 (0=ok)
; ============================================================================
g4_create_buffer:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 136                    ; 56(buf_ci) + 24(mem_req) + 32(mem_alloc) + 24 pad

    mov     r12, rdi                    ; size
    mov     r13d, esi                   ; usage
    mov     r14d, edx                   ; mem_flags
    mov     r15, rcx                    ; out_buf
    mov     rbp, r8                     ; out_mem
    lea     rbx, [g_g4]

    ; VkBufferCreateInfo at rsp+0
    ZERO_MEM rsp, VK_BUF_CI_SIZE
    mov     dword [rsp + VK_BUF_CI_STYPE], VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO
    mov     [rsp + VK_BUF_CI_BUF_SIZE], r12
    mov     [rsp + VK_BUF_CI_USAGE], r13d
    mov     dword [rsp + VK_BUF_CI_SHARING_MODE], VK_SHARING_MODE_EXCLUSIVE

    mov     rdi, [rbx + G4S_DEVICE]
    mov     rsi, rsp
    xor     edx, edx
    mov     rcx, r15
    call    vkCreateBuffer wrt ..plt
    test    eax, eax
    jnz     .fail

    ; vkGetBufferMemoryRequirements -> rsp+64
    mov     rdi, [rbx + G4S_DEVICE]
    mov     rsi, [r15]
    lea     rdx, [rsp + 64]
    call    vkGetBufferMemoryRequirements wrt ..plt

    ; Find memory type (verifying heapSize >= alloc_size)
    mov     edi, [rsp + 64 + VK_MEM_REQ_TYPE_BITS]
    mov     esi, r14d
    mov     rdx, [rsp + 64 + VK_MEM_REQ_ALLOC_SIZE]
    call    g4_find_mem_type
    test    eax, eax
    js      .fail
    mov     r13d, eax

    ; VkMemoryAllocateInfo at rsp+96
    ZERO_MEM rsp + 96, VK_MEM_ALLOC_SIZE
    mov     dword [rsp + 96 + VK_MEM_ALLOC_STYPE], VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO
    mov     rax, [rsp + 64 + VK_MEM_REQ_ALLOC_SIZE]
    mov     [rsp + 96 + VK_MEM_ALLOC_ALLOC_SIZE], rax
    mov     [rsp + 96 + VK_MEM_ALLOC_TYPE_IDX], r13d

    mov     rdi, [rbx + G4S_DEVICE]
    lea     rsi, [rsp + 96]
    xor     edx, edx
    mov     rcx, rbp
    call    vkAllocateMemory wrt ..plt
    test    eax, eax
    jnz     .fail

    ; Bind buffer memory
    mov     rdi, [rbx + G4S_DEVICE]
    mov     rsi, [r15]
    mov     rdx, [rbp]
    xor     ecx, ecx
    call    vkBindBufferMemory wrt ..plt
    test    eax, eax
    jnz     .fail

    xor     eax, eax
    jmp     .done
.fail:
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

; Clean barrier helper: g4_barrier_compute(cmd [rdi])
g4_barrier_compute:
    sub     rsp, 72                     ; 32B stack args + 24B barrier + 16B align
    mov     dword [rsp + 32 + VK_MEM_BARRIER_STYPE], VK_STRUCTURE_TYPE_MEMORY_BARRIER
    mov     qword [rsp + 32 + 8], 0
    mov     dword [rsp + 32 + VK_MEM_BARRIER_SRC_ACCESS], VK_ACCESS_SHADER_WRITE_BIT
    mov     dword [rsp + 32 + VK_MEM_BARRIER_DST_ACCESS], VK_ACCESS_SHADER_RW_BITS

    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    xor     ecx, ecx
    mov     r8d, 1
    lea     r9, [rsp + 32]
    mov     qword [rsp + 0], 0
    mov     qword [rsp + 8], 0
    mov     qword [rsp + 16], 0
    mov     qword [rsp + 24], 0
    call    vkCmdPipelineBarrier wrt ..plt
    add     rsp, 72
    ret

; Clean transfer->compute barrier: g4_barrier_xfer_to_compute(cmd [rdi])
g4_barrier_xfer_to_compute:
    sub     rsp, 72
    mov     dword [rsp + 32 + VK_MEM_BARRIER_STYPE], VK_STRUCTURE_TYPE_MEMORY_BARRIER
    mov     qword [rsp + 32 + 8], 0
    mov     dword [rsp + 32 + VK_MEM_BARRIER_SRC_ACCESS], VK_ACCESS_TRANSFER_WRITE_BIT
    mov     dword [rsp + 32 + VK_MEM_BARRIER_DST_ACCESS], VK_ACCESS_SHADER_RW_BITS

    mov     esi, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     edx, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    xor     ecx, ecx
    mov     r8d, 1
    lea     r9, [rsp + 32]
    mov     qword [rsp + 0], 0
    mov     qword [rsp + 8], 0
    mov     qword [rsp + 16], 0
    mov     qword [rsp + 24], 0
    call    vkCmdPipelineBarrier wrt ..plt
    add     rsp, 72
    ret

; ============================================================================
; Helper: g4_submit_and_wait(cmd [rdi]) -> int64
; ============================================================================
g4_submit_and_wait:
    push    rbx
    push    r12
    sub     rsp, 88                     ; 72B submit_info + 8B cmd_ptr + 8B align
    mov     r12, rdi
    lea     rbx, [g_g4]

    mov     rdi, [rbx + G4S_DEVICE]
    mov     esi, 1
    lea     rdx, [rbx + G4S_FENCE]
    call    vkResetFences wrt ..plt

    ZERO_MEM rsp, VK_SUBMIT_INFO_SIZE
    mov     dword [rsp + VK_SUBMIT_INFO_STYPE], VK_STRUCTURE_TYPE_SUBMIT_INFO
    mov     dword [rsp + VK_SUBMIT_INFO_CMD_COUNT], 1
    mov     [rsp + 72], r12
    lea     rax, [rsp + 72]
    mov     [rsp + VK_SUBMIT_INFO_P_CMDS], rax

    mov     rdi, [rbx + G4S_QUEUE]
    mov     esi, 1
    mov     rdx, rsp
    mov     rcx, [rbx + G4S_FENCE]
    call    vkQueueSubmit wrt ..plt
    test    eax, eax
    jnz     .fail

    mov     rdi, [rbx + G4S_DEVICE]
    mov     esi, 1
    lea     rdx, [rbx + G4S_FENCE]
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
; Helper: g4_create_pipeline(spv_ptr [rdi], spv_size [rsi], pipe_idx [edx]) -> int64
; ============================================================================
g4_create_pipeline:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 168                    ; 40(sm_ci) + 96(cp_ci) + 8(sm) + 24 pad

    mov     r12, rdi                    ; spv_ptr
    mov     r13, rsi                    ; spv_size
    mov     r14d, edx                   ; pipe_idx
    lea     rbx, [g_g4]

    ; VkShaderModuleCreateInfo at rsp+0
    ZERO_MEM rsp, VK_SM_CI_SIZE
    mov     dword [rsp + VK_SM_CI_STYPE], VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO
    mov     [rsp + VK_SM_CI_CODE_SIZE], r13
    mov     [rsp + VK_SM_CI_P_CODE], r12

    mov     rdi, [rbx + G4S_DEVICE]
    mov     rsi, rsp
    xor     edx, edx
    lea     rcx, [rsp + 144]            ; shader module handle
    call    vkCreateShaderModule wrt ..plt
    test    eax, eax
    jnz     .fail

    ; VkComputePipelineCreateInfo at rsp+48
    ZERO_MEM rsp + 48, VK_CP_CI_SIZE
    mov     dword [rsp + 48 + VK_CP_CI_STYPE], VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO
    mov     dword [rsp + 48 + VK_CP_CI_STAGE + VK_PSTAGE_CI_STYPE], VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO
    mov     dword [rsp + 48 + VK_CP_CI_STAGE + VK_PSTAGE_CI_STAGE], VK_SHADER_STAGE_COMPUTE_BIT
    mov     rax, [rsp + 144]
    mov     [rsp + 48 + VK_CP_CI_STAGE + VK_PSTAGE_CI_MODULE], rax
    lea     rax, [str_main]
    mov     [rsp + 48 + VK_CP_CI_STAGE + VK_PSTAGE_CI_P_NAME], rax
    mov     rax, [rbx + G4S_PLAYOUT]
    mov     [rsp + 48 + VK_CP_CI_LAYOUT], rax

    mov     rdi, [rbx + G4S_DEVICE]
    xor     esi, esi                    ; pipelineCache = NULL
    mov     edx, 1
    lea     rcx, [rsp + 48]
    xor     r8d, r8d                    ; pAllocator = NULL
    lea     r9, [rbx + G4S_PIPELINES + r14 * 8]
    call    vkCreateComputePipelines wrt ..plt
    mov     r12d, eax

    ; Destroy shader module
    mov     rdi, [rbx + G4S_DEVICE]
    mov     rsi, [rsp + 144]
    xor     edx, edx
    call    vkDestroyShaderModule wrt ..plt

    test    r12d, r12d
    jnz     .fail
    xor     eax, eax
    jmp     .done
.fail:
    mov     rax, -1
.done:
    add     rsp, 168
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; int64 g4_vk_init(void)
; Initializes Vulkan 1.3, creates buffers, uploads GPU weights, builds 8 pipelines.
; ============================================================================
g4_vk_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 1024 + 8               ; scratch structs, 16B aligned

    lea     rbx, [g_g4]

    ; 1. vkCreateInstance
    ZERO_MEM rsp, VK_APP_INFO_SIZE
    mov     dword [rsp + VK_APP_INFO_STYPE], VK_STRUCTURE_TYPE_APPLICATION_INFO
    mov     dword [rsp + VK_APP_INFO_API_VERSION], VK_API_VERSION_1_3

    ZERO_MEM rsp + 64, VK_INST_CI_SIZE
    mov     dword [rsp + 64 + VK_INST_CI_STYPE], VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO
    mov     [rsp + 64 + VK_INST_CI_P_APP_INFO], rsp

    lea     rdi, [rsp + 64]
    xor     esi, esi
    lea     rdx, [rbx + G4S_INSTANCE]
    call    vkCreateInstance wrt ..plt
    test    eax, eax
    jnz     .fail

    ; 2. Enumerate physical devices (pick first discrete GPU or device 0)
    mov     dword [rsp + 128], G4_MAX_PHYS_DEVS
    mov     rdi, [rbx + G4S_INSTANCE]
    lea     rsi, [rsp + 128]
    lea     rdx, [rsp + 144]
    call    vkEnumeratePhysicalDevices wrt ..plt
    test    eax, eax
    jnz     .fail
    mov     eax, [rsp + 128]
    test    eax, eax
    jz      .fail
    mov     rax, [rsp + 144]
    mov     [rbx + G4S_PHYS_DEV], rax

    ; Memory properties
    mov     rdi, [rbx + G4S_PHYS_DEV]
    lea     rsi, [g_vk_mem_props]
    call    vkGetPhysicalDeviceMemoryProperties wrt ..plt

    ; Queue family properties
    mov     dword [rsp + 128], G4_MAX_QUEUE_FAMS
    mov     rdi, [rbx + G4S_PHYS_DEV]
    lea     rsi, [rsp + 128]
    lea     rdx, [rsp + 144]
    call    vkGetPhysicalDeviceQueueFamilyProperties wrt ..plt

    ; Prefer dedicated Async Compute queue family (COMPUTE && !GRAPHICS, e.g. ACE Family 1)
    ; with fallback to first queue family supporting COMPUTE_BIT.
    mov     ecx, [rsp + 128]
    xor     eax, eax
    mov     r12d, -1                    ; fallback first compute-capable family
.qf_loop:
    cmp     eax, ecx
    jge     .qf_done
    imul    rdx, rax, VK_QFP_SIZE
    mov     edx, [rsp + 144 + rdx + VK_QFP_QUEUE_FLAGS]
    test    edx, VK_QUEUE_COMPUTE_BIT
    jz      .qf_next
    cmp     r12d, -1
    jne     .qf_check_ace
    mov     r12d, eax
.qf_check_ace:
    test    edx, VK_QUEUE_GRAPHICS_BIT
    jz      .qf_found                   ; dedicated async compute (ACE)
.qf_next:
    inc     eax
    jmp     .qf_loop
.qf_done:
    test    r12d, r12d
    js      .fail
    mov     eax, r12d
.qf_found:
    mov     [rbx + G4S_QF_IDX], rax

    ; 3. vkCreateDevice: attempt VK_KHR_global_priority (HIGH=512), fallback cleanly to normal priority
    mov     dword [rsp + 0], 0x3F800000 ; queue priority = 1.0f
    lea     rax, [str_ext_global_prio]
    mov     [rsp + 8], rax              ; ppEnabledExtensionNames[0]

    ZERO_MEM rsp + 144, VK_QUEUE_GLOBAL_PRIO_CI_SIZE
    mov     dword [rsp + 144 + VK_QUEUE_GLOBAL_PRIO_CI_STYPE], VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR
    mov     dword [rsp + 144 + VK_QUEUE_GLOBAL_PRIO_CI_PRIO], VK_QUEUE_GLOBAL_PRIORITY_HIGH_KHR

    ZERO_MEM rsp + 16, VK_DEV_QUEUE_CI_SIZE
    mov     dword [rsp + 16 + VK_DEV_QUEUE_CI_STYPE], VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO
    lea     rax, [rsp + 144]
    mov     [rsp + 16 + VK_DEV_QUEUE_CI_PNEXT], rax
    mov     eax, [rbx + G4S_QF_IDX]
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

    mov     rdi, [rbx + G4S_PHYS_DEV]
    lea     rsi, [rsp + 64]
    xor     edx, edx
    lea     rcx, [rbx + G4S_DEVICE]
    call    vkCreateDevice wrt ..plt
    test    eax, eax
    jz      .dev_ok

    ; Fallback: retry without VK_KHR_global_priority (e.g. VK_ERROR_NOT_PERMITTED_KHR)
    mov     qword [rsp + 16 + VK_DEV_QUEUE_CI_PNEXT], 0
    mov     dword [rsp + 64 + VK_DEV_CI_EXT_COUNT], 0
    mov     qword [rsp + 64 + VK_DEV_CI_PP_EXT_NAMES], 0
    mov     rdi, [rbx + G4S_PHYS_DEV]
    lea     rsi, [rsp + 64]
    xor     edx, edx
    lea     rcx, [rbx + G4S_DEVICE]
    call    vkCreateDevice wrt ..plt
    test    eax, eax
    jnz     .fail
.dev_ok:

    mov     rdi, [rbx + G4S_DEVICE]
    mov     esi, [rbx + G4S_QF_IDX]
    xor     edx, edx
    lea     rcx, [rbx + G4S_QUEUE]
    call    vkGetDeviceQueue wrt ..plt

    ; 4. Command pool, 2 static command buffers (PREFILL + DECODE), fence
    ZERO_MEM rsp, VK_CMD_POOL_CI_SIZE
    mov     dword [rsp + VK_CMD_POOL_CI_STYPE], VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO
    mov     dword [rsp + VK_CMD_POOL_CI_FLAGS], VK_COMMAND_POOL_CREATE_RESET_CMD_BUF_BIT
    mov     eax, [rbx + G4S_QF_IDX]
    mov     [rsp + VK_CMD_POOL_CI_QF_IDX], eax

    mov     rdi, [rbx + G4S_DEVICE]
    mov     rsi, rsp
    xor     edx, edx
    lea     rcx, [rbx + G4S_CMD_POOL]
    call    vkCreateCommandPool wrt ..plt
    test    eax, eax
    jnz     .fail

    ZERO_MEM rsp, VK_CMD_BUF_AI_SIZE
    mov     dword [rsp + VK_CMD_BUF_AI_STYPE], VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO
    mov     rax, [rbx + G4S_CMD_POOL]
    mov     [rsp + VK_CMD_BUF_AI_POOL], rax
    mov     dword [rsp + VK_CMD_BUF_AI_LEVEL], VK_COMMAND_BUFFER_LEVEL_PRIMARY
    mov     dword [rsp + VK_CMD_BUF_AI_COUNT], 2

    mov     rdi, [rbx + G4S_DEVICE]
    mov     rsi, rsp
    lea     rdx, [rbx + G4S_CMD_PREFILL]
    call    vkAllocateCommandBuffers wrt ..plt
    test    eax, eax
    jnz     .fail
    mov     dword [rbx + G4S_REC_BATCH_PRE], 0
    mov     dword [rbx + G4S_REC_BATCH_DEC], 0

    ZERO_MEM rsp, VK_FENCE_CI_SIZE
    mov     dword [rsp + VK_FENCE_CI_STYPE], VK_STRUCTURE_TYPE_FENCE_CREATE_INFO
    mov     rdi, [rbx + G4S_DEVICE]
    mov     rsi, rsp
    xor     edx, edx
    lea     rcx, [rbx + G4S_FENCE]
    call    vkCreateFence wrt ..plt
    test    eax, eax
    jnz     .fail

    ; 5. Allocate GPU buffers
    ; 5a. weights_buf (DEVICE_LOCAL)
    mov     rdi, [rbx + G4S_GPU_BYTES]
    mov     esi, VK_BUF_USAGE_WEIGHTS
    mov     edx, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
    lea     rcx, [rbx + G4S_WEIGHTS_BUF]
    lea     r8, [rbx + G4S_WEIGHTS_MEM]
    call    g4_create_buffer
    test    rax, rax
    js      .fail

    ; 5b. arena_buf (DEVICE_LOCAL)
    mov     rdi, ARENA_TOTAL_BYTES
    mov     esi, VK_BUF_USAGE_ARENA
    mov     edx, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
    lea     rcx, [rbx + G4S_ARENA_BUF]
    lea     r8, [rbx + G4S_ARENA_MEM]
    call    g4_create_buffer
    test    rax, rax
    js      .fail

    ; 5c. readback_buf (HOST_VISIBLE | HOST_COHERENT)
    mov     rdi, 4096
    mov     esi, VK_BUF_USAGE_READBACK
    mov     edx, VK_MEMORY_HOST_VIS_COH
    lea     rcx, [rbx + G4S_READBACK_BUF]
    lea     r8, [rbx + G4S_READBACK_MEM]
    call    g4_create_buffer
    test    rax, rax
    js      .fail

    mov     rdi, [rbx + G4S_DEVICE]
    mov     rsi, [rbx + G4S_READBACK_MEM]
    xor     edx, edx
    mov     rcx, 4096
    xor     r8d, r8d
    lea     r9, [rbx + G4S_READBACK_PTR]
    call    vkMapMemory wrt ..plt
    test    eax, eax
    jnz     .fail

    ; 5d. kv_buf (DEVICE_LOCAL)
    mov     rdi, [rbx + G4S_KV_TOTAL_BYTES]
    mov     esi, VK_BUF_USAGE_KV
    mov     edx, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
    lea     rcx, [rbx + G4S_KV_BUF]
    lea     r8, [rbx + G4S_KV_MEM]
    call    g4_create_buffer
    test    rax, rax
    js      .fail

    ; 5e. xfer_buf (HOST_VISIBLE | HOST_COHERENT, 1 MiB)
    mov     rdi, G4_XFER_BUF_BYTES
    mov     esi, VK_BUF_USAGE_XFER
    mov     edx, VK_MEMORY_HOST_VIS_COH
    lea     rcx, [rbx + G4S_XFER_BUF]
    lea     r8, [rbx + G4S_XFER_MEM]
    call    g4_create_buffer
    test    rax, rax
    js      .fail

    mov     rdi, [rbx + G4S_DEVICE]
    mov     rsi, [rbx + G4S_XFER_MEM]
    xor     edx, edx
    mov     rcx, G4_XFER_BUF_BYTES
    xor     r8d, r8d
    lea     r9, [rbx + G4S_XFER_PTR]
    call    vkMapMemory wrt ..plt
    test    eax, eax
    jnz     .fail

    ; Total VRAM accounted
    mov     rax, [rbx + G4S_GPU_BYTES]
    add     rax, ARENA_TOTAL_BYTES
    add     rax, [rbx + G4S_KV_TOTAL_BYTES]
    mov     [rbx + G4S_VRAM_TOTAL_BYTES], rax

    ; 6. Upload GPU weights in 64 MiB staging chunks
    mov     rdi, G4_STAGING_CHUNK_BYTES
    mov     esi, VK_BUF_USAGE_STAGING
    mov     edx, VK_MEMORY_HOST_VIS_COH
    lea     rcx, [rsp + 0]              ; staging_buf
    lea     r8, [rsp + 8]               ; staging_mem
    call    g4_create_buffer
    test    rax, rax
    js      .fail

    mov     rdi, [rbx + G4S_DEVICE]
    mov     rsi, [rsp + 8]
    xor     edx, edx
    mov     rcx, G4_STAGING_CHUNK_BYTES
    xor     r8d, r8d
    lea     r9, [rsp + 16]              ; staging_ptr
    call    vkMapMemory wrt ..plt
    test    eax, eax
    jnz     .fail

    xor     r12, r12                    ; offset = 0
    mov     r13, [rbx + G4S_GPU_BYTES]
.upload_loop:
    cmp     r12, r13
    jae     .upload_done
    mov     r14, r13
    sub     r14, r12
    cmp     r14, G4_STAGING_CHUNK_BYTES
    jbe     .chunk_ok
    mov     r14, G4_STAGING_CHUNK_BYTES
.chunk_ok:
    ; memcpy staging_ptr <- gpu_src_ptr + r12 (r14 bytes, multiple of 64)
    mov     rdi, [rsp + 16]
    mov     rsi, [rbx + G4S_GPU_SRC_PTR]
    add     rsi, r12
    mov     rcx, r14
    shr     rcx, 3
    rep     movsq

    ; Begin cmd buffer (reuse G4S_CMD_PREFILL during init; REC_BATCH_PRE remains 0)
    mov     rdi, [rbx + G4S_CMD_PREFILL]
    xor     esi, esi
    call    vkResetCommandBuffer wrt ..plt

    ZERO_MEM rsp + 32, VK_CMD_BUF_BI_SIZE
    mov     dword [rsp + 32 + VK_CMD_BUF_BI_STYPE], VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
    mov     dword [rsp + 32 + VK_CMD_BUF_BI_FLAGS], VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    mov     rdi, [rbx + G4S_CMD_PREFILL]
    lea     rsi, [rsp + 32]
    call    vkBeginCommandBuffer wrt ..plt

    mov     qword [rsp + 64 + VK_BUF_COPY_SRC_OFF], 0
    mov     [rsp + 64 + VK_BUF_COPY_DST_OFF], r12
    mov     [rsp + 64 + VK_BUF_COPY_COPY_SIZE], r14
    mov     rdi, [rbx + G4S_CMD_PREFILL]
    mov     rsi, [rsp + 0]              ; staging_buf
    mov     rdx, [rbx + G4S_WEIGHTS_BUF]
    mov     ecx, 1
    lea     r8, [rsp + 64]
    call    vkCmdCopyBuffer wrt ..plt

    mov     rdi, [rbx + G4S_CMD_PREFILL]
    call    vkEndCommandBuffer wrt ..plt

    mov     rdi, [rbx + G4S_CMD_PREFILL]
    call    g4_submit_and_wait
    test    rax, rax
    js      .fail

    add     r12, r14
    jmp     .upload_loop

.upload_done:
    mov     rdi, [rbx + G4S_DEVICE]
    mov     rsi, [rsp + 8]
    call    vkUnmapMemory wrt ..plt
    mov     rdi, [rbx + G4S_DEVICE]
    mov     rsi, [rsp + 0]
    xor     edx, edx
    call    vkDestroyBuffer wrt ..plt
    mov     rdi, [rbx + G4S_DEVICE]
    mov     rsi, [rsp + 8]
    xor     edx, edx
    call    vkFreeMemory wrt ..plt

    ; 7. Descriptor set layout (4 SSBO bindings: 0,1,2,3)
    ZERO_MEM rsp, 4 * VK_DSL_BIND_SIZE
    xor     ecx, ecx
.dsl_loop:
    imul    rax, rcx, VK_DSL_BIND_SIZE
    mov     [rsp + rax + VK_DSL_BIND_BINDING], ecx
    mov     dword [rsp + rax + VK_DSL_BIND_TYPE], VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
    mov     dword [rsp + rax + VK_DSL_BIND_COUNT], 1
    mov     dword [rsp + rax + VK_DSL_BIND_STAGES], VK_SHADER_STAGE_COMPUTE_BIT
    inc     ecx
    cmp     ecx, G4_NUM_BINDINGS
    jb      .dsl_loop

    ZERO_MEM rsp + 128, VK_DSL_CI_SIZE
    mov     dword [rsp + 128 + VK_DSL_CI_STYPE], VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO
    mov     dword [rsp + 128 + VK_DSL_CI_BIND_COUNT], G4_NUM_BINDINGS
    mov     [rsp + 128 + VK_DSL_CI_P_BINDINGS], rsp

    mov     rdi, [rbx + G4S_DEVICE]
    lea     rsi, [rsp + 128]
    xor     edx, edx
    lea     rcx, [rbx + G4S_DSL]
    call    vkCreateDescriptorSetLayout wrt ..plt
    test    eax, eax
    jnz     .fail

    ; Descriptor pool
    mov     dword [rsp + 0 + VK_DP_SIZE_TYPE], VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
    mov     dword [rsp + 0 + VK_DP_SIZE_COUNT], G4_NUM_BINDINGS
    ZERO_MEM rsp + 16, VK_DP_CI_SIZE
    mov     dword [rsp + 16 + VK_DP_CI_STYPE], VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO
    mov     dword [rsp + 16 + VK_DP_CI_MAX_SETS], 1
    mov     dword [rsp + 16 + VK_DP_CI_POOL_SIZE_COUNT], 1
    mov     [rsp + 16 + VK_DP_CI_P_POOL_SIZES], rsp

    mov     rdi, [rbx + G4S_DEVICE]
    lea     rsi, [rsp + 16]
    xor     edx, edx
    lea     rcx, [rbx + G4S_DPOOL]
    call    vkCreateDescriptorPool wrt ..plt
    test    eax, eax
    jnz     .fail

    ; Allocate descriptor set
    ZERO_MEM rsp, VK_DS_AI_SIZE
    mov     dword [rsp + VK_DS_AI_STYPE], VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO
    mov     rax, [rbx + G4S_DPOOL]
    mov     [rsp + VK_DS_AI_POOL], rax
    mov     dword [rsp + VK_DS_AI_SET_COUNT], 1
    lea     rax, [rbx + G4S_DSL]
    mov     [rsp + VK_DS_AI_P_LAYOUTS], rax

    mov     rdi, [rbx + G4S_DEVICE]
    mov     rsi, rsp
    lea     rdx, [rbx + G4S_DSET]
    call    vkAllocateDescriptorSets wrt ..plt
    test    eax, eax
    jnz     .fail

    ; Update descriptor set (bindings 0=weights, 1=arena, 2=readback, 3=kv)
    mov     rax, [rbx + G4S_WEIGHTS_BUF]
    mov     [rsp + 0 + VK_DESC_BUF_INFO_BUFFER], rax
    mov     qword [rsp + 0 + VK_DESC_BUF_INFO_OFFSET], 0
    mov     qword [rsp + 0 + VK_DESC_BUF_INFO_RANGE], VK_WHOLE_SIZE

    mov     rax, [rbx + G4S_ARENA_BUF]
    mov     [rsp + 24 + VK_DESC_BUF_INFO_BUFFER], rax
    mov     qword [rsp + 24 + VK_DESC_BUF_INFO_OFFSET], 0
    mov     qword [rsp + 24 + VK_DESC_BUF_INFO_RANGE], VK_WHOLE_SIZE

    mov     rax, [rbx + G4S_READBACK_BUF]
    mov     [rsp + 48 + VK_DESC_BUF_INFO_BUFFER], rax
    mov     qword [rsp + 48 + VK_DESC_BUF_INFO_OFFSET], 0
    mov     qword [rsp + 48 + VK_DESC_BUF_INFO_RANGE], VK_WHOLE_SIZE

    mov     rax, [rbx + G4S_KV_BUF]
    mov     [rsp + 72 + VK_DESC_BUF_INFO_BUFFER], rax
    mov     qword [rsp + 72 + VK_DESC_BUF_INFO_OFFSET], 0
    mov     qword [rsp + 72 + VK_DESC_BUF_INFO_RANGE], VK_WHOLE_SIZE

    ZERO_MEM rsp + 128, 4 * VK_WRITE_DS_SIZE
    xor     ecx, ecx
.wds_loop:
    imul    rax, rcx, VK_WRITE_DS_SIZE
    add     rax, 128
    mov     dword [rsp + rax + VK_WRITE_DS_STYPE], VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET
    mov     rdx, [rbx + G4S_DSET]
    mov     [rsp + rax + VK_WRITE_DS_DST_SET], rdx
    mov     [rsp + rax + VK_WRITE_DS_DST_BINDING], ecx
    mov     dword [rsp + rax + VK_WRITE_DS_DESC_COUNT], 1
    mov     dword [rsp + rax + VK_WRITE_DS_DESC_TYPE], VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
    imul    rdx, rcx, VK_DESC_BUF_INFO_SIZE
    lea     r8, [rsp + rdx]
    mov     [rsp + rax + VK_WRITE_DS_P_BUF_INFO], r8
    inc     ecx
    cmp     ecx, G4_NUM_BINDINGS
    jb      .wds_loop

    mov     rdi, [rbx + G4S_DEVICE]
    mov     esi, G4_NUM_BINDINGS
    lea     rdx, [rsp + 128]
    xor     ecx, ecx
    xor     r8d, r8d
    call    vkUpdateDescriptorSets wrt ..plt

    ; 8. Pipeline layout (1 dsl, 64B push constants)
    mov     dword [rsp + 0 + VK_PC_RANGE_STAGES], VK_SHADER_STAGE_COMPUTE_BIT
    mov     dword [rsp + 0 + VK_PC_RANGE_OFFSET], 0
    mov     dword [rsp + 0 + VK_PC_RANGE_RANGE_SIZE], G4_PUSH_CONST_SIZE

    ZERO_MEM rsp + 16, VK_PL_CI_SIZE
    mov     dword [rsp + 16 + VK_PL_CI_STYPE], VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO
    mov     dword [rsp + 16 + VK_PL_CI_SET_LAYOUT_COUNT], 1
    lea     rax, [rbx + G4S_DSL]
    mov     [rsp + 16 + VK_PL_CI_P_SET_LAYOUTS], rax
    mov     dword [rsp + 16 + VK_PL_CI_PC_RANGE_COUNT], 1
    mov     [rsp + 16 + VK_PL_CI_P_PC_RANGES], rsp

    mov     rdi, [rbx + G4S_DEVICE]
    lea     rsi, [rsp + 16]
    xor     edx, edx
    lea     rcx, [rbx + G4S_PLAYOUT]
    call    vkCreatePipelineLayout wrt ..plt
    test    eax, eax
    jnz     .fail

    ; 9. Build all 8 compute pipelines
    lea     rdi, [spv_embed_q4]
    mov     rsi, spv_embed_q4_end - spv_embed_q4
    mov     edx, G4P_EMBED_Q4
    call    g4_create_pipeline
    test    rax, rax
    js      .fail

    lea     rdi, [spv_rmsnorm]
    mov     rsi, spv_rmsnorm_end - spv_rmsnorm
    mov     edx, G4P_RMSNORM
    call    g4_create_pipeline
    test    rax, rax
    js      .fail

    lea     rdi, [spv_ple_combine]
    mov     rsi, spv_ple_combine_end - spv_ple_combine
    mov     edx, G4P_PLE_COMBINE
    call    g4_create_pipeline
    test    rax, rax
    js      .fail

    lea     rdi, [spv_q4_gemm_b1]
    mov     rsi, spv_q4_gemm_b1_end - spv_q4_gemm_b1
    mov     edx, G4P_Q4_GEMM
    call    g4_create_pipeline
    test    rax, rax
    js      .fail

    lea     rdi, [spv_q4_gemm_b4]
    mov     rsi, spv_q4_gemm_b4_end - spv_q4_gemm_b4
    mov     edx, G4P_Q4_GEMM_B4
    call    g4_create_pipeline
    test    rax, rax
    js      .fail

    lea     rdi, [spv_q4_gemm_b8]
    mov     rsi, spv_q4_gemm_b8_end - spv_q4_gemm_b8
    mov     edx, G4P_Q4_GEMM_B8
    call    g4_create_pipeline
    test    rax, rax
    js      .fail

    lea     rdi, [spv_qk_rope_kv]
    mov     rsi, spv_qk_rope_kv_end - spv_qk_rope_kv
    mov     edx, G4P_QK_ROPE_KV
    call    g4_create_pipeline
    test    rax, rax
    js      .fail

    lea     rdi, [spv_gqa_attn]
    mov     rsi, spv_gqa_attn_end - spv_gqa_attn
    mov     edx, G4P_GQA_ATTN
    call    g4_create_pipeline
    test    rax, rax
    js      .fail

    lea     rdi, [spv_geglu]
    mov     rsi, spv_geglu_end - spv_geglu
    mov     edx, G4P_GEGLU
    call    g4_create_pipeline
    test    rax, rax
    js      .fail

    lea     rdi, [spv_argmax]
    mov     rsi, spv_argmax_end - spv_argmax
    mov     edx, G4P_ARGMAX
    call    g4_create_pipeline
    test    rax, rax
    js      .fail

    lea     rdi, [spv_lmhead_b1]
    mov     rsi, spv_lmhead_b1_end - spv_lmhead_b1
    mov     edx, G4P_LMHEAD_B1
    call    g4_create_pipeline
    test    rax, rax
    js      .fail

    lea     rdi, [spv_lmhead_b4]
    mov     rsi, spv_lmhead_b4_end - spv_lmhead_b4
    mov     edx, G4P_LMHEAD_B4
    call    g4_create_pipeline
    test    rax, rax
    js      .fail

    lea     rdi, [spv_lmhead_b8]
    mov     rsi, spv_lmhead_b8_end - spv_lmhead_b8
    mov     edx, G4P_LMHEAD_B8
    call    g4_create_pipeline
    test    rax, rax
    js      .fail

    xor     eax, eax
    jmp     .done
.fail:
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
; void g4_vk_free(void)
; Destroys all Vulkan resources in strict reverse creation order.
; ============================================================================
g4_vk_free:
    push    rbx
    push    r12
    push    r13
    lea     rbx, [g_g4]
    mov     r12, [rbx + G4S_DEVICE]
    test    r12, r12
    jz      .inst

    mov     rdi, r12
    call    vkDeviceWaitIdle wrt ..plt

    ; Unmap persistent host-visible mappings
    cmp     qword [rbx + G4S_XFER_PTR], 0
    je      .unmap_rb
    mov     rdi, r12
    mov     rsi, [rbx + G4S_XFER_MEM]
    call    vkUnmapMemory wrt ..plt
    mov     qword [rbx + G4S_XFER_PTR], 0
.unmap_rb:
    cmp     qword [rbx + G4S_READBACK_PTR], 0
    je      .destroy_pipes
    mov     rdi, r12
    mov     rsi, [rbx + G4S_READBACK_MEM]
    call    vkUnmapMemory wrt ..plt
    mov     qword [rbx + G4S_READBACK_PTR], 0

    ; Destroy all 13 compute pipelines
.destroy_pipes:
    xor     r13d, r13d
.pipe_loop:
    mov     rsi, [rbx + G4S_PIPELINES + r13 * 8]
    test    rsi, rsi
    jz      .pipe_next
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyPipeline wrt ..plt
    mov     qword [rbx + G4S_PIPELINES + r13 * 8], 0
.pipe_next:
    inc     r13d
    cmp     r13d, G4_NUM_PIPELINES
    jb      .pipe_loop

    ; Pipeline layout, descriptor pool, descriptor set layout
    mov     rsi, [rbx + G4S_PLAYOUT]
    test    rsi, rsi
    jz      .dpool
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyPipelineLayout wrt ..plt
    mov     qword [rbx + G4S_PLAYOUT], 0
.dpool:
    mov     rsi, [rbx + G4S_DPOOL]
    test    rsi, rsi
    jz      .dsl
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyDescriptorPool wrt ..plt
    mov     qword [rbx + G4S_DPOOL], 0
    mov     qword [rbx + G4S_DSET], 0
.dsl:
    mov     rsi, [rbx + G4S_DSL]
    test    rsi, rsi
    jz      .buf_xfer
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyDescriptorSetLayout wrt ..plt
    mov     qword [rbx + G4S_DSL], 0

    ; Destroy 5 buffers and free 5 device memories in reverse order
.buf_xfer:
    mov     rsi, [rbx + G4S_XFER_BUF]
    test    rsi, rsi
    jz      .mem_xfer
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyBuffer wrt ..plt
    mov     qword [rbx + G4S_XFER_BUF], 0
.mem_xfer:
    mov     rsi, [rbx + G4S_XFER_MEM]
    test    rsi, rsi
    jz      .buf_kv
    mov     rdi, r12
    xor     edx, edx
    call    vkFreeMemory wrt ..plt
    mov     qword [rbx + G4S_XFER_MEM], 0
.buf_kv:
    mov     rsi, [rbx + G4S_KV_BUF]
    test    rsi, rsi
    jz      .mem_kv
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyBuffer wrt ..plt
    mov     qword [rbx + G4S_KV_BUF], 0
.mem_kv:
    mov     rsi, [rbx + G4S_KV_MEM]
    test    rsi, rsi
    jz      .buf_rb
    mov     rdi, r12
    xor     edx, edx
    call    vkFreeMemory wrt ..plt
    mov     qword [rbx + G4S_KV_MEM], 0
.buf_rb:
    mov     rsi, [rbx + G4S_READBACK_BUF]
    test    rsi, rsi
    jz      .mem_rb
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyBuffer wrt ..plt
    mov     qword [rbx + G4S_READBACK_BUF], 0
.mem_rb:
    mov     rsi, [rbx + G4S_READBACK_MEM]
    test    rsi, rsi
    jz      .buf_arena
    mov     rdi, r12
    xor     edx, edx
    call    vkFreeMemory wrt ..plt
    mov     qword [rbx + G4S_READBACK_MEM], 0
.buf_arena:
    mov     rsi, [rbx + G4S_ARENA_BUF]
    test    rsi, rsi
    jz      .mem_arena
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyBuffer wrt ..plt
    mov     qword [rbx + G4S_ARENA_BUF], 0
.mem_arena:
    mov     rsi, [rbx + G4S_ARENA_MEM]
    test    rsi, rsi
    jz      .buf_weights
    mov     rdi, r12
    xor     edx, edx
    call    vkFreeMemory wrt ..plt
    mov     qword [rbx + G4S_ARENA_MEM], 0
.buf_weights:
    mov     rsi, [rbx + G4S_WEIGHTS_BUF]
    test    rsi, rsi
    jz      .mem_weights
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyBuffer wrt ..plt
    mov     qword [rbx + G4S_WEIGHTS_BUF], 0
.mem_weights:
    mov     rsi, [rbx + G4S_WEIGHTS_MEM]
    test    rsi, rsi
    jz      .fence
    mov     rdi, r12
    xor     edx, edx
    call    vkFreeMemory wrt ..plt
    mov     qword [rbx + G4S_WEIGHTS_MEM], 0

    ; Fence & command pool
.fence:
    mov     rsi, [rbx + G4S_FENCE]
    test    rsi, rsi
    jz      .cmd_pool
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyFence wrt ..plt
    mov     qword [rbx + G4S_FENCE], 0
.cmd_pool:
    mov     rsi, [rbx + G4S_CMD_POOL]
    test    rsi, rsi
    jz      .dev
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyCommandPool wrt ..plt
    mov     qword [rbx + G4S_CMD_POOL], 0
    mov     qword [rbx + G4S_CMD_PREFILL], 0
    mov     qword [rbx + G4S_CMD_DECODE], 0
    mov     dword [rbx + G4S_REC_BATCH_PRE], 0
    mov     dword [rbx + G4S_REC_BATCH_DEC], 0

.dev:
    mov     rdi, r12
    xor     esi, esi
    call    vkDestroyDevice wrt ..plt
    mov     qword [rbx + G4S_DEVICE], 0
    mov     qword [rbx + G4S_QUEUE], 0
.inst:
    mov     rdi, [rbx + G4S_INSTANCE]
    test    rdi, rdi
    jz      .done
    xor     esi, esi
    call    vkDestroyInstance wrt ..plt
    mov     qword [rbx + G4S_INSTANCE], 0
.done:
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; Pure AVX1-safe fp16 -> fp32 helper (no F16C):
;   input:  edi (uint16 bits)
;   output: xmm0 (float32)
; ============================================================================
g4_fp16_to_f32:
    mov     eax, edi
    and     eax, 0x8000
    shl     eax, 16                     ; sign bit at bit 31
    mov     ecx, edi
    shr     ecx, 10
    and     ecx, 0x1F                   ; exp5
    mov     edx, edi
    and     edx, 0x03FF                 ; mant10
    test    ecx, ecx
    jz      .zero_or_sub
    cmp     ecx, 31
    je      .inf_nan
    add     ecx, 112                    ; exp8 = exp5 + 127 - 15
    shl     ecx, 23
    shl     edx, 13
    or      eax, ecx
    or      eax, edx
    vmovd   xmm0, eax
    ret
.zero_or_sub:
    test    edx, edx
    jz      .ret_bits                   ; +/- 0.0
    ; Subnormal: convert edx * 2^-24
    vcvtsi2ss xmm0, xmm0, edx
    vmulss  xmm0, xmm0, [rel c_2_neg24]
    test    eax, eax
    jz      .sub_done
    vxorps  xmm0, xmm0, [rel c_sign_mask]
.sub_done:
    ret
.inf_nan:
    or      eax, 0x7F800000
    shl     edx, 13
    or      eax, edx
.ret_bits:
    vmovd   xmm0, eax
    ret

; ============================================================================
; void g4_dequant_ple_row(uint32 tok_id [edi], float *dst [rsi])
; Dequantizes 10,752 Q4_0 weights from host-RAM PLE table -> dst[0..10751].
; Layout in .g4bin: 5376B packed nibbles (336 blocks * 16B) + 672B fp16 scales.
; ============================================================================
g4_dequant_ple_row:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15

    mov     eax, edi
    imul    rax, G4_PLE_ROW_Q4_BYTES
    lea     r8, [g_g4]
    add     rax, [r8 + G4S_PLE_HOST_PTR]
    mov     r12, rax                    ; data_ptr (5376 bytes)
    lea     r13, [rax + 5376]           ; scale_ptr (336 uint16)
    mov     r14, rsi                    ; dst float*
    xor     r15d, r15d                  ; blk = 0..335

.blk_loop:
    movzx   edi, word [r13 + r15 * 2]
    call    g4_fp16_to_f32              ; xmm0 = scale

    ; Process 32 weights = 16 bytes -> 4 groups of 4 bytes (8 nibbles -> 8 floats)
    mov     rcx, r15
    shl     rcx, 4                      ; blk * 16
    lea     rax, [r12 + rcx]            ; 16 bytes of nibbles
    mov     rdx, r15
    shl     rdx, 7                      ; blk * 128 bytes (32 floats)
    lea     rbx, [r14 + rdx]

    xor     r9d, r9d
.byte_loop:
    movzx   r10d, byte [rax + r9]
    mov     r11d, r10d
    and     r10d, 0x0F
    sub     r10d, 8
    shr     r11d, 4
    sub     r11d, 8
    vcvtsi2ss xmm2, xmm2, r10d
    vcvtsi2ss xmm3, xmm3, r11d
    vmulss  xmm2, xmm2, xmm0
    vmulss  xmm3, xmm3, xmm0
    vmovss  [rbx + r9 * 8], xmm2
    vmovss  [rbx + r9 * 8 + 4], xmm3
    inc     r9d
    cmp     r9d, 16
    jb      .byte_loop

    inc     r15d
    cmp     r15d, 336
    jb      .blk_loop

    vzeroupper
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; Helper: g4_dispatch(cmd [rdi], pipe_idx [esi], pc_ptr [rdx],
;                     gx [ecx], gy [r8d], gz [r9d])
; Binds pipeline, pushes 64B constants, dispatches, and inserts compute barrier.
; ============================================================================
g4_dispatch:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 16

    mov     r12, rdi                    ; cmd
    mov     r13d, esi                   ; pipe_idx
    mov     r14, rdx                    ; pc_ptr
    mov     r15d, ecx                   ; gx
    mov     [rsp + 0], r8d              ; gy
    mov     [rsp + 4], r9d              ; gz
    lea     rbx, [g_g4]

    mov     rdi, r12
    mov     esi, VK_PIPELINE_BIND_POINT_COMPUTE
    mov     rdx, [rbx + G4S_PIPELINES + r13 * 8]
    call    vkCmdBindPipeline wrt ..plt

    mov     rdi, r12
    mov     rsi, [rbx + G4S_PLAYOUT]
    mov     edx, VK_SHADER_STAGE_COMPUTE_BIT
    xor     ecx, ecx
    mov     r8d, G4_PUSH_CONST_SIZE
    mov     r9, r14
    call    vkCmdPushConstants wrt ..plt

    mov     rdi, r12
    mov     esi, r15d
    mov     edx, [rsp + 0]
    mov     ecx, [rsp + 4]
    call    vkCmdDispatch wrt ..plt

    mov     rdi, r12
    call    g4_barrier_compute

    add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; Helper: g4_dispatch_gemm(cmd [rdi], pc_ptr [rdx])
; Reads N=[rdx+12], batch=[rdx+20]; selects B1 (8 rows/WG), B4 (4 rows/WG), or B8 (4 rows/WG)
g4_dispatch_gemm:
    mov     eax, [rdx + 20]             ; batch (1..8)
    mov     ecx, [rdx + 12]             ; N
    mov     r8d, 1                      ; gy = 1
    mov     r9d, 1                      ; gz = 1
    cmp     eax, 1
    jbe     .use_b1
    cmp     eax, 4
    jbe     .use_b4
    ; B=5..8: 16 rows/WG -> gx = (N + 15) >> 4
    add     ecx, 15
    shr     ecx, 4
    mov     esi, G4P_Q4_GEMM_B8
    jmp     g4_dispatch
.use_b4:
    ; B=2..4: 32 rows/WG -> gx = (N + 31) >> 5
    add     ecx, 31
    shr     ecx, 5
    mov     esi, G4P_Q4_GEMM_B4
    jmp     g4_dispatch
.use_b1:
    ; B=1: 16 rows/WG -> gx = (N + 15) >> 4
    add     ecx, 15
    shr     ecx, 4
    mov     esi, G4P_Q4_GEMM
    jmp     g4_dispatch

; ============================================================================
; int64 g4_vk_step_batch(uint32 *tok_ids [rdi], uint32 *seq_ids [rsi],
;                        uint32 *pos_ids [rdx], uint32 batch [ecx],
;                        uint32 compute_logits [r8d], uint32 *out_toks [r9])
; ============================================================================
g4_vk_step_batch:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 168

    mov     [rsp + 64], rdi             ; tok_ids
    mov     [rsp + 72], rsi             ; seq_ids
    mov     [rsp + 80], rdx             ; pos_ids
    mov     [rsp + 88], ecx             ; batch (B)
    mov     [rsp + 92], r8d             ; compute_logits
    mov     [rsp + 96], r9              ; out_toks

    lea     rbx, [g_g4]
    mov     r12, [rbx + G4S_XFER_PTR]
    mov     r13d, ecx

    ; 1. Stage tok_ids, pos_ids, seq_ids + raw Q4_0 PLE rows (6048B = 756 qwords/token)
    xor     ebp, ebp
.stage_loop:
    cmp     ebp, r13d
    jae     .stage_done
    mov     rax, [rsp + 64]
    mov     eax, [rax + rbp * 4]        ; tok_id (zero-extended)
    mov     [r12 + rbp * 4], eax
    mov     rdx, [rsp + 80]
    mov     edx, [rdx + rbp * 4]        ; pos_id
    mov     [r12 + 64 + rbp * 4], edx
    mov     rdx, [rsp + 72]
    mov     edx, [rdx + rbp * 4]        ; seq_id
    mov     [r12 + 128 + rbp * 4], edx

    ; Copy raw Q4_0 PLE row (6048B = 756 qwords) directly to xfer_buf + 256 + b * 6048
    imul    rsi, rax, G4_PLE_ROW_Q4_BYTES
    add     rsi, [rbx + G4S_PLE_HOST_PTR]
    imul    rdi, rbp, G4_PLE_ROW_Q4_BYTES
    lea     rdi, [r12 + 256 + rdi]
    mov     ecx, G4_PLE_ROW_Q4_BYTES / 8
    rep     movsq

    inc     ebp
    jmp     .stage_loop
.stage_done:

    ; 2. Select static reusable CB (PREFILL vs DECODE) and skip recording if already built for batch
    cmp     dword [rsp + 92], 0
    jne     .use_dec_cb
    mov     r14, [rbx + G4S_CMD_PREFILL]
    cmp     [rbx + G4S_REC_BATCH_PRE], r13d
    je      .submit_cb
    jmp     .record_cb
.use_dec_cb:
    mov     r14, [rbx + G4S_CMD_DECODE]
    cmp     [rbx + G4S_REC_BATCH_DEC], r13d
    je      .submit_cb

.record_cb:
    mov     rdi, r14
    xor     esi, esi
    call    vkResetCommandBuffer wrt ..plt

    ZERO_MEM rsp + 104, VK_CMD_BUF_BI_SIZE
    mov     dword [rsp + 104 + VK_CMD_BUF_BI_STYPE], VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
    ; flags = 0 (NO ONE_TIME_SUBMIT_BIT) -> legal to resubmit across steps in Vulkan 1.3
    mov     rdi, r14
    lea     rsi, [rsp + 104]
    call    vkBeginCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .fail

    mov     rdi, r14
    mov     esi, VK_PIPELINE_BIND_POINT_COMPUTE
    mov     rdx, [rbx + G4S_PLAYOUT]
    xor     ecx, ecx
    mov     r8d, 1
    lea     r9, [rbx + G4S_DSET]
    sub     rsp, 16
    mov     qword [rsp + 0], 0
    mov     qword [rsp + 8], 0
    call    vkCmdBindDescriptorSets wrt ..plt
    add     rsp, 16

    mov     qword [rsp + 104 + VK_BUF_COPY_SRC_OFF], 0
    mov     qword [rsp + 104 + VK_BUF_COPY_DST_OFF], 0
    mov     qword [rsp + 104 + VK_BUF_COPY_COPY_SIZE], 192
    mov     rdi, r14
    mov     rsi, [rbx + G4S_XFER_BUF]
    mov     rdx, [rbx + G4S_ARENA_BUF]
    mov     ecx, 1
    lea     r8, [rsp + 104]
    call    vkCmdCopyBuffer wrt ..plt

    mov     qword [rsp + 104 + VK_BUF_COPY_SRC_OFF], 256
    mov     qword [rsp + 104 + VK_BUF_COPY_DST_OFF], ARENA_TOK_PLE * 4
    imul    rax, r13, G4_PLE_ROW_Q4_BYTES
    mov     [rsp + 104 + VK_BUF_COPY_COPY_SIZE], rax
    mov     rdi, r14
    mov     rsi, [rbx + G4S_XFER_BUF]
    mov     rdx, [rbx + G4S_ARENA_BUF]
    mov     ecx, 1
    lea     r8, [rsp + 104]
    call    vkCmdCopyBuffer wrt ..plt

    mov     rdi, r14
    call    g4_barrier_xfer_to_compute

    ; 3. Embedding lookup: g4_embed_q4 -> ARENA_H
    mov     eax, [rbx + G4S_W_EMB]
    mov     [rsp + 0], eax
    mov     dword [rsp + 4], ARENA_TOK_IDS
    mov     dword [rsp + 8], ARENA_H
    mov     dword [rsp + 12], 2560
    mov     [rsp + 16], r13d
    mov     eax, [rbx + G4S_SQRT_DIM]
    mov     [rsp + 20], eax
    mov     rdi, r14
    mov     esi, G4P_EMBED_Q4
    mov     rdx, rsp
    mov     ecx, 40
    mov     r8d, r13d
    mov     r9d, 1
    call    g4_dispatch

    ; 4. Model PLE projection: h[B,2560] -> mod_ple[B,10752]
    mov     eax, [rbx + G4S_W_PLE_PROJ]
    mov     [rsp + 0], eax
    mov     dword [rsp + 4], ARENA_H
    mov     dword [rsp + 8], ARENA_MOD_PLE
    mov     dword [rsp + 12], G4_PLE_TOTAL_DIM
    mov     dword [rsp + 16], 2560
    mov     [rsp + 20], r13d
    mov     dword [rsp + 24], 2560
    mov     dword [rsp + 28], G4_PLE_TOTAL_DIM
    mov     rdi, r14
    mov     rdi, r14
    mov     rdx, rsp
    call    g4_dispatch_gemm

    ; 5. PLE combine: mod_ple + tok_ple -> ARENA_PLE
    mov     dword [rsp + 0], ARENA_MOD_PLE
    mov     dword [rsp + 4], ARENA_TOK_PLE
    mov     dword [rsp + 8], ARENA_PLE
    mov     eax, [rbx + G4S_W_PLE_NORM]
    mov     [rsp + 12], eax
    mov     dword [rsp + 16], 42
    mov     dword [rsp + 20], 256
    mov     eax, [rbx + G4S_INV_SQRT_DIM]
    mov     [rsp + 24], eax
    mov     eax, [rbx + G4S_RMS_EPS]
    mov     [rsp + 28], eax
    mov     rdi, r14
    mov     esi, G4P_PLE_COMBINE
    mov     rdx, rsp
    imul    ecx, r13d, 42               ; B * 42 workgroups
    mov     r8d, 1
    mov     r9d, 1
    call    g4_dispatch

    ; 6.0 Layer 0 Pre-attention RMSNorm: ARENA_H -> ARENA_XN
    ;     (Layers 1..41 pre-attn RMSNorm are fused into layer l-1 step 6.15 mode=4!)
    mov     r15, [rbx + G4S_LAYER_DESCS] ; &LayerDesc[0]
    mov     dword [rsp + 0], ARENA_H
    mov     dword [rsp + 4], ARENA_XN
    mov     eax, [r15 + G4L_W_ATTN_NORM]
    mov     [rsp + 8], eax
    mov     dword [rsp + 12], 2560
    mov     [rsp + 16], r13d
    mov     dword [rsp + 20], 0         ; mode=0
    mov     eax, [rbx + G4S_RMS_EPS]
    mov     [rsp + 24], eax
    mov     dword [rsp + 28], 0x3F800000
    mov     dword [rsp + 32], 0
    mov     dword [rsp + 36], 0
    mov     rdi, r14
    mov     esi, G4P_RMSNORM
    mov     rdx, rsp
    mov     ecx, r13d
    mov     r8d, 1
    mov     r9d, 1
    call    g4_dispatch

    ; 6. 42 Transformer Layers
    xor     ebp, ebp                    ; layer l = 0..41
.layer_loop:
    imul    r15, rbp, G4L_SIZE
    add     r15, [rbx + G4S_LAYER_DESCS] ; r15 = &LayerDesc[l]

    ; Compute q_dim, qkv_dim, is_swa, is_shared for this layer
    mov     eax, [r15 + G4L_HEAD_DIM]   ; 256 or 512
    mov     [rsp + 104], eax            ; hd
    shl     eax, 3                      ; q_dim = 8 * hd (2048 or 4096)
    mov     [rsp + 108], eax            ; q_dim
    mov     ecx, [r15 + G4L_FLAGS]
    test    ecx, G4_FLAG_IS_SHARED
    jnz     .qkv_shared
    mov     edx, [rsp + 104]
    shl     edx, 2                      ; 2 * 2 * hd (1024 or 2048)
    add     eax, edx                    ; qkv_dim = q_dim + 2*kv_dim
.qkv_shared:
    mov     [rsp + 112], eax            ; qkv_dim

    ; 6.2 QKV (or Q-only) projection: ARENA_XN -> ARENA_QKV
    mov     edx, [r15 + G4L_W_QKV]
    mov     [rsp + 0], edx
    mov     dword [rsp + 4], ARENA_XN
    mov     dword [rsp + 8], ARENA_QKV
    mov     [rsp + 12], eax             ; N = qkv_dim
    mov     dword [rsp + 16], 2560      ; K = 2560
    mov     [rsp + 20], r13d            ; B
    mov     dword [rsp + 24], 2560
    mov     [rsp + 28], eax             ; y_stride = qkv_dim
    mov     ecx, eax
    shr     ecx, 2                      ; N / 4
    mov     rdi, r14
    mov     rdi, r14
    mov     rdx, rsp
    call    g4_dispatch_gemm

    ; Compute kv_layer_off, seq_stride_w, cap_pos, inv_freq_off
    mov     eax, [r15 + G4L_FLAGS]
    test    eax, G4_FLAG_IS_SWA
    jz      .kv_is_full
    ; SWA layer
    mov     eax, [r15 + G4L_CSLOT]
    imul    rax, [rbx + G4S_N_SLOTS]
    imul    rax, [rbx + G4S_SWA_SEQ_STRIDE_W]
    mov     [rsp + 116], eax            ; kv_layer_off (u32 words)
    mov     eax, [rbx + G4S_SWA_SEQ_STRIDE_W]
    mov     [rsp + 120], eax            ; seq_stride_w
    mov     dword [rsp + 124], 512      ; cap_pos
    mov     eax, [rbx + G4S_W_INV_SWA]
    mov     [rsp + 128], eax            ; inv_freq_off
    mov     dword [rsp + 132], 1        ; is_swa
    jmp     .kv_params_ready
.kv_is_full:
    mov     eax, [r15 + G4L_CSLOT]
    imul    rax, [rbx + G4S_N_SLOTS]
    imul    rax, [rbx + G4S_FULL_SEQ_STRIDE_W]
    add     rax, [rbx + G4S_FULL_KV_BASE_W]
    mov     [rsp + 116], eax            ; kv_layer_off
    mov     eax, [rbx + G4S_FULL_SEQ_STRIDE_W]
    mov     [rsp + 120], eax            ; seq_stride_w
    mov     eax, [rbx + G4S_CAP_FULL]
    mov     [rsp + 124], eax            ; cap_pos
    mov     eax, [rbx + G4S_W_INV_FULL]
    mov     [rsp + 128], eax            ; inv_freq_off
    mov     dword [rsp + 132], 0        ; is_swa
.kv_params_ready:

    ; 6.3 QK-norm + unweighted V-norm + RoPE + Q8_0 KV write
    mov     dword [rsp + 0], ARENA_QKV
    mov     eax, [rsp + 112]
    mov     [rsp + 4], eax              ; qkv_stride
    mov     eax, [r15 + G4L_W_Q_NORM]
    mov     [rsp + 8], eax
    mov     eax, [r15 + G4L_W_K_NORM]
    mov     [rsp + 12], eax
    mov     eax, [rsp + 128]
    mov     [rsp + 16], eax             ; inv_freq_off
    mov     dword [rsp + 20], ARENA_POS_IDS
    mov     dword [rsp + 24], ARENA_SEQ_IDS
    mov     eax, [rsp + 116]
    mov     [rsp + 28], eax             ; kv_layer_off
    mov     eax, [rsp + 120]
    mov     [rsp + 32], eax             ; seq_stride_w
    mov     eax, [rsp + 104]
    mov     [rsp + 36], eax             ; head_dim
    mov     dword [rsp + 40], 8         ; n_heads
    mov     dword [rsp + 44], 2         ; n_kv_heads
    mov     eax, [rsp + 124]
    mov     [rsp + 48], eax             ; cap_pos
    mov     eax, [rsp + 132]
    mov     [rsp + 52], eax             ; is_swa
    mov     eax, [r15 + G4L_FLAGS]
    shr     eax, 1
    and     eax, 1
    mov     [rsp + 56], eax             ; is_shared
    mov     edx, [rbx + G4S_RMS_EPS]
    mov     [rsp + 60], edx             ; eps

    mov     ecx, 12                     ; 8 Q + 2 K + 2 V
    test    eax, eax
    jz      .qk_gx_ok
    mov     ecx, 8                      ; shared: Q only
.qk_gx_ok:
    mov     rdi, r14
    mov     esi, G4P_QK_ROPE_KV
    mov     rdx, rsp
    mov     r8d, r13d                   ; B
    mov     r9d, 1
    call    g4_dispatch

    ; 6.4 GQA Attention (SWA ring or Global 32K)
    mov     dword [rsp + 0], ARENA_QKV
    mov     eax, [rsp + 112]
    mov     [rsp + 4], eax              ; q_stride
    mov     dword [rsp + 8], ARENA_ATT_OUT
    mov     dword [rsp + 12], ARENA_POS_IDS
    mov     dword [rsp + 16], ARENA_SEQ_IDS
    mov     eax, [rsp + 116]
    mov     [rsp + 20], eax             ; kv_layer_off
    mov     eax, [rsp + 120]
    mov     [rsp + 24], eax             ; seq_stride_w
    mov     eax, [rsp + 104]
    mov     [rsp + 28], eax             ; head_dim
    mov     dword [rsp + 32], 8
    mov     dword [rsp + 36], 2
    mov     eax, [rsp + 124]
    mov     [rsp + 40], eax             ; cap_pos
    mov     eax, [rsp + 132]
    mov     [rsp + 44], eax             ; is_swa
    mov     rdi, r14
    mov     esi, G4P_GQA_ATTN
    mov     rdx, rsp
    mov     ecx, 8                      ; 8 heads
    mov     r8d, r13d                   ; B
    mov     r9d, 1
    call    g4_dispatch

    ; 6.5 Output projection: ARENA_ATT_OUT[B, q_dim] -> ARENA_XN[B, 2560]
    mov     eax, [r15 + G4L_W_O]
    mov     [rsp + 0], eax
    mov     dword [rsp + 4], ARENA_ATT_OUT
    mov     dword [rsp + 8], ARENA_XN
    mov     dword [rsp + 12], 2560
    mov     eax, [rsp + 108]
    mov     [rsp + 16], eax             ; K = q_dim
    mov     [rsp + 20], r13d
    mov     [rsp + 24], eax             ; x_stride = q_dim
    mov     dword [rsp + 28], 2560
    mov     rdi, r14
    mov     rdi, r14
    mov     rdx, rsp
    call    g4_dispatch_gemm

    ; 6.6 + 6.7 Fused Post-attention norm + residual AND Pre-FFN RMSNorm (mode=3):
    ;     ARENA_H += rmsnorm(ARENA_XN, w_post_attn); ARENA_XN = rmsnorm(ARENA_H, w_ffn)
    mov     dword [rsp + 0], ARENA_XN
    mov     dword [rsp + 4], ARENA_H
    mov     eax, [r15 + G4L_W_POST_ATTN_NORM]
    mov     [rsp + 8], eax
    mov     dword [rsp + 12], 2560
    mov     [rsp + 16], r13d
    mov     dword [rsp + 20], 3         ; mode=3 (fused residual + pre-FFN norm)
    mov     eax, [rbx + G4S_RMS_EPS]
    mov     [rsp + 24], eax
    mov     dword [rsp + 28], 0x3F800000
    mov     eax, [r15 + G4L_W_FFN_NORM]
    mov     [rsp + 32], eax             ; pc[8] = w2_f_off
    mov     dword [rsp + 36], ARENA_XN  ; pc[9] = xn_f_off
    mov     rdi, r14
    mov     esi, G4P_RMSNORM
    mov     rdx, rsp
    mov     ecx, r13d
    mov     r8d, 1
    mov     r9d, 1
    call    g4_dispatch

    ; 6.8 Fused FFN gate+up: ARENA_XN[B,2560] -> ARENA_GATE_UP[B,20480]
    mov     eax, [r15 + G4L_W_GATE_UP]
    mov     [rsp + 0], eax
    mov     dword [rsp + 4], ARENA_XN
    mov     dword [rsp + 8], ARENA_GATE_UP
    mov     dword [rsp + 12], 20480
    mov     dword [rsp + 16], 2560
    mov     [rsp + 20], r13d
    mov     dword [rsp + 24], 2560
    mov     dword [rsp + 28], 20480
    mov     rdi, r14
    mov     rdi, r14
    mov     rdx, rsp
    call    g4_dispatch_gemm

    ; 6.9 GeGLU: ARENA_GATE_UP -> ARENA_FFN_ACT[B,10240]
    mov     dword [rsp + 0], ARENA_GATE_UP
    mov     dword [rsp + 4], ARENA_GATE_UP + 10240
    mov     dword [rsp + 8], ARENA_FFN_ACT
    mov     dword [rsp + 12], 20480
    mov     dword [rsp + 16], 20480
    mov     dword [rsp + 20], 10240
    mov     dword [rsp + 24], 10240
    mov     [rsp + 28], r13d
    mov     rdi, r14
    mov     esi, G4P_GEGLU
    mov     rdx, rsp
    mov     ecx, 10                     ; 2560 vec4s / 256 = 10
    mov     r8d, r13d
    mov     r9d, 1
    call    g4_dispatch

    ; 6.10 FFN down: ARENA_FFN_ACT[B,10240] -> ARENA_XN[B,2560]
    mov     eax, [r15 + G4L_W_DOWN]
    mov     [rsp + 0], eax
    mov     dword [rsp + 4], ARENA_FFN_ACT
    mov     dword [rsp + 8], ARENA_XN
    mov     dword [rsp + 12], 2560
    mov     dword [rsp + 16], 10240
    mov     [rsp + 20], r13d
    mov     dword [rsp + 24], 10240
    mov     dword [rsp + 28], 2560
    mov     rdi, r14
    mov     rdi, r14
    mov     rdx, rsp
    call    g4_dispatch_gemm

    ; 6.11 Post-FFN norm + residual: ARENA_H += rmsnorm(ARENA_XN)
    mov     dword [rsp + 0], ARENA_XN
    mov     dword [rsp + 4], ARENA_H
    mov     eax, [r15 + G4L_W_POST_FFW_NORM]
    mov     [rsp + 8], eax
    mov     dword [rsp + 12], 2560
    mov     [rsp + 16], r13d
    mov     dword [rsp + 20], 1
    mov     eax, [rbx + G4S_RMS_EPS]
    mov     [rsp + 24], eax
    mov     dword [rsp + 28], 0x3F800000
    mov     rdi, r14
    mov     esi, G4P_RMSNORM
    mov     rdx, rsp
    mov     ecx, r13d
    mov     r8d, 1
    mov     r9d, 1
    call    g4_dispatch

    ; 6.12 PLE per-layer input gate: ARENA_H[B,2560] -> ARENA_PLE_G[B,256]
    mov     eax, [r15 + G4L_W_INP_GATE]
    mov     [rsp + 0], eax
    mov     dword [rsp + 4], ARENA_H
    mov     dword [rsp + 8], ARENA_PLE_G
    mov     dword [rsp + 12], 256
    mov     dword [rsp + 16], 2560
    mov     [rsp + 20], r13d
    mov     dword [rsp + 24], 2560
    mov     dword [rsp + 28], 256
    mov     rdi, r14
    mov     rdi, r14
    mov     rdx, rsp
    call    g4_dispatch_gemm

    ; 6.13 PLE GeGLU: gelu(ARENA_PLE_G) * ARENA_PLE[:, l, :] -> ARENA_PLE_G
    mov     dword [rsp + 0], ARENA_PLE_G
    mov     eax, ebp
    shl     eax, 8                      ; l * 256
    add     eax, ARENA_PLE
    mov     [rsp + 4], eax              ; up_off
    mov     dword [rsp + 8], ARENA_PLE_G
    mov     dword [rsp + 12], 256
    mov     dword [rsp + 16], G4_PLE_TOTAL_DIM
    mov     dword [rsp + 20], 256
    mov     dword [rsp + 24], 256
    mov     [rsp + 28], r13d
    mov     rdi, r14
    mov     esi, G4P_GEGLU
    mov     rdx, rsp
    mov     ecx, 1                      ; 256 / 256 = 1
    mov     r8d, r13d
    mov     r9d, 1
    call    g4_dispatch

    ; 6.14 PLE projection: ARENA_PLE_G[B,256] -> ARENA_XN[B,2560]
    mov     eax, [r15 + G4L_W_PLE_PROJ]
    mov     [rsp + 0], eax
    mov     dword [rsp + 4], ARENA_PLE_G
    mov     dword [rsp + 8], ARENA_XN
    mov     dword [rsp + 12], 2560
    mov     dword [rsp + 16], 256
    mov     [rsp + 20], r13d
    mov     dword [rsp + 24], 256
    mov     dword [rsp + 28], 2560
    mov     rdi, r14
    mov     rdi, r14
    mov     rdx, rsp
    call    g4_dispatch_gemm

    ; 6.15 Fused Post-PLE norm + residual + scale AND next-layer Pre-Attn (l<41) or Final Norm (l==41, logits!=0)
    mov     dword [rsp + 0], ARENA_XN
    mov     dword [rsp + 4], ARENA_H
    mov     eax, [r15 + G4L_W_PLE_POST_NORM]
    mov     [rsp + 8], eax
    mov     dword [rsp + 12], 2560
    mov     [rsp + 16], r13d
    mov     eax, [rbx + G4S_RMS_EPS]
    mov     [rsp + 24], eax
    mov     eax, [r15 + G4L_SCALE]
    mov     [rsp + 28], eax
    cmp     ebp, 41
    jb      .ple_fuse_next_layer
    cmp     dword [rsp + 92], 0
    jne     .ple_fuse_final_norm
    ; Layer 41 without logits: mode=2 (no second RMSNorm)
    mov     dword [rsp + 20], 2
    mov     dword [rsp + 32], 0
    mov     dword [rsp + 36], 0
    jmp     .ple_norm_go
.ple_fuse_next_layer:
    mov     dword [rsp + 20], 4         ; mode=4 (fused residual+scale + next layer pre-attn norm)
    mov     eax, [r15 + G4L_SIZE + G4L_W_ATTN_NORM]
    mov     [rsp + 32], eax             ; pc[8] = w2_f_off
    mov     dword [rsp + 36], ARENA_XN  ; pc[9] = xn_f_off
    jmp     .ple_norm_go
.ple_fuse_final_norm:
    mov     dword [rsp + 20], 4         ; mode=4 (fused residual+scale + final RMSNorm)
    mov     eax, [rbx + G4S_W_OUT_NORM]
    mov     [rsp + 32], eax             ; pc[8] = w2_f_off
    mov     dword [rsp + 36], ARENA_XN  ; pc[9] = xn_f_off
.ple_norm_go:
    mov     rdi, r14
    mov     esi, G4P_RMSNORM
    mov     rdx, rsp
    mov     ecx, r13d
    mov     r8d, 1
    mov     r9d, 1
    call    g4_dispatch

    inc     ebp
    cmp     ebp, 42
    jb      .layer_loop

    ; 7. Optional tied LM head + batched argmax (Final RMSNorm already fused into layer 41 step 6.15!)
    cmp     dword [rsp + 92], 0
    je      .skip_logits

    ; Fused Tied LM head + WG Argmax:
    ;   B=1: 16384 WGs (16 rows/WG), B=2..4: 8192 WGs (32 rows/WG), B=5..8: 16384 WGs (16 rows/WG)
    mov     eax, [rbx + G4S_W_EMB]
    mov     [rsp + 0], eax
    mov     dword [rsp + 4], ARENA_XN
    mov     dword [rsp + 8], ARENA_LOGITS
    mov     dword [rsp + 12], 262144
    mov     dword [rsp + 16], 2560
    mov     [rsp + 20], r13d
    mov     dword [rsp + 24], 2560
    mov     ecx, 16384                  ; n_wgs = 16384 (B=1 and B=5..8: 16 rows/WG)
    mov     esi, G4P_LMHEAD_B1
    cmp     r13d, 1
    jbe     .lm_go
    cmp     r13d, 4
    jbe     .lm_b4
    mov     esi, G4P_LMHEAD_B8
    jmp     .lm_go
.lm_b4:
    mov     ecx, 8192                   ; n_wgs = 8192 (B=2..4: 32 rows/WG)
    mov     esi, G4P_LMHEAD_B4
.lm_go:
    mov     [rsp + 104], ecx            ; save n_pairs
    lea     eax, [ecx * 2]
    mov     [rsp + 28], eax             ; y_stride = n_pairs * 2
    mov     rdi, r14
    mov     rdx, rsp
    mov     r8d, 1
    mov     r9d, 1
    call    g4_dispatch

    ; Final Batched Pair Argmax -> readback_buf[0..B-1]
    mov     dword [rsp + 0], ARENA_LOGITS
    mov     eax, [rsp + 104]
    mov     [rsp + 4], eax              ; n_pairs
    mov     [rsp + 8], r13d
    mov     rdi, r14
    mov     esi, G4P_ARGMAX
    mov     rdx, rsp
    mov     ecx, r13d
    mov     r8d, 1
    mov     r9d, 1
    call    g4_dispatch

.skip_logits:
    mov     rdi, r14
    call    vkEndCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .fail

    ; Cache recorded batch size for static CB reuse
    cmp     dword [rsp + 92], 0
    jne     .mark_dec_rec
    mov     [rbx + G4S_REC_BATCH_PRE], r13d
    jmp     .submit_cb
.mark_dec_rec:
    mov     [rbx + G4S_REC_BATCH_DEC], r13d

.submit_cb:
    mov     rdi, r14
    call    g4_submit_and_wait
    test    rax, rax
    js      .fail

    ; Copy readback argmax tokens to out_toks if requested
    cmp     dword [rsp + 92], 0
    je      .ok
    mov     rdi, [rsp + 96]
    test    rdi, rdi
    jz      .ok
    mov     rsi, [rbx + G4S_READBACK_PTR]
    mov     ecx, r13d
    rep     movsd

.ok:
    xor     eax, eax
    jmp     .done
.fail:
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
; Embedded SPIR-V Shaders & Constants
; ============================================================================
section .rodata
align 16
c_2_neg24:      dd 0x33800000           ; 2^-24
c_sign_mask:    dd 0x80000000
str_main:            db "main", 0
str_ext_global_prio: db "VK_KHR_global_priority", 0

align 4
spv_embed_q4:       incbin "g4_embed_q4.spv"
spv_embed_q4_end:
align 4
spv_rmsnorm:        incbin "g4_rmsnorm.spv"
spv_rmsnorm_end:
align 4
spv_ple_combine:    incbin "g4_ple_combine.spv"
spv_ple_combine_end:
align 4
spv_q4_gemm_b1:     incbin "g4_q4_gemm_b1.spv"
spv_q4_gemm_b1_end:
align 4
spv_q4_gemm_b4:     incbin "g4_q4_gemm_b4.spv"
spv_q4_gemm_b4_end:
align 4
spv_q4_gemm_b8:     incbin "g4_q4_gemm_b8.spv"
spv_q4_gemm_b8_end:
align 4
spv_qk_rope_kv:     incbin "g4_qk_norm_rope_kv.spv"
spv_qk_rope_kv_end:
align 4
spv_gqa_attn:       incbin "g4_gqa_attn.spv"
spv_gqa_attn_end:
align 4
spv_geglu:          incbin "g4_geglu.spv"
spv_geglu_end:
align 4
spv_argmax:         incbin "g4_argmax.spv"
spv_argmax_end:
align 4
spv_lmhead_b1:      incbin "g4_lmhead_argmax_b1.spv"
spv_lmhead_b1_end:
align 4
spv_lmhead_b4:      incbin "g4_lmhead_argmax_b4.spv"
spv_lmhead_b4_end:
align 4
spv_lmhead_b8:      incbin "g4_lmhead_argmax_b8.spv"
spv_lmhead_b8_end:

section .bss
align 64
g_ctx:              resb CTX_SIZE
align 64
g_g4:               resb G4S_STRUCT_SIZE
align 16
g_vk_mem_props:     resb VK_MEM_PROPS_SIZE
