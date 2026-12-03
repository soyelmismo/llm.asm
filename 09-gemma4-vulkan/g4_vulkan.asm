; ============================================================================
; g4_vulkan.asm — Pure x86-64 NASM Vulkan 1.3 Engine for Gemma 4 E4B
;                 (32K context, B=1..8 batched decode/prefill, Host-RAM PLE,
;                  Q4_0 GPU weights, Q8_0 SWA+Global KV-cache with KV sharing)
; Zero C, zero libc — shared/vk_runtime.asm + libvulkan.so.1 + shared/syscalls.asm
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

extern vkrt_init
extern vkrt_free
extern vkrt_create_buffer
extern vkrt_create_mapped_buffer
extern vkrt_destroy_buffer
extern vkrt_alloc_cmd_bufs
extern vkrt_submit_wait
extern vkrt_upload_chunked
extern vkrt_barrier
extern vkrt_barrier_compute
extern vkrt_setup_descriptors
extern vkrt_create_pipeline_layout
extern vkrt_create_pipelines
extern vkrt_destroy_pipelines

extern vkDeviceWaitIdle
extern vkDestroyDescriptorSetLayout
extern vkDestroyDescriptorPool
extern vkDestroyPipelineLayout
extern vkResetCommandBuffer
extern vkBeginCommandBuffer
extern vkEndCommandBuffer
extern vkCmdBindPipeline
extern vkCmdBindDescriptorSets
extern vkCmdPushConstants
extern vkCmdDispatch
extern vkCmdCopyBuffer

global g_ctx
global g_g4
global g4_model_init
global g4_model_free
global g4_vk_init
global g4_vk_free
global g4_vk_step_batch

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

    ; swa_seq_stride_w = 2 * 2 * 520 * 68 = 141440 (SWA_CAP=520, win_len=512, B<=8 exact)
    mov     rax, 141440
    mov     [rbx + G4S_SWA_SEQ_STRIDE_W], rax
    ; full_seq_stride_w = 2 * 2 * cap_full * 136 = cap_full * 544
    imul    rax, rcx, 544
    mov     [rbx + G4S_FULL_SEQ_STRIDE_W], rax
    mov     r8, rax                     ; full_seq_stride_w

    ; full_kv_base_w = 20 * n_slots * 141440
    imul    rax, r14, 20
    imul    rax, 141440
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
; int64 g4_vk_init(void)
; Initializes shared Vulkan 1.3 context, allocates buffers & 2 static CBs,
; uploads GPU weights, sets up 4-SSBO descriptors, and builds all 13 pipelines.
; Cleans up all partial resources via g4_vk_free on failure.
; ============================================================================
g4_vk_init:
    push    rbx                         ; 1 push -> 16B aligned
    sub     rsp, 32                     ; 4 VkBuffer handles for vkrt_setup_descriptors

    lea     rbx, [g_g4]                 ; rbx = &g_g4 = &g_g4.vkctx (offset 0)

    ; 1. Shared Vulkan 1.3 init (Instance, Discrete GPU, ACE Queue, Priority, Pool, Fence)
    mov     rdi, rbx
    call    vkrt_init
    test    rax, rax
    js      .fail

    ; 2. Allocate 4 static reusable command buffers (PREFILL, DEC_B1, DEC_B4, DEC_B8)
    mov     rdi, rbx
    mov     esi, 4
    lea     rdx, [rbx + G4S_CMD_PREFILL]
    call    vkrt_alloc_cmd_bufs
    test    rax, rax
    js      .fail
    mov     dword [rbx + G4S_REC_BATCH_PRE], 0
    mov     dword [rbx + G4S_REC_BATCH_DEC_B1], 0
    mov     dword [rbx + G4S_REC_BATCH_DEC_B4], 0
    mov     dword [rbx + G4S_REC_BATCH_DEC_B8], 0

    ; 3. Allocate GPU & host-visible buffers
    ; 3a. weights_buf (DEVICE_LOCAL)
    mov     rdi, rbx
    mov     rsi, [rbx + G4S_GPU_BYTES]
    mov     edx, VK_BUF_USAGE_WEIGHTS
    mov     ecx, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
    lea     r8, [rbx + G4S_WEIGHTS_BUF]
    lea     r9, [rbx + G4S_WEIGHTS_MEM]
    call    vkrt_create_buffer
    test    rax, rax
    js      .fail

    ; 3b. arena_buf (DEVICE_LOCAL)
    mov     rdi, rbx
    mov     rsi, ARENA_TOTAL_BYTES
    mov     edx, VK_BUF_USAGE_ARENA
    mov     ecx, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
    lea     r8, [rbx + G4S_ARENA_BUF]
    lea     r9, [rbx + G4S_ARENA_MEM]
    call    vkrt_create_buffer
    test    rax, rax
    js      .fail

    ; 3c. readback_buf (HOST_VISIBLE | HOST_COHERENT, mapped)
    mov     rdi, rbx
    mov     rsi, 4096
    mov     edx, VK_BUF_USAGE_READBACK
    lea     rcx, [rbx + G4S_READBACK_BUF]
    lea     r8, [rbx + G4S_READBACK_MEM]
    lea     r9, [rbx + G4S_READBACK_PTR]
    call    vkrt_create_mapped_buffer
    test    rax, rax
    js      .fail

    ; 3d. kv_buf (DEVICE_LOCAL)
    mov     rdi, rbx
    mov     rsi, [rbx + G4S_KV_TOTAL_BYTES]
    mov     edx, VK_BUF_USAGE_KV
    mov     ecx, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
    lea     r8, [rbx + G4S_KV_BUF]
    lea     r9, [rbx + G4S_KV_MEM]
    call    vkrt_create_buffer
    test    rax, rax
    js      .fail

    ; 3e. xfer_buf (HOST_VISIBLE | HOST_COHERENT, 1 MiB mapped)
    mov     rdi, rbx
    mov     rsi, G4_XFER_BUF_BYTES
    mov     edx, VK_BUF_USAGE_XFER
    lea     rcx, [rbx + G4S_XFER_BUF]
    lea     r8, [rbx + G4S_XFER_MEM]
    lea     r9, [rbx + G4S_XFER_PTR]
    call    vkrt_create_mapped_buffer
    test    rax, rax
    js      .fail

    ; Total VRAM accounted
    mov     rax, [rbx + G4S_GPU_BYTES]
    add     rax, ARENA_TOTAL_BYTES
    add     rax, [rbx + G4S_KV_TOTAL_BYTES]
    mov     [rbx + G4S_VRAM_TOTAL_BYTES], rax

    ; 4. Upload GPU weights in <= 64 MiB chunks (reuses G4S_CMD_PREFILL; REC_BATCH_PRE == 0)
    mov     rdi, rbx
    mov     rsi, [rbx + G4S_CMD_PREFILL]
    mov     rdx, [rbx + G4S_WEIGHTS_BUF]
    xor     ecx, ecx
    mov     r8, [rbx + G4S_GPU_SRC_PTR]
    mov     r9, [rbx + G4S_GPU_BYTES]
    call    vkrt_upload_chunked
    test    rax, rax
    js      .fail

    ; 5. Descriptor set (bindings 0=weights, 1=arena, 2=readback, 3=kv)
    mov     rax, [rbx + G4S_WEIGHTS_BUF]
    mov     [rsp + 0], rax
    mov     rax, [rbx + G4S_ARENA_BUF]
    mov     [rsp + 8], rax
    mov     rax, [rbx + G4S_READBACK_BUF]
    mov     [rsp + 16], rax
    mov     rax, [rbx + G4S_KV_BUF]
    mov     [rsp + 24], rax

    mov     rdi, rbx
    mov     rsi, rsp
    mov     edx, G4_NUM_BINDINGS
    lea     rcx, [rbx + G4S_DSL]
    lea     r8, [rbx + G4S_DPOOL]
    lea     r9, [rbx + G4S_DSET]
    call    vkrt_setup_descriptors
    test    rax, rax
    js      .fail

    ; 6. Pipeline layout (1 dsl, 64B push constants)
    mov     rdi, rbx
    mov     rsi, [rbx + G4S_DSL]
    mov     edx, G4_PUSH_CONST_SIZE
    lea     rcx, [rbx + G4S_PLAYOUT]
    call    vkrt_create_pipeline_layout
    test    rax, rax
    js      .fail

    ; 7. Build all 13 compute pipelines from table
    mov     rdi, rbx
    mov     rsi, [rbx + G4S_PLAYOUT]
    lea     rdx, [g4_spv_table]
    mov     ecx, G4_NUM_PIPELINES
    lea     r8, [rbx + G4S_PIPELINES]
    call    vkrt_create_pipelines
    test    rax, rax
    js      .fail

    xor     eax, eax
    jmp     .done

.fail:
    call    g4_vk_free
    mov     rax, -1
.done:
    add     rsp, 32
    pop     rbx
    ret

; ============================================================================
; void g4_vk_free(void)
; Destroys all Gemma 4 Vulkan resources in reverse order, then vkrt_free.
; ============================================================================
g4_vk_free:
    push    rbx
    push    r12
    sub     rsp, 8                      ; 2 pushes + 8B -> 16B aligned

    lea     rbx, [g_g4]
    mov     r12, [rbx + VKCTX_DEVICE]
    test    r12, r12
    jz      .free_ctx

    mov     rdi, r12
    call    vkDeviceWaitIdle wrt ..plt

    ; Destroy all 13 compute pipelines
    mov     rdi, rbx
    lea     rsi, [rbx + G4S_PIPELINES]
    mov     edx, G4_NUM_PIPELINES
    call    vkrt_destroy_pipelines

    ; Pipeline layout, descriptor pool, descriptor set layout
    mov     rsi, [rbx + G4S_PLAYOUT]
    test    rsi, rsi
    jz      .no_playout
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyPipelineLayout wrt ..plt
    mov     qword [rbx + G4S_PLAYOUT], 0
.no_playout:

    mov     rsi, [rbx + G4S_DPOOL]
    test    rsi, rsi
    jz      .no_dpool
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyDescriptorPool wrt ..plt
    mov     qword [rbx + G4S_DPOOL], 0
    mov     qword [rbx + G4S_DSET], 0
.no_dpool:

    mov     rsi, [rbx + G4S_DSL]
    test    rsi, rsi
    jz      .no_dsl
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyDescriptorSetLayout wrt ..plt
    mov     qword [rbx + G4S_DSL], 0
.no_dsl:

    ; Destroy 5 buffers + memories + mappings in reverse creation order
    mov     rdi, rbx
    lea     rsi, [rbx + G4S_XFER_BUF]
    lea     rdx, [rbx + G4S_XFER_MEM]
    lea     rcx, [rbx + G4S_XFER_PTR]
    call    vkrt_destroy_buffer

    mov     rdi, rbx
    lea     rsi, [rbx + G4S_KV_BUF]
    lea     rdx, [rbx + G4S_KV_MEM]
    xor     ecx, ecx
    call    vkrt_destroy_buffer

    mov     rdi, rbx
    lea     rsi, [rbx + G4S_READBACK_BUF]
    lea     rdx, [rbx + G4S_READBACK_MEM]
    lea     rcx, [rbx + G4S_READBACK_PTR]
    call    vkrt_destroy_buffer

    mov     rdi, rbx
    lea     rsi, [rbx + G4S_ARENA_BUF]
    lea     rdx, [rbx + G4S_ARENA_MEM]
    xor     ecx, ecx
    call    vkrt_destroy_buffer

    mov     rdi, rbx
    lea     rsi, [rbx + G4S_WEIGHTS_BUF]
    lea     rdx, [rbx + G4S_WEIGHTS_MEM]
    xor     ecx, ecx
    call    vkrt_destroy_buffer

    mov     qword [rbx + G4S_CMD_PREFILL], 0
    mov     qword [rbx + G4S_CMD_DEC_B1], 0
    mov     qword [rbx + G4S_CMD_DEC_B4], 0
    mov     qword [rbx + G4S_CMD_DEC_B8], 0
    mov     dword [rbx + G4S_REC_BATCH_PRE], 0
    mov     dword [rbx + G4S_REC_BATCH_DEC_B1], 0
    mov     dword [rbx + G4S_REC_BATCH_DEC_B4], 0
    mov     dword [rbx + G4S_REC_BATCH_DEC_B8], 0

.free_ctx:
    mov     rdi, rbx
    call    vkrt_free

    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ============================================================================
; Helper: g4_dispatch_nobarrier(cmd [rdi], pipe_idx [esi], pc_ptr [rdx],
;                               gx [ecx], gy [r8d], gz [r9d])
; Binds pipeline, pushes 64B constants, and dispatches (NO trailing barrier).
; ============================================================================
g4_dispatch_nobarrier:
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

    add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; Helper: g4_dispatch(cmd [rdi], pipe_idx [esi], pc_ptr [rdx],
;                     gx [ecx], gy [r8d], gz [r9d])
; Calls g4_dispatch_nobarrier followed by vkrt_barrier_compute.
g4_dispatch:
    push    rbx                         ; 1 push -> 16B aligned
    mov     rbx, rdi
    call    g4_dispatch_nobarrier
    mov     rdi, rbx
    pop     rbx
    jmp     vkrt_barrier_compute

; Helper: g4_dispatch_gemm_nobarrier(cmd [rdi], pc_ptr [rdx])
g4_dispatch_gemm_nobarrier:
    mov     eax, [rdx + 20]             ; batch (1..8)
    mov     ecx, [rdx + 12]             ; N
    mov     r8d, 1                      ; gy = 1
    mov     r9d, 1                      ; gz = 1
    cmp     eax, 1
    jbe     .use_b1
    cmp     eax, 4
    jbe     .use_b4
    add     ecx, 31
    shr     ecx, 5
    mov     esi, G4P_Q4_GEMM_B8
    jmp     g4_dispatch_nobarrier
.use_b4:
    add     ecx, 31
    shr     ecx, 5
    mov     esi, G4P_Q4_GEMM_B4
    jmp     g4_dispatch_nobarrier
.use_b1:
    add     ecx, 15
    shr     ecx, 4
    mov     esi, G4P_Q4_GEMM
    jmp     g4_dispatch_nobarrier

; Helper: g4_dispatch_gemm(cmd [rdi], pc_ptr [rdx])
; Reads N=[rdx+12], batch=[rdx+20]; selects B1 (16 rows/WG), B4 (32 rows/WG), or B8 (32 rows/WG)
g4_dispatch_gemm:
    push    rbx                         ; 1 push -> 16B aligned
    mov     rbx, rdi
    call    g4_dispatch_gemm_nobarrier
    mov     rdi, rbx
    pop     rbx
    jmp     vkrt_barrier_compute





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

    ; 2. Select static reusable CB (PREFILL, DEC_B1, DEC_B4, DEC_B8) — 0 thrashing on B1/B4/B8 switches
    cmp     dword [rsp + 92], 0
    jne     .use_dec_cb
    mov     r14, [rbx + G4S_CMD_PREFILL]
    lea     rax, [rbx + G4S_REC_BATCH_PRE]
    jmp     .check_cb_rec
.use_dec_cb:
    cmp     r13d, 1
    jbe     .use_dec_b1
    cmp     r13d, 4
    jbe     .use_dec_b4
    mov     r14, [rbx + G4S_CMD_DEC_B8]
    lea     rax, [rbx + G4S_REC_BATCH_DEC_B8]
    jmp     .check_cb_rec
.use_dec_b4:
    mov     r14, [rbx + G4S_CMD_DEC_B4]
    lea     rax, [rbx + G4S_REC_BATCH_DEC_B4]
    jmp     .check_cb_rec
.use_dec_b1:
    mov     r14, [rbx + G4S_CMD_DEC_B1]
    lea     rax, [rbx + G4S_REC_BATCH_DEC_B1]
.check_cb_rec:
    mov     [rsp + 144], rax            ; save ptr to G4S_REC_BATCH_* slot
    cmp     [rax], r13d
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

    ; Transfer -> Compute barrier
    mov     rdi, r14
    mov     esi, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     edx, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     ecx, VK_ACCESS_TRANSFER_WRITE_BIT
    mov     r8d, VK_ACCESS_SHADER_RW_BITS
    call    vkrt_barrier

    ; 3. Embedding lookup: vk_embed_q4 -> ARENA_H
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

    ; 4. Model PLE projection: h[B,2560] -> mod_ple[B,10752] (no barrier: overlaps w/ L0 pre-attn norm)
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
    mov     rdx, rsp
    call    g4_dispatch_gemm_nobarrier

    ; 4b. Layer 0 Pre-attention RMSNorm: ARENA_H -> ARENA_XN (single barrier covers both MOD_PLE & XN!)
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

    ; 5. PLE combine: mod_ple + raw Q4_0 tok_ple -> ARENA_PLE (no barrier: L0 6.2 QKV doesn't read ARENA_PLE)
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
    call    g4_dispatch_nobarrier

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
    mov     dword [rsp + 124], 520      ; cap_pos (SWA_CAP=520)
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
    mov     esi, G4P_QK_ROPE_KV_256
    cmp     dword [rsp + 132], 0
    jne     .qk_pipe_ok
    mov     esi, G4P_QK_ROPE_KV_512
.qk_pipe_ok:
    mov     rdi, r14
    mov     rdx, rsp
    mov     r8d, r13d                   ; B
    mov     r9d, 1
    call    g4_dispatch

    ; 6.4 2-Stage Split-K FlashDecoding + 4-Q-Head GQA Sharing
    ; Select S (n_splits):
    ;   FULL (hd=512): B==1 -> 32, B<=4 -> 8, B>4 -> 4
    ;   SWA  (hd=256): B==1 -> 8,  B<=4 -> 4, B>4 -> 2
    cmp     dword [rsp + 132], 0
    jne     .gqa_s_swa
    mov     r9d, 32
    cmp     r13d, 1
    jbe     .gqa_s_ready
    mov     r9d, 8
    cmp     r13d, 4
    jbe     .gqa_s_ready
    mov     r9d, 4
    jmp     .gqa_s_ready
.gqa_s_swa:
    mov     r9d, 8
    cmp     r13d, 1
    jbe     .gqa_s_ready
    mov     r9d, 4
    cmp     r13d, 4
    jbe     .gqa_s_ready
    mov     r9d, 2
.gqa_s_ready:
    mov     [rsp + 136], r9d            ; save n_splits (S)

    ; Stage 1: g4_gqa_attn_splitk_hd{256|512}, grid = (2, B, S), scratch = ARENA_LOGITS
    mov     dword [rsp + 0], ARENA_QKV
    mov     eax, [rsp + 112]
    mov     [rsp + 4], eax              ; q_stride
    mov     dword [rsp + 8], ARENA_LOGITS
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
    mov     [rsp + 48], r9d             ; n_splits (S)

    mov     esi, G4P_GQA_SPLITK_256
    cmp     dword [rsp + 132], 0
    jne     .gqa_sk_pipe_ok
    mov     esi, G4P_GQA_SPLITK_512
.gqa_sk_pipe_ok:
    mov     rdi, r14
    mov     rdx, rsp
    mov     ecx, 2                      ; 2 KV heads (4 Q heads/WG share K/V in L1)
    mov     r8d, r13d                   ; B
    ; r9d = S
    call    g4_dispatch                 ; includes vkrt_barrier_compute

    ; Stage 2: g4_gqa_reduce_hd{256|512}, grid = (8, B, 1)
    mov     dword [rsp + 0], ARENA_LOGITS
    mov     dword [rsp + 4], ARENA_ATT_OUT
    mov     eax, [rsp + 104]
    mov     [rsp + 8], eax              ; head_dim
    mov     dword [rsp + 12], 8         ; n_heads
    mov     eax, [rsp + 136]
    mov     [rsp + 16], eax             ; n_splits (S)
    mov     [rsp + 20], r13d            ; batch (B)

    mov     esi, G4P_GQA_REDUCE_256
    cmp     dword [rsp + 132], 0
    jne     .gqa_rd_pipe_ok
    mov     esi, G4P_GQA_REDUCE_512
.gqa_rd_pipe_ok:
    mov     rdi, r14
    mov     rdx, rsp
    mov     ecx, 8                      ; 8 Q heads
    mov     r8d, r13d                   ; B
    mov     r9d, 1
    call    g4_dispatch                 ; includes vkrt_barrier_compute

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

    ; 6.8 + 6.9 FFN gate+up + GeGLU:
    ;   B==1: fused g4_ffn_geglu_b1 (1 dispatch, -42 dispatches/-42 barriers)
    ;   B>1:  contiguous vk_q4_gemm_b{4,8} + g4_geglu (avoids 14.75 MB split-stream DRAM penalty)
    cmp     r13d, 1
    ja      .ffn_batched
    mov     eax, [r15 + G4L_W_GATE_UP]
    mov     [rsp + 0], eax
    mov     dword [rsp + 4], ARENA_XN
    mov     dword [rsp + 8], ARENA_FFN_ACT
    mov     dword [rsp + 12], 10240     ; N_half = 10240
    mov     dword [rsp + 16], 2560      ; K = 2560
    mov     [rsp + 20], r13d
    mov     dword [rsp + 24], 2560
    mov     dword [rsp + 28], 10240
    mov     rdi, r14
    mov     esi, G4P_FFN_GEGLU_B1
    mov     rdx, rsp
    mov     ecx, 1280                   ; 10240 / 8 pairs/WG
    mov     r8d, 1
    mov     r9d, 1
    call    g4_dispatch
    jmp     .ffn_done
.ffn_batched:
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
    mov     rdx, rsp
    call    g4_dispatch_gemm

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
    mov     ecx, 10
    mov     r8d, r13d
    mov     r9d, 1
    call    g4_dispatch
.ffn_done:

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
    mov     dword [rsp + 32], 0
    mov     dword [rsp + 36], 0
    mov     rdi, r14
    mov     esi, G4P_RMSNORM
    mov     rdx, rsp
    mov     ecx, r13d
    mov     r8d, 1
    mov     r9d, 1
    call    g4_dispatch

    ; 6.12 + 6.13 PLE inp_gate + GeGLU:
    ;   B==1: fused g4_ple_gate_geglu_b1 (-42 dispatches, -42 barriers)
    ;   B>1:  vk_q4_gemm_b{4,8} + g4_geglu (preserves max VGPR occupancy on Polaris 10)
    cmp     r13d, 1
    ja      .ple_batched
    mov     eax, [r15 + G4L_W_INP_GATE]
    mov     [rsp + 0], eax
    mov     dword [rsp + 4], ARENA_H
    mov     dword [rsp + 8], ARENA_PLE_G
    mov     dword [rsp + 12], 256
    mov     dword [rsp + 16], 2560
    mov     [rsp + 20], r13d
    mov     dword [rsp + 24], 2560
    mov     dword [rsp + 28], 256
    mov     eax, ebp
    shl     eax, 8                      ; l * 256
    add     eax, ARENA_PLE
    mov     [rsp + 32], eax             ; pc[8] = up_off
    mov     dword [rsp + 36], G4_PLE_TOTAL_DIM ; pc[9] = up_stride
    mov     rdi, r14
    mov     esi, G4P_PLE_GEGLU_B1
    mov     rdx, rsp
    mov     ecx, 16                     ; 256 / 16 rows/WG
    mov     r8d, 1
    mov     r9d, 1
    call    g4_dispatch
    jmp     .ple_done
.ple_batched:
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
    mov     rdx, rsp
    call    g4_dispatch_gemm

    mov     dword [rsp + 0], ARENA_PLE_G
    mov     eax, ebp
    shl     eax, 8
    add     eax, ARENA_PLE
    mov     [rsp + 4], eax
    mov     dword [rsp + 8], ARENA_PLE_G
    mov     dword [rsp + 12], 256
    mov     dword [rsp + 16], G4_PLE_TOTAL_DIM
    mov     dword [rsp + 20], 256
    mov     dword [rsp + 24], 256
    mov     [rsp + 28], r13d
    mov     rdi, r14
    mov     esi, G4P_GEGLU
    mov     rdx, rsp
    mov     ecx, 1
    mov     r8d, r13d
    mov     r9d, 1
    call    g4_dispatch
.ple_done:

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
    ; Layer 41 without logits (prefill): mode=2, no trailing barrier (fence guarantees completion)
    mov     dword [rsp + 20], 2
    mov     dword [rsp + 32], 0
    mov     dword [rsp + 36], 0
    mov     rdi, r14
    mov     esi, G4P_RMSNORM
    mov     rdx, rsp
    mov     ecx, r13d
    mov     r8d, 1
    mov     r9d, 1
    call    g4_dispatch_nobarrier
    jmp     .ple_norm_done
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
.ple_norm_done:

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
    mov     ecx, 16384                  ; n_wgs = 16384 (B=1: 16 rows/WG)
    mov     esi, G4P_LMHEAD_B1
    cmp     r13d, 1
    jbe     .lm_go
    mov     ecx, 8192                   ; n_wgs = 8192 (B=2..8: 32 rows/WG)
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

    ; Final Batched Pair Argmax -> readback_buf[0..B-1] (no barrier: fence + HOST_COHERENT)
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
    call    g4_dispatch_nobarrier

.skip_logits:
    mov     rdi, r14
    call    vkEndCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .fail

    ; Cache recorded batch size for static CB reuse
    mov     rax, [rsp + 144]
    mov     [rax], r13d

.submit_cb:
    mov     rdi, rbx
    mov     rsi, r14
    call    vkrt_submit_wait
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
; Embedded SPIR-V Shaders (9 shared vk_*.spv + 4 Gemma-4-specific g4_*.spv)
; ============================================================================
section .rodata
align 8
g4_spv_table:
    dq spv_embed_q4       - g4_spv_table, spv_embed_q4_end       - spv_embed_q4       ; 0: G4P_EMBED_Q4
    dq spv_rmsnorm        - g4_spv_table, spv_rmsnorm_end        - spv_rmsnorm        ; 1: G4P_RMSNORM
    dq spv_ple_combine    - g4_spv_table, spv_ple_combine_end    - spv_ple_combine    ; 2: G4P_PLE_COMBINE
    dq spv_q4_gemm_b1     - g4_spv_table, spv_q4_gemm_b1_end     - spv_q4_gemm_b1     ; 3: G4P_Q4_GEMM
    dq spv_qk_rope_kv_256 - g4_spv_table, spv_qk_rope_kv_256_end - spv_qk_rope_kv_256 ; 4: G4P_QK_ROPE_KV_256
    dq spv_gqa_splitk_256 - g4_spv_table, spv_gqa_splitk_256_end - spv_gqa_splitk_256 ; 5: G4P_GQA_SPLITK_256
    dq spv_geglu          - g4_spv_table, spv_geglu_end          - spv_geglu          ; 6: G4P_GEGLU
    dq spv_argmax         - g4_spv_table, spv_argmax_end         - spv_argmax         ; 7: G4P_ARGMAX
    dq spv_q4_gemm_b4     - g4_spv_table, spv_q4_gemm_b4_end     - spv_q4_gemm_b4     ; 8: G4P_Q4_GEMM_B4
    dq spv_q4_gemm_b8     - g4_spv_table, spv_q4_gemm_b8_end     - spv_q4_gemm_b8     ; 9: G4P_Q4_GEMM_B8
    dq spv_lmhead_b1      - g4_spv_table, spv_lmhead_b1_end      - spv_lmhead_b1      ; 10: G4P_LMHEAD_B1
    dq spv_lmhead_b4      - g4_spv_table, spv_lmhead_b4_end      - spv_lmhead_b4      ; 11: G4P_LMHEAD_B4
    dq spv_lmhead_b8      - g4_spv_table, spv_lmhead_b8_end      - spv_lmhead_b8      ; 12: G4P_LMHEAD_B8
    dq spv_qk_rope_kv_512 - g4_spv_table, spv_qk_rope_kv_512_end - spv_qk_rope_kv_512 ; 13: G4P_QK_ROPE_KV_512
    dq spv_gqa_splitk_512 - g4_spv_table, spv_gqa_splitk_512_end - spv_gqa_splitk_512 ; 14: G4P_GQA_SPLITK_512
    dq spv_gqa_reduce_256 - g4_spv_table, spv_gqa_reduce_256_end - spv_gqa_reduce_256 ; 15: G4P_GQA_REDUCE_256
    dq spv_gqa_reduce_512 - g4_spv_table, spv_gqa_reduce_512_end - spv_gqa_reduce_512 ; 16: G4P_GQA_REDUCE_512
    dq spv_ffn_geglu_b1   - g4_spv_table, spv_ffn_geglu_b1_end   - spv_ffn_geglu_b1   ; 17: G4P_FFN_GEGLU_B1
    dq spv_ple_geglu_b1   - g4_spv_table, spv_ple_geglu_b1_end   - spv_ple_geglu_b1   ; 18: G4P_PLE_GEGLU_B1

align 4
spv_embed_q4:       incbin "vk_embed_q4.spv"
spv_embed_q4_end:
align 4
spv_rmsnorm:        incbin "vk_rmsnorm.spv"
spv_rmsnorm_end:
align 4
spv_ple_combine:    incbin "g4_ple_combine.spv"
spv_ple_combine_end:
align 4
spv_q4_gemm_b1:     incbin "vk_q4_gemm_b1.spv"
spv_q4_gemm_b1_end:
align 4
spv_q4_gemm_b4:     incbin "vk_q4_gemm_b4.spv"
spv_q4_gemm_b4_end:
align 4
spv_q4_gemm_b8:     incbin "vk_q4_gemm_b8.spv"
spv_q4_gemm_b8_end:
align 4
spv_qk_rope_kv_256: incbin "g4_qk_norm_rope_kv_hd256.spv"
spv_qk_rope_kv_256_end:
align 4
spv_qk_rope_kv_512: incbin "g4_qk_norm_rope_kv_hd512.spv"
spv_qk_rope_kv_512_end:
align 4
spv_gqa_splitk_256: incbin "g4_gqa_attn_splitk_hd256.spv"
spv_gqa_splitk_256_end:
align 4
spv_gqa_splitk_512: incbin "g4_gqa_attn_splitk_hd512.spv"
spv_gqa_splitk_512_end:
align 4
spv_gqa_reduce_256: incbin "g4_gqa_reduce_hd256.spv"
spv_gqa_reduce_256_end:
align 4
spv_gqa_reduce_512: incbin "g4_gqa_reduce_hd512.spv"
spv_gqa_reduce_512_end:
align 4
spv_geglu:          incbin "g4_geglu.spv"
spv_geglu_end:
align 4
spv_ffn_geglu_b1:   incbin "g4_ffn_geglu_b1.spv"
spv_ffn_geglu_b1_end:
align 4
spv_ple_geglu_b1:   incbin "g4_ple_gate_geglu_b1.spv"
spv_ple_geglu_b1_end:
align 4
spv_argmax:         incbin "vk_argmax_pairs.spv"
spv_argmax_end:
align 4
spv_lmhead_b1:      incbin "vk_lmhead_argmax_b1.spv"
spv_lmhead_b1_end:
align 4
spv_lmhead_b4:      incbin "vk_lmhead_argmax_b4.spv"
spv_lmhead_b4_end:
align 4
spv_lmhead_b8:      incbin "vk_lmhead_argmax_b8.spv"
spv_lmhead_b8_end:

section .bss
align 64
g_ctx:              resb CTX_SIZE
align 64
g_g4:               resb G4S_STRUCT_SIZE
