; ============================================================================
; lfm3_vulkan.asm — Pure x86-64 NASM Vulkan 1.3 Engine for LFM3-1.7B-Looped
;                   (256K resident VRAM context, Q4 weights, Q8_0 KV-cache)
; Zero C, zero libc — libvulkan.so.1 via PLT + shared/syscalls.asm + math.asm
;
; Exports:
;   g_ctx, g_lfm3
;   int64  lfm3_model_init(const char *path, uint64 max_seq_override)
;   void   lfm3_model_free(void)
;   int64  lfm3_vk_init(void)
;   int64  lfm3_vk_reset_state(void)
;   uint32 lfm3_vk_forward(uint32 token_id, uint64 pos,
;                          int compute_logits, int copy_logits_to_cpu)
;   void   lfm3_vk_free(void)
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "lfm3_constants.inc"

extern sys_openat_ro
extern sys_close
extern sys_fstat
extern sys_mmap_file
extern sys_mmap_anon
extern sys_munmap
extern log_f64
extern exp_f64

; --- Direct libvulkan.so.1 symbols (called via wrt ..plt) ---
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
extern vkCmdFillBuffer

global g_ctx
global g_lfm3
global lfm3_model_init
global lfm3_model_free
global lfm3_vk_init
global lfm3_vk_reset_state
global lfm3_vk_save_state
global lfm3_vk_load_state
global lfm3_vk_snapshot_size
global lfm3_vk_export_snapshot
global lfm3_vk_import_snapshot
global lfm3_vk_forward
global lfm3_vk_prefill_batch
global lfm3_vk_free

%macro ALIGN64 1
    add     %1, 63
    and     %1, -64
%endmacro

%macro ZERO_MEM 2
    lea     rdi, [%1]
    xor     eax, eax
    mov     ecx, %2
    rep     stosb
%endmacro

; Q4_0 (fp16 scales): 18B per 32 weights = 36B (9 words) per 64 weights (K % 64 == 0)
%macro Q4_STRIDE_W 1
    shr     %1, 6
    imul    %1, 9
%endmacro

section .text

; ============================================================================
; int64 lfm3_model_init(const char *path [rdi], uint64 max_seq_override [rsi])
; Opens & mmaps .lfm3bin v1, validates header, populates g_ctx & g_lfm3,
; allocates host scratch buffers (logits, probs, prompt, gen) via mmap.
; Returns 0 on success, negative error code on failure.
; ============================================================================
lfm3_model_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, STAT_SIZE + 8          ; 6 pushes(48) + 152 + ret(8) = 208 (16B aligned)
    cld

    mov     r13, rdi                    ; save path across ZERO_MEM (clobbers rdi)
    mov     r12, rsi                    ; max_seq_override
    ZERO_MEM rel g_ctx, CTX_SIZE
    ZERO_MEM rel g_lfm3, LFM3_ST_TOTAL_SIZE

    lea     rbx, [rel g_ctx]
    lea     rbp, [rel g_lfm3]

    ; Open .lfm3bin read-only
    mov     rdi, r13
    call    sys_openat_ro
    test    rax, rax
    js      .err_open
    mov     r13, rax                    ; fd

    ; fstat -> file size
    mov     rdi, r13
    mov     rsi, rsp
    call    sys_fstat
    test    rax, rax
    js      .err_close
    mov     r14, [rsp + STAT_ST_SIZE]

    ; mmap entire file
    mov     rdi, r14
    mov     rsi, r13
    call    sys_mmap_file
    mov     r15, rax                    ; mmap_base

    mov     rdi, r13
    call    sys_close

    test    r15, r15
    js      .err_mmap

    ; Validate header bounds, magic "LFM3", version 1, file_size
    cmp     r14, LFM3_HEADER_BYTES
    jb      .err_hdr
    cmp     dword [r15 + LHDR_MAGIC], LFM3_MAGIC
    jne     .err_hdr
    cmp     dword [r15 + LHDR_VERSION], LFM3_VERSION
    jne     .err_hdr
    cmp     [r15 + LHDR_FILE_SIZE], r14
    ja      .err_hdr

    mov     [rbx + CTX_MMAP_BASE], r15
    mov     [rbx + CTX_MMAP_SIZE], r14

    ; Load scalar dimensions
    mov     eax, [r15 + LHDR_DIM]
    mov     [rbx + CTX_DIM], rax
    mov     eax, [r15 + LHDR_HIDDEN_DIM]
    mov     [rbx + CTX_HIDDEN_DIM], rax
    mov     eax, [r15 + LHDR_N_LAYERS]
    mov     [rbx + CTX_N_LAYERS], rax
    mov     eax, [r15 + LHDR_N_HEADS]
    mov     [rbx + CTX_N_HEADS], rax
    mov     eax, [r15 + LHDR_N_KV_HEADS]
    mov     [rbx + CTX_N_KV_HEADS], rax
    mov     eax, [r15 + LHDR_HEAD_DIM]
    mov     [rbx + CTX_HEAD_DIM], rax
    mov     eax, [r15 + LHDR_VOCAB_SIZE]
    mov     [rbx + CTX_VOCAB_SIZE], rax

    ; Validate core dimensions
    mov     rax, [rbx + CTX_DIM]
    test    rax, rax
    jz      .err_hdr
    test    rax, 63
    jnz     .err_hdr
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    test    rax, rax
    jz      .err_hdr
    test    rax, 63
    jnz     .err_hdr
    mov     rax, [rbx + CTX_N_LAYERS]
    test    rax, rax
    jz      .err_hdr
    mov     rax, [rbx + CTX_N_HEADS]
    test    rax, rax
    jz      .err_hdr
    mov     rcx, [rbx + CTX_N_KV_HEADS]
    test    rcx, rcx
    jz      .err_hdr
    xor     edx, edx
    div     rcx
    test    rdx, rdx
    jnz     .err_hdr
    mov     [rbp + LFM3_ST_GQA_RATIO], eax

    cmp     qword [rbx + CTX_VOCAB_SIZE], 0
    je      .err_hdr

    mov     rax, [rbx + CTX_HEAD_DIM]
    cmp     rax, 128
    jne     .err_hdr

    ; q_dim = n_heads * head_dim; kv_dim = n_kv_heads * head_dim
    mov     rax, [rbx + CTX_N_HEADS]
    imul    rax, [rbx + CTX_HEAD_DIM]
    test    rax, 63
    jnz     .err_hdr
    mov     [rbx + CTX_Q_DIM], rax

    mov     rax, [rbx + CTX_N_KV_HEADS]
    imul    rax, [rbx + CTX_HEAD_DIM]
    mov     [rbx + CTX_KV_DIM], rax

    ; max_seq_len with optional CLI override
    mov     eax, [r15 + LHDR_MAX_SEQ_LEN]
    test    eax, eax
    jz      .err_hdr
    test    r12, r12
    jz      .use_hdr_seq
    cmp     r12, rax
    ja      .use_hdr_seq
    mov     rax, r12
.use_hdr_seq:
    mov     [rbx + CTX_MAX_SEQ], rax

    ; LFM3-specific header fields (shader-pinned kernel=7, sliding_window=256)
    mov     eax, [r15 + LHDR_CONV_KERNEL]
    cmp     eax, 7
    jne     .err_hdr
    mov     [rbp + LFM3_ST_CONV_KERNEL], rax
    mov     eax, [r15 + LHDR_SLIDING_WINDOW]
    cmp     eax, 256
    jne     .err_hdr
    mov     [rbp + LFM3_ST_SLIDING_WIN], rax

    mov     eax, [r15 + LHDR_RMS_EPS]
    mov     [rbx + CTX_RMS_EPS], eax
    mov     eax, [r15 + LHDR_ROPE_THETA_FULL]
    mov     [rbp + LFM3_ST_ROPE_THETA_FULL], eax
    mov     eax, [r15 + LHDR_ROPE_THETA_SWA]
    mov     [rbp + LFM3_ST_ROPE_THETA_SWA], eax
    mov     eax, [r15 + LHDR_PARTIAL_ROT_FULL]
    mov     [rbp + LFM3_ST_PARTIAL_ROT_FULL], eax

    mov     eax, [r15 + LHDR_BOS_ID]
    mov     [rbp + LFM3_ST_BOS_ID], rax
    mov     eax, [r15 + LHDR_EOS_1]
    mov     [rbx + CTX_EOS_1], rax
    mov     eax, [r15 + LHDR_EOS_2]
    mov     [rbx + CTX_EOS_2], rax
    mov     eax, [r15 + LHDR_HT_MASK]
    mov     [rbx + CTX_HT_MASK], rax

    mov     eax, [r15 + LHDR_N_CONV_LAYERS]
    mov     [rbp + LFM3_ST_N_CONV_LAYERS], rax
    mov     eax, [r15 + LHDR_N_SWA_LAYERS]
    mov     [rbp + LFM3_ST_N_SWA_LAYERS], rax
    mov     eax, [r15 + LHDR_N_FULL_LAYERS]
    mov     [rbp + LFM3_ST_N_FULL_LAYERS], rax

    ; Validate tokenizer section & all 4 sub-offsets without 64-bit overflow
    mov     rax, [r15 + LHDR_OFF_TOKENIZER]
    cmp     rax, r14
    ja      .err_hdr
    mov     r8, r14
    sub     r8, rax                     ; rem = file_size - off_tokenizer
    cmp     r8, 32
    jb      .err_hdr
    lea     r9, [r15 + rax]             ; tok_base

    ; TOKH_OFF_B2T: <= rem && rem - off >= 1024
    mov     rcx, [r9 + TOKH_OFF_B2T]
    cmp     rcx, r8
    ja      .err_hdr
    mov     rdx, r8
    sub     rdx, rcx
    cmp     rdx, 1024
    jb      .err_hdr
    lea     rax, [r9 + rcx]
    mov     [rbx + CTX_B2T_PTR], rax

    ; TOKH_OFF_OFFSETS: <= rem && rem - off >= (vocab_size + 1) * 4
    mov     rcx, [r9 + TOKH_OFF_OFFSETS]
    cmp     rcx, r8
    ja      .err_hdr
    mov     rdx, r8
    sub     rdx, rcx
    mov     rax, [rbx + CTX_VOCAB_SIZE]
    inc     rax
    shl     rax, 2
    cmp     rdx, rax
    jb      .err_hdr
    lea     rax, [r9 + rcx]
    mov     [rbx + CTX_TOK_OFFS_PTR], rax

    ; TOKH_OFF_BYTES: <= rem
    mov     rcx, [r9 + TOKH_OFF_BYTES]
    cmp     rcx, r8
    ja      .err_hdr
    lea     rax, [r9 + rcx]
    mov     [rbx + CTX_TOK_BYTES_PTR], rax

    ; TOKH_OFF_HT: <= rem && rem - off >= (ht_mask + 1) * 16
    mov     rcx, [r9 + TOKH_OFF_HT]
    cmp     rcx, r8
    ja      .err_hdr
    mov     rdx, r8
    sub     rdx, rcx
    mov     rax, [rbx + CTX_HT_MASK]
    inc     rax
    shl     rax, 4
    cmp     rdx, rax
    jb      .err_hdr
    lea     rax, [r9 + rcx]
    mov     [rbx + CTX_HT_PTR], rax

    ; Validate off_embed & off_final_norm
    mov     rax, [r15 + LHDR_OFF_EMBED]
    cmp     rax, r14
    jae     .err_hdr
    lea     rcx, [r15 + rax]
    mov     [rbx + CTX_EMB_PTR], rcx

    mov     rcx, [r15 + LHDR_OFF_FINAL_NORM]
    cmp     rcx, r14
    ja      .err_hdr
    mov     rdx, r14
    sub     rdx, rcx                    ; r14 - off_final_norm
    mov     r8, [rbx + CTX_DIM]
    shl     r8, 2                       ; dim * 4
    cmp     rdx, r8
    jb      .err_hdr
    cmp     rcx, rax
    jb      .err_hdr
    lea     rdx, [r15 + rcx]
    mov     [rbx + CTX_FINAL_NORM_PTR], rdx
    sub     rcx, rax
    shr     rcx, 2
    mov     rdx, 0xFFFFFFFF
    cmp     rcx, rdx
    ja      .err_hdr
    mov     [rbp + LFM3_ST_FINAL_NORM_W], ecx

    ; Validate off_layer_table without 64-bit wraparound
    mov     r8, [r15 + LHDR_OFF_LAYER_TABLE]
    cmp     r8, r14
    ja      .err_hdr
    mov     rdx, r14
    sub     rdx, r8                     ; r14 - off_layer_table
    mov     rcx, [rbx + CTX_N_LAYERS]
    imul    rcx, LDESC_SIZE
    cmp     rcx, rdx
    ja      .err_hdr
    lea     r9, [r15 + r8]
    mov     [rbp + LFM3_ST_LAYER_TBL_PTR], r9

    ; Validate every LayerDesc[0..n_layers-1]: type, cache_slot, and weight word offsets
    mov     r10, r14
    sub     r10, [r15 + LHDR_OFF_EMBED]
    shr     r10, 2                      ; max_weight_words = (r14 - off_embed) >> 2
    xor     ecx, ecx
.chk_layer_lp:
    cmp     rcx, [rbx + CTX_N_LAYERS]
    jae     .chk_layers_done
    mov     eax, [r9 + LDESC_TYPE]
    mov     edx, [r9 + LDESC_CACHE_SLOT]
    cmp     eax, LFM3_LAYER_CONV
    je      .chk_slot_conv
    cmp     eax, LFM3_LAYER_SWA
    je      .chk_slot_swa
    cmp     eax, LFM3_LAYER_FULL
    jne     .err_hdr
    cmp     rdx, [rbp + LFM3_ST_N_FULL_LAYERS]
    jae     .err_hdr
    jmp     .chk_w_offs
.chk_slot_conv:
    cmp     rdx, [rbp + LFM3_ST_N_CONV_LAYERS]
    jae     .err_hdr
    jmp     .chk_w_offs
.chk_slot_swa:
    cmp     rdx, [rbp + LFM3_ST_N_SWA_LAYERS]
    jae     .err_hdr
.chk_w_offs:
    mov     edx, [r9 + LDESC_W_OP_NORM]
    cmp     rdx, r10
    jae     .err_hdr
    mov     edx, [r9 + LDESC_W_POST_OP_NORM]
    cmp     rdx, r10
    jae     .err_hdr
    mov     edx, [r9 + LDESC_W_FFN_NORM]
    cmp     rdx, r10
    jae     .err_hdr
    mov     edx, [r9 + LDESC_W_POST_FFN_NORM]
    cmp     rdx, r10
    jae     .err_hdr
    mov     edx, [r9 + LDESC_W_OP_A]
    cmp     rdx, r10
    jae     .err_hdr
    mov     edx, [r9 + LDESC_W_OP_B]
    cmp     rdx, r10
    jae     .err_hdr
    mov     edx, [r9 + LDESC_W_OP_C]
    cmp     rdx, r10
    jae     .err_hdr
    mov     edx, [r9 + LDESC_W_FFN_GATE_UP]
    cmp     rdx, r10
    jae     .err_hdr
    mov     edx, [r9 + LDESC_W_FFN_DOWN]
    cmp     rdx, r10
    jae     .err_hdr
    test    eax, eax                    ; W_OP_D used when type != 0 (swa/full)
    jz      .chk_layer_next
    mov     edx, [r9 + LDESC_W_OP_D]
    cmp     rdx, r10
    jae     .err_hdr
.chk_layer_next:
    add     r9, LDESC_SIZE
    inc     rcx
    jmp     .chk_layer_lp
.chk_layers_done:

    ; Allocate host scratch arena for logits, probs, prompt, gen
    xor     r12, r12
    mov     rax, [rbx + CTX_VOCAB_SIZE]
    shl     rax, 2                      ; vocab * 4
    mov     [rbx + CTX_BUF_LOGITS], r12
    add     r12, rax
    ALIGN64 r12
    mov     [rbx + CTX_BUF_PROBS], r12
    add     r12, rax
    ALIGN64 r12
    mov     [rbx + CTX_BUF_PROMPT], r12
    add     r12, LFM3_MAX_PROMPT_TOKS * 4
    ALIGN64 r12
    mov     [rbx + CTX_BUF_GEN], r12
    add     r12, LFM3_MAX_GEN_TOKS * 4
    ALIGN64 r12
    mov     [rbx + CTX_ARENA_SIZE], r12

    mov     rdi, r12
    call    sys_mmap_anon
    test    rax, rax
    js      .err_arena
    mov     [rbx + CTX_ARENA_BASE], rax

    add     [rbx + CTX_BUF_LOGITS], rax
    add     [rbx + CTX_BUF_PROBS], rax
    add     [rbx + CTX_BUF_PROMPT], rax
    add     [rbx + CTX_BUF_GEN], rax

    xor     eax, eax
    jmp     .ret

.err_arena:
    mov     rdi, r15
    mov     rsi, r14
    call    sys_munmap
    mov     qword [rbx + CTX_MMAP_BASE], 0
    mov     rax, -4
    jmp     .ret
.err_hdr:
    mov     rdi, r15
    mov     rsi, r14
    call    sys_munmap
    mov     qword [rbx + CTX_MMAP_BASE], 0
    mov     rax, -3
    jmp     .ret
.err_mmap:
    mov     rax, -2
    jmp     .ret
.err_close:
    mov     rdi, r13
    call    sys_close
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
; void lfm3_model_free(void)
; ============================================================================
lfm3_model_free:
    push    rbx
    lea     rbx, [rel g_ctx]
    mov     rdi, [rbx + CTX_ARENA_BASE]
    test    rdi, rdi
    jz      .unmap_file
    mov     rsi, [rbx + CTX_ARENA_SIZE]
    call    sys_munmap
    mov     qword [rbx + CTX_ARENA_BASE], 0
.unmap_file:
    mov     rdi, [rbx + CTX_MMAP_BASE]
    test    rdi, rdi
    jz      .done
    mov     rsi, [rbx + CTX_MMAP_SIZE]
    call    sys_munmap
    mov     qword [rbx + CTX_MMAP_BASE], 0
.done:
    pop     rbx
    ret

; ============================================================================
; Internal: int32 vk_find_mem_type(uint32 type_bits [edi], uint32 req_flags [esi])
; ============================================================================
vk_find_mem_type:
    lea     r8, [rel g_lfm3 + LFM3_ST_MEM_PROPS]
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
; ============================================================================
vk_create_buffer_and_mem:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 120                    ; 6 pushes(48) + 120 + ret(8) = 176 (16B aligned)

    mov     r12, rdi
    mov     r13d, esi
    mov     r14d, edx
    mov     r15, rcx
    mov     rbp, r8
    lea     rbx, [rel g_lfm3]

    mov     qword [r15], 0
    mov     qword [rbp], 0

    ZERO_MEM rsp, VK_BUF_CI_SIZE
    mov     dword [rsp + VK_BUF_CI_STYPE], VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO
    mov     [rsp + VK_BUF_CI_BUF_SIZE], r12
    mov     [rsp + VK_BUF_CI_USAGE], r13d
    mov     dword [rsp + VK_BUF_CI_SHARING_MODE], VK_SHARING_MODE_EXCLUSIVE

    mov     rdi, [rbx + LFM3_ST_DEVICE]
    mov     rsi, rsp
    xor     edx, edx
    mov     rcx, r15
    call    vkCreateBuffer wrt ..plt
    test    eax, eax
    jnz     .err_buf

    mov     rdi, [rbx + LFM3_ST_DEVICE]
    mov     rsi, [r15]
    lea     rdx, [rsp + 56]
    call    vkGetBufferMemoryRequirements wrt ..plt

    mov     edi, [rsp + 56 + VK_MEM_REQ_TYPE_BITS]
    mov     esi, r14d
    call    vk_find_mem_type
    test    eax, eax
    js      .err_mem_type

    mov     r12d, eax
    ZERO_MEM rsp + 80, VK_MEM_ALLOC_SIZE
    mov     dword [rsp + 80 + VK_MEM_ALLOC_STYPE], VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO
    mov     rax, [rsp + 56 + VK_MEM_REQ_ALLOC_SIZE]
    mov     [rsp + 80 + VK_MEM_ALLOC_ALLOC_SIZE], rax
    mov     [rsp + 80 + VK_MEM_ALLOC_TYPE_IDX], r12d

    mov     rdi, [rbx + LFM3_ST_DEVICE]
    lea     rsi, [rsp + 80]
    xor     edx, edx
    mov     rcx, rbp
    call    vkAllocateMemory wrt ..plt
    test    eax, eax
    jnz     .err_alloc

    mov     rdi, [rbx + LFM3_ST_DEVICE]
    mov     rsi, [r15]
    mov     rdx, [rbp]
    xor     ecx, ecx
    call    vkBindBufferMemory wrt ..plt
    test    eax, eax
    jnz     .err_bind

    xor     eax, eax
    jmp     .ret

.err_bind:
    mov     rdi, [rbx + LFM3_ST_DEVICE]
    mov     rsi, [rbp]
    xor     edx, edx
    call    vkFreeMemory wrt ..plt
    mov     qword [rbp], 0
.err_alloc:
.err_mem_type:
    mov     rdi, [rbx + LFM3_ST_DEVICE]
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
; ============================================================================
vk_submit_and_wait:
    push    rbx
    sub     rsp, 80                     ; 1 push(8) + 80 + ret(8) = 96 (16B aligned)
    lea     rbx, [rel g_lfm3]

    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    call    vkEndCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .err

    ZERO_MEM rsp, VK_SUBMIT_INFO_SIZE
    mov     dword [rsp + VK_SUBMIT_INFO_STYPE], VK_STRUCTURE_TYPE_SUBMIT_INFO
    mov     dword [rsp + VK_SUBMIT_INFO_CMD_COUNT], 1
    lea     rax, [rbx + LFM3_ST_CMD_BUF]
    mov     [rsp + VK_SUBMIT_INFO_P_CMDS], rax

    mov     rdi, [rbx + LFM3_ST_QUEUE]
    mov     esi, 1
    mov     rdx, rsp
    mov     rcx, [rbx + LFM3_ST_FENCE]
    call    vkQueueSubmit wrt ..plt
    test    eax, eax
    jnz     .err

    mov     rdi, [rbx + LFM3_ST_DEVICE]
    mov     esi, 1
    lea     rdx, [rbx + LFM3_ST_FENCE]
    mov     ecx, 1
    mov     r8, VK_TIMEOUT_INF
    call    vkWaitForFences wrt ..plt
    test    eax, eax
    jnz     .err

    mov     rdi, [rbx + LFM3_ST_DEVICE]
    mov     esi, 1
    lea     rdx, [rbx + LFM3_ST_FENCE]
    call    vkResetFences wrt ..plt
    test    eax, eax
    jnz     .err

    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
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
; ============================================================================
vk_emit_barrier:
    push    rbx
    sub     rsp, 64                     ; 1 push(8) + 64 + ret(8) = 80 (16B aligned)
    lea     rbx, [rel g_lfm3]

    mov     dword [rsp + 32 + VK_MEM_BARRIER_STYPE], VK_STRUCTURE_TYPE_MEMORY_BARRIER
    mov     dword [rsp + 32 + 4], 0
    mov     qword [rsp + 32 + 8], 0
    mov     [rsp + 32 + VK_MEM_BARRIER_SRC_ACCESS], edx
    mov     [rsp + 32 + VK_MEM_BARRIER_DST_ACCESS], ecx

    mov     qword [rsp + 0], 0
    mov     qword [rsp + 8], 0
    mov     qword [rsp + 16], 0
    mov     qword [rsp + 24], 0

    mov     edx, esi
    mov     esi, edi
    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    xor     ecx, ecx
    mov     r8d, 1
    lea     r9, [rsp + 32]
    call    vkCmdPipelineBarrier wrt ..plt

    add     rsp, 64
    pop     rbx
    ret

; ============================================================================
; Internal: void vk_dispatch_pipe(uint32 pipe_idx [edi], const void *pc [rsi],
;                                 uint32 group_x [edx])
; ============================================================================
vk_dispatch_pipe:
    mov     ecx, 1
vk_dispatch_pipe_2d:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8                      ; 4 pushes(32) + 8 + ret(8) = 48 (16B aligned)

    lea     rbx, [rel g_lfm3]
    mov     r12, rsi
    mov     r13d, edx                   ; group_x
    mov     r14d, ecx                   ; group_y

    mov     eax, edi
    mov     rdx, [rbx + LFM3_ST_PIPELINES + rax*8]
    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     esi, VK_PIPELINE_BIND_POINT_COMPUTE
    call    vkCmdBindPipeline wrt ..plt

    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     rsi, [rbx + LFM3_ST_PIPE_LAYOUT]
    mov     edx, VK_SHADER_STAGE_COMPUTE_BIT
    xor     ecx, ecx
    mov     r8d, LFM3_PUSH_CONST_SIZE
    mov     r9, r12
    call    vkCmdPushConstants wrt ..plt

    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     esi, r13d
    mov     edx, r14d
    mov     ecx, 1
    call    vkCmdDispatch wrt ..plt

    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; Internal: void compute_inv_freq_f32(float *dst [rdi], uint64 head_dim [rsi],
;                                     uint64 rot_half [rdx], float theta [xmm0])
; Computes inv_freq[i] = theta^(-2*i/head_dim) for i < rot_half, else 0.0f.
; ============================================================================
compute_inv_freq_f32:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 24                     ; 4 pushes(32) + 24 + ret(8) = 64 (16B aligned)

    mov     r12, rdi                    ; dst
    mov     r13, rsi                    ; head_dim
    mov     r14, rdx                    ; rot_half

    cvtss2sd xmm0, xmm0
    call    log_f64                     ; xmm0 = ln(theta)
    cvtsi2sd xmm1, r13                  ; (double)head_dim
    divsd   xmm0, xmm1                  ; ln(theta) / head_dim
    xorpd   xmm0, [rel lfm3_d_sign]     ; -ln(theta) / head_dim
    movsd   [rsp], xmm0                 ; step

    shr     r13, 1                      ; half_dim = head_dim / 2
    xor     ebx, ebx
.lp:
    cmp     rbx, r13
    jae     .done
    cmp     rbx, r14
    jae     .store_zero
    lea     rax, [rbx + rbx]            ; 2 * i
    cvtsi2sd xmm0, rax
    mulsd   xmm0, [rsp]
    call    exp_f64
    cvtsd2ss xmm0, xmm0
    movss   [r12 + rbx*4], xmm0
    inc     rbx
    jmp     .lp
.store_zero:
    mov     dword [r12 + rbx*4], 0
    inc     rbx
    jmp     .lp
.done:
    add     rsp, 24
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; int64 lfm3_vk_reset_state(void)
; Zeroes conv_state in arena_buf via vkCmdFillBuffer (for init & /clear).
; ============================================================================
lfm3_vk_reset_state:
    push    rbx
    sub     rsp, 48                     ; 1 push(8) + 48 + ret(8) = 64 (16B aligned)
    lea     rbx, [rel g_lfm3]

    mov     rcx, [rbx + LFM3_ST_CONV_STATE_BYTES]
    test    rcx, rcx
    jz      .ok

    ZERO_MEM rsp, VK_CMD_BUF_BI_SIZE
    mov     dword [rsp + VK_CMD_BUF_BI_STYPE], VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
    mov     dword [rsp + VK_CMD_BUF_BI_FLAGS], VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT

    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     rsi, rsp
    call    vkBeginCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .err

    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     rsi, [rbx + LFM3_ST_ARENA_BUF]
    mov     edx, [rbx + LFM3_ST_OFF_CONV_STATE]
    shl     rdx, 2                      ; dstOffset in bytes
    mov     rcx, [rbx + LFM3_ST_CONV_STATE_BYTES]
    xor     r8d, r8d                    ; data = 0
    call    vkCmdFillBuffer wrt ..plt

    call    vk_submit_and_wait
    test    rax, rax
    jnz     .err
.ok:
    xor     eax, eax
    jmp     .ret
.err:
    mov     rax, -1
.ret:
    add     rsp, 48
    pop     rbx
    ret

; ============================================================================
; int64 lfm3_vk_save_state(uint32 slot [edi])  (slot in {0, 1})
; int64 lfm3_vk_load_state(uint32 slot [edi])  (slot in {0, 1})
; Copies live conv_state (arena_buf) + live swa_kv (kv_buf) to/from checkpoint
; slot in a single Vulkan command buffer (~0.05 ms on Polaris 10).
; ============================================================================
lfm3_vk_save_state:
    xor     esi, esi                    ; dir = 0 (save: live -> ckpt)
    jmp     lfm3_vk_copy_state_common

lfm3_vk_load_state:
    mov     esi, 1                      ; dir = 1 (load: ckpt -> live)

lfm3_vk_copy_state_common:
    push    rbx
    push    r12
    push    r13
    sub     rsp, 80                     ; 3 pushes(24) + 80 + ret(8) = 112 (16B aligned)
    lea     rbx, [rel g_lfm3]
    mov     r12d, edi                   ; slot (0 or 1)
    mov     r13d, esi                   ; dir (0=save, 1=load)
    cmp     r12d, 1
    ja      .err

    ZERO_MEM rsp, VK_CMD_BUF_BI_SIZE
    mov     dword [rsp + VK_CMD_BUF_BI_STYPE], VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
    mov     dword [rsp + VK_CMD_BUF_BI_FLAGS], VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT

    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     rsi, rsp
    call    vkBeginCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .err

    ; 1. Copy conv_state in arena_buf if conv_state_bytes > 0
    mov     rcx, [rbx + LFM3_ST_CONV_STATE_BYTES]
    test    rcx, rcx
    jz      .copy_swa
    mov     eax, [rbx + LFM3_ST_OFF_CONV_STATE]
    shl     rax, 2                      ; live conv byte offset
    mov     edx, [rbx + LFM3_ST_OFF_CONV_CKPT0]
    test    r12d, r12d
    jz      .conv_slot_ok
    mov     edx, [rbx + LFM3_ST_OFF_CONV_CKPT1]
.conv_slot_ok:
    shl     rdx, 2                      ; ckpt conv byte offset
    test    r13d, r13d
    jz      .conv_dir_ok
    xchg    rax, rdx                    ; load: src=ckpt, dst=live
.conv_dir_ok:
    mov     [rsp + 48 + VK_BUF_COPY_SRC_OFF], rax
    mov     [rsp + 48 + VK_BUF_COPY_DST_OFF], rdx
    mov     [rsp + 48 + VK_BUF_COPY_COPY_SIZE], rcx
    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     rsi, [rbx + LFM3_ST_ARENA_BUF]
    mov     rdx, rsi
    mov     ecx, 1
    lea     r8, [rsp + 48]
    call    vkCmdCopyBuffer wrt ..plt

.copy_swa:
    ; 2. Copy swa_kv in kv_buf if swa_kv_bytes > 0
    mov     rcx, [rbx + LFM3_ST_SWA_KV_BYTES]
    test    rcx, rcx
    jz      .do_submit
    mov     eax, [rbx + LFM3_ST_SWA_KV_BASE_W]
    shl     rax, 2                      ; live swa byte offset
    mov     edx, [rbx + LFM3_ST_SWA_CKPT0_W]
    test    r12d, r12d
    jz      .swa_slot_ok
    mov     edx, [rbx + LFM3_ST_SWA_CKPT1_W]
.swa_slot_ok:
    shl     rdx, 2                      ; ckpt swa byte offset
    test    r13d, r13d
    jz      .swa_dir_ok
    xchg    rax, rdx                    ; load: src=ckpt, dst=live
.swa_dir_ok:
    mov     [rsp + 48 + VK_BUF_COPY_SRC_OFF], rax
    mov     [rsp + 48 + VK_BUF_COPY_DST_OFF], rdx
    mov     [rsp + 48 + VK_BUF_COPY_COPY_SIZE], rcx
    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     rsi, [rbx + LFM3_ST_KV_BUF]
    mov     rdx, rsi
    mov     ecx, 1
    lea     r8, [rsp + 48]
    call    vkCmdCopyBuffer wrt ..plt

.do_submit:
    call    vk_submit_and_wait
    test    rax, rax
    jnz     .err
    xor     eax, eax
    jmp     .ret
.err:
    mov     rax, -1
.ret:
    add     rsp, 80
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; uint64 lfm3_vk_snapshot_size(uint64 n_tokens [rdi]) -> rax
; Returns exact byte size of [conv_state | swa_kv | full_kv(0..n_tokens)].
; ============================================================================
lfm3_vk_snapshot_size:
    lea     r8, [rel g_lfm3]
    lea     r9, [rel g_ctx]
    mov     rax, [r8 + LFM3_ST_N_FULL_LAYERS]
    shl     rax, 1                      ; 2 * n_full_layers (K + V)
    imul    rax, [r9 + CTX_N_KV_HEADS]  ; n_slices = 2 * n_full_layers * n_kv_heads
    imul    rax, rdi                    ; n_slices * n_tokens
    imul    rax, LFM3_KV_Q8_WORDS_PER_HD * 4 ; * 136 bytes per token-head
    add     rax, [r8 + LFM3_ST_CONV_STATE_BYTES]
    add     rax, [r8 + LFM3_ST_SWA_KV_BYTES]
    ret

; ============================================================================
; int64 lfm3_vk_export_snapshot(void *dst [rdi], uint64 n_tokens [rsi]) -> rax
; int64 lfm3_vk_import_snapshot(const void *src [rdi], uint64 n_tokens [rsi]) -> rax
; Copies [conv_state | swa_kv | full_kv(0..n_tokens)] between GPU VRAM and
; host RAM via the persistent 4 MiB DMA transfer buffer. Returns 0 or -1.
; ============================================================================
lfm3_vk_export_snapshot:
    xor     edx, edx                    ; dir = 0 (GPU -> RAM)
    jmp     lfm3_vk_snapshot_common

lfm3_vk_import_snapshot:
    mov     edx, 1                      ; dir = 1 (RAM -> GPU)

lfm3_vk_snapshot_common:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Stack layout (6 pushes = 48B + ret 8B = 56B -> need 1608B so 1664 % 16 == 0):
    ;   [rsp + 0..31]     : VkCommandBufferBeginInfo (32B)
    ;   [rsp + 32..55]    : single VkBufferCopy (24B) for conv/swa
    ;   [rsp + 56..63]    : n_slices (uint64)
    ;   [rsp + 64..71]    : slice_bytes (uint64 = n_tokens * 136)
    ;   [rsp + 72..79]    : head_stride_bytes (uint64 = max_seq * 136)
    ;   [rsp + 80..87]    : cur_slice (uint64)
    ;   [rsp + 88..95]    : cur_slice_off (uint64)
    ;   [rsp + 96..103]   : batch_bytes (uint64)
    ;   [rsp + 104..111]  : batch_count (uint64)
    ;   [rsp + 112..1647] : VkBufferCopy[64] (64 * 24 = 1536B)
    sub     rsp, 1656                   ; 48 + 8 + 1656 = 1712 (1712 % 16 == 0!)
    cld

    lea     rbx, [rel g_lfm3]
    lea     rbp, [rel g_ctx]
    mov     r12, rdi                    ; host_ptr (cursor)
    mov     r13, rsi                    ; n_tokens
    mov     r14d, edx                   ; dir (0=export, 1=import)

    cmp     r13, [rbp + CTX_MAX_SEQ]
    ja      .snap_err
    mov     rax, [rbx + LFM3_ST_XFER_MAP]
    test    rax, rax
    jz      .snap_err

    ; --- 1. Transfer conv_state (arena_buf <-> host_ptr) ---
    mov     r15, [rbx + LFM3_ST_CONV_STATE_BYTES]
    test    r15, r15
    jz      .snap_swa
    cmp     r15, LFM3_XFER_BUF_BYTES
    ja      .snap_err

    test    r14d, r14d
    jz      .conv_exp
    ; Import conv_state: memcpy host_ptr -> xfer_map, then GPU copy xfer -> arena
    mov     rdi, [rbx + LFM3_ST_XFER_MAP]
    mov     rsi, r12
    mov     rcx, r15
    rep     movsb
    mov     qword [rsp + 32 + VK_BUF_COPY_SRC_OFF], 0
    mov     eax, [rbx + LFM3_ST_OFF_CONV_STATE]
    shl     rax, 2
    mov     [rsp + 32 + VK_BUF_COPY_DST_OFF], rax
    mov     [rsp + 32 + VK_BUF_COPY_COPY_SIZE], r15
    ZERO_MEM rsp, VK_CMD_BUF_BI_SIZE
    mov     dword [rsp + VK_CMD_BUF_BI_STYPE], VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
    mov     dword [rsp + VK_CMD_BUF_BI_FLAGS], VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     rsi, rsp
    call    vkBeginCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .snap_err
    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     rsi, [rbx + LFM3_ST_XFER_BUF]
    mov     rdx, [rbx + LFM3_ST_ARENA_BUF]
    mov     ecx, 1
    lea     r8, [rsp + 32]
    call    vkCmdCopyBuffer wrt ..plt
    call    vk_submit_and_wait
    test    rax, rax
    jnz     .snap_err
    add     r12, r15
    jmp     .snap_swa

.conv_exp:
    mov     eax, [rbx + LFM3_ST_OFF_CONV_STATE]
    shl     rax, 2
    mov     [rsp + 32 + VK_BUF_COPY_SRC_OFF], rax
    mov     qword [rsp + 32 + VK_BUF_COPY_DST_OFF], 0
    mov     [rsp + 32 + VK_BUF_COPY_COPY_SIZE], r15
    ZERO_MEM rsp, VK_CMD_BUF_BI_SIZE
    mov     dword [rsp + VK_CMD_BUF_BI_STYPE], VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
    mov     dword [rsp + VK_CMD_BUF_BI_FLAGS], VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     rsi, rsp
    call    vkBeginCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .snap_err
    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     rsi, [rbx + LFM3_ST_ARENA_BUF]
    mov     rdx, [rbx + LFM3_ST_XFER_BUF]
    mov     ecx, 1
    lea     r8, [rsp + 32]
    call    vkCmdCopyBuffer wrt ..plt
    call    vk_submit_and_wait
    test    rax, rax
    jnz     .snap_err
    mov     rdi, r12
    mov     rsi, [rbx + LFM3_ST_XFER_MAP]
    mov     rcx, r15
    rep     movsb
    add     r12, r15

.snap_swa:
    ; --- 2. Transfer swa_kv (kv_buf[swa_base] <-> host_ptr) ---
    mov     r15, [rbx + LFM3_ST_SWA_KV_BYTES]
    test    r15, r15
    jz      .snap_full
    cmp     r15, LFM3_XFER_BUF_BYTES
    ja      .snap_err

    test    r14d, r14d
    jz      .swa_exp
    mov     rdi, [rbx + LFM3_ST_XFER_MAP]
    mov     rsi, r12
    mov     rcx, r15
    rep     movsb
    mov     qword [rsp + 32 + VK_BUF_COPY_SRC_OFF], 0
    mov     eax, [rbx + LFM3_ST_SWA_KV_BASE_W]
    shl     rax, 2
    mov     [rsp + 32 + VK_BUF_COPY_DST_OFF], rax
    mov     [rsp + 32 + VK_BUF_COPY_COPY_SIZE], r15
    ZERO_MEM rsp, VK_CMD_BUF_BI_SIZE
    mov     dword [rsp + VK_CMD_BUF_BI_STYPE], VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
    mov     dword [rsp + VK_CMD_BUF_BI_FLAGS], VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     rsi, rsp
    call    vkBeginCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .snap_err
    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     rsi, [rbx + LFM3_ST_XFER_BUF]
    mov     rdx, [rbx + LFM3_ST_KV_BUF]
    mov     ecx, 1
    lea     r8, [rsp + 32]
    call    vkCmdCopyBuffer wrt ..plt
    call    vk_submit_and_wait
    test    rax, rax
    jnz     .snap_err
    add     r12, r15
    jmp     .snap_full

.swa_exp:
    mov     eax, [rbx + LFM3_ST_SWA_KV_BASE_W]
    shl     rax, 2
    mov     [rsp + 32 + VK_BUF_COPY_SRC_OFF], rax
    mov     qword [rsp + 32 + VK_BUF_COPY_DST_OFF], 0
    mov     [rsp + 32 + VK_BUF_COPY_COPY_SIZE], r15
    ZERO_MEM rsp, VK_CMD_BUF_BI_SIZE
    mov     dword [rsp + VK_CMD_BUF_BI_STYPE], VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
    mov     dword [rsp + VK_CMD_BUF_BI_FLAGS], VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     rsi, rsp
    call    vkBeginCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .snap_err
    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     rsi, [rbx + LFM3_ST_KV_BUF]
    mov     rdx, [rbx + LFM3_ST_XFER_BUF]
    mov     ecx, 1
    lea     r8, [rsp + 32]
    call    vkCmdCopyBuffer wrt ..plt
    call    vk_submit_and_wait
    test    rax, rax
    jnz     .snap_err
    mov     rdi, r12
    mov     rsi, [rbx + LFM3_ST_XFER_MAP]
    mov     rcx, r15
    rep     movsb
    add     r12, r15

.snap_full:
    ; --- 3. Batched transfer of all full-KV slices (2 * n_full_layers * n_kv_heads) ---
    test    r13, r13
    jz      .snap_ok
    mov     rax, [rbx + LFM3_ST_N_FULL_LAYERS]
    shl     rax, 1
    imul    rax, [rbp + CTX_N_KV_HEADS]
    test    rax, rax
    jz      .snap_ok
    mov     [rsp + 56], rax             ; n_slices

    mov     rax, r13
    imul    rax, LFM3_KV_Q8_WORDS_PER_HD * 4
    mov     [rsp + 64], rax             ; slice_bytes = n_tokens * 136

    mov     rax, [rbp + CTX_MAX_SEQ]
    imul    rax, LFM3_KV_Q8_WORDS_PER_HD * 4
    mov     [rsp + 72], rax             ; head_stride_bytes = max_seq * 136

    mov     qword [rsp + 80], 0         ; cur_slice = 0
    mov     qword [rsp + 88], 0         ; cur_slice_off = 0

.snap_batch_lp:
    mov     rax, [rsp + 80]
    cmp     rax, [rsp + 56]
    jae     .snap_ok

    mov     qword [rsp + 96], 0         ; batch_bytes = 0
    mov     qword [rsp + 104], 0        ; batch_count = 0

.snap_pack_lp:
    mov     rax, [rsp + 80]             ; cur_slice
    cmp     rax, [rsp + 56]
    jae     .snap_flush
    mov     rcx, [rsp + 104]            ; batch_count
    cmp     rcx, 64
    jae     .snap_flush
    mov     rdx, LFM3_XFER_BUF_BYTES
    sub     rdx, [rsp + 96]             ; xfer_rem
    jz      .snap_flush

    mov     r8, [rsp + 64]              ; slice_bytes
    sub     r8, [rsp + 88]              ; slice_rem = slice_bytes - cur_slice_off
    cmp     r8, rdx
    jbe     .snap_chk_ok
    mov     r8, rdx                     ; chunk = min(slice_rem, xfer_rem)
.snap_chk_ok:
    ; kv_off = cur_slice * head_stride_bytes + cur_slice_off
    ; (since full_kv is contiguous [layer][K/V][head][pos], slice index is flat!)
    mov     r9, rax
    imul    r9, [rsp + 72]
    add     r9, [rsp + 88]              ; kv_off
    mov     r10, [rsp + 96]             ; xfer_off

    ; Store VkBufferCopy at [rsp + 112 + batch_count * 24]
    imul    r11, rcx, 24
    lea     r11, [rsp + 112 + r11]
    test    r14d, r14d
    jz      .pack_exp
    ; Import: src=xfer_off, dst=kv_off
    mov     [r11 + VK_BUF_COPY_SRC_OFF], r10
    mov     [r11 + VK_BUF_COPY_DST_OFF], r9
    jmp     .pack_sz
.pack_exp:
    ; Export: src=kv_off, dst=xfer_off
    mov     [r11 + VK_BUF_COPY_SRC_OFF], r9
    mov     [r11 + VK_BUF_COPY_DST_OFF], r10
.pack_sz:
    mov     [r11 + VK_BUF_COPY_COPY_SIZE], r8

    add     [rsp + 96], r8              ; batch_bytes += chunk
    inc     qword [rsp + 104]           ; batch_count++
    add     [rsp + 88], r8              ; cur_slice_off += chunk
    mov     r9, [rsp + 88]
    cmp     r9, [rsp + 64]
    jb      .snap_pack_lp
    mov     qword [rsp + 88], 0
    inc     qword [rsp + 80]
    jmp     .snap_pack_lp

.snap_flush:
    mov     r15, [rsp + 96]             ; batch_bytes
    test    r15, r15
    jz      .snap_ok

    test    r14d, r14d
    jz      .flush_exp
    ; Import: memcpy host_ptr -> xfer_map, then vkCmdCopyBuffer(xfer -> kv)
    mov     rdi, [rbx + LFM3_ST_XFER_MAP]
    mov     rsi, r12
    mov     rcx, r15
    rep     movsb

    ZERO_MEM rsp, VK_CMD_BUF_BI_SIZE
    mov     dword [rsp + VK_CMD_BUF_BI_STYPE], VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
    mov     dword [rsp + VK_CMD_BUF_BI_FLAGS], VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     rsi, rsp
    call    vkBeginCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .snap_err
    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     rsi, [rbx + LFM3_ST_XFER_BUF]
    mov     rdx, [rbx + LFM3_ST_KV_BUF]
    mov     ecx, [rsp + 104]
    lea     r8, [rsp + 112]
    call    vkCmdCopyBuffer wrt ..plt
    call    vk_submit_and_wait
    test    rax, rax
    jnz     .snap_err
    add     r12, r15
    jmp     .snap_batch_lp

.flush_exp:
    ZERO_MEM rsp, VK_CMD_BUF_BI_SIZE
    mov     dword [rsp + VK_CMD_BUF_BI_STYPE], VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
    mov     dword [rsp + VK_CMD_BUF_BI_FLAGS], VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     rsi, rsp
    call    vkBeginCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .snap_err
    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     rsi, [rbx + LFM3_ST_KV_BUF]
    mov     rdx, [rbx + LFM3_ST_XFER_BUF]
    mov     ecx, [rsp + 104]
    lea     r8, [rsp + 112]
    call    vkCmdCopyBuffer wrt ..plt
    call    vk_submit_and_wait
    test    rax, rax
    jnz     .snap_err
    mov     rdi, r12
    mov     rsi, [rbx + LFM3_ST_XFER_MAP]
    mov     rcx, r15
    rep     movsb
    add     r12, r15
    jmp     .snap_batch_lp

.snap_ok:
    xor     eax, eax
    jmp     .snap_ret
.snap_err:
    mov     rax, -1
.snap_ret:
    add     rsp, 1656
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; int64 lfm3_vk_init(void)
; Initializes Vulkan 1.3 device, 4 SSBOs (weights, arena, readback, kv_buf),
; validates maxStorageBufferRange + 64-bit overflows, uploads weights & RoPE
; tables, zeroes conv_state, creates 8 compute pipelines.
; ============================================================================
lfm3_vk_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 1032                   ; 6 pushes(48) + 1032 + ret(8) = 1088 (16B aligned)
    cld

    lea     rbx, [rel g_lfm3]
    lea     rbp, [rel g_ctx]

    ; --- 1. Precompute scalars & Q4 row strides ---
    mov     rax, [rbp + CTX_HEAD_DIM]
    cvtsi2ss xmm0, rax
    sqrtss  xmm0, xmm0
    movss   xmm1, [rel lfm3_f_one]
    divss   xmm1, xmm0
    movss   [rbx + LFM3_ST_ATT_SCALE], xmm1

    mov     rax, [rbp + CTX_DIM]
    Q4_STRIDE_W rax
    mov     [rbx + LFM3_ST_Q4_DIM_STRIDE_W], eax

    mov     rax, [rbp + CTX_Q_DIM]
    Q4_STRIDE_W rax
    mov     [rbx + LFM3_ST_Q4_QDIM_STRIDE_W], eax

    mov     rax, [rbp + CTX_HIDDEN_DIM]
    Q4_STRIDE_W rax
    mov     [rbx + LFM3_ST_Q4_HID_STRIDE_W], eax

    ; --- 2. vkCreateInstance (Vulkan 1.3) ---
    ZERO_MEM rsp, VK_APP_INFO_SIZE + VK_INST_CI_SIZE
    mov     dword [rsp + VK_APP_INFO_STYPE], VK_STRUCTURE_TYPE_APPLICATION_INFO
    mov     dword [rsp + VK_APP_INFO_API_VERSION], VK_API_VERSION_1_3

    mov     dword [rsp + 48 + VK_INST_CI_STYPE], VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO
    mov     [rsp + 48 + VK_INST_CI_P_APP_INFO], rsp

    lea     rdi, [rsp + 48]
    xor     esi, esi
    lea     rdx, [rbx + LFM3_ST_INSTANCE]
    call    vkCreateInstance wrt ..plt
    test    eax, eax
    jnz     .err_inst

    ; --- 3. vkEnumeratePhysicalDevices + vkGetPhysicalDeviceProperties ---
    mov     dword [rsp + 0], 0
    mov     rdi, [rbx + LFM3_ST_INSTANCE]
    mov     rsi, rsp
    xor     edx, edx
    call    vkEnumeratePhysicalDevices wrt ..plt
    test    eax, eax
    jnz     .err_phys
    mov     eax, [rsp + 0]
    test    eax, eax
    jz      .err_phys
    cmp     eax, LFM3_MAX_PHYS_DEVS
    jbe     .phys_cnt_ok
    mov     dword [rsp + 0], LFM3_MAX_PHYS_DEVS
.phys_cnt_ok:
    mov     rdi, [rbx + LFM3_ST_INSTANCE]
    mov     rsi, rsp
    lea     rdx, [rsp + 16]
    call    vkEnumeratePhysicalDevices wrt ..plt
    cmp     eax, 0
    jl      .err_phys

    mov     rax, [rsp + 16]
    mov     [rbx + LFM3_ST_PHYS_DEV], rax

    ; Read limits.maxStorageBufferRange into [rsp + 1024] (64-bit zero-extended)
    mov     rdi, rax
    mov     rsi, rsp                    ; 824B fits in [rsp + 0..823]
    call    vkGetPhysicalDeviceProperties wrt ..plt
    mov     eax, [rsp + VK_PHYS_DEV_PROPS_MAX_SSBO_RANGE]
    mov     [rsp + 1024], rax

    ; --- 4. Find compute queue family ---
    mov     dword [rsp + 768], 0
    mov     rdi, [rbx + LFM3_ST_PHYS_DEV]
    lea     rsi, [rsp + 768]
    xor     edx, edx
    call    vkGetPhysicalDeviceQueueFamilyProperties wrt ..plt
    mov     eax, [rsp + 768]
    test    eax, eax
    jz      .err_qf
    cmp     eax, LFM3_MAX_QUEUE_FAMS
    jbe     .qf_cnt_ok
    mov     dword [rsp + 768], LFM3_MAX_QUEUE_FAMS
.qf_cnt_ok:
    mov     rdi, [rbx + LFM3_ST_PHYS_DEV]
    lea     rsi, [rsp + 768]
    mov     rdx, rsp
    call    vkGetPhysicalDeviceQueueFamilyProperties wrt ..plt

    ; Prefer dedicated Async Compute MEC ring (COMPUTE && !GRAPHICS); fallback to first COMPUTE
    mov     r8d, [rsp + 768]
    xor     ecx, ecx
    mov     edx, -1                     ; fallback compute queue family
    mov     rax, rsp
.qf_lp:
    cmp     ecx, r8d
    jae     .qf_done_scan
    cmp     dword [rax + VK_QFP_QUEUE_COUNT], 0
    je      .qf_next
    mov     r9d, [rax + VK_QFP_QUEUE_FLAGS]
    test    r9d, VK_QUEUE_COMPUTE_BIT
    jz      .qf_next
    test    r9d, VK_QUEUE_GRAPHICS_BIT
    jz      .qf_found                   ; dedicated async compute MEC queue!
    cmp     edx, -1
    jne     .qf_next
    mov     edx, ecx                    ; record fallback compute+graphics queue
.qf_next:
    add     rax, VK_QFP_SIZE
    inc     ecx
    jmp     .qf_lp
.qf_done_scan:
    cmp     edx, -1
    je      .err_qf
    mov     ecx, edx
.qf_found:
    mov     [rbx + LFM3_ST_QF_IDX], ecx

    ; --- 5. Memory properties ---
    mov     rdi, [rbx + LFM3_ST_PHYS_DEV]
    lea     rsi, [rbx + LFM3_ST_MEM_PROPS]
    call    vkGetPhysicalDeviceMemoryProperties wrt ..plt

    ; --- 6. Logical device & queue (VK_KHR_global_priority: REALTIME -> HIGH -> default) ---
    ; [rsp + 0..39]    = VkDeviceQueueCreateInfo (40B)
    ; [rsp + 48..119]  = VkDeviceCreateInfo (72B)
    ; [rsp + 120..143] = VkDeviceQueueGlobalPriorityCreateInfoKHR (24B)
    ; [rsp + 144..151] = const char *ext_names[1]
    ZERO_MEM rsp, 160
    mov     dword [rsp + 120 + VK_DEV_Q_PRIO_CI_STYPE], VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR
    mov     dword [rsp + 120 + VK_DEV_Q_PRIO_CI_PRIORITY], VK_QUEUE_GLOBAL_PRIORITY_REALTIME_KHR
    lea     rax, [rel lfm3_ext_global_priority]
    mov     [rsp + 144], rax

    mov     dword [rsp + VK_DEV_QUEUE_CI_STYPE], VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO
    lea     rax, [rsp + 120]
    mov     [rsp + VK_DEV_QUEUE_CI_PNEXT], rax
    mov     eax, [rbx + LFM3_ST_QF_IDX]
    mov     [rsp + VK_DEV_QUEUE_CI_QF_IDX], eax
    mov     dword [rsp + VK_DEV_QUEUE_CI_COUNT], 1
    lea     rax, [rel lfm3_f_one]
    mov     [rsp + VK_DEV_QUEUE_CI_P_PRIORITIES], rax

    mov     dword [rsp + 48 + VK_DEV_CI_STYPE], VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO
    mov     dword [rsp + 48 + VK_DEV_CI_QCI_COUNT], 1
    mov     [rsp + 48 + VK_DEV_CI_P_QCI], rsp
    mov     dword [rsp + 48 + VK_DEV_CI_EXT_COUNT], 1
    lea     rax, [rsp + 144]
    mov     [rsp + 48 + VK_DEV_CI_PP_EXT_NAMES], rax

    ; Attempt 1: REALTIME (1024)
    mov     rdi, [rbx + LFM3_ST_PHYS_DEV]
    lea     rsi, [rsp + 48]
    xor     edx, edx
    lea     rcx, [rbx + LFM3_ST_DEVICE]
    call    vkCreateDevice wrt ..plt
    test    eax, eax
    jz      .dev_ok

    ; Attempt 2: HIGH (512)
    mov     dword [rsp + 120 + VK_DEV_Q_PRIO_CI_PRIORITY], VK_QUEUE_GLOBAL_PRIORITY_HIGH_KHR
    mov     rdi, [rbx + LFM3_ST_PHYS_DEV]
    lea     rsi, [rsp + 48]
    xor     edx, edx
    lea     rcx, [rbx + LFM3_ST_DEVICE]
    call    vkCreateDevice wrt ..plt
    test    eax, eax
    jz      .dev_ok

    ; Attempt 3: universal fallback without VK_KHR_global_priority
    mov     qword [rsp + VK_DEV_QUEUE_CI_PNEXT], 0
    mov     dword [rsp + 48 + VK_DEV_CI_EXT_COUNT], 0
    mov     qword [rsp + 48 + VK_DEV_CI_PP_EXT_NAMES], 0
    mov     rdi, [rbx + LFM3_ST_PHYS_DEV]
    lea     rsi, [rsp + 48]
    xor     edx, edx
    lea     rcx, [rbx + LFM3_ST_DEVICE]
    call    vkCreateDevice wrt ..plt
    test    eax, eax
    jnz     .err_dev
.dev_ok:

    mov     rdi, [rbx + LFM3_ST_DEVICE]
    mov     esi, [rbx + LFM3_ST_QF_IDX]
    xor     edx, edx
    lea     rcx, [rbx + LFM3_ST_QUEUE]
    call    vkGetDeviceQueue wrt ..plt

    ; --- 7. Command pool, command buffer, fence ---
    ZERO_MEM rsp, 96
    mov     dword [rsp + VK_CMD_POOL_CI_STYPE], VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO
    mov     dword [rsp + VK_CMD_POOL_CI_FLAGS], VK_COMMAND_POOL_CREATE_RESET_CMD_BUF_BIT
    mov     eax, [rbx + LFM3_ST_QF_IDX]
    mov     [rsp + VK_CMD_POOL_CI_QF_IDX], eax

    mov     rdi, [rbx + LFM3_ST_DEVICE]
    mov     rsi, rsp
    xor     edx, edx
    lea     rcx, [rbx + LFM3_ST_CMD_POOL]
    call    vkCreateCommandPool wrt ..plt
    test    eax, eax
    jnz     .err_cmd

    ZERO_MEM rsp, VK_CMD_BUF_AI_SIZE
    mov     dword [rsp + VK_CMD_BUF_AI_STYPE], VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO
    mov     rax, [rbx + LFM3_ST_CMD_POOL]
    mov     [rsp + VK_CMD_BUF_AI_POOL], rax
    mov     dword [rsp + VK_CMD_BUF_AI_LEVEL], VK_COMMAND_BUFFER_LEVEL_PRIMARY
    mov     dword [rsp + VK_CMD_BUF_AI_COUNT], 1

    mov     rdi, [rbx + LFM3_ST_DEVICE]
    mov     rsi, rsp
    lea     rdx, [rbx + LFM3_ST_CMD_BUF]
    call    vkAllocateCommandBuffers wrt ..plt
    test    eax, eax
    jnz     .err_cmd

    ZERO_MEM rsp, VK_FENCE_CI_SIZE
    mov     dword [rsp + VK_FENCE_CI_STYPE], VK_STRUCTURE_TYPE_FENCE_CREATE_INFO
    mov     rdi, [rbx + LFM3_ST_DEVICE]
    mov     rsi, rsp
    xor     edx, edx
    lea     rcx, [rbx + LFM3_ST_FENCE]
    call    vkCreateFence wrt ..plt
    test    eax, eax
    jnz     .err_cmd

    ; --- 8. Compute arena_buf, kv_buf, weights_buf, readback_buf sizes (64-bit) ---
    ; Arena layout (64B aligned, contiguous q|k|v|attn_gate and gate|up):
    xor     r12, r12                    ; running byte offset

    ; x, xb, op_out: dim * 4 each
    mov     rcx, [rbp + CTX_DIM]
    shl     rcx, 2
    mov     rax, r12
    shr     rax, 2
    mov     [rbx + LFM3_ST_OFF_X], eax
    add     r12, rcx
    ALIGN64 r12

    mov     rax, r12
    shr     rax, 2
    mov     [rbx + LFM3_ST_OFF_XB], eax
    add     r12, rcx
    ALIGN64 r12

    mov     rax, r12
    shr     rax, 2
    mov     [rbx + LFM3_ST_OFF_OP_OUT], eax
    add     r12, rcx
    ALIGN64 r12

    ; q, k, v, attn_gate: CONTIGUOUS (q_dim + 2*kv_dim + n_heads floats)
    mov     rax, r12
    shr     rax, 2
    mov     [rbx + LFM3_ST_OFF_Q], eax
    mov     rdx, [rbp + CTX_Q_DIM]
    shl     rdx, 2
    add     r12, rdx

    mov     rax, r12
    shr     rax, 2
    mov     [rbx + LFM3_ST_OFF_K], eax
    mov     r8, [rbp + CTX_KV_DIM]
    shl     r8, 2
    add     r12, r8

    mov     rax, r12
    shr     rax, 2
    mov     [rbx + LFM3_ST_OFF_V], eax
    add     r12, r8

    mov     rax, r12
    shr     rax, 2
    mov     [rbx + LFM3_ST_OFF_ATTN_GATE], eax
    mov     r8, [rbp + CTX_N_HEADS]
    shl     r8, 2
    add     r12, r8
    ALIGN64 r12

    ; bcx: 3 * dim * 4
    mov     rax, r12
    shr     rax, 2
    mov     [rbx + LFM3_ST_OFF_BCX], eax
    lea     r8, [rcx + rcx*2]           ; 3 * dim * 4
    add     r12, r8
    ALIGN64 r12

    ; att_out: q_dim * 4
    mov     rax, r12
    shr     rax, 2
    mov     [rbx + LFM3_ST_OFF_ATT_OUT], eax
    add     r12, rdx                    ; q_dim * 4
    ALIGN64 r12

    ; gate, up: CONTIGUOUS (2 * hidden_dim floats)
    mov     rax, r12
    shr     rax, 2
    mov     [rbx + LFM3_ST_OFF_GATE], eax
    mov     rcx, [rbp + CTX_HIDDEN_DIM]
    shl     rcx, 2
    add     r12, rcx

    mov     rax, r12
    shr     rax, 2
    mov     [rbx + LFM3_ST_OFF_UP], eax
    add     r12, rcx
    ALIGN64 r12

    ; logits: vocab_size * 4
    mov     rax, r12
    shr     rax, 2
    mov     [rbx + LFM3_ST_OFF_LOGITS], eax
    mov     rcx, [rbp + CTX_VOCAB_SIZE]
    shl     rcx, 2
    add     r12, rcx
    ALIGN64 r12

    ; inv_freq_full & inv_freq_swa: (head_dim / 2) * 4 bytes each
    mov     rcx, [rbp + CTX_HEAD_DIM]
    shl     rcx, 1
    mov     rax, r12
    shr     rax, 2
    mov     [rbx + LFM3_ST_OFF_INV_FULL], eax
    add     r12, rcx
    ALIGN64 r12

    mov     rax, r12
    shr     rax, 2
    mov     [rbx + LFM3_ST_OFF_INV_SWA], eax
    add     r12, rcx
    ALIGN64 r12

    ; conv_state: n_conv_layers * dim * (conv_kernel - 1) * 4 bytes
    mov     r13, r12                    ; conv_state byte offset (64-bit)
    mov     rax, [rbx + LFM3_ST_CONV_KERNEL]
    dec     rax                         ; conv_kernel - 1 (7 for kernel=8)
    imul    rax, [rbp + CTX_DIM]        ; slot_floats = dim * (conv_kernel - 1)
    mov     rdx, 0xFFFFFFFF
    cmp     rax, rdx
    ja      .err_bufs
    mov     [rbx + LFM3_ST_CONV_SLOT_FLOATS], eax
    imul    rax, [rbx + LFM3_ST_N_CONV_LAYERS]
    cmp     rax, rdx                    ; guard against 64-bit wraparound across 3 slots
    ja      .err_bufs
    shl     rax, 2                      ; total conv_state bytes
    mov     [rbx + LFM3_ST_CONV_STATE_BYTES], rax
    add     r12, rax
    ALIGN64 r12

    ; Prefix-cache conv_state checkpoint slots 0 and 1 in arena_buf
    mov     rcx, r12
    shr     rcx, 2
    mov     [rbx + LFM3_ST_OFF_CONV_CKPT0], ecx
    add     r12, rax
    ALIGN64 r12
    mov     rcx, r12
    shr     rcx, 2
    mov     [rbx + LFM3_ST_OFF_CONV_CKPT1], ecx
    add     r12, rax
    ALIGN64 r12

    ; split_scratch: n_heads * LFM3_GQA_MAX_SPLITS * 130 * 4 bytes (64B aligned)
    mov     r14, r12                    ; split_scratch byte offset (64-bit)
    mov     rax, [rbp + CTX_N_HEADS]
    imul    rax, LFM3_GQA_MAX_SPLITS * 130 * 4
    add     r12, rax
    ALIGN64 r12

    ; Save conv_state & split_scratch float offsets (validated below via arena_size)
    mov     rax, r13
    shr     rax, 2
    mov     [rbx + LFM3_ST_OFF_CONV_STATE], eax
    mov     rax, r14
    shr     rax, 2
    mov     [rbx + LFM3_ST_OFF_SPLIT_SCRATCH], eax

    ; Batched prefill arena buffers (B <= LFM3_BATCH_MAX = 64, 64B aligned)
    %macro ALLOC_BATCH_F32 2
        mov     rax, r12
        shr     rax, 2
        mov     [rbx + %1], eax
        mov     rax, %2
        shl     rax, 2
        add     r12, rax
        ALIGN64 r12
    %endmacro

    ALLOC_BATCH_F32 LFM3_ST_OFF_BATCH_TOK_IDS, LFM3_BATCH_MAX
    mov     rcx, [rbp + CTX_DIM]
    imul    rcx, LFM3_BATCH_MAX
    ALLOC_BATCH_F32 LFM3_ST_OFF_BATCH_X, rcx
    ALLOC_BATCH_F32 LFM3_ST_OFF_BATCH_XB, rcx
    ALLOC_BATCH_F32 LFM3_ST_OFF_BATCH_OP_OUT, rcx

    mov     rcx, [rbp + CTX_Q_DIM]
    mov     rax, [rbp + CTX_KV_DIM]
    lea     rcx, [rcx + rax*2]
    add     rcx, [rbp + CTX_N_HEADS]    ; qkvg_dim
    imul    rcx, LFM3_BATCH_MAX
    ALLOC_BATCH_F32 LFM3_ST_OFF_BATCH_QKVG, rcx

    mov     rcx, [rbp + CTX_DIM]
    lea     rcx, [rcx + rcx*2]          ; 3 * dim
    imul    rcx, LFM3_BATCH_MAX
    ALLOC_BATCH_F32 LFM3_ST_OFF_BATCH_BCX, rcx

    mov     rcx, [rbp + CTX_Q_DIM]
    imul    rcx, LFM3_BATCH_MAX
    ALLOC_BATCH_F32 LFM3_ST_OFF_BATCH_ATT_OUT, rcx

    mov     rcx, [rbp + CTX_HIDDEN_DIM]
    shl     rcx, 1                      ; 2 * hidden_dim
    imul    rcx, LFM3_BATCH_MAX
    ALLOC_BATCH_F32 LFM3_ST_OFF_BATCH_GATE_UP, rcx

    ; Validate arena_size > 0, (arena_size >> 2) <= 0xFFFFFFFF, <= maxStorageBufferRange
    test    r12, r12
    jz      .err_bufs
    mov     rax, r12
    shr     rax, 2
    cmp     rax, rdx
    ja      .err_bufs
    cmp     r12, [rsp + 1024]
    ja      .err_bufs
    mov     [rbx + LFM3_ST_ARENA_SIZE], r12

    ; weights_size = file_size - off_embed = CTX_MMAP_BASE + CTX_MMAP_SIZE - CTX_EMB_PTR
    mov     rax, [rbp + CTX_MMAP_BASE]
    add     rax, [rbp + CTX_MMAP_SIZE]
    cmp     rax, [rbp + CTX_EMB_PTR]
    jbe     .err_bufs
    sub     rax, [rbp + CTX_EMB_PTR]
    mov     rcx, rax
    shr     rcx, 2
    cmp     rcx, rdx
    ja      .err_bufs
    cmp     rax, [rsp + 1024]
    ja      .err_bufs
    mov     [rbx + LFM3_ST_WEIGHTS_SIZE], rax

    ; readback_size = max(64, vocab_size * 4)
    mov     rax, [rbp + CTX_VOCAB_SIZE]
    shl     rax, 2
    cmp     rax, 64
    jae     .rb_sz_ok
    mov     eax, 64
.rb_sz_ok:
    test    rax, rax
    jz      .err_bufs
    cmp     rax, [rsp + 1024]
    ja      .err_bufs
    mov     [rbx + LFM3_ST_READBACK_SIZE], rax

    ; kv_buf (binding 3, Q8_0 INT8 KV-cache):
    ;   full_layer_words = 2 * n_kv_heads * max_seq * 34
    ;   swa_base_words   = n_full_layers * full_layer_words
    ;   swa_layer_words  = 2 * n_kv_heads * sliding_window * 34
    ;   total_kv_words   = swa_base_words + n_swa_layers * swa_layer_words
    mov     rax, [rbp + CTX_N_KV_HEADS]
    shl     rax, 1                      ; 2 * n_kv_heads
    imul    rax, LFM3_KV_Q8_WORDS_PER_HD
    mov     r13, rax                    ; 2 * n_kv_heads * 34

    mov     r14, r13
    imul    r14, [rbp + CTX_MAX_SEQ]    ; full_layer_words
    cmp     r14, rdx
    ja      .err_bufs

    mov     r15, r14
    imul    r15, [rbx + LFM3_ST_N_FULL_LAYERS] ; swa_base_words
    cmp     r15, rdx
    ja      .err_bufs

    mov     rcx, r13
    imul    rcx, [rbx + LFM3_ST_SLIDING_WIN]   ; swa_layer_words
    cmp     rcx, rdx
    ja      .err_bufs

    mov     r8, rcx
    imul    r8, [rbx + LFM3_ST_N_SWA_LAYERS] ; swa_total_words
    mov     r9, r8
    shl     r9, 2
    mov     [rbx + LFM3_ST_SWA_KV_BYTES], r9

    mov     r9, r15
    add     r9, r8                      ; end of live SWA = ckpt0_w
    cmp     r9, rdx
    ja      .err_bufs
    mov     [rbx + LFM3_ST_SWA_CKPT0_W], r9d

    add     r9, r8                      ; end of ckpt0 = ckpt1_w
    cmp     r9, rdx
    ja      .err_bufs
    mov     [rbx + LFM3_ST_SWA_CKPT1_W], r9d

    add     r9, r8                      ; total_kv_words (live + 2 SWA ckpt slots)
    cmp     r9, rdx
    ja      .err_bufs

    mov     rax, r9
    shl     rax, 2                      ; total_kv_bytes
    cmp     rax, 64
    jae     .kv_sz_min_ok
    mov     eax, 64                     ; allow 0-layer edge case cleanly
.kv_sz_min_ok:
    cmp     rax, [rsp + 1024]           ; kv_size <= maxStorageBufferRange
    ja      .err_bufs

    mov     [rbx + LFM3_ST_FULL_KV_LAYER_W], r14d
    mov     [rbx + LFM3_ST_SWA_KV_BASE_W], r15d
    mov     [rbx + LFM3_ST_SWA_KV_LAYER_W], ecx
    mov     [rbx + LFM3_ST_KV_SIZE], rax

    ; --- 9. Create all 4 permanent GPU buffers ---
    mov     rdi, [rbx + LFM3_ST_WEIGHTS_SIZE]
    mov     esi, VK_BUF_USAGE_WEIGHTS
    mov     edx, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
    lea     rcx, [rbx + LFM3_ST_WEIGHTS_BUF]
    lea     r8,  [rbx + LFM3_ST_WEIGHTS_MEM]
    call    vk_create_buffer_and_mem
    test    rax, rax
    jnz     .err_bufs

    mov     rdi, [rbx + LFM3_ST_ARENA_SIZE]
    mov     esi, VK_BUF_USAGE_ARENA
    mov     edx, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
    lea     rcx, [rbx + LFM3_ST_ARENA_BUF]
    lea     r8,  [rbx + LFM3_ST_ARENA_MEM]
    call    vk_create_buffer_and_mem
    test    rax, rax
    jnz     .err_bufs

    mov     rdi, [rbx + LFM3_ST_READBACK_SIZE]
    mov     esi, VK_BUF_USAGE_READBACK
    mov     edx, VK_MEMORY_HOST_VIS_COH
    lea     rcx, [rbx + LFM3_ST_READBACK_BUF]
    lea     r8,  [rbx + LFM3_ST_READBACK_MEM]
    call    vk_create_buffer_and_mem
    test    rax, rax
    jnz     .err_bufs

    mov     rdi, [rbx + LFM3_ST_DEVICE]
    mov     rsi, [rbx + LFM3_ST_READBACK_MEM]
    xor     edx, edx
    mov     rcx, VK_WHOLE_SIZE
    xor     r8d, r8d
    lea     r9,  [rbx + LFM3_ST_READBACK_MAP]
    call    vkMapMemory wrt ..plt
    test    eax, eax
    jnz     .err_bufs

    mov     rdi, [rbx + LFM3_ST_KV_SIZE]
    mov     esi, VK_BUF_USAGE_KV
    mov     edx, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
    lea     rcx, [rbx + LFM3_ST_KV_BUF]
    lea     r8,  [rbx + LFM3_ST_KV_MEM]
    call    vk_create_buffer_and_mem
    test    rax, rax
    jnz     .err_bufs

    ; Persistent 256B staging buffer for batched token IDs (HOST_VISIBLE | HOST_COHERENT)
    mov     rdi, LFM3_BATCH_MAX * 4
    mov     esi, VK_BUF_USAGE_STAGING
    mov     edx, VK_MEMORY_HOST_VIS_COH
    lea     rcx, [rbx + LFM3_ST_TOK_STAGE_BUF]
    lea     r8,  [rbx + LFM3_ST_TOK_STAGE_MEM]
    call    vk_create_buffer_and_mem
    test    rax, rax
    jnz     .err_bufs

    mov     rdi, [rbx + LFM3_ST_DEVICE]
    mov     rsi, [rbx + LFM3_ST_TOK_STAGE_MEM]
    xor     edx, edx
    mov     rcx, VK_WHOLE_SIZE
    xor     r8d, r8d
    lea     r9,  [rbx + LFM3_ST_TOK_STAGE_MAP]
    call    vkMapMemory wrt ..plt
    test    eax, eax
    jnz     .err_bufs

    ; Persistent 4 MiB DMA transfer buffer for RAM prefix-cache snapshots
    mov     rdi, LFM3_XFER_BUF_BYTES
    mov     esi, VK_BUF_USAGE_XFER
    mov     edx, VK_MEMORY_HOST_VIS_COH
    lea     rcx, [rbx + LFM3_ST_XFER_BUF]
    lea     r8,  [rbx + LFM3_ST_XFER_MEM]
    call    vk_create_buffer_and_mem
    test    rax, rax
    jnz     .err_bufs

    mov     rdi, [rbx + LFM3_ST_DEVICE]
    mov     rsi, [rbx + LFM3_ST_XFER_MEM]
    xor     edx, edx
    mov     rcx, VK_WHOLE_SIZE
    xor     r8d, r8d
    lea     r9,  [rbx + LFM3_ST_XFER_MAP]
    call    vkMapMemory wrt ..plt
    test    eax, eax
    jnz     .err_bufs

    ; --- 10. Upload weights (64 MiB chunks) + inv_freq_full + inv_freq_swa ---
    mov     qword [rsp + 0], 0          ; staging_buf
    mov     qword [rsp + 8], 0          ; staging_mem
    mov     qword [rsp + 16], 0         ; staging_map

    mov     rax, [rbx + LFM3_ST_WEIGHTS_SIZE]
    mov     rcx, LFM3_STAGING_CHUNK_BYTES
    cmp     rax, rcx
    jbe     .stg_le
    mov     rax, rcx
.stg_le:
    cmp     rax, 4096
    jae     .stg_ok
    mov     eax, 4096
.stg_ok:
    mov     [rsp + 24], rax             ; staging_size

    mov     rdi, rax
    mov     esi, VK_BUF_USAGE_STAGING
    mov     edx, VK_MEMORY_HOST_VIS_COH
    lea     rcx, [rsp + 0]
    lea     r8,  [rsp + 8]
    call    vk_create_buffer_and_mem
    test    rax, rax
    jnz     .err_bufs

    mov     rdi, [rbx + LFM3_ST_DEVICE]
    mov     rsi, [rsp + 8]
    xor     edx, edx
    mov     rcx, VK_WHOLE_SIZE
    xor     r8d, r8d
    lea     r9,  [rsp + 16]
    call    vkMapMemory wrt ..plt
    test    eax, eax
    jnz     .err_staging

    ZERO_MEM rsp + 32, VK_CMD_BUF_BI_SIZE
    mov     dword [rsp + 32 + VK_CMD_BUF_BI_STYPE], VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
    mov     dword [rsp + 32 + VK_CMD_BUF_BI_FLAGS], VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT

    xor     r12, r12
    mov     r13, [rbx + LFM3_ST_WEIGHTS_SIZE]
.up_w_lp:
    cmp     r12, r13
    jae     .up_inv_freqs

    mov     r14, r13
    sub     r14, r12
    cmp     r14, [rsp + 24]
    jbe     .chunk_ok
    mov     r14, [rsp + 24]
.chunk_ok:
    mov     rdi, [rsp + 16]
    mov     rsi, [rbp + CTX_EMB_PTR]
    add     rsi, r12
    mov     rcx, r14
    rep     movsb

    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    lea     rsi, [rsp + 32]
    call    vkBeginCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .err_staging

    mov     qword [rsp + 64 + VK_BUF_COPY_SRC_OFF], 0
    mov     [rsp + 64 + VK_BUF_COPY_DST_OFF], r12
    mov     [rsp + 64 + VK_BUF_COPY_COPY_SIZE], r14

    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     rsi, [rsp + 0]
    mov     rdx, [rbx + LFM3_ST_WEIGHTS_BUF]
    mov     ecx, 1
    lea     r8,  [rsp + 64]
    call    vkCmdCopyBuffer wrt ..plt

    call    vk_submit_and_wait
    test    rax, rax
    jnz     .err_staging

    add     r12, r14
    jmp     .up_w_lp

.up_inv_freqs:
    ; Compute inv_freq_full (rot_half = (head_dim * partial_rotary_full) / 2)
    mov     rax, [rbp + CTX_HEAD_DIM]
    cvtsi2ss xmm0, rax
    mulss   xmm0, [rbx + LFM3_ST_PARTIAL_ROT_FULL]
    cvttss2si rdx, xmm0
    shr     rdx, 1                      ; rot_half (32 for head_dim=128, 0.5)
    mov     rdi, [rsp + 16]
    mov     rsi, [rbp + CTX_HEAD_DIM]
    movss   xmm0, [rbx + LFM3_ST_ROPE_THETA_FULL]
    call    compute_inv_freq_f32

    ; Upload inv_freq_full -> arena_buf + OFF_INV_FULL * 4
    mov     r14, [rbp + CTX_HEAD_DIM]
    shl     r14, 1                      ; (head_dim / 2) * 4 bytes

    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    lea     rsi, [rsp + 32]
    call    vkBeginCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .err_staging

    mov     qword [rsp + 64 + VK_BUF_COPY_SRC_OFF], 0
    mov     eax, [rbx + LFM3_ST_OFF_INV_FULL]
    shl     rax, 2
    mov     [rsp + 64 + VK_BUF_COPY_DST_OFF], rax
    mov     [rsp + 64 + VK_BUF_COPY_COPY_SIZE], r14

    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     rsi, [rsp + 0]
    mov     rdx, [rbx + LFM3_ST_ARENA_BUF]
    mov     ecx, 1
    lea     r8,  [rsp + 64]
    call    vkCmdCopyBuffer wrt ..plt

    call    vk_submit_and_wait
    test    rax, rax
    jnz     .err_staging

    ; Compute inv_freq_swa (full head_dim / 2 rotary)
    mov     rdi, [rsp + 16]
    mov     rsi, [rbp + CTX_HEAD_DIM]
    mov     rdx, rsi
    shr     rdx, 1                      ; rot_half = head_dim / 2 (64)
    movss   xmm0, [rbx + LFM3_ST_ROPE_THETA_SWA]
    call    compute_inv_freq_f32

    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    lea     rsi, [rsp + 32]
    call    vkBeginCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .err_staging

    mov     qword [rsp + 64 + VK_BUF_COPY_SRC_OFF], 0
    mov     eax, [rbx + LFM3_ST_OFF_INV_SWA]
    shl     rax, 2
    mov     [rsp + 64 + VK_BUF_COPY_DST_OFF], rax
    mov     [rsp + 64 + VK_BUF_COPY_COPY_SIZE], r14

    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     rsi, [rsp + 0]
    mov     rdx, [rbx + LFM3_ST_ARENA_BUF]
    mov     ecx, 1
    lea     r8,  [rsp + 64]
    call    vkCmdCopyBuffer wrt ..plt

    call    vk_submit_and_wait
    test    rax, rax
    jnz     .err_staging

    ; Destroy temporary staging buffer & memory
    mov     rdi, [rbx + LFM3_ST_DEVICE]
    mov     rsi, [rsp + 8]
    call    vkUnmapMemory wrt ..plt
    mov     rdi, [rbx + LFM3_ST_DEVICE]
    mov     rsi, [rsp + 0]
    xor     edx, edx
    call    vkDestroyBuffer wrt ..plt
    mov     rdi, [rbx + LFM3_ST_DEVICE]
    mov     rsi, [rsp + 8]
    xor     edx, edx
    call    vkFreeMemory wrt ..plt

    ; Zero conv_state in VRAM via vkCmdFillBuffer
    call    lfm3_vk_reset_state
    test    rax, rax
    jnz     .err_bufs

    ; --- 11. Descriptor Set Layout (4 STORAGE_BUFFER bindings: 0..3) ---
    ; [rsp + 0..95] = 4 * VkDescriptorSetLayoutBinding (24B each)
    ; [rsp + 96..127] = VkDescriptorSetLayoutCreateInfo (32B)
    ZERO_MEM rsp, 128
    xor     ecx, ecx
    mov     rax, rsp
.dsl_lp:
    mov     [rax + VK_DSL_BIND_BINDING], ecx
    mov     dword [rax + VK_DSL_BIND_TYPE], VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
    mov     dword [rax + VK_DSL_BIND_COUNT], 1
    mov     dword [rax + VK_DSL_BIND_STAGES], VK_SHADER_STAGE_COMPUTE_BIT
    add     rax, VK_DSL_BIND_SIZE
    inc     ecx
    cmp     ecx, LFM3_NUM_BINDINGS
    jb      .dsl_lp

    mov     dword [rsp + 96 + VK_DSL_CI_STYPE], VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO
    mov     dword [rsp + 96 + VK_DSL_CI_BIND_COUNT], LFM3_NUM_BINDINGS
    mov     [rsp + 96 + VK_DSL_CI_P_BINDINGS], rsp

    mov     rdi, [rbx + LFM3_ST_DEVICE]
    lea     rsi, [rsp + 96]
    xor     edx, edx
    lea     rcx, [rbx + LFM3_ST_DESC_LAYOUT]
    call    vkCreateDescriptorSetLayout wrt ..plt
    test    eax, eax
    jnz     .err_desc

    ; --- 12. Descriptor Pool, Allocate & Update 4 bindings ---
    ZERO_MEM rsp, 64
    mov     dword [rsp + VK_DP_SIZE_TYPE], VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
    mov     dword [rsp + VK_DP_SIZE_COUNT], LFM3_NUM_BINDINGS

    mov     dword [rsp + 16 + VK_DP_CI_STYPE], VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO
    mov     dword [rsp + 16 + VK_DP_CI_MAX_SETS], 1
    mov     dword [rsp + 16 + VK_DP_CI_POOL_SIZE_COUNT], 1
    mov     [rsp + 16 + VK_DP_CI_P_POOL_SIZES], rsp

    mov     rdi, [rbx + LFM3_ST_DEVICE]
    lea     rsi, [rsp + 16]
    xor     edx, edx
    lea     rcx, [rbx + LFM3_ST_DESC_POOL]
    call    vkCreateDescriptorPool wrt ..plt
    test    eax, eax
    jnz     .err_desc

    ZERO_MEM rsp, VK_DS_AI_SIZE
    mov     dword [rsp + VK_DS_AI_STYPE], VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO
    mov     rax, [rbx + LFM3_ST_DESC_POOL]
    mov     [rsp + VK_DS_AI_POOL], rax
    mov     dword [rsp + VK_DS_AI_SET_COUNT], 1
    lea     rax, [rbx + LFM3_ST_DESC_LAYOUT]
    mov     [rsp + VK_DS_AI_P_LAYOUTS], rax

    mov     rdi, [rbx + LFM3_ST_DEVICE]
    mov     rsi, rsp
    lea     rdx, [rbx + LFM3_ST_DESC_SET]
    call    vkAllocateDescriptorSets wrt ..plt
    test    eax, eax
    jnz     .err_desc

    ; [rsp + 0..95]    = 4 * VkDescriptorBufferInfo (24B each)
    ; [rsp + 96..351]  = 4 * VkWriteDescriptorSet (64B each)
    ZERO_MEM rsp, 352

    mov     rax, [rbx + LFM3_ST_WEIGHTS_BUF]
    mov     [rsp + 0  + VK_DESC_BUF_INFO_BUFFER], rax
    mov     qword [rsp + 0  + VK_DESC_BUF_INFO_RANGE], VK_WHOLE_SIZE

    mov     rax, [rbx + LFM3_ST_ARENA_BUF]
    mov     [rsp + 24 + VK_DESC_BUF_INFO_BUFFER], rax
    mov     qword [rsp + 24 + VK_DESC_BUF_INFO_RANGE], VK_WHOLE_SIZE

    mov     rax, [rbx + LFM3_ST_READBACK_BUF]
    mov     [rsp + 48 + VK_DESC_BUF_INFO_BUFFER], rax
    mov     qword [rsp + 48 + VK_DESC_BUF_INFO_RANGE], VK_WHOLE_SIZE

    mov     rax, [rbx + LFM3_ST_KV_BUF]
    mov     [rsp + 72 + VK_DESC_BUF_INFO_BUFFER], rax
    mov     qword [rsp + 72 + VK_DESC_BUF_INFO_RANGE], VK_WHOLE_SIZE

    xor     ecx, ecx
    lea     rax, [rsp + 96]
    mov     rdx, rsp
    mov     r8, [rbx + LFM3_ST_DESC_SET]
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
    cmp     ecx, LFM3_NUM_BINDINGS
    jb      .wds_lp

    mov     rdi, [rbx + LFM3_ST_DEVICE]
    mov     esi, LFM3_NUM_BINDINGS
    lea     rdx, [rsp + 96]
    xor     ecx, ecx
    xor     r8d, r8d
    call    vkUpdateDescriptorSets wrt ..plt

    ; --- 13. Pipeline Layout (1 descriptor set + 64B push constants) ---
    ZERO_MEM rsp, 64
    mov     dword [rsp + VK_PC_RANGE_STAGES], VK_SHADER_STAGE_COMPUTE_BIT
    mov     dword [rsp + VK_PC_RANGE_OFFSET], 0
    mov     dword [rsp + VK_PC_RANGE_RANGE_SIZE], LFM3_PUSH_CONST_SIZE

    mov     dword [rsp + 16 + VK_PL_CI_STYPE], VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO
    mov     dword [rsp + 16 + VK_PL_CI_SET_LAYOUT_COUNT], 1
    lea     rax, [rbx + LFM3_ST_DESC_LAYOUT]
    mov     [rsp + 16 + VK_PL_CI_P_SET_LAYOUTS], rax
    mov     dword [rsp + 16 + VK_PL_CI_PC_RANGE_COUNT], 1
    mov     [rsp + 16 + VK_PL_CI_P_PC_RANGES], rsp

    mov     rdi, [rbx + LFM3_ST_DEVICE]
    lea     rsi, [rsp + 16]
    xor     edx, edx
    lea     rcx, [rbx + LFM3_ST_PIPE_LAYOUT]
    call    vkCreatePipelineLayout wrt ..plt
    test    eax, eax
    jnz     .err_pipe

    ; --- 14. Create all 8 Compute Pipelines from embedded SPIR-V ---
    xor     r12d, r12d
    lea     r13, [rel lfm3_spv_table]
.pipe_lp:
    cmp     r12d, LFM3_NUM_PIPELINES
    jae     .init_ok

    ZERO_MEM rsp, 152
    mov     dword [rsp + VK_SM_CI_STYPE], VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO
    mov     rax, r12
    shl     rax, 4
    mov     rcx, [r13 + rax + 0]
    add     rcx, r13                    ; pCode (position-independent)
    mov     rdx, [r13 + rax + 8]        ; codeSize
    mov     [rsp + VK_SM_CI_CODE_SIZE], rdx
    mov     [rsp + VK_SM_CI_P_CODE], rcx

    mov     rdi, [rbx + LFM3_ST_DEVICE]
    mov     rsi, rsp
    xor     edx, edx
    lea     rcx, [rsp + 144]
    call    vkCreateShaderModule wrt ..plt
    test    eax, eax
    jnz     .err_pipe

    mov     dword [rsp + 48 + VK_CP_CI_STYPE], VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO
    mov     dword [rsp + 48 + VK_CP_CI_STAGE + VK_PSTAGE_CI_STYPE], VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO
    mov     dword [rsp + 48 + VK_CP_CI_STAGE + VK_PSTAGE_CI_STAGE], VK_SHADER_STAGE_COMPUTE_BIT
    mov     rax, [rsp + 144]
    mov     [rsp + 48 + VK_CP_CI_STAGE + VK_PSTAGE_CI_MODULE], rax
    lea     rax, [rel lfm3_entry_main]
    mov     [rsp + 48 + VK_CP_CI_STAGE + VK_PSTAGE_CI_P_NAME], rax
    mov     rax, [rbx + LFM3_ST_PIPE_LAYOUT]
    mov     [rsp + 48 + VK_CP_CI_LAYOUT], rax

    mov     rdi, [rbx + LFM3_ST_DEVICE]
    xor     esi, esi
    mov     edx, 1
    lea     rcx, [rsp + 48]
    xor     r8d, r8d
    lea     r9,  [rbx + LFM3_ST_PIPELINES + r12*8]
    call    vkCreateComputePipelines wrt ..plt
    mov     r14d, eax

    mov     rdi, [rbx + LFM3_ST_DEVICE]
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
    mov     rdi, [rbx + LFM3_ST_DEVICE]
    mov     rsi, [rsp + 8]
    call    vkUnmapMemory wrt ..plt
.stg_no_unmap:
    cmp     qword [rsp + 0], 0
    je      .stg_no_buf
    mov     rdi, [rbx + LFM3_ST_DEVICE]
    mov     rsi, [rsp + 0]
    xor     edx, edx
    call    vkDestroyBuffer wrt ..plt
.stg_no_buf:
    cmp     qword [rsp + 8], 0
    je      .err_bufs
    mov     rdi, [rbx + LFM3_ST_DEVICE]
    mov     rsi, [rsp + 8]
    xor     edx, edx
    call    vkFreeMemory wrt ..plt
    jmp     .err_bufs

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
    call    lfm3_vk_free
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
; uint32 lfm3_vk_forward(uint32 token_id [edi], uint64 pos [rsi],
;                        int compute_logits [edx], int copy_logits_to_cpu [ecx])
; Records entire LFM3 forward pass into 1 command buffer, submits & waits.
; Returns argmax token_id (or 0 if !compute_logits / copy_logits_to_cpu),
; or 0xFFFFFFFF (-1) on Vulkan error.
; ============================================================================
lfm3_vk_forward:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 184                    ; 6 pushes(48) + 184 + ret(8) = 240 (16B aligned)
    cld

    ; Stack layout:
    ;   [rsp + 0..15]   = stack args for vkCmdBindDescriptorSets (0, NULL)
    ;   [rsp + 16..79]  = 64B push-constant buffer
    ;   [rsp + 80..111] = VkCommandBufferBeginInfo (32B) / VkBufferCopy (24B)
    ;   [rsp + 112]     = token_id (u64)
    ;   [rsp + 120]     = pos (u64)
    ;   [rsp + 128]     = compute_logits (u64)
    ;   [rsp + 136]     = copy_logits_to_cpu (u64)
    ;   [rsp + 144]     = layer_idx l (u64)
    ;   [rsp + 152]     = k_cache_w_off (u32),  [rsp + 156] = v_cache_w_off (u32)
    ;   [rsp + 160]     = cache_len (u32),      [rsp + 164] = is_swa (u32)
    ;   [rsp + 168]     = inv_freq_off (u32)

    mov     eax, edi
    mov     [rsp + 112], rax
    mov     [rsp + 120], rsi
    mov     eax, edx
    mov     [rsp + 128], rax
    mov     eax, ecx
    mov     [rsp + 136], rax

    lea     rbx, [rel g_lfm3]
    lea     rbp, [rel g_ctx]

    ; --- 1. vkBeginCommandBuffer ---
    ZERO_MEM rsp + 80, VK_CMD_BUF_BI_SIZE
    mov     dword [rsp + 80 + VK_CMD_BUF_BI_STYPE], VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
    mov     dword [rsp + 80 + VK_CMD_BUF_BI_FLAGS], VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT

    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    lea     rsi, [rsp + 80]
    call    vkBeginCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .err_fwd

    ; --- 2. Bind Descriptor Set 0 once ---
    mov     qword [rsp + 0], 0
    mov     qword [rsp + 8], 0
    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     esi, VK_PIPELINE_BIND_POINT_COMPUTE
    mov     rdx, [rbx + LFM3_ST_PIPE_LAYOUT]
    xor     ecx, ecx
    mov     r8d, 1
    lea     r9,  [rbx + LFM3_ST_DESC_SET]
    call    vkCmdBindDescriptorSets wrt ..plt

    ; --- 3. lfm3_embed_q4 (token_id -> x) ---
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rsp + 112]
    mov     [rsp + 16 + PC_EMB_TOKEN_ID], eax
    mov     edx, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_EMB_DIM], edx
    mov     eax, [rbx + LFM3_ST_Q4_DIM_STRIDE_W]
    mov     [rsp + 16 + PC_EMB_ROW_STRIDE_W], eax
    mov     eax, [rbx + LFM3_ST_OFF_X]
    mov     [rsp + 16 + PC_EMB_DST_OFF], eax
    mov     dword [rsp + 16 + PC_EMB_W_WORD_OFF], 0

    add     edx, 63
    shr     edx, 6
    mov     edi, LPIPE_EMBED_Q4
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_RW_BITS
    call    vk_emit_barrier

    ; --- 4. Layer Loop (l = 0 .. n_layers - 1) ---
    mov     qword [rsp + 144], 0
.layer_lp:
    mov     r12, [rsp + 144]
    cmp     r12, [rbp + CTX_N_LAYERS]
    jae     .layers_done

    ; r14 = &LayerDesc[l]
    mov     r14, r12
    shl     r14, 6                      ; l * 64
    add     r14, [rbx + LFM3_ST_LAYER_TBL_PTR]

    ; --- 4a. Pre-op RMSNorm: x -> xb (add_residual = 0) ---
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rbx + LFM3_ST_OFF_X]
    mov     [rsp + 16 + PC_RMS_SRC_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_XB]
    mov     [rsp + 16 + PC_RMS_DST_OFF], eax
    mov     eax, [r14 + LDESC_W_OP_NORM]
    mov     [rsp + 16 + PC_RMS_W_WORD_OFF], eax
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_RMS_DIM], eax
    mov     eax, [rbp + CTX_RMS_EPS]
    mov     [rsp + 16 + PC_RMS_EPS], eax
    mov     dword [rsp + 16 + PC_RMS_ADD_RESIDUAL], 0

    mov     edi, LPIPE_RMSNORM
    lea     rsi, [rsp + 16]
    mov     edx, 1
    call    vk_dispatch_pipe

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_RW_BITS
    call    vk_emit_barrier

    ; Branch on LayerDesc.layer_type (0=conv, 1=swa, 2=full)
    mov     eax, [r14 + LDESC_TYPE]
    cmp     eax, LFM3_LAYER_CONV
    jne     .op_attn

    ; === Conv Layer (layer_type == 0) ===
    ; 1) q4_gemv(w_op_a, xb -> bcx, K=dim, N=3*dim, add_res=0)
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [r14 + LDESC_W_OP_A]
    mov     [rsp + 16 + PC_GEMV_W_WORD_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_XB]
    mov     [rsp + 16 + PC_GEMV_X_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_BCX]
    mov     [rsp + 16 + PC_GEMV_Y_OFF], eax
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_GEMV_K], eax
    lea     edx, [rax + rax*2]          ; N = 3 * dim
    mov     [rsp + 16 + PC_GEMV_N], edx
    mov     eax, [rbx + LFM3_ST_Q4_DIM_STRIDE_W]
    mov     [rsp + 16 + PC_GEMV_ROW_STRIDE_W], eax
    mov     dword [rsp + 16 + PC_GEMV_ADD_RESIDUAL], 0

    add     edx, 3
    shr     edx, 2
    mov     edi, LPIPE_Q4_GEMV
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_RW_BITS
    call    vk_emit_barrier

    ; 2) lfm3_short_conv(bcx, conv_state[slot], w_op_b -> op_out, dim)
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rbx + LFM3_ST_OFF_BCX]
    mov     [rsp + 16 + PC_CONV_BCX_OFF], eax
    mov     eax, [r14 + LDESC_CACHE_SLOT]
    imul    eax, [rbx + LFM3_ST_CONV_SLOT_FLOATS]
    add     eax, [rbx + LFM3_ST_OFF_CONV_STATE]
    mov     [rsp + 16 + PC_CONV_STATE_OFF], eax
    mov     eax, [r14 + LDESC_W_OP_B]
    mov     [rsp + 16 + PC_CONV_W_WORD_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_OP_OUT]
    mov     [rsp + 16 + PC_CONV_OUT_OFF], eax
    mov     edx, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_CONV_DIM], edx
    mov     eax, [rbx + LFM3_ST_CONV_KERNEL]
    mov     [rsp + 16 + PC_CONV_KERNEL], eax

    add     edx, 63
    shr     edx, 6
    mov     edi, LPIPE_SHORT_CONV
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_RW_BITS
    call    vk_emit_barrier

    ; 3) q4_gemv(w_op_c, op_out -> xb, K=dim, N=dim, add_res=0)
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [r14 + LDESC_W_OP_C]
    mov     [rsp + 16 + PC_GEMV_W_WORD_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_OP_OUT]
    mov     [rsp + 16 + PC_GEMV_X_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_XB]
    mov     [rsp + 16 + PC_GEMV_Y_OFF], eax
    mov     edx, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_GEMV_K], edx
    mov     [rsp + 16 + PC_GEMV_N], edx
    mov     eax, [rbx + LFM3_ST_Q4_DIM_STRIDE_W]
    mov     [rsp + 16 + PC_GEMV_ROW_STRIDE_W], eax
    mov     dword [rsp + 16 + PC_GEMV_ADD_RESIDUAL], 0

    add     edx, 3
    shr     edx, 2
    mov     edi, LPIPE_Q4_GEMV
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_RW_BITS
    call    vk_emit_barrier

    jmp     .post_op_norm

.op_attn:
    ; === Attention Layer (layer_type == 1 SWA or 2 Full) ===
    ; Compute split K/V cache word offsets, cache_len, is_swa, inv_freq_off
    cmp     eax, LFM3_LAYER_SWA
    je      .is_swa_cfg
    ; Full attention
    mov     ecx, [rbx + LFM3_ST_FULL_KV_LAYER_W]
    mov     eax, [r14 + LDESC_CACHE_SLOT]
    imul    eax, ecx
    mov     [rsp + 152], eax            ; k_cache_w_off
    shr     ecx, 1                      ; half layer = n_kv_heads * max_seq * 34
    add     eax, ecx
    mov     [rsp + 156], eax            ; v_cache_w_off
    mov     eax, [rbp + CTX_MAX_SEQ]
    mov     [rsp + 160], eax            ; cache_len
    mov     dword [rsp + 164], 0        ; is_swa = 0
    mov     eax, [rbx + LFM3_ST_OFF_INV_FULL]
    mov     [rsp + 168], eax            ; inv_freq_off
    jmp     .attn_qkvg

.is_swa_cfg:
    mov     ecx, [rbx + LFM3_ST_SWA_KV_LAYER_W]
    mov     eax, [r14 + LDESC_CACHE_SLOT]
    imul    eax, ecx
    add     eax, [rbx + LFM3_ST_SWA_KV_BASE_W]
    mov     [rsp + 152], eax            ; k_cache_w_off
    shr     ecx, 1                      ; half layer = n_kv_heads * sliding_win * 34
    add     eax, ecx
    mov     [rsp + 156], eax            ; v_cache_w_off
    mov     eax, [rbx + LFM3_ST_SLIDING_WIN]
    mov     [rsp + 160], eax            ; cache_len
    mov     dword [rsp + 164], 1        ; is_swa = 1
    mov     eax, [rbx + LFM3_ST_OFF_INV_SWA]
    mov     [rsp + 168], eax            ; inv_freq_off

.attn_qkvg:
    ; 1) Fused Q+K+V+Gate q4_gemv(w_op_a, xb -> q, K=dim, N=q_dim+2*kv_dim+n_heads)
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [r14 + LDESC_W_OP_A]
    mov     [rsp + 16 + PC_GEMV_W_WORD_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_XB]
    mov     [rsp + 16 + PC_GEMV_X_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_Q]
    mov     [rsp + 16 + PC_GEMV_Y_OFF], eax
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_GEMV_K], eax
    mov     edx, [rbp + CTX_Q_DIM]
    mov     eax, [rbp + CTX_KV_DIM]
    lea     edx, [rdx + rax*2]
    add     edx, [rbp + CTX_N_HEADS]    ; N = q_dim + 2*kv_dim + n_heads
    mov     [rsp + 16 + PC_GEMV_N], edx
    mov     eax, [rbx + LFM3_ST_Q4_DIM_STRIDE_W]
    mov     [rsp + 16 + PC_GEMV_ROW_STRIDE_W], eax
    mov     dword [rsp + 16 + PC_GEMV_ADD_RESIDUAL], 0

    add     edx, 3
    shr     edx, 2
    mov     edi, LPIPE_Q4_GEMV
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_RW_BITS
    call    vk_emit_barrier

    ; 2) lfm3_qk_norm_rope_kvq8
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rbx + LFM3_ST_OFF_Q]
    mov     [rsp + 16 + PC_QK_Q_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_K]
    mov     [rsp + 16 + PC_QK_K_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_V]
    mov     [rsp + 16 + PC_QK_V_OFF], eax
    mov     eax, [r14 + LDESC_W_OP_B]   ; q_norm
    mov     [rsp + 16 + PC_QK_W_Q_NORM], eax
    mov     eax, [r14 + LDESC_W_OP_C]   ; k_norm
    mov     [rsp + 16 + PC_QK_W_K_NORM], eax
    mov     eax, [rsp + 168]            ; inv_freq_off
    mov     [rsp + 16 + PC_QK_INV_FREQ_OFF], eax
    mov     eax, [rsp + 152]            ; k_cache_w_off
    mov     [rsp + 16 + PC_QK_K_CACHE_W_OFF], eax
    mov     eax, [rsp + 156]            ; v_cache_w_off
    mov     [rsp + 16 + PC_QK_V_CACHE_W_OFF], eax
    mov     edx, [rbp + CTX_N_HEADS]
    mov     [rsp + 16 + PC_QK_N_HEADS], edx
    add     edx, [rbp + CTX_N_KV_HEADS] ; gx = n_heads + n_kv_heads
    mov     eax, [rbp + CTX_HEAD_DIM]
    mov     [rsp + 16 + PC_QK_HEAD_DIM], eax
    mov     eax, [rsp + 120]            ; pos
    mov     [rsp + 16 + PC_QK_POS], eax
    mov     eax, [rsp + 160]            ; cache_len
    mov     [rsp + 16 + PC_QK_CACHE_LEN], eax
    mov     eax, [rbp + CTX_RMS_EPS]
    mov     [rsp + 16 + PC_QK_EPS], eax
    mov     eax, [rsp + 164]            ; is_swa
    mov     [rsp + 16 + PC_QK_IS_SWA], eax

    mov     edi, LPIPE_QK_ROPE_KVQ8
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_RW_BITS
    call    vk_emit_barrier

    ; 3) GQA Attention: single-pass if n_steps <= 128, else 2-stage FlashDecoding Split-K
    mov     rax, [rsp + 120]            ; pos
    inc     rax                         ; pos + 1
    cmp     dword [rsp + 164], 0        ; is_swa != 0?
    je      .gqa_steps_ok
    mov     rcx, [rbx + LFM3_ST_SLIDING_WIN]
    cmp     rax, rcx
    jbe     .gqa_steps_ok
    mov     rax, rcx                    ; clamp SWA n_steps = sliding_window (256)
.gqa_steps_ok:
    cmp     rax, 128
    ja      .gqa_splitk

    ; Fast path (n_steps <= 128): single-pass lfm3_gqa_attn_q8
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rbx + LFM3_ST_OFF_Q]
    mov     [rsp + 16 + PC_ATT_Q_OFF], eax
    mov     eax, [rsp + 152]
    mov     [rsp + 16 + PC_ATT_K_CACHE_W_OFF], eax
    mov     eax, [rsp + 156]
    mov     [rsp + 16 + PC_ATT_V_CACHE_W_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_ATT_OUT]
    mov     [rsp + 16 + PC_ATT_OUT_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_ATTN_GATE]
    mov     [rsp + 16 + PC_ATT_GATE_OFF], eax
    mov     eax, [rbp + CTX_HEAD_DIM]
    mov     [rsp + 16 + PC_ATT_HEAD_DIM], eax
    mov     eax, [rsp + 160]
    mov     [rsp + 16 + PC_ATT_CACHE_LEN], eax
    mov     eax, [rsp + 120]
    mov     [rsp + 16 + PC_ATT_POS], eax
    mov     eax, [rbx + LFM3_ST_GQA_RATIO]
    mov     [rsp + 16 + PC_ATT_GQA_RATIO], eax
    mov     eax, [rbx + LFM3_ST_ATT_SCALE]
    mov     [rsp + 16 + PC_ATT_SCALE], eax
    mov     eax, [rsp + 164]
    mov     [rsp + 16 + PC_ATT_IS_SWA], eax
    mov     edx, [rbp + CTX_N_HEADS]

    mov     edi, LPIPE_GQA_ATTN_Q8
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe
    jmp     .gqa_done_barrier

.gqa_splitk:
    ; FlashDecoding 2-Stage Split-K: 16 (<=1024), 32 (>1024)
    mov     r15d, 16
    cmp     rax, 1024
    jbe     .splits_ok
    mov     r15d, LFM3_GQA_MAX_SPLITS   ; 32
.splits_ok:
    ; Stage 1: lfm3_gqa_attn_splitk (dispatch(n_kv_heads, n_splits, 1))
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rbx + LFM3_ST_OFF_Q]
    mov     [rsp + 16 + PC_SPLK_Q_OFF], eax
    mov     eax, [rsp + 152]
    mov     [rsp + 16 + PC_SPLK_K_CACHE_W_OFF], eax
    mov     eax, [rsp + 156]
    mov     [rsp + 16 + PC_SPLK_V_CACHE_W_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_SPLIT_SCRATCH]
    mov     [rsp + 16 + PC_SPLK_SCRATCH_OFF], eax
    mov     eax, [rbp + CTX_HEAD_DIM]
    mov     [rsp + 16 + PC_SPLK_HEAD_DIM], eax
    mov     eax, [rsp + 160]
    mov     [rsp + 16 + PC_SPLK_CACHE_LEN], eax
    mov     eax, [rsp + 120]
    mov     [rsp + 16 + PC_SPLK_POS], eax
    mov     eax, [rbx + LFM3_ST_GQA_RATIO]
    mov     [rsp + 16 + PC_SPLK_GQA_RATIO], eax
    mov     eax, [rbx + LFM3_ST_ATT_SCALE]
    mov     [rsp + 16 + PC_SPLK_SCALE], eax
    mov     eax, [rsp + 164]
    mov     [rsp + 16 + PC_SPLK_IS_SWA], eax
    mov     [rsp + 16 + PC_SPLK_N_SPLITS], r15d

    mov     edi, LPIPE_GQA_SPLITK
    lea     rsi, [rsp + 16]
    mov     edx, [rbp + CTX_N_KV_HEADS] ; group_x = n_kv_heads
    mov     ecx, r15d                   ; group_y = n_splits
    call    vk_dispatch_pipe_2d

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_READ_BIT
    call    vk_emit_barrier

    ; Stage 2: lfm3_gqa_reduce (dispatch(n_heads, 1, 1))
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rbx + LFM3_ST_OFF_SPLIT_SCRATCH]
    mov     [rsp + 16 + PC_RED_SCRATCH_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_ATT_OUT]
    mov     [rsp + 16 + PC_RED_OUT_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_ATTN_GATE]
    mov     [rsp + 16 + PC_RED_GATE_OFF], eax
    mov     [rsp + 16 + PC_RED_N_SPLITS], r15d
    mov     eax, [rbp + CTX_HEAD_DIM]
    mov     [rsp + 16 + PC_RED_HEAD_DIM], eax

    mov     edi, LPIPE_GQA_REDUCE
    lea     rsi, [rsp + 16]
    mov     edx, [rbp + CTX_N_HEADS]
    call    vk_dispatch_pipe

.gqa_done_barrier:
    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_READ_BIT
    call    vk_emit_barrier

    ; 4) q4_gemv(w_op_d, att_out -> xb, K=q_dim, N=dim, add_res=0)
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [r14 + LDESC_W_OP_D]
    mov     [rsp + 16 + PC_GEMV_W_WORD_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_ATT_OUT]
    mov     [rsp + 16 + PC_GEMV_X_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_XB]
    mov     [rsp + 16 + PC_GEMV_Y_OFF], eax
    mov     eax, [rbp + CTX_Q_DIM]
    mov     [rsp + 16 + PC_GEMV_K], eax
    mov     edx, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_GEMV_N], edx
    mov     eax, [rbx + LFM3_ST_Q4_QDIM_STRIDE_W]
    mov     [rsp + 16 + PC_GEMV_ROW_STRIDE_W], eax
    mov     dword [rsp + 16 + PC_GEMV_ADD_RESIDUAL], 0

    add     edx, 3
    shr     edx, 2
    mov     edi, LPIPE_Q4_GEMV
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_RW_BITS
    call    vk_emit_barrier

.post_op_norm:
    ; --- Sandwich Post-Op RMSNorm + Residual: x += rmsnorm(xb, w_post_op_norm) ---
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rbx + LFM3_ST_OFF_XB]
    mov     [rsp + 16 + PC_RMS_SRC_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_X]
    mov     [rsp + 16 + PC_RMS_DST_OFF], eax
    mov     eax, [r14 + LDESC_W_POST_OP_NORM]
    mov     [rsp + 16 + PC_RMS_W_WORD_OFF], eax
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_RMS_DIM], eax
    mov     eax, [rbp + CTX_RMS_EPS]
    mov     [rsp + 16 + PC_RMS_EPS], eax
    mov     dword [rsp + 16 + PC_RMS_ADD_RESIDUAL], 1

    mov     edi, LPIPE_RMSNORM
    lea     rsi, [rsp + 16]
    mov     edx, 1
    call    vk_dispatch_pipe

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_RW_BITS
    call    vk_emit_barrier

    ; === FFN (common to all layers) ===
    ; 1) lfm3_rmsnorm(x -> xb, w_ffn_norm, add_residual=0)
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rbx + LFM3_ST_OFF_X]
    mov     [rsp + 16 + PC_RMS_SRC_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_XB]
    mov     [rsp + 16 + PC_RMS_DST_OFF], eax
    mov     eax, [r14 + LDESC_W_FFN_NORM]
    mov     [rsp + 16 + PC_RMS_W_WORD_OFF], eax
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_RMS_DIM], eax
    mov     eax, [rbp + CTX_RMS_EPS]
    mov     [rsp + 16 + PC_RMS_EPS], eax
    mov     dword [rsp + 16 + PC_RMS_ADD_RESIDUAL], 0

    mov     edi, LPIPE_RMSNORM
    lea     rsi, [rsp + 16]
    mov     edx, 1
    call    vk_dispatch_pipe

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_RW_BITS
    call    vk_emit_barrier

    ; 2) Fused Gate+Up q4_gemv(w_ffn_gate_up, xb -> gate, K=dim, N=2*hidden_dim)
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [r14 + LDESC_W_FFN_GATE_UP]
    mov     [rsp + 16 + PC_GEMV_W_WORD_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_XB]
    mov     [rsp + 16 + PC_GEMV_X_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_GATE]
    mov     [rsp + 16 + PC_GEMV_Y_OFF], eax
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_GEMV_K], eax
    mov     edx, [rbp + CTX_HIDDEN_DIM]
    add     edx, edx                    ; N = 2 * hidden_dim
    mov     [rsp + 16 + PC_GEMV_N], edx
    mov     eax, [rbx + LFM3_ST_Q4_DIM_STRIDE_W]
    mov     [rsp + 16 + PC_GEMV_ROW_STRIDE_W], eax
    mov     dword [rsp + 16 + PC_GEMV_ADD_RESIDUAL], 0

    add     edx, 3
    shr     edx, 2
    mov     edi, LPIPE_Q4_GEMV
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_RW_BITS
    call    vk_emit_barrier

    ; 3) lfm3_swiglu(gate, up, hidden_dim)
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rbx + LFM3_ST_OFF_GATE]
    mov     [rsp + 16 + PC_SWI_GATE_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_UP]
    mov     [rsp + 16 + PC_SWI_UP_OFF], eax
    mov     edx, [rbp + CTX_HIDDEN_DIM]
    mov     [rsp + 16 + PC_SWI_HIDDEN_DIM], edx

    add     edx, 63
    shr     edx, 6
    mov     edi, LPIPE_SWIGLU
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_RW_BITS
    call    vk_emit_barrier

    ; 4) q4_gemv(w_ffn_down, gate -> xb, K=hidden_dim, N=dim, add_res=0)
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [r14 + LDESC_W_FFN_DOWN]
    mov     [rsp + 16 + PC_GEMV_W_WORD_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_GATE]
    mov     [rsp + 16 + PC_GEMV_X_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_XB]
    mov     [rsp + 16 + PC_GEMV_Y_OFF], eax
    mov     eax, [rbp + CTX_HIDDEN_DIM]
    mov     [rsp + 16 + PC_GEMV_K], eax
    mov     edx, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_GEMV_N], edx
    mov     eax, [rbx + LFM3_ST_Q4_HID_STRIDE_W]
    mov     [rsp + 16 + PC_GEMV_ROW_STRIDE_W], eax
    mov     dword [rsp + 16 + PC_GEMV_ADD_RESIDUAL], 0

    add     edx, 3
    shr     edx, 2
    mov     edi, LPIPE_Q4_GEMV
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_RW_BITS
    call    vk_emit_barrier

    ; 5) Sandwich Post-FFN RMSNorm + Residual: x += rmsnorm(xb, w_post_ffn_norm)
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rbx + LFM3_ST_OFF_XB]
    mov     [rsp + 16 + PC_RMS_SRC_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_X]
    mov     [rsp + 16 + PC_RMS_DST_OFF], eax
    mov     eax, [r14 + LDESC_W_POST_FFN_NORM]
    mov     [rsp + 16 + PC_RMS_W_WORD_OFF], eax
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_RMS_DIM], eax
    mov     eax, [rbp + CTX_RMS_EPS]
    mov     [rsp + 16 + PC_RMS_EPS], eax
    mov     dword [rsp + 16 + PC_RMS_ADD_RESIDUAL], 1

    mov     edi, LPIPE_RMSNORM
    lea     rsi, [rsp + 16]
    mov     edx, 1
    call    vk_dispatch_pipe

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_RW_BITS
    call    vk_emit_barrier

    inc     qword [rsp + 144]
    jmp     .layer_lp

.layers_done:
    cmp     qword [rsp + 128], 0
    je      .submit

    ; --- 5. Final RMSNorm: x -> xb (add_residual = 0) ---
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rbx + LFM3_ST_OFF_X]
    mov     [rsp + 16 + PC_RMS_SRC_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_XB]
    mov     [rsp + 16 + PC_RMS_DST_OFF], eax
    mov     eax, [rbx + LFM3_ST_FINAL_NORM_W]
    mov     [rsp + 16 + PC_RMS_W_WORD_OFF], eax
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_RMS_DIM], eax
    mov     eax, [rbp + CTX_RMS_EPS]
    mov     [rsp + 16 + PC_RMS_EPS], eax
    mov     dword [rsp + 16 + PC_RMS_ADD_RESIDUAL], 0

    mov     edi, LPIPE_RMSNORM
    lea     rsi, [rsp + 16]
    mov     edx, 1
    call    vk_dispatch_pipe

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_RW_BITS
    call    vk_emit_barrier

    ; --- 6. Tied LM-head q4_gemv(0, xb -> logits, K=dim, N=vocab_size) ---
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     dword [rsp + 16 + PC_GEMV_W_WORD_OFF], 0
    mov     eax, [rbx + LFM3_ST_OFF_XB]
    mov     [rsp + 16 + PC_GEMV_X_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_LOGITS]
    mov     [rsp + 16 + PC_GEMV_Y_OFF], eax
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_GEMV_K], eax
    mov     edx, [rbp + CTX_VOCAB_SIZE]
    mov     [rsp + 16 + PC_GEMV_N], edx
    mov     eax, [rbx + LFM3_ST_Q4_DIM_STRIDE_W]
    mov     [rsp + 16 + PC_GEMV_ROW_STRIDE_W], eax
    mov     dword [rsp + 16 + PC_GEMV_ADD_RESIDUAL], 0

    add     edx, 3
    shr     edx, 2
    mov     edi, LPIPE_Q4_GEMV
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe

    cmp     qword [rsp + 136], 0
    je      .do_argmax

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_TRANSFER_READ_BIT
    call    vk_emit_barrier

    mov     eax, [rbx + LFM3_ST_OFF_LOGITS]
    shl     rax, 2
    mov     [rsp + 80 + VK_BUF_COPY_SRC_OFF], rax
    mov     qword [rsp + 80 + VK_BUF_COPY_DST_OFF], 0
    mov     rax, [rbp + CTX_VOCAB_SIZE]
    shl     rax, 2
    mov     [rsp + 80 + VK_BUF_COPY_COPY_SIZE], rax

    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     rsi, [rbx + LFM3_ST_ARENA_BUF]
    mov     rdx, [rbx + LFM3_ST_READBACK_BUF]
    mov     ecx, 1
    lea     r8,  [rsp + 80]
    call    vkCmdCopyBuffer wrt ..plt
    jmp     .submit

.do_argmax:
    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_READ_BIT
    call    vk_emit_barrier

    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rbx + LFM3_ST_OFF_LOGITS]
    mov     [rsp + 16 + PC_ARG_LOGITS_OFF], eax
    mov     eax, [rbp + CTX_VOCAB_SIZE]
    mov     [rsp + 16 + PC_ARG_VOCAB_SIZE], eax

    mov     edi, LPIPE_ARGMAX
    lea     rsi, [rsp + 16]
    mov     edx, 1
    call    vk_dispatch_pipe

.submit:
    call    vk_submit_and_wait
    test    rax, rax
    jnz     .err_fwd

    cmp     qword [rsp + 128], 0
    je      .ret_zero

    cmp     qword [rsp + 136], 0
    je      .ret_argmax

    mov     rdi, [rbp + CTX_BUF_LOGITS]
    mov     rsi, [rbx + LFM3_ST_READBACK_MAP]
    mov     rcx, [rbp + CTX_VOCAB_SIZE]
    shl     rcx, 2
    rep     movsb
.ret_zero:
    xor     eax, eax
    jmp     .ret

.ret_argmax:
    mov     rax, [rbx + LFM3_ST_READBACK_MAP]
    mov     eax, [rax]
    jmp     .ret

.err_fwd:
    mov     eax, 0xFFFFFFFF

.ret:
    add     rsp, 184
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; uint32 lfm3_vk_prefill_batch(const uint32 *tokens [rdi], uint64 count [rsi],
;                              uint64 start_pos [rdx], int compute_logits_last [ecx],
;                              int copy_logits_to_cpu [r8d])
; Processes count (1..64) tokens in one batched command buffer.
; Returns argmax token_id if compute_logits_last && !copy_logits_to_cpu,
; 0 otherwise, or 0xFFFFFFFF (-1) on invalid bounds / Vulkan error.
; ============================================================================
lfm3_vk_prefill_batch:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 200                    ; 6 pushes(48) + 200 + ret(8) = 256 (16B aligned)
    cld

    ; Stack layout:
    ;   [rsp + 0..15]   = stack args for vkCmdBindDescriptorSets
    ;   [rsp + 16..79]  = 64B push-constant buffer
    ;   [rsp + 80..111] = VkCommandBufferBeginInfo (32B) / VkBufferCopy (24B)
    ;   [rsp + 112]     = count (u64, B)
    ;   [rsp + 120]     = start_pos (u64)
    ;   [rsp + 128]     = compute_logits_last (u64)
    ;   [rsp + 136]     = copy_logits_to_cpu (u64)
    ;   [rsp + 144]     = layer_idx l (u64)
    ;   [rsp + 152]     = k_cache_w_off (u32),  [rsp + 156] = v_cache_w_off (u32)
    ;   [rsp + 160]     = cache_len (u32),      [rsp + 164] = is_swa (u32)
    ;   [rsp + 168]     = inv_freq_off (u32),   [rsp + 172] = qkvg_dim (u32)
    ;   [rsp + 176]     = gemm_gy = (count + 7) >> 3 (u32)

    lea     rbx, [rel g_lfm3]
    lea     rbp, [rel g_ctx]

    ; Validate 1 <= count <= LFM3_BATCH_MAX and start_pos + count <= max_seq (no u64 wrap)
    test    rsi, rsi
    jz      .b_err
    cmp     rsi, LFM3_BATCH_MAX
    ja      .b_err
    mov     rax, [rbp + CTX_MAX_SEQ]
    cmp     rdx, rax
    jae     .b_err
    sub     rax, rdx
    cmp     rsi, rax
    ja      .b_err

    mov     [rsp + 112], rsi            ; count
    mov     [rsp + 120], rdx            ; start_pos
    mov     eax, ecx
    mov     [rsp + 128], rax            ; compute_logits_last
    mov     eax, r8d
    mov     [rsp + 136], rax            ; copy_logits_to_cpu

    mov     rax, rsi
    add     rax, 7
    shr     rax, 3
    mov     [rsp + 176], eax            ; gemm_gy = (count + 7) / 8

    mov     eax, [rbp + CTX_Q_DIM]
    mov     ecx, [rbp + CTX_KV_DIM]
    lea     eax, [rax + rcx*2]
    add     eax, [rbp + CTX_N_HEADS]
    mov     [rsp + 172], eax            ; qkvg_dim

    ; Copy count * 4 bytes of token IDs -> tok_stage_map
    mov     r12, rdi                    ; save tokens ptr
    mov     rdi, [rbx + LFM3_ST_TOK_STAGE_MAP]
    mov     rsi, r12
    mov     rcx, [rsp + 112]
    shl     rcx, 2
    rep     movsb

    ; --- 1. vkBeginCommandBuffer ---
    ZERO_MEM rsp + 80, VK_CMD_BUF_BI_SIZE
    mov     dword [rsp + 80 + VK_CMD_BUF_BI_STYPE], VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
    mov     dword [rsp + 80 + VK_CMD_BUF_BI_FLAGS], VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT

    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    lea     rsi, [rsp + 80]
    call    vkBeginCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .b_err

    ; --- 2. Upload token IDs: tok_stage_buf -> arena_buf + batch_tok_ids*4 ---
    mov     qword [rsp + 80 + VK_BUF_COPY_SRC_OFF], 0
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_TOK_IDS]
    shl     rax, 2
    mov     [rsp + 80 + VK_BUF_COPY_DST_OFF], rax
    mov     rax, [rsp + 112]
    shl     rax, 2
    mov     [rsp + 80 + VK_BUF_COPY_COPY_SIZE], rax

    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     rsi, [rbx + LFM3_ST_TOK_STAGE_BUF]
    mov     rdx, [rbx + LFM3_ST_ARENA_BUF]
    mov     ecx, 1
    lea     r8,  [rsp + 80]
    call    vkCmdCopyBuffer wrt ..plt

    mov     edi, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_TRANSFER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_READ_BIT
    call    vk_emit_barrier

    ; --- 3. Bind Descriptor Set 0 once ---
    mov     qword [rsp + 0], 0
    mov     qword [rsp + 8], 0
    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     esi, VK_PIPELINE_BIND_POINT_COMPUTE
    mov     rdx, [rbx + LFM3_ST_PIPE_LAYOUT]
    xor     ecx, ecx
    mov     r8d, 1
    lea     r9,  [rbx + LFM3_ST_DESC_SET]
    call    vkCmdBindDescriptorSets wrt ..plt

    ; --- 4. lfm3_embed_q4_batch: dispatch(dim/64, count, 1) ---
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_TOK_IDS]
    mov     [rsp + 16 + PC_EMB_TOKEN_ID], eax
    mov     edx, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_EMB_DIM], edx
    mov     eax, [rbx + LFM3_ST_Q4_DIM_STRIDE_W]
    mov     [rsp + 16 + PC_EMB_ROW_STRIDE_W], eax
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_X]
    mov     [rsp + 16 + PC_EMB_DST_OFF], eax
    mov     dword [rsp + 16 + PC_EMB_W_WORD_OFF], 0
    mov     [rsp + 16 + PC_BEM_DST_STRIDE], edx

    shr     edx, 6                      ; dim / 64
    mov     ecx, [rsp + 112]            ; count
    mov     edi, LPIPE_EMBED_Q4_BATCH
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe_2d

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_RW_BITS
    call    vk_emit_barrier

    ; --- 5. Layer Loop (l = 0 .. n_layers - 1) ---
    mov     qword [rsp + 144], 0
.b_layer_lp:
    mov     r12, [rsp + 144]
    cmp     r12, [rbp + CTX_N_LAYERS]
    jae     .b_layers_done

    mov     r14, r12
    shl     r14, 6
    add     r14, [rbx + LFM3_ST_LAYER_TBL_PTR]

    ; 5a. Pre-op RMSNorm batch: batch_x -> batch_xb (add_res=0)
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_X]
    mov     [rsp + 16 + PC_RMS_SRC_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_XB]
    mov     [rsp + 16 + PC_RMS_DST_OFF], eax
    mov     eax, [r14 + LDESC_W_OP_NORM]
    mov     [rsp + 16 + PC_RMS_W_WORD_OFF], eax
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_RMS_DIM], eax
    mov     [rsp + 16 + PC_BRMS_SRC_STRIDE], eax
    mov     [rsp + 16 + PC_BRMS_DST_STRIDE], eax
    mov     eax, [rbp + CTX_RMS_EPS]
    mov     [rsp + 16 + PC_RMS_EPS], eax
    mov     dword [rsp + 16 + PC_RMS_ADD_RESIDUAL], 0

    mov     edi, LPIPE_RMSNORM_BATCH
    lea     rsi, [rsp + 16]
    mov     edx, [rsp + 112]            ; count
    call    vk_dispatch_pipe

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_RW_BITS
    call    vk_emit_barrier

    mov     eax, [r14 + LDESC_TYPE]
    cmp     eax, LFM3_LAYER_CONV
    jne     .b_op_attn

    ; === Conv Layer Batch ===
    ; 1) Q4 GEMM batch: batch_xb -> batch_bcx (K=dim, N=3*dim)
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [r14 + LDESC_W_OP_A]
    mov     [rsp + 16 + PC_GEMV_W_WORD_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_XB]
    mov     [rsp + 16 + PC_GEMV_X_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_BCX]
    mov     [rsp + 16 + PC_GEMV_Y_OFF], eax
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_GEMV_K], eax
    mov     [rsp + 16 + PC_BGEMM_X_STRIDE], eax
    lea     edx, [rax + rax*2]          ; 3 * dim
    mov     [rsp + 16 + PC_GEMV_N], edx
    mov     [rsp + 16 + PC_BGEMM_OUT_STRIDE], edx
    mov     eax, [rbx + LFM3_ST_Q4_DIM_STRIDE_W]
    mov     [rsp + 16 + PC_GEMV_ROW_STRIDE_W], eax
    mov     dword [rsp + 16 + PC_GEMV_ADD_RESIDUAL], 0
    mov     eax, [rsp + 112]
    mov     [rsp + 16 + PC_BGEMM_B], eax

    add     edx, 3
    shr     edx, 2
    mov     ecx, [rsp + 176]            ; (count + 7) / 8
    mov     edi, LPIPE_Q4_GEMM_BATCH
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe_2d

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_RW_BITS
    call    vk_emit_barrier

    ; 2) Short Conv batch: batch_bcx, conv_state[slot], w_op_b -> batch_op_out
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_BCX]
    mov     [rsp + 16 + PC_CONV_BCX_OFF], eax
    mov     eax, [r14 + LDESC_CACHE_SLOT]
    imul    eax, [rbx + LFM3_ST_CONV_SLOT_FLOATS]
    add     eax, [rbx + LFM3_ST_OFF_CONV_STATE]
    mov     [rsp + 16 + PC_CONV_STATE_OFF], eax
    mov     eax, [r14 + LDESC_W_OP_B]
    mov     [rsp + 16 + PC_CONV_W_WORD_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_OP_OUT]
    mov     [rsp + 16 + PC_CONV_OUT_OFF], eax
    mov     edx, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_CONV_DIM], edx
    mov     [rsp + 16 + PC_BCONV_OUT_STRIDE], edx
    lea     eax, [rdx + rdx*2]
    mov     [rsp + 16 + PC_BCONV_BCX_STRIDE], eax
    mov     eax, [rsp + 112]
    mov     [rsp + 16 + PC_BCONV_B], eax

    shr     edx, 6                      ; dim / 64
    mov     edi, LPIPE_SHORT_CONV_BATCH
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_RW_BITS
    call    vk_emit_barrier

    ; 3) Q4 GEMM batch: batch_op_out -> batch_xb (K=dim, N=dim)
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [r14 + LDESC_W_OP_C]
    mov     [rsp + 16 + PC_GEMV_W_WORD_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_OP_OUT]
    mov     [rsp + 16 + PC_GEMV_X_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_XB]
    mov     [rsp + 16 + PC_GEMV_Y_OFF], eax
    mov     edx, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_GEMV_K], edx
    mov     [rsp + 16 + PC_GEMV_N], edx
    mov     [rsp + 16 + PC_BGEMM_X_STRIDE], edx
    mov     [rsp + 16 + PC_BGEMM_OUT_STRIDE], edx
    mov     eax, [rbx + LFM3_ST_Q4_DIM_STRIDE_W]
    mov     [rsp + 16 + PC_GEMV_ROW_STRIDE_W], eax
    mov     dword [rsp + 16 + PC_GEMV_ADD_RESIDUAL], 0
    mov     eax, [rsp + 112]
    mov     [rsp + 16 + PC_BGEMM_B], eax

    add     edx, 3
    shr     edx, 2
    mov     ecx, [rsp + 176]
    mov     edi, LPIPE_Q4_GEMM_BATCH
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe_2d

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_RW_BITS
    call    vk_emit_barrier
    jmp     .b_post_op_norm

.b_op_attn:
    cmp     eax, LFM3_LAYER_SWA
    je      .b_swa_cfg
    mov     ecx, [rbx + LFM3_ST_FULL_KV_LAYER_W]
    mov     eax, [r14 + LDESC_CACHE_SLOT]
    imul    eax, ecx
    mov     [rsp + 152], eax            ; k_cache_w_off
    shr     ecx, 1
    add     eax, ecx
    mov     [rsp + 156], eax            ; v_cache_w_off
    mov     eax, [rbp + CTX_MAX_SEQ]
    mov     [rsp + 160], eax            ; cache_len
    mov     dword [rsp + 164], 0        ; is_swa = 0
    mov     eax, [rbx + LFM3_ST_OFF_INV_FULL]
    mov     [rsp + 168], eax
    jmp     .b_attn_qkvg

.b_swa_cfg:
    mov     ecx, [rbx + LFM3_ST_SWA_KV_LAYER_W]
    mov     eax, [r14 + LDESC_CACHE_SLOT]
    imul    eax, ecx
    add     eax, [rbx + LFM3_ST_SWA_KV_BASE_W]
    mov     [rsp + 152], eax
    shr     ecx, 1
    add     eax, ecx
    mov     [rsp + 156], eax
    mov     eax, [rbx + LFM3_ST_SLIDING_WIN]
    mov     [rsp + 160], eax
    mov     dword [rsp + 164], 1
    mov     eax, [rbx + LFM3_ST_OFF_INV_SWA]
    mov     [rsp + 168], eax

.b_attn_qkvg:
    ; 1) QKV+Gate Q4 GEMM batch: batch_xb -> batch_qkvg (K=dim, N=qkvg_dim)
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [r14 + LDESC_W_OP_A]
    mov     [rsp + 16 + PC_GEMV_W_WORD_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_XB]
    mov     [rsp + 16 + PC_GEMV_X_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_QKVG]
    mov     [rsp + 16 + PC_GEMV_Y_OFF], eax
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_GEMV_K], eax
    mov     [rsp + 16 + PC_BGEMM_X_STRIDE], eax
    mov     edx, [rsp + 172]            ; qkvg_dim
    mov     [rsp + 16 + PC_GEMV_N], edx
    mov     [rsp + 16 + PC_BGEMM_OUT_STRIDE], edx
    mov     eax, [rbx + LFM3_ST_Q4_DIM_STRIDE_W]
    mov     [rsp + 16 + PC_GEMV_ROW_STRIDE_W], eax
    mov     dword [rsp + 16 + PC_GEMV_ADD_RESIDUAL], 0
    mov     eax, [rsp + 112]
    mov     [rsp + 16 + PC_BGEMM_B], eax

    add     edx, 3
    shr     edx, 2
    mov     ecx, [rsp + 176]
    mov     edi, LPIPE_Q4_GEMM_BATCH
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe_2d

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_RW_BITS
    call    vk_emit_barrier

    ; 2) lfm3_qk_norm_rope_kvq8_batch: dispatch(n_heads + n_kv_heads, count, 1)
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_QKVG]
    mov     [rsp + 16 + PC_QK_Q_OFF], eax
    add     eax, [rbp + CTX_Q_DIM]
    mov     [rsp + 16 + PC_QK_K_OFF], eax
    add     eax, [rbp + CTX_KV_DIM]
    mov     [rsp + 16 + PC_QK_V_OFF], eax
    mov     eax, [r14 + LDESC_W_OP_B]
    mov     [rsp + 16 + PC_QK_W_Q_NORM], eax
    mov     eax, [r14 + LDESC_W_OP_C]
    mov     [rsp + 16 + PC_QK_W_K_NORM], eax
    mov     eax, [rsp + 168]
    mov     [rsp + 16 + PC_QK_INV_FREQ_OFF], eax
    mov     eax, [rsp + 152]
    mov     [rsp + 16 + PC_QK_K_CACHE_W_OFF], eax
    mov     eax, [rsp + 156]
    mov     [rsp + 16 + PC_QK_V_CACHE_W_OFF], eax
    mov     edx, [rbp + CTX_N_HEADS]
    mov     [rsp + 16 + PC_QK_N_HEADS], edx
    add     edx, [rbp + CTX_N_KV_HEADS] ; group_x
    mov     eax, [rbp + CTX_HEAD_DIM]
    mov     [rsp + 16 + PC_QK_HEAD_DIM], eax
    mov     eax, [rsp + 120]            ; start_pos
    mov     [rsp + 16 + PC_QK_POS], eax
    mov     eax, [rsp + 160]
    mov     [rsp + 16 + PC_QK_CACHE_LEN], eax
    mov     eax, [rbp + CTX_RMS_EPS]
    mov     [rsp + 16 + PC_QK_EPS], eax
    mov     eax, [rsp + 164]
    mov     [rsp + 16 + PC_QK_IS_SWA], eax
    mov     eax, [rsp + 172]            ; qkvg_dim
    mov     [rsp + 16 + PC_BQK_Q_STRIDE], eax
    mov     [rsp + 16 + PC_BQK_KV_STRIDE], eax

    mov     ecx, [rsp + 112]            ; group_y = count
    mov     edi, LPIPE_QK_NORM_ROPE_BATCH
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe_2d

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_RW_BITS
    call    vk_emit_barrier

    ; 3) lfm3_gqa_attn_batch_q8: dispatch(n_heads, count, 1)
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_QKVG]
    mov     [rsp + 16 + PC_ATT_Q_OFF], eax
    mov     ecx, [rbp + CTX_Q_DIM]
    add     eax, ecx
    add     eax, [rbp + CTX_KV_DIM]
    add     eax, [rbp + CTX_KV_DIM]     ; gate_off = q + q_dim + 2*kv_dim
    mov     [rsp + 16 + PC_ATT_GATE_OFF], eax
    mov     eax, [rsp + 152]
    mov     [rsp + 16 + PC_ATT_K_CACHE_W_OFF], eax
    mov     eax, [rsp + 156]
    mov     [rsp + 16 + PC_ATT_V_CACHE_W_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_ATT_OUT]
    mov     [rsp + 16 + PC_ATT_OUT_OFF], eax
    mov     eax, [rbp + CTX_HEAD_DIM]
    mov     [rsp + 16 + PC_ATT_HEAD_DIM], eax
    mov     eax, [rsp + 160]
    mov     [rsp + 16 + PC_ATT_CACHE_LEN], eax
    mov     eax, [rsp + 120]            ; start_pos
    mov     [rsp + 16 + PC_ATT_POS], eax
    mov     eax, [rbx + LFM3_ST_GQA_RATIO]
    mov     [rsp + 16 + PC_ATT_GQA_RATIO], eax
    mov     eax, [rbx + LFM3_ST_ATT_SCALE]
    mov     [rsp + 16 + PC_ATT_SCALE], eax
    mov     eax, [rsp + 164]
    mov     [rsp + 16 + PC_ATT_IS_SWA], eax
    mov     eax, [rsp + 172]            ; qkvg_dim
    mov     [rsp + 16 + PC_BATT_Q_STRIDE], eax
    mov     [rsp + 16 + PC_BATT_GATE_STRIDE], eax
    mov     [rsp + 16 + PC_BATT_OUT_STRIDE], ecx ; q_dim

    mov     edx, [rbp + CTX_N_HEADS]
    mov     ecx, [rsp + 112]
    mov     edi, LPIPE_GQA_ATTN_BATCH
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe_2d

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_RW_BITS
    call    vk_emit_barrier

    ; 4) O-proj Q4 GEMM batch: batch_att_out -> batch_xb (K=q_dim, N=dim)
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [r14 + LDESC_W_OP_D]
    mov     [rsp + 16 + PC_GEMV_W_WORD_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_ATT_OUT]
    mov     [rsp + 16 + PC_GEMV_X_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_XB]
    mov     [rsp + 16 + PC_GEMV_Y_OFF], eax
    mov     eax, [rbp + CTX_Q_DIM]
    mov     [rsp + 16 + PC_GEMV_K], eax
    mov     [rsp + 16 + PC_BGEMM_X_STRIDE], eax
    mov     edx, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_GEMV_N], edx
    mov     [rsp + 16 + PC_BGEMM_OUT_STRIDE], edx
    mov     eax, [rbx + LFM3_ST_Q4_QDIM_STRIDE_W]
    mov     [rsp + 16 + PC_GEMV_ROW_STRIDE_W], eax
    mov     dword [rsp + 16 + PC_GEMV_ADD_RESIDUAL], 0
    mov     eax, [rsp + 112]
    mov     [rsp + 16 + PC_BGEMM_B], eax

    add     edx, 3
    shr     edx, 2
    mov     ecx, [rsp + 176]
    mov     edi, LPIPE_Q4_GEMM_BATCH
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe_2d

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_RW_BITS
    call    vk_emit_barrier

.b_post_op_norm:
    ; Sandwich Post-Op RMSNorm + Residual batch: batch_x += rmsnorm(batch_xb)
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_XB]
    mov     [rsp + 16 + PC_RMS_SRC_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_X]
    mov     [rsp + 16 + PC_RMS_DST_OFF], eax
    mov     eax, [r14 + LDESC_W_POST_OP_NORM]
    mov     [rsp + 16 + PC_RMS_W_WORD_OFF], eax
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_RMS_DIM], eax
    mov     [rsp + 16 + PC_BRMS_SRC_STRIDE], eax
    mov     [rsp + 16 + PC_BRMS_DST_STRIDE], eax
    mov     eax, [rbp + CTX_RMS_EPS]
    mov     [rsp + 16 + PC_RMS_EPS], eax
    mov     dword [rsp + 16 + PC_RMS_ADD_RESIDUAL], 1

    mov     edi, LPIPE_RMSNORM_BATCH
    lea     rsi, [rsp + 16]
    mov     edx, [rsp + 112]
    call    vk_dispatch_pipe

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_RW_BITS
    call    vk_emit_barrier

    ; === FFN Batch ===
    ; 1) FFN RMSNorm batch: batch_x -> batch_xb
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_X]
    mov     [rsp + 16 + PC_RMS_SRC_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_XB]
    mov     [rsp + 16 + PC_RMS_DST_OFF], eax
    mov     eax, [r14 + LDESC_W_FFN_NORM]
    mov     [rsp + 16 + PC_RMS_W_WORD_OFF], eax
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_RMS_DIM], eax
    mov     [rsp + 16 + PC_BRMS_SRC_STRIDE], eax
    mov     [rsp + 16 + PC_BRMS_DST_STRIDE], eax
    mov     eax, [rbp + CTX_RMS_EPS]
    mov     [rsp + 16 + PC_RMS_EPS], eax
    mov     dword [rsp + 16 + PC_RMS_ADD_RESIDUAL], 0

    mov     edi, LPIPE_RMSNORM_BATCH
    lea     rsi, [rsp + 16]
    mov     edx, [rsp + 112]
    call    vk_dispatch_pipe

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_RW_BITS
    call    vk_emit_barrier

    ; 2) Gate+Up Q4 GEMM batch: batch_xb -> batch_gate_up (K=dim, N=2*hidden_dim)
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [r14 + LDESC_W_FFN_GATE_UP]
    mov     [rsp + 16 + PC_GEMV_W_WORD_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_XB]
    mov     [rsp + 16 + PC_GEMV_X_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_GATE_UP]
    mov     [rsp + 16 + PC_GEMV_Y_OFF], eax
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_GEMV_K], eax
    mov     [rsp + 16 + PC_BGEMM_X_STRIDE], eax
    mov     edx, [rbp + CTX_HIDDEN_DIM]
    add     edx, edx                    ; 2 * hidden_dim
    mov     [rsp + 16 + PC_GEMV_N], edx
    mov     [rsp + 16 + PC_BGEMM_OUT_STRIDE], edx
    mov     eax, [rbx + LFM3_ST_Q4_DIM_STRIDE_W]
    mov     [rsp + 16 + PC_GEMV_ROW_STRIDE_W], eax
    mov     dword [rsp + 16 + PC_GEMV_ADD_RESIDUAL], 0
    mov     eax, [rsp + 112]
    mov     [rsp + 16 + PC_BGEMM_B], eax

    add     edx, 3
    shr     edx, 2
    mov     ecx, [rsp + 176]
    mov     edi, LPIPE_Q4_GEMM_BATCH
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe_2d

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_RW_BITS
    call    vk_emit_barrier

    ; 3) lfm3_swiglu_batch: dispatch(hidden_dim/64, count, 1)
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_GATE_UP]
    mov     [rsp + 16 + PC_SWI_GATE_OFF], eax
    mov     edx, [rbp + CTX_HIDDEN_DIM]
    add     eax, edx
    mov     [rsp + 16 + PC_SWI_UP_OFF], eax
    mov     [rsp + 16 + PC_SWI_HIDDEN_DIM], edx
    lea     eax, [rdx + rdx]
    mov     [rsp + 16 + PC_BSWI_STRIDE], eax

    shr     edx, 6                      ; hidden_dim / 64
    mov     ecx, [rsp + 112]
    mov     edi, LPIPE_SWIGLU_BATCH
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe_2d

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_RW_BITS
    call    vk_emit_barrier

    ; 4) Down Q4 GEMM batch: batch_gate_up -> batch_xb (K=hidden_dim, N=dim, x_stride=2*hidden_dim)
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [r14 + LDESC_W_FFN_DOWN]
    mov     [rsp + 16 + PC_GEMV_W_WORD_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_GATE_UP]
    mov     [rsp + 16 + PC_GEMV_X_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_XB]
    mov     [rsp + 16 + PC_GEMV_Y_OFF], eax
    mov     eax, [rbp + CTX_HIDDEN_DIM]
    mov     [rsp + 16 + PC_GEMV_K], eax
    add     eax, eax
    mov     [rsp + 16 + PC_BGEMM_X_STRIDE], eax
    mov     edx, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_GEMV_N], edx
    mov     [rsp + 16 + PC_BGEMM_OUT_STRIDE], edx
    mov     eax, [rbx + LFM3_ST_Q4_HID_STRIDE_W]
    mov     [rsp + 16 + PC_GEMV_ROW_STRIDE_W], eax
    mov     dword [rsp + 16 + PC_GEMV_ADD_RESIDUAL], 0
    mov     eax, [rsp + 112]
    mov     [rsp + 16 + PC_BGEMM_B], eax

    add     edx, 3
    shr     edx, 2
    mov     ecx, [rsp + 176]
    mov     edi, LPIPE_Q4_GEMM_BATCH
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe_2d

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_RW_BITS
    call    vk_emit_barrier

    ; 5) Sandwich Post-FFN RMSNorm + Residual batch: batch_x += rmsnorm(batch_xb)
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_XB]
    mov     [rsp + 16 + PC_RMS_SRC_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_BATCH_X]
    mov     [rsp + 16 + PC_RMS_DST_OFF], eax
    mov     eax, [r14 + LDESC_W_POST_FFN_NORM]
    mov     [rsp + 16 + PC_RMS_W_WORD_OFF], eax
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_RMS_DIM], eax
    mov     [rsp + 16 + PC_BRMS_SRC_STRIDE], eax
    mov     [rsp + 16 + PC_BRMS_DST_STRIDE], eax
    mov     eax, [rbp + CTX_RMS_EPS]
    mov     [rsp + 16 + PC_RMS_EPS], eax
    mov     dword [rsp + 16 + PC_RMS_ADD_RESIDUAL], 1

    mov     edi, LPIPE_RMSNORM_BATCH
    lea     rsi, [rsp + 16]
    mov     edx, [rsp + 112]
    call    vk_dispatch_pipe

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_RW_BITS
    call    vk_emit_barrier

    inc     qword [rsp + 144]
    jmp     .b_layer_lp

.b_layers_done:
    cmp     qword [rsp + 128], 0
    je      .b_submit

    ; --- 6. Final RMSNorm on last token: batch_x + (count-1)*dim -> xb ---
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rsp + 112]
    dec     eax
    imul    eax, [rbp + CTX_DIM]
    add     eax, [rbx + LFM3_ST_OFF_BATCH_X]
    mov     [rsp + 16 + PC_RMS_SRC_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_XB]
    mov     [rsp + 16 + PC_RMS_DST_OFF], eax
    mov     eax, [rbx + LFM3_ST_FINAL_NORM_W]
    mov     [rsp + 16 + PC_RMS_W_WORD_OFF], eax
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_RMS_DIM], eax
    mov     eax, [rbp + CTX_RMS_EPS]
    mov     [rsp + 16 + PC_RMS_EPS], eax
    mov     dword [rsp + 16 + PC_RMS_ADD_RESIDUAL], 0

    mov     edi, LPIPE_RMSNORM
    lea     rsi, [rsp + 16]
    mov     edx, 1
    call    vk_dispatch_pipe

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_RW_BITS
    call    vk_emit_barrier

    ; --- 7. Tied LM-head GEMV: xb -> logits ---
    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     dword [rsp + 16 + PC_GEMV_W_WORD_OFF], 0
    mov     eax, [rbx + LFM3_ST_OFF_XB]
    mov     [rsp + 16 + PC_GEMV_X_OFF], eax
    mov     eax, [rbx + LFM3_ST_OFF_LOGITS]
    mov     [rsp + 16 + PC_GEMV_Y_OFF], eax
    mov     eax, [rbp + CTX_DIM]
    mov     [rsp + 16 + PC_GEMV_K], eax
    mov     edx, [rbp + CTX_VOCAB_SIZE]
    mov     [rsp + 16 + PC_GEMV_N], edx
    mov     eax, [rbx + LFM3_ST_Q4_DIM_STRIDE_W]
    mov     [rsp + 16 + PC_GEMV_ROW_STRIDE_W], eax
    mov     dword [rsp + 16 + PC_GEMV_ADD_RESIDUAL], 0

    add     edx, 3
    shr     edx, 2
    mov     edi, LPIPE_Q4_GEMV
    lea     rsi, [rsp + 16]
    call    vk_dispatch_pipe

    cmp     qword [rsp + 136], 0
    je      .b_do_argmax

    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_TRANSFER_READ_BIT
    call    vk_emit_barrier

    mov     eax, [rbx + LFM3_ST_OFF_LOGITS]
    shl     rax, 2
    mov     [rsp + 80 + VK_BUF_COPY_SRC_OFF], rax
    mov     qword [rsp + 80 + VK_BUF_COPY_DST_OFF], 0
    mov     rax, [rbp + CTX_VOCAB_SIZE]
    shl     rax, 2
    mov     [rsp + 80 + VK_BUF_COPY_COPY_SIZE], rax

    mov     rdi, [rbx + LFM3_ST_CMD_BUF]
    mov     rsi, [rbx + LFM3_ST_ARENA_BUF]
    mov     rdx, [rbx + LFM3_ST_READBACK_BUF]
    mov     ecx, 1
    lea     r8,  [rsp + 80]
    call    vkCmdCopyBuffer wrt ..plt
    jmp     .b_submit

.b_do_argmax:
    mov     edi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_ACCESS_SHADER_WRITE_BIT
    mov     ecx, VK_ACCESS_SHADER_READ_BIT
    call    vk_emit_barrier

    ZERO_MEM rsp + 16, LFM3_PUSH_CONST_SIZE
    mov     eax, [rbx + LFM3_ST_OFF_LOGITS]
    mov     [rsp + 16 + PC_ARG_LOGITS_OFF], eax
    mov     eax, [rbp + CTX_VOCAB_SIZE]
    mov     [rsp + 16 + PC_ARG_VOCAB_SIZE], eax

    mov     edi, LPIPE_ARGMAX
    lea     rsi, [rsp + 16]
    mov     edx, 1
    call    vk_dispatch_pipe

.b_submit:
    call    vk_submit_and_wait
    test    rax, rax
    jnz     .b_err

    cmp     qword [rsp + 128], 0
    je      .b_ret_zero
    cmp     qword [rsp + 136], 0
    je      .b_ret_argmax

    mov     rdi, [rbp + CTX_BUF_LOGITS]
    mov     rsi, [rbx + LFM3_ST_READBACK_MAP]
    mov     rcx, [rbp + CTX_VOCAB_SIZE]
    shl     rcx, 2
    rep     movsb
.b_ret_zero:
    xor     eax, eax
    jmp     .b_ret

.b_ret_argmax:
    mov     rax, [rbx + LFM3_ST_READBACK_MAP]
    mov     eax, [rax]
    jmp     .b_ret

.b_err:
    mov     eax, 0xFFFFFFFF

.b_ret:
    add     rsp, 200
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; void lfm3_vk_free(void)
; ============================================================================
lfm3_vk_free:
    push    rbx
    push    r12
    push    r13                         ; 3 pushes(24) + ret(8) = 32 (16B aligned)
    cld

    lea     rbx, [rel g_lfm3]
    mov     r12, [rbx + LFM3_ST_DEVICE]
    test    r12, r12
    jz      .destroy_inst

    mov     rdi, r12
    call    vkDeviceWaitIdle wrt ..plt

    xor     r13d, r13d
.free_pipe_lp:
    cmp     r13d, LFM3_NUM_PIPELINES
    jae     .free_pipe_layout
    mov     rsi, [rbx + LFM3_ST_PIPELINES + r13*8]
    test    rsi, rsi
    jz      .free_pipe_next
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyPipeline wrt ..plt
.free_pipe_next:
    inc     r13d
    jmp     .free_pipe_lp

.free_pipe_layout:
    mov     rsi, [rbx + LFM3_ST_PIPE_LAYOUT]
    test    rsi, rsi
    jz      .free_desc_pool
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyPipelineLayout wrt ..plt

.free_desc_pool:
    mov     rsi, [rbx + LFM3_ST_DESC_POOL]
    test    rsi, rsi
    jz      .free_desc_layout
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyDescriptorPool wrt ..plt

.free_desc_layout:
    mov     rsi, [rbx + LFM3_ST_DESC_LAYOUT]
    test    rsi, rsi
    jz      .free_kv
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyDescriptorSetLayout wrt ..plt

.free_kv:
    mov     rsi, [rbx + LFM3_ST_KV_BUF]
    test    rsi, rsi
    jz      .free_kv_mem
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyBuffer wrt ..plt
.free_kv_mem:
    mov     rsi, [rbx + LFM3_ST_KV_MEM]
    test    rsi, rsi
    jz      .free_tok_stage
    mov     rdi, r12
    xor     edx, edx
    call    vkFreeMemory wrt ..plt

.free_tok_stage:
    cmp     qword [rbx + LFM3_ST_TOK_STAGE_MAP], 0
    je      .free_ts_buf
    mov     rsi, [rbx + LFM3_ST_TOK_STAGE_MEM]
    test    rsi, rsi
    jz      .free_ts_buf
    mov     rdi, r12
    call    vkUnmapMemory wrt ..plt
.free_ts_buf:
    mov     rsi, [rbx + LFM3_ST_TOK_STAGE_BUF]
    test    rsi, rsi
    jz      .free_ts_mem
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyBuffer wrt ..plt
.free_ts_mem:
    mov     rsi, [rbx + LFM3_ST_TOK_STAGE_MEM]
    test    rsi, rsi
    jz      .free_readback
    mov     rdi, r12
    xor     edx, edx
    call    vkFreeMemory wrt ..plt

.free_readback:
    cmp     qword [rbx + LFM3_ST_READBACK_MAP], 0
    je      .free_rb_buf
    mov     rsi, [rbx + LFM3_ST_READBACK_MEM]
    test    rsi, rsi
    jz      .free_rb_buf
    mov     rdi, r12
    call    vkUnmapMemory wrt ..plt
.free_xfer_buf:
    mov     rsi, [rbx + LFM3_ST_XFER_BUF]
    test    rsi, rsi
    jz      .free_xfer_mem
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyBuffer wrt ..plt
.free_xfer_mem:
    mov     rsi, [rbx + LFM3_ST_XFER_MEM]
    test    rsi, rsi
    jz      .free_rb_buf
    mov     rdi, r12
    xor     edx, edx
    call    vkFreeMemory wrt ..plt

.free_rb_buf:
    mov     rsi, [rbx + LFM3_ST_READBACK_BUF]
    test    rsi, rsi
    jz      .free_rb_mem
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyBuffer wrt ..plt
.free_rb_mem:
    mov     rsi, [rbx + LFM3_ST_READBACK_MEM]
    test    rsi, rsi
    jz      .free_arena
    mov     rdi, r12
    xor     edx, edx
    call    vkFreeMemory wrt ..plt

.free_arena:
    mov     rsi, [rbx + LFM3_ST_ARENA_BUF]
    test    rsi, rsi
    jz      .free_arena_mem
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyBuffer wrt ..plt
.free_arena_mem:
    mov     rsi, [rbx + LFM3_ST_ARENA_MEM]
    test    rsi, rsi
    jz      .free_weights
    mov     rdi, r12
    xor     edx, edx
    call    vkFreeMemory wrt ..plt

.free_weights:
    mov     rsi, [rbx + LFM3_ST_WEIGHTS_BUF]
    test    rsi, rsi
    jz      .free_weights_mem
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyBuffer wrt ..plt
.free_weights_mem:
    mov     rsi, [rbx + LFM3_ST_WEIGHTS_MEM]
    test    rsi, rsi
    jz      .free_fence
    mov     rdi, r12
    xor     edx, edx
    call    vkFreeMemory wrt ..plt

.free_fence:
    mov     rsi, [rbx + LFM3_ST_FENCE]
    test    rsi, rsi
    jz      .free_cmd_pool
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyFence wrt ..plt

.free_cmd_pool:
    mov     rsi, [rbx + LFM3_ST_CMD_POOL]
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
    mov     rdi, [rbx + LFM3_ST_INSTANCE]
    test    rdi, rdi
    jz      .clear_vk_handles
    xor     esi, esi
    call    vkDestroyInstance wrt ..plt

.clear_vk_handles:
    ; Zero Vulkan handle block [0..223] (preserve model metadata if needed)
    ZERO_MEM rel g_lfm3, LFM3_ST_WEIGHTS_SIZE

    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; Read-only data: constants & 8 embedded SPIR-V shaders (4B aligned)
; ============================================================================
section .rodata

align 16
lfm3_d_sign:    dq 0x8000000000000000, 0
lfm3_f_one:     dd 1.0
lfm3_entry_main:          db "main", 0
lfm3_ext_global_priority: db "VK_KHR_global_priority", 0

align 4
spv_embed_q4:
    incbin "lfm3_embed_q4.spv"
spv_embed_q4_end:

align 4
spv_rmsnorm:
    incbin "lfm3_rmsnorm.spv"
spv_rmsnorm_end:

align 4
spv_q4_gemv:
    incbin "lfm3_q4_gemv.spv"
spv_q4_gemv_end:

align 4
spv_short_conv:
    incbin "lfm3_short_conv.spv"
spv_short_conv_end:

align 4
spv_qk_norm_rope_kvq8:
    incbin "lfm3_qk_norm_rope_kvq8.spv"
spv_qk_norm_rope_kvq8_end:

align 4
spv_gqa_attn_q8:
    incbin "lfm3_gqa_attn_q8.spv"
spv_gqa_attn_q8_end:

align 4
spv_swiglu:
    incbin "lfm3_swiglu.spv"
spv_swiglu_end:

align 4
spv_argmax:
    incbin "lfm3_argmax.spv"
spv_argmax_end:

align 4
spv_gqa_splitk:
    incbin "lfm3_gqa_attn_splitk.spv"
spv_gqa_splitk_end:

align 4
spv_gqa_reduce:
    incbin "lfm3_gqa_reduce.spv"
spv_gqa_reduce_end:

align 4
spv_q4_gemm_batch:
    incbin "lfm3_q4_gemm_batch.spv"
spv_q4_gemm_batch_end:

align 4
spv_rmsnorm_batch:
    incbin "lfm3_rmsnorm_batch.spv"
spv_rmsnorm_batch_end:

align 4
spv_short_conv_batch:
    incbin "lfm3_short_conv_batch.spv"
spv_short_conv_batch_end:

align 4
spv_gqa_attn_batch:
    incbin "lfm3_gqa_attn_batch_q8.spv"
spv_gqa_attn_batch_end:

align 4
spv_embed_q4_batch:
    incbin "lfm3_embed_q4_batch.spv"
spv_embed_q4_batch_end:

align 4
spv_swiglu_batch:
    incbin "lfm3_swiglu_batch.spv"
spv_swiglu_batch_end:

align 4
spv_qk_norm_rope_batch:
    incbin "lfm3_qk_norm_rope_kvq8_batch.spv"
spv_qk_norm_rope_batch_end:

align 8
lfm3_spv_table:
    dq spv_embed_q4           - lfm3_spv_table, spv_embed_q4_end           - spv_embed_q4
    dq spv_rmsnorm            - lfm3_spv_table, spv_rmsnorm_end            - spv_rmsnorm
    dq spv_q4_gemv            - lfm3_spv_table, spv_q4_gemv_end            - spv_q4_gemv
    dq spv_short_conv         - lfm3_spv_table, spv_short_conv_end         - spv_short_conv
    dq spv_qk_norm_rope_kvq8  - lfm3_spv_table, spv_qk_norm_rope_kvq8_end  - spv_qk_norm_rope_kvq8
    dq spv_gqa_attn_q8        - lfm3_spv_table, spv_gqa_attn_q8_end        - spv_gqa_attn_q8
    dq spv_swiglu             - lfm3_spv_table, spv_swiglu_end             - spv_swiglu
    dq spv_argmax             - lfm3_spv_table, spv_argmax_end             - spv_argmax
    dq spv_gqa_splitk         - lfm3_spv_table, spv_gqa_splitk_end         - spv_gqa_splitk
    dq spv_gqa_reduce         - lfm3_spv_table, spv_gqa_reduce_end         - spv_gqa_reduce
    dq spv_q4_gemm_batch      - lfm3_spv_table, spv_q4_gemm_batch_end      - spv_q4_gemm_batch
    dq spv_rmsnorm_batch      - lfm3_spv_table, spv_rmsnorm_batch_end      - spv_rmsnorm_batch
    dq spv_short_conv_batch   - lfm3_spv_table, spv_short_conv_batch_end   - spv_short_conv_batch
    dq spv_gqa_attn_batch     - lfm3_spv_table, spv_gqa_attn_batch_end     - spv_gqa_attn_batch
    dq spv_embed_q4_batch     - lfm3_spv_table, spv_embed_q4_batch_end     - spv_embed_q4_batch
    dq spv_swiglu_batch       - lfm3_spv_table, spv_swiglu_batch_end       - spv_swiglu_batch
    dq spv_qk_norm_rope_batch - lfm3_spv_table, spv_qk_norm_rope_batch_end - spv_qk_norm_rope_batch

section .bss
alignb 64
g_ctx:  resb CTX_SIZE
alignb 64
g_lfm3: resb LFM3_ST_TOTAL_SIZE
