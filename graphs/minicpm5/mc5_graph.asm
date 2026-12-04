; ============================================================================
; mc5_vulkan.asm — Pure x86-64 NASM Vulkan 1.3 + Strata Engine for
;                  MiniCPM5-15B-A2.5B (MiniCPM5MoEForCausalLM: 28 layers =
;                  1 dense + 27 MoE, 32Q/2KV GQA hd=128, NeoX RoPE theta=5e6,
;                  Q4_0/Q2_0 KV Cache, FlashDecoding Split-K, Strata CLOCK-2bit
;                  hot-expert VRAM cache + CPU/GPU MoE overlap + zero-copy merge)
; Zero C, zero C++, zero libc, strict AVX1 (no AVX2/FMA/F16C/BMI1/BMI2).
;
; External CPU worker ABI (provided by 11-minicpm5-vulkan/mc5_cpu_q2_0.asm):
;   int64 mc5_cpu_pool_init(uint64 n_threads [rdi])
;   void  mc5_cpu_pool_free(void)
;   void  mc5_cpu_bf16_embed_lookup(const void *emb_base [rdi],
;                                   const uint32 *tok_ids [rsi],
;                                   uint64 B [rdx], float *dst_f32 [rcx])
;   int64 mc5_cpu_moe_run_misses(const Mc5MissJob *jobs [rdi], uint64 n_misses [rsi],
;                                const void *moe_experts_base [rdx],
;                                const float *x_f32 [rcx], float *y_out_f32 [r8],
;                                uint64 B [r9])
; ============================================================================

bits 64
default rel

%include "mc5_constants.inc"
%include "vk_dispatch.inc"
%include "strata_cache.inc"
%include "cpu_common.inc"

; --- External shared Vulkan runtime (shared/vk_runtime.asm) ---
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

; --- External libvulkan.so.1 symbols (via PLT) ---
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
extern vkCmdFillBuffer
extern vkResetFences
extern vkQueueSubmit
extern vkWaitForFences
extern vkMapMemory

; --- Shared engine/cpu & engine/vk symbols ---
extern eng_cpu_pool_init
extern eng_cpu_pool_free
extern eng_cpu_moe_set_ops
extern eng_cpu_moe_run_misses
extern eng_cpu_bf16_embed_lookup
extern eng_moe_ops_q4_mc5

extern eng_vk_disp_bind
extern eng_vk_cmd_begin
extern eng_vk_cmd_copy
extern eng_vk_submit_async
extern eng_vk_wait_fence
extern eng_vk_dispatch
extern eng_vk_dispatch_3d
extern eng_vk_dispatch_q4_gemm
extern eng_vk_dispatch_rmsnorm

extern eng_strata_init
extern eng_strata_reset
extern eng_strata_lookup
extern eng_strata_promo_cap
extern eng_strata_stage_promo
extern eng_strata_flush_promos

extern eng_prof_pre_moe_ns
extern eng_prof_cpu_miss_ns
extern eng_prof_gpu_wait_ns
extern eng_prof_promo_dma_ns
extern eng_prof_lm_head_ns
extern eng_prof_other_ns
extern eng_prof_t0

extern sys_clock_ns

; --- Exported System V AMD64 ABI symbols ---
global mc5_vk_init
global mc5_vk_free
global mc5_vk_reset_kv
global mc5_vk_fill_kv_sat
global mc5_vk_forward_batch

; --- Local pipeline indices (14 compiled SPIR-V shaders: 8 shared + 6 MiniCPM5) ---
%define P_RMSNORM               0
%define P_Q4_GEMM_B1            1
%define P_Q4_GEMM_B4            2
%define P_Q4_GEMM_B8            3
%define P_LMHEAD_B1             4
%define P_LMHEAD_B4             5
%define P_LMHEAD_B8             6
%define P_ARGMAX_PAIRS          7
%define P_ROPE_KV               8
%define P_GQA_ATTN              9
%define P_SWIGLU                10
%define P_MOE_ROUTER            11
%define P_MOE_Q2_0              12
%define P_VEC_ADD               13
%define P_COUNT                 14

; --- Readback word/float offsets derived from mc5_constants.inc ---
%define MC5_RB_POS_IDS_W        ((MC5_RB_META_IDS_B >> 2) + MC5_ARENA_POS_IDS) ; 1040
%define MC5_RB_SEQ_IDS_W        ((MC5_RB_META_IDS_B >> 2) + MC5_ARENA_SEQ_IDS) ; 1056
%define MC5_RB_CPU_MISS_Y_F     (MC5_RB_CPU_MISS_Y_B >> 2)                     ; 34816

; --- Strata VRAM budget & promotion tuning ---
%define MC5_VRAM_BUDGET_BYTES   3292528640  ; 3140 MiB device buffers -> <= 3420 MiB peak VRAM
%define MC5_MIN_STRATA_SLOTS    32
%define MC5_CAP_STRATA_SLOTS    MC5_MAX_STRATA_SLOTS
%define MC5_DEFAULT_MAX_SEQ     32768
%define MC5_MAX_PENDING_PROMOS  8
%define PPROMO_STAGING_OFF      0           ; uint64
%define PPROMO_DST_OFF          8           ; uint64
%define PPROMO_SIZE             16          ; uint64
%define PPROMO_STRIDE           32          ; 32 B/entry (power-of-2 indexing)
%define MC5_K_PROMO_FILL        4           ; max DMA promotions per layer while filling cache
%define MC5_K_PROMO_FULL        1           ; max DMA promotions per layer once cache is full
%define MC5_CPU_THREADS         4

; --- Floating-point bit constants ---
%define F32_NORM_EPS_2M14       0x38800000  ; 6.103515625e-5f (2^-14)

section .text

; ============================================================================
; int64 mc5_vk_init(void *mmap_base [rdi], uint64 mmap_size [rsi],
;                   uint64 max_seq_per_stream [rdx], uint64 batch_size [rcx],
;                   uint64 kv_mode [r8])
; Returns 0 on success, <0 on error.
; ============================================================================
mc5_vk_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56                     ; 8B ret + 6 pushes (48B) + 56B = 112B -> 16B aligned

    mov     r12, rdi                    ; mmap_base
    mov     r13, rsi                    ; mmap_size
    mov     r14, rdx                    ; max_seq_per_stream
    mov     r15, rcx                    ; batch_size
    xor     ebp, ebp
    test    r8, r8
    setnz   bpl                         ; rbp = kv_mode (0 = Q4_0, 1 = Q2_0)

    ; Validate pointers & header
    test    r12, r12
    jz      .err_args
    cmp     r13, MC5_HEADER_BYTES + MC5_N_LAYERS * MC5_LD_SIZE
    jb      .err_args
    cmp     dword [r12 + MC5_HDR_MAGIC], MC5_MAGIC
    jne     .err_args
    cmp     dword [r12 + MC5_HDR_VERSION], MC5_VERSION
    jne     .err_args

    ; Sanitize max_seq_per_stream & batch_size
    test    r14, r14
    jnz     .seq_ok
    mov     r14, MC5_DEFAULT_MAX_SEQ
.seq_ok:
    test    r15, r15
    jnz     .bs_ok
    mov     r15, 1
.bs_ok:
    cmp     r15, MC5_MAX_BATCH
    jbe     .bs_cap
    mov     r15, MC5_MAX_BATCH
.bs_cap:

    ; Zero g_mc5 state
    lea     rbx, [g_mc5]
    ZERO_MEM rbx, MC5S_STRUCT_SIZE

    ; Populate host model pointers & header fields
    mov     [rbx + MC5S_MMAP_BASE], r12
    mov     [rbx + MC5S_MMAP_SIZE], r13

    mov     rax, [r12 + MC5_HDR_OFF_LAYER_TABLE]
    add     rax, r12
    mov     [rbx + MC5S_LAYER_DESCS], rax

    mov     rax, [r12 + MC5_HDR_OFF_WEIGHTS_GPU]
    add     rax, r12
    mov     [rbx + MC5S_GPU_SRC_PTR], rax
    mov     rax, [r12 + MC5_HDR_WEIGHTS_GPU_BYTES]
    mov     [rbx + MC5S_GPU_BYTES], rax

    mov     rax, [r12 + MC5_HDR_OFF_TOKEN_EMBD]
    add     rax, r12
    mov     [rbx + MC5S_EMB_HOST_PTR], rax
    mov     rax, [r12 + MC5_HDR_TOKEN_EMBD_BYTES]
    mov     [rbx + MC5S_EMB_HOST_BYTES], rax

    mov     rax, [r12 + MC5_HDR_OFF_MOE_EXPERTS]
    add     rax, r12
    mov     [rbx + MC5S_EXP_HOST_PTR], rax
    mov     rax, MC5_TOTAL_EXPERTS
    imul    rax, MC5_EXP_STRIDE_B
    mov     [rbx + MC5S_EXP_HOST_BYTES], rax

    mov     [rbx + MC5S_N_SLOTS], r15
    mov     [rbx + MC5S_CAP_PER_SLOT], r14
    mov     rax, r14
    imul    rax, r15
    mov     [rbx + MC5S_TOTAL_CTX], rax
    mov     [rbx + MC5S_KV_MODE], rbp

    ; Cache global offsets & float hyperparams from header
    mov     rax, [r12 + MC5_HDR_W_OUTPUT_NORM_W]
    mov     [rbx + MC5S_W_OUTPUT_NORM_W], rax
    mov     rax, [r12 + MC5_HDR_W_OUTPUT_W]
    mov     [rbx + MC5S_W_OUTPUT_W], rax

    mov     eax, [r12 + MC5_HDR_ROPE_THETA]
    mov     [rbx + MC5S_ROPE_THETA], eax
    mov     eax, [r12 + MC5_HDR_RMS_EPS]
    mov     [rbx + MC5S_RMS_EPS], eax
    mov     eax, [r12 + MC5_HDR_ROUTED_SCALE]
    mov     [rbx + MC5S_ROUTED_SCALE], eax
    mov     eax, [r12 + MC5_HDR_KQ_SCALE]
    mov     [rbx + MC5S_KQ_SCALE], eax
    mov     eax, [r12 + MC5_HDR_BOS_ID]
    mov     [rbx + MC5S_BOS_ID], eax
    mov     eax, [r12 + MC5_HDR_EOS_ID]
    mov     [rbx + MC5S_EOS_ID], eax
    mov     eax, [r12 + MC5_HDR_EOS_ID2]
    mov     [rbx + MC5S_EOS_ID2], eax
    mov     eax, [r12 + MC5_HDR_FLAGS]
    mov     [rbx + MC5S_HDR_FLAGS_CACHE], eax

    ; KV cache geometry:
    ;   kv_tok_stride_w   = kv_mode ? 36 (144 B) : 72 (288 B)
    ;   kv_seq_stride_w   = max_seq_per_stream * kv_tok_stride_w
    ;   kv_layer_stride_w = batch_size * kv_seq_stride_w
    ;   kv_total_bytes    = 28 * kv_layer_stride_w * 4
    mov     eax, MC5_KV_Q4_TOK_W
    mov     ecx, MC5_KV_Q2_TOK_W
    test    ebp, ebp
    cmovnz  eax, ecx
    mov     [rbx + MC5S_KV_TOK_STRIDE_W], rax

    imul    rax, r14                    ; kv_seq_stride_w
    mov     [rbx + MC5S_KV_SEQ_STRIDE_W], rax

    imul    rax, r15                    ; kv_layer_stride_w
    mov     [rbx + MC5S_KV_LAYER_STRIDE_W], rax

    imul    rax, MC5_N_LAYERS * 4       ; kv_total_bytes
    mov     [rbx + MC5S_KV_TOTAL_BYTES], rax

    ; Arena total bytes (fixed 6,609,088 B)
    mov     qword [rbx + MC5S_ARENA_TOTAL_BYTES], MC5_ARENA_TOTAL_BYTES

    ; Dynamic Strata hot expert cache slot count:
    ;   strata_slots = clamp(floor((3080 MiB - (weights + kv + arena)) / 1769472), 32, 1480)
    mov     rcx, [rbx + MC5S_GPU_BYTES]
    add     rcx, [rbx + MC5S_ARENA_TOTAL_BYTES]
    add     rcx, [rbx + MC5S_KV_TOTAL_BYTES]
    mov     rax, MC5_VRAM_BUDGET_BYTES
    sub     rax, rcx
    jc      .strata_min
    xor     edx, edx
    mov     rcx, MC5_EXP_STRIDE_B
    div     rcx
    cmp     rax, MC5_CAP_STRATA_SLOTS
    jbe     .strata_check_min
    mov     rax, MC5_CAP_STRATA_SLOTS
.strata_check_min:
    cmp     rax, MC5_MIN_STRATA_SLOTS
    jae     .strata_ok
.strata_min:
    mov     rax, MC5_MIN_STRATA_SLOTS
.strata_ok:
    mov     [rbx + MC5S_STRATA_SLOTS], rax
    imul    rax, MC5_EXP_STRIDE_B
    mov     [rbx + MC5S_STRATA_BYTES], rax

    ; Account total device VRAM
    mov     rax, [rbx + MC5S_GPU_BYTES]
    add     rax, [rbx + MC5S_ARENA_TOTAL_BYTES]
    add     rax, [rbx + MC5S_KV_TOTAL_BYTES]
    add     rax, [rbx + MC5S_STRATA_BYTES]
    mov     [rbx + MC5S_VRAM_TOTAL_BYTES], rax

    ; 1. Initialize shared Vulkan 1.3 runtime
    mov     rdi, rbx
    call    vkrt_init
    test    rax, rax
    js      .fail

    ; 2. Allocate 4 command buffers (PREFILL=main, DEC_B1=moe, DEC_B4=post, DEC_B8=aux)
    mov     rdi, rbx
    mov     esi, 4
    lea     rdx, [rbx + MC5S_CMD_PREFILL]
    call    vkrt_alloc_cmd_bufs
    test    rax, rax
    js      .fail

    ; 3. Create Vulkan buffers
    ; 3a. Binding 0: weights_buf (DEVICE_LOCAL)
    mov     rdi, rbx
    mov     rsi, [rbx + MC5S_GPU_BYTES]
    mov     edx, VK_BUF_USAGE_WEIGHTS
    mov     ecx, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
    lea     r8, [rbx + MC5S_WEIGHTS_BUF]
    lea     r9, [rbx + MC5S_WEIGHTS_MEM]
    call    vkrt_create_buffer
    test    rax, rax
    js      .fail

    ; 3b. Binding 1: arena_buf (DEVICE_LOCAL)
    mov     rdi, rbx
    mov     rsi, [rbx + MC5S_ARENA_TOTAL_BYTES]
    mov     edx, VK_BUF_USAGE_ARENA
    mov     ecx, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
    lea     r8, [rbx + MC5S_ARENA_BUF]
    lea     r9, [rbx + MC5S_ARENA_MEM]
    call    vkrt_create_buffer
    test    rax, rax
    js      .fail

    ; 3c. Binding 2: readback_buf (prefer HOST_VISIBLE | HOST_COHERENT | HOST_CACHED = 0x000E)
    mov     qword [rbx + MC5S_READBACK_PTR], 0
    mov     rdi, rbx
    mov     rsi, MC5_RB_TOTAL_BYTES
    mov     edx, VK_BUF_USAGE_ARENA
    mov     ecx, 0x0000000E
    lea     r8, [rbx + MC5S_READBACK_BUF]
    lea     r9, [rbx + MC5S_READBACK_MEM]
    call    vkrt_create_buffer
    test    rax, rax
    jns     .rb_map
    mov     rdi, rbx
    mov     rsi, MC5_RB_TOTAL_BYTES
    mov     edx, VK_BUF_USAGE_ARENA
    mov     ecx, VK_MEMORY_HOST_VIS_COH
    lea     r8, [rbx + MC5S_READBACK_BUF]
    lea     r9, [rbx + MC5S_READBACK_MEM]
    call    vkrt_create_buffer
    test    rax, rax
    js      .fail
.rb_map:
    mov     rdi, [rbx + VKCTX_DEVICE]
    mov     rsi, [rbx + MC5S_READBACK_MEM]
    xor     edx, edx
    mov     rcx, VK_WHOLE_SIZE
    xor     r8d, r8d
    lea     r9, [rbx + MC5S_READBACK_PTR]
    call    vkMapMemory wrt ..plt
    test    eax, eax
    jnz     .fail

    ; 3d. Binding 3: kv_buf (DEVICE_LOCAL, STORAGE | TRANSFER_SRC | TRANSFER_DST for fill_kv_sat)
    mov     rdi, rbx
    mov     rsi, [rbx + MC5S_KV_TOTAL_BYTES]
    mov     edx, VK_BUF_USAGE_ARENA     ; STORAGE | TRANSFER_SRC | TRANSFER_DST
    mov     ecx, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
    lea     r8, [rbx + MC5S_KV_BUF]
    lea     r9, [rbx + MC5S_KV_MEM]
    call    vkrt_create_buffer
    test    rax, rax
    js      .fail

    ; 3e. Binding 4: expert_cache_buf (DEVICE_LOCAL, Strata hot cache)
    mov     rdi, rbx
    mov     rsi, [rbx + MC5S_STRATA_BYTES]
    mov     edx, VK_BUF_USAGE_WEIGHTS
    mov     ecx, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
    lea     r8, [rbx + MC5S_EXP_CACHE_BUF]
    lea     r9, [rbx + MC5S_EXP_CACHE_MEM]
    call    vkrt_create_buffer
    test    rax, rax
    js      .fail

    ; 3f. Persistent 16 MiB staging_buf (HOST_VISIBLE | HOST_COHERENT, SRC|DST)
    mov     rdi, rbx
    mov     rsi, MC5_STAGING_BYTES
    mov     edx, VK_BUF_USAGE_XFER
    lea     rcx, [rbx + MC5S_STAGING_BUF]
    lea     r8, [rbx + MC5S_STAGING_MEM]
    lea     r9, [rbx + MC5S_STAGING_PTR]
    call    vkrt_create_mapped_buffer
    test    rax, rax
    js      .fail

    ; 4. Upload dense weights_buf in <= 64 MiB chunks
    mov     rdi, rbx
    mov     rsi, [rbx + MC5S_CMD_PREFILL]
    mov     rdx, [rbx + MC5S_WEIGHTS_BUF]
    xor     ecx, ecx
    mov     r8, [rbx + MC5S_GPU_SRC_PTR]
    mov     r9, [rbx + MC5S_GPU_BYTES]
    call    vkrt_upload_chunked
    test    rax, rax
    js      .fail

    ; 5. Descriptor set (5 bindings: 0=weights, 1=arena, 2=readback, 3=kv, 4=expert_cache)
    mov     rax, [rbx + MC5S_WEIGHTS_BUF]
    mov     [rsp + 0], rax
    mov     rax, [rbx + MC5S_ARENA_BUF]
    mov     [rsp + 8], rax
    mov     rax, [rbx + MC5S_READBACK_BUF]
    mov     [rsp + 16], rax
    mov     rax, [rbx + MC5S_KV_BUF]
    mov     [rsp + 24], rax
    mov     rax, [rbx + MC5S_EXP_CACHE_BUF]
    mov     [rsp + 32], rax

    mov     rdi, rbx
    mov     rsi, rsp
    mov     edx, MC5_NUM_BINDINGS
    lea     rcx, [rbx + MC5S_DSL]
    lea     r8, [rbx + MC5S_DPOOL]
    lea     r9, [rbx + MC5S_DSET]
    call    vkrt_setup_descriptors
    test    rax, rax
    js      .fail

    ; 6. Pipeline layout (1 DSL, 64B push constants)
    mov     rdi, rbx
    mov     rsi, [rbx + MC5S_DSL]
    mov     edx, MC5_PUSH_CONST_SIZE
    lea     rcx, [rbx + MC5S_PLAYOUT]
    call    vkrt_create_pipeline_layout
    test    rax, rax
    js      .fail

    ; 7. Create all 14 compute pipelines
    mov     rdi, rbx
    mov     rsi, [rbx + MC5S_PLAYOUT]
    lea     rdx, [mc5_spv_table]
    mov     ecx, P_COUNT
    lea     r8, [rbx + MC5S_PIPELINES]
    call    vkrt_create_pipelines
    test    rax, rax
    js      .fail

    ; 7b. Bind shared engine/vk dispatch context
    mov     rdi, rbx
    mov     rsi, [rbx + MC5S_PLAYOUT]
    lea     rdx, [rbx + MC5S_DSET]
    lea     rcx, [rbx + MC5S_PIPELINES]
    call    eng_vk_disp_bind

    ; 8. Initialize shared Strata CLOCK-2bit cache
    sub     rsp, 64
    mov     qword [rsp + ESC_TOTAL_EXPERTS], MC5_TOTAL_EXPERTS
    mov     rax, [rbx + MC5S_STRATA_SLOTS]
    mov     [rsp + ESC_N_SLOTS], rax
    mov     qword [rsp + ESC_EXPERT_BYTES], MC5_EXP_STRIDE_B
    mov     rax, [rbx + MC5S_STAGING_BUF]
    mov     [rsp + ESC_STAGING_BUF], rax
    mov     rax, [rbx + MC5S_STAGING_PTR]
    mov     [rsp + ESC_STAGING_PTR], rax
    mov     rax, [rbx + MC5S_EXP_CACHE_BUF]
    mov     [rsp + ESC_EXP_CACHE_BUF], rax
    mov     rax, [rbx + MC5S_EXP_HOST_PTR]
    mov     [rsp + ESC_EXP_HOST_PTR], rax
    mov     rdi, rsp
    call    eng_strata_init
    add     rsp, 64

    ; 9. Zero KV cache
    call    mc5_vk_reset_kv
    test    rax, rax
    js      .fail

    ; 10. Configure Q4_0 MoE ops and initialize 4-thread CPU worker pool
    lea     rdi, [eng_moe_ops_q4_mc5]
    call    eng_cpu_moe_set_ops
    mov     edi, MC5_CPU_THREADS
    call    eng_cpu_pool_init
    test    rax, rax
    js      .fail

    xor     eax, eax
    jmp     .done

.err_args:
    mov     rax, -2
    jmp     .done
.fail:
    call    mc5_vk_free
    mov     rax, -1
.done:
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; void mc5_vk_free(void)
; Tears down CPU pool and all Vulkan resources in reverse order.
; ============================================================================
mc5_vk_free:
    push    rbx
    push    r12
    sub     rsp, 8                      ; 2 pushes + 8B -> 16B aligned

    call    eng_cpu_pool_free

    lea     rbx, [g_mc5]
    mov     r12, [rbx + VKCTX_DEVICE]
    test    r12, r12
    jz      .free_ctx

    mov     rdi, r12
    call    vkDeviceWaitIdle wrt ..plt

    ; Destroy 14 compute pipelines
    mov     rdi, rbx
    lea     rsi, [rbx + MC5S_PIPELINES]
    mov     edx, P_COUNT
    call    vkrt_destroy_pipelines

    ; Destroy pipeline layout
    mov     rsi, [rbx + MC5S_PLAYOUT]
    test    rsi, rsi
    jz      .no_playout
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyPipelineLayout wrt ..plt
    mov     qword [rbx + MC5S_PLAYOUT], 0
.no_playout:

    ; Destroy descriptor pool
    mov     rsi, [rbx + MC5S_DPOOL]
    test    rsi, rsi
    jz      .no_dpool
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyDescriptorPool wrt ..plt
    mov     qword [rbx + MC5S_DPOOL], 0
    mov     qword [rbx + MC5S_DSET], 0
.no_dpool:

    ; Destroy descriptor set layout
    mov     rsi, [rbx + MC5S_DSL]
    test    rsi, rsi
    jz      .no_dsl
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyDescriptorSetLayout wrt ..plt
    mov     qword [rbx + MC5S_DSL], 0
.no_dsl:

    ; Destroy 6 buffers in reverse creation order
    mov     rdi, rbx
    lea     rsi, [rbx + MC5S_STAGING_BUF]
    lea     rdx, [rbx + MC5S_STAGING_MEM]
    lea     rcx, [rbx + MC5S_STAGING_PTR]
    call    vkrt_destroy_buffer

    mov     rdi, rbx
    lea     rsi, [rbx + MC5S_EXP_CACHE_BUF]
    lea     rdx, [rbx + MC5S_EXP_CACHE_MEM]
    xor     ecx, ecx
    call    vkrt_destroy_buffer

    mov     rdi, rbx
    lea     rsi, [rbx + MC5S_KV_BUF]
    lea     rdx, [rbx + MC5S_KV_MEM]
    xor     ecx, ecx
    call    vkrt_destroy_buffer

    mov     rdi, rbx
    lea     rsi, [rbx + MC5S_READBACK_BUF]
    lea     rdx, [rbx + MC5S_READBACK_MEM]
    lea     rcx, [rbx + MC5S_READBACK_PTR]
    call    vkrt_destroy_buffer

    mov     rdi, rbx
    lea     rsi, [rbx + MC5S_ARENA_BUF]
    lea     rdx, [rbx + MC5S_ARENA_MEM]
    xor     ecx, ecx
    call    vkrt_destroy_buffer

    mov     rdi, rbx
    lea     rsi, [rbx + MC5S_WEIGHTS_BUF]
    lea     rdx, [rbx + MC5S_WEIGHTS_MEM]
    xor     ecx, ecx
    call    vkrt_destroy_buffer

.free_ctx:
    mov     rdi, rbx
    call    vkrt_free

    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ============================================================================
; int64 mc5_vk_reset_kv(void)
; Zeroes kv_buf via vkCmdFillBuffer.
; ============================================================================
mc5_vk_reset_kv:
    push    rbx
    push    r12
    sub     rsp, 8                      ; 2 pushes + 8B -> 16B aligned

    lea     rbx, [g_mc5]
    mov     r12, [rbx + MC5S_CMD_DEC_B8] ; aux cmd buffer
    test    r12, r12
    jz      .fail

    mov     rdi, r12
    call    eng_vk_cmd_begin
    test    rax, rax
    js      .fail

    ; Zero kv_buf
    mov     rdi, r12
    mov     rsi, [rbx + MC5S_KV_BUF]
    xor     edx, edx
    mov     rcx, [rbx + MC5S_KV_TOTAL_BYTES]
    xor     r8d, r8d
    call    vkCmdFillBuffer wrt ..plt

    ; Barrier transfer -> compute
    mov     rdi, r12
    mov     esi, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     edx, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     ecx, VK_ACCESS_TRANSFER_WRITE_BIT
    mov     r8d, VK_ACCESS_SHADER_RW_BITS
    call    vkrt_barrier

    mov     rdi, r12
    call    vkEndCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .fail

    mov     rdi, rbx
    mov     rsi, r12
    call    vkrt_submit_wait
    test    rax, rax
    js      .fail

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
; int64 mc5_vk_fill_kv_sat(uint64 target_pos [rdi], uint64 B [rsi])
; Replicates KV slot 0 into slots 1..target_pos-1 across all 28 layers and
; B sequences via exponential doubling (1, 2, 4, 8...) vkCmdCopyBuffer.
; Returns 0 on success, <0 on error.
; ============================================================================
mc5_vk_fill_kv_sat:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Frame (40B; 8B ret + 6 pushes + 40B = 96B -> 16B aligned):
    ;   [rsp +  0] : uint64 target_pos
    ;   [rsp +  8] : uint64 B
    ;   [rsp + 16] : uint64 tok_b         (kv_tok_stride_w * 4)
    ;   [rsp + 24] : uint64 seq_stride_b  (kv_seq_stride_w * 4)
    ;   [rsp + 32] : uint64 layer_stride_b(kv_layer_stride_w * 4)
    sub     rsp, 40

    lea     rbx, [g_mc5]
    cmp     rdi, 1
    jbe     .ok                         ; 0 or 1: nothing to replicate
    test    rsi, rsi
    jz      .ok

    cmp     rdi, [rbx + MC5S_CAP_PER_SLOT]
    ja      .err_args
    cmp     rsi, [rbx + MC5S_N_SLOTS]
    ja      .err_args

    mov     [rsp + 0], rdi              ; target_pos
    mov     [rsp + 8], rsi              ; B

    mov     rax, [rbx + MC5S_KV_TOK_STRIDE_W]
    shl     rax, 2
    mov     [rsp + 16], rax             ; tok_b
    mov     rax, [rbx + MC5S_KV_SEQ_STRIDE_W]
    shl     rax, 2
    mov     [rsp + 24], rax             ; seq_stride_b
    mov     rax, [rbx + MC5S_KV_LAYER_STRIDE_W]
    shl     rax, 2
    mov     [rsp + 32], rax             ; layer_stride_b

    mov     r12, [rbx + MC5S_CMD_DEC_B8] ; aux cmd buffer
    test    r12, r12
    jz      .fail

    mov     rdi, r12
    call    eng_vk_cmd_begin
    test    rax, rax
    js      .fail

    ; Exponential doubling outer loop: filled = 1, 2, 4, ..., target_pos
    mov     r13, 1                      ; r13 = filled
.double_lp:
    mov     rax, [rsp + 0]              ; target_pos
    sub     rax, r13                    ; remaining = target_pos - filled
    jbe     .double_done
    mov     r14, r13                    ; chunk = filled
    cmp     rax, r14
    cmovb   r14, rax                    ; chunk = min(filled, remaining)

    ; r15 = copy_bytes = chunk * tok_b
    mov     r15, r14
    imul    r15, [rsp + 16]

    ; rbp = dst_rel = filled * tok_b
    mov     rbp, r13
    imul    rbp, [rsp + 16]

    ; Emit copies for all 28 layers and all B sequences (disjoint regions -> 1 barrier per step)
    xor     ecx, ecx                    ; layer_idx = 0..27
.layer_lp:
    cmp     ecx, MC5_N_LAYERS
    jae     .layer_done
    push    rcx                         ; save layer_idx (rsp%16 == 8)
    xor     edx, edx                    ; seq_idx = 0..B-1
.seq_lp:
    cmp     rdx, [rsp + 8 + 8]          ; B (shifted by 1 push)
    jae     .seq_done
    push    rdx                         ; save seq_idx (rsp%16 == 0!)

    ; base_b = layer_idx * layer_stride_b + seq_idx * seq_stride_b
    mov     rax, [rsp + 8]              ; layer_idx
    imul    rax, [rsp + 32 + 16]        ; layer_stride_b
    mov     r10, [rsp + 0]              ; seq_idx
    imul    r10, [rsp + 24 + 16]        ; seq_stride_b
    add     rax, r10                    ; src_off = base_b

    mov     rdi, r12                    ; cmd
    mov     rsi, [rbx + MC5S_KV_BUF]    ; src = kv_buf
    mov     rdx, rax                    ; src_off
    mov     rcx, rsi                    ; dst = kv_buf
    lea     r8, [rax + rbp]             ; dst_off = base_b + dst_rel
    mov     r9, r15                     ; size = copy_bytes
    call    eng_vk_cmd_copy

    pop     rdx
    inc     rdx
    jmp     .seq_lp
.seq_done:
    pop     rcx
    inc     ecx
    jmp     .layer_lp
.layer_done:

    ; Barrier TRANSFER_WRITE -> TRANSFER_READ before next doubling step
    mov     rdi, r12
    mov     esi, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     edx, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     ecx, VK_ACCESS_TRANSFER_WRITE_BIT
    mov     r8d, VK_ACCESS_TRANSFER_READ_BIT
    call    vkrt_barrier

    add     r13, r14                    ; filled += chunk
    jmp     .double_lp

.double_done:
    ; Final barrier TRANSFER_WRITE -> COMPUTE SHADER_RW
    mov     rdi, r12
    mov     esi, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     edx, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     ecx, VK_ACCESS_TRANSFER_WRITE_BIT
    mov     r8d, VK_ACCESS_SHADER_RW_BITS
    call    vkrt_barrier

    mov     rdi, r12
    call    vkEndCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .fail

    mov     rdi, rbx
    mov     rsi, r12
    call    vkrt_submit_wait
    test    rax, rax
    js      .fail

.ok:
    xor     eax, eax
    jmp     .done
.err_args:
    mov     rax, -2
    jmp     .done
.fail:
    mov     rax, -1
.done:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Model-specific thin dispatch helpers (rmsnorm, swiglu_packed, vec_add)
; ============================================================================
mc5_dispatch_rmsnorm:
    sub     rsp, 8
    lea     rax, [g_mc5]
    mov     r9d, [rax + MC5S_RMS_EPS]
    mov     [rsp + 0], r9d
    mov     r9d, MC5_DIM
    call    eng_vk_dispatch_rmsnorm
    add     rsp, 8
    ret

mc5_dispatch_swiglu:
    sub     rsp, 24
    mov     [rsp + 0], esi
    mov     [rsp + 4], edx
    mov     [rsp + 8], ecx
    mov     [rsp + 12], r8d
    mov     r9d, r8d
    lea     r8d, [ecx + 63]
    shr     r8d, 6
    mov     esi, P_SWIGLU
    mov     rdx, rsp
    mov     ecx, 16
    call    eng_vk_dispatch
    add     rsp, 24
    ret

mc5_dispatch_vec_add:
    sub     rsp, 40
    mov     [rsp + 0], esi
    mov     [rsp + 4], edx
    mov     [rsp + 8], ecx
    mov     dword [rsp + 12], 0
    mov     dword [rsp + 16], 0
    mov     [rsp + 20], r8d
    mov     [rsp + 24], r9d
    mov     [rsp + 28], r8d
    lea     r8d, [r8d + 63]
    shr     r8d, 6
    mov     esi, P_VEC_ADD
    mov     rdx, rsp
    mov     ecx, 32
    call    eng_vk_dispatch
    add     rsp, 40
    ret

; ============================================================================
; Internal: int64 mc5_run_layer(uint32 layer [edi], uint32 B [esi],
;                               uint32 n_splits [edx])
; Executes one MiniCPM5 layer (l = 0 dense, l = 1..27 MoE with Strata overlap
; and zero-copy GPU merge).
; Invariant: ARENA_X holds current hidden state [B, 2048] on GPU!
; ============================================================================
mc5_run_layer:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Frame layout (168B; 8B ret + 6 pushes + 168B = 224B -> 16B aligned):
    ;   [rsp +   0 ..  63] : push_constant scratch (64 B)
    ;   [rsp +  64]        : uint32 layer (0..27)
    ;   [rsp +  68]        : uint32 B (1..8)
    ;   [rsp +  72]        : uint32 n_splits (1, 8, or 16)
    ;   [rsp +  76]        : uint32 kv_layer_off_w (layer * kv_layer_stride_w)
    ;   [rsp +  80]        : uint32 phys_moe_layer (layer - 1, 0..26)
    ;   [rsp +  84]        : uint32 n_hits
    ;   [rsp +  88]        : uint32 n_misses
    ;   [rsp +  92]        : uint32 n_promos
    ;   [rsp +  96]        : uint64 x_bytes (B * 2048 * 4)
    ;   [rsp + 104]        : uint32 moe_base_idx (phys_moe_layer * 160)
    ;   [rsp + 108]        : uint32 pad
    ;   [rsp + 112 .. 127] : uint32 promo_exp_ids[4]
    ;   [rsp + 128 .. 143] : uint32 promo_slots[4]
    ;   [rsp + 144 .. 167] : scratch/pad
    sub     rsp, 168

    lea     rbx, [g_mc5]
    mov     [rsp + 64], edi             ; layer
    mov     [rsp + 68], esi             ; B
    mov     [rsp + 72], edx             ; n_splits

    ; r15 = &LayerDesc[layer]
    mov     eax, edi
    imul    rax, MC5_LD_SIZE
    add     rax, [rbx + MC5S_LAYER_DESCS]
    mov     r15, rax

    ; kv_layer_off_w = layer * kv_layer_stride_w
    mov     eax, edi
    imul    rax, [rbx + MC5S_KV_LAYER_STRIDE_W]
    mov     [rsp + 76], eax

    ; x_bytes = B * 2048 * 4
    mov     eax, esi
    imul    rax, MC5_DIM * 4
    mov     [rsp + 96], rax

    call    sys_clock_ns
    mov     [eng_prof_t0], rax

    ; Begin cmd_main (MC5S_CMD_PREFILL)
    mov     r14, [rbx + MC5S_CMD_PREFILL]
    mov     rdi, r14
    call    eng_vk_cmd_begin
    test    rax, rax
    js      .fail

    ; 0a. Flush pending Strata DMA promotions from previous layer (staging -> expert_cache)
    mov     rdi, r14
    call    eng_strata_flush_promos
    mov     r12d, eax                   ; remember if any transfer happened

    ; 0b. If layer == 0, upload initial BF16-decoded embeddings RB_X_IO -> ARENA_X
    cmp     dword [rsp + 64], 0
    jne     .check_xfer_barrier
    mov     rdi, r14
    mov     rsi, [rbx + MC5S_READBACK_BUF]
    mov     edx, MC5_RB_X_IO_B
    mov     rcx, [rbx + MC5S_ARENA_BUF]
    mov     r8d, MC5_ARENA_X * 4
    mov     r9, [rsp + 96]
    call    eng_vk_cmd_copy
    mov     r12d, 1

.check_xfer_barrier:
    test    r12d, r12d
    jz      .skip_xfer_barrier
    mov     rdi, r14
    mov     esi, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     edx, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     ecx, VK_ACCESS_TRANSFER_WRITE_BIT
    mov     r8d, VK_ACCESS_SHADER_RW_BITS
    call    vkrt_barrier
.skip_xfer_barrier:

    ; 1. Attention RMSNorm: ARENA_X -> ARENA_XN (w_attn_norm)
    mov     rdi, r14
    mov     esi, MC5_ARENA_X
    mov     edx, MC5_ARENA_XN
    mov     ecx, [r15 + MC5_LD_W_ATTN_NORM]
    mov     r8d, [rsp + 68]
    call    mc5_dispatch_rmsnorm

    ; 2. Fused Q+K+V+Gate Q4_0 GEMM: ARENA_XN [B, 2048] -> ARENA_QKVG [B, 8704]
    mov     rdi, r14
    mov     esi, [r15 + MC5_LD_W_QKVG]
    mov     edx, MC5_ARENA_XN
    mov     ecx, MC5_ARENA_QKVG
    mov     r8d, MC5_QKVG_DIM           ; N = 8704
    mov     r9d, MC5_DIM                ; K = 2048
    sub     rsp, 16
    mov     eax, [rsp + 68 + 16]
    mov     [rsp + 0], eax
    call    eng_vk_dispatch_q4_gemm
    add     rsp, 16

    ; 3. NeoX RoPE (theta=5e6) + KV Cache Quantize & Write (Q4_0 or Q2_0)
    ;    Dispatch: (36, B, 1)
    mov     dword [rsp + 0], MC5_ARENA_QKVG
    mov     dword [rsp + 4], MC5_QKVG_DIM
    mov     dword [rsp + 8], MC5_RB_POS_IDS_W
    mov     dword [rsp + 12], MC5_RB_SEQ_IDS_W
    mov     eax, [rsp + 76]
    mov     [rsp + 16], eax             ; kv_layer_off
    mov     eax, [rbx + MC5S_KV_SEQ_STRIDE_W]
    mov     [rsp + 20], eax             ; seq_stride_w
    mov     eax, [rbx + MC5S_ROPE_THETA]
    mov     [rsp + 24], eax             ; rope_theta
    mov     eax, [rsp + 68]
    mov     [rsp + 28], eax             ; batch = B
    mov     eax, [rbx + MC5S_KV_MODE]
    mov     [rsp + 32], eax             ; kv_mode (0=Q4_0, 1=Q2_0)

    mov     rdi, r14
    mov     esi, P_ROPE_KV
    mov     rdx, rsp
    mov     ecx, 36
    mov     r8d, 36                     ; gx = 36 (32 Q + 2 K + 2 V)
    mov     r9d, [rsp + 68]             ; gy = B
    call    eng_vk_dispatch

    ; 4. FlashDecoding Split-K GQA Attention + Fused * sigmoid(attn_gate)
    ;    Phase 0 (mode=0): Dispatch (16, n_splits, B) [8-Tokens-Per-Wave64 GQA-2:1]
    mov     dword [rsp + 0], MC5_ARENA_QKVG
    mov     dword [rsp + 4], MC5_QKVG_DIM
    mov     dword [rsp + 8], MC5_ARENA_ATT_OUT
    mov     dword [rsp + 12], MC5_ARENA_SPLITK_SCRATCH
    mov     dword [rsp + 16], MC5_RB_POS_IDS_W
    mov     dword [rsp + 20], MC5_RB_SEQ_IDS_W
    mov     eax, [rsp + 76]
    mov     [rsp + 24], eax             ; kv_layer_off
    mov     eax, [rbx + MC5S_KV_SEQ_STRIDE_W]
    mov     [rsp + 28], eax             ; seq_stride_w
    mov     eax, [rbx + MC5S_KV_MODE]
    mov     [rsp + 32], eax             ; kv_mode
    mov     eax, [rsp + 72]
    mov     [rsp + 36], eax             ; n_splits
    mov     dword [rsp + 40], 0         ; mode = 0 (partial Split-K)
    mov     eax, [rsp + 68]
    mov     [rsp + 44], eax             ; batch = B

    mov     rdi, r14
    mov     esi, P_GQA_ATTN
    mov     rdx, rsp
    mov     ecx, 48
    mov     r8d, 16                     ; gx = 16 (8-tok/wave64 GQA-2:1)
    mov     r9d, [rsp + 72]             ; gy = n_splits
    sub     rsp, 16
    mov     eax, [rsp + 68 + 16]
    mov     [rsp + 0], eax              ; gz = B
    call    eng_vk_dispatch_3d
    add     rsp, 16

    ;    Phase 1 (mode=1): Merge Split-K + * sigmoid(gate) -> ARENA_ATT_OUT
    ;    Dispatch (32, 1, B)
    mov     dword [rsp + 40], 1         ; mode = 1 (merge + gate)

    mov     rdi, r14
    mov     esi, P_GQA_ATTN
    mov     rdx, rsp
    mov     ecx, 48
    mov     r8d, MC5_N_HEADS            ; gx = 32
    mov     r9d, 1                      ; gy = 1
    sub     rsp, 16
    mov     eax, [rsp + 68 + 16]
    mov     [rsp + 0], eax              ; gz = B
    call    eng_vk_dispatch_3d
    add     rsp, 16

    ; 5. Wo projection fused with residual add directly onto ARENA_X (add_residual=1)
    mov     rdi, r14
    mov     esi, [r15 + MC5_LD_W_O]
    mov     edx, MC5_ARENA_ATT_OUT
    mov     ecx, MC5_ARENA_X
    mov     r8d, MC5_DIM                ; N = 2048
    mov     r9d, MC5_Q_DIM              ; K = 4096
    sub     rsp, 16
    mov     eax, [rsp + 68 + 16]
    or      eax, 0x80000000             ; add_residual = 1
    mov     [rsp + 0], eax
    call    eng_vk_dispatch_q4_gemm
    add     rsp, 16

    ; 6. FFN RMSNorm: ARENA_X -> ARENA_XN (w_ffn_norm)
    mov     rdi, r14
    mov     esi, MC5_ARENA_X
    mov     edx, MC5_ARENA_XN
    mov     ecx, [r15 + MC5_LD_W_FFN_NORM]
    mov     r8d, [rsp + 68]
    call    mc5_dispatch_rmsnorm

    ; Branch: Dense (l == 0) vs MoE (l >= 1)
    cmp     dword [rsp + 64], 0
    jne     .moe_layer

    ; --- LAYER 0: DENSE FFN (N=16384 -> SwiGLU N=8192 -> Down N=2048 -> += X) ---
    mov     rdi, r14
    mov     esi, [r15 + MC5_LD_W_DENSE_GU]
    mov     edx, MC5_ARENA_XN
    mov     ecx, MC5_ARENA_DENSE_GU
    mov     r8d, MC5_DENSE_GU_DIM       ; N = 16384
    mov     r9d, MC5_DIM                ; K = 2048
    sub     rsp, 16
    mov     eax, [rsp + 68 + 16]
    mov     [rsp + 0], eax
    call    eng_vk_dispatch_q4_gemm
    add     rsp, 16

    mov     rdi, r14
    mov     esi, MC5_ARENA_DENSE_GU
    mov     edx, MC5_ARENA_DENSE_H
    mov     ecx, MC5_DENSE_FFN          ; N = 8192
    mov     r8d, [rsp + 68]
    call    mc5_dispatch_swiglu

    mov     rdi, r14
    mov     esi, [r15 + MC5_LD_W_DENSE_DOWN]
    mov     edx, MC5_ARENA_DENSE_H
    mov     ecx, MC5_ARENA_X
    mov     r8d, MC5_DIM                ; N = 2048
    mov     r9d, MC5_DENSE_FFN          ; K = 8192
    sub     rsp, 16
    mov     eax, [rsp + 68 + 16]
    or      eax, 0x80000000             ; add_residual = 1
    mov     [rsp + 0], eax
    call    eng_vk_dispatch_q4_gemm
    add     rsp, 16

    mov     rdi, r14
    call    vkEndCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .fail

    mov     rdi, rbx
    mov     rsi, r14
    call    vkrt_submit_wait
    test    rax, rax
    js      .fail

    call    sys_clock_ns
    sub     rax, [eng_prof_t0]
    add     [eng_prof_pre_moe_ns], rax
    xor     eax, eax
    jmp     .done

.moe_layer:
    ; --- LAYERS 1..27: ROUTER + COPY XN->RB_MOE_X_CPU (shared_expert moved to async cmd_moe) ---

    ; 7b. Fused MoE Router GEMV + Sigmoid + Bias + Top-16 -> readback_buf[MC5_RB_ROUTER_IDS_W]
    ;     Output interleaved (exp_id, floatBitsToUint(w)) per k=0..15 per b=0..B-1
    mov     eax, [r15 + MC5_LD_W_ROUTER]
    mov     [rsp + 0], eax              ; w_router_off
    mov     eax, [r15 + MC5_LD_W_ROUTER_B]
    mov     [rsp + 4], eax              ; bias_off
    mov     dword [rsp + 8], MC5_ARENA_XN
    mov     dword [rsp + 12], MC5_DIM   ; x_stride = 2048
    mov     dword [rsp + 16], MC5_RB_ROUTER_IDS_W ; rb_router_off = 64 (byte 0x100)
    mov     dword [rsp + 20], MC5_N_EXPERTS       ; 160
    mov     dword [rsp + 24], MC5_DIM             ; K = 2048
    mov     dword [rsp + 28], MC5_N_EXPERTS_USED  ; top_k = 16
    mov     eax, [rsp + 68]
    mov     [rsp + 32], eax             ; batch = B
    mov     eax, [rbx + MC5S_ROUTED_SCALE]
    mov     [rsp + 36], eax             ; routed_scale (3.66)
    mov     dword [rsp + 40], F32_NORM_EPS_2M14   ; 6.103515625e-5

    mov     rdi, r14
    mov     esi, P_MOE_ROUTER
    mov     rdx, rsp
    mov     ecx, 44
    mov     r8d, 1                      ; gx = 1
    mov     r9d, [rsp + 68]             ; gy = B
    call    eng_vk_dispatch

    ; 7c. Copy ARENA_XN -> RB_MOE_X_CPU_B for CPU miss execution
    mov     rdi, r14
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     ecx, VK_ACCESS_SHADER_WRITE_BIT
    mov     r8d, VK_ACCESS_TRANSFER_READ_BIT
    call    vkrt_barrier

    mov     rdi, r14
    mov     rsi, [rbx + MC5S_ARENA_BUF]
    mov     edx, MC5_ARENA_XN * 4
    mov     rcx, [rbx + MC5S_READBACK_BUF]
    mov     r8d, MC5_RB_MOE_X_CPU_B
    mov     r9, [rsp + 96]
    call    eng_vk_cmd_copy

    mov     rdi, r14
    call    vkEndCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .fail

    mov     rdi, rbx
    mov     rsi, r14
    call    vkrt_submit_wait
    test    rax, rax
    js      .fail

    call    sys_clock_ns
    sub     rax, [eng_prof_t0]
    add     [eng_prof_pre_moe_ns], rax

    ; 8. Strata CLOCK-2bit lookup: classify B * 16 routed experts into GPU hits & CPU misses
    mov     eax, [rsp + 64]
    dec     eax                         ; phys_moe_layer = layer - 1 (0..26)
    mov     [rsp + 80], eax
    imul    eax, MC5_N_EXPERTS          ; moe_base_idx = phys_moe_layer * 160
    mov     [rsp + 104], eax

    mov     dword [rsp + 84], 0         ; n_hits = 0
    mov     dword [rsp + 88], 0         ; n_misses = 0
    mov     dword [rsp + 92], 0         ; n_promos = 0

    mov     r10, [rbx + MC5S_READBACK_PTR]

    xor     r12d, r12d                  ; b = 0..B-1
.classify_b:
    cmp     r12d, [rsp + 68]
    jae     .classify_done
    xor     r13d, r13d                  ; k = 0..15
.classify_k:
    mov     eax, r12d
    shl     eax, 4
    add     eax, r13d
    mov     r9d,  [r10 + MC5_RB_ROUTER_IDS_W * 4 + rax * 8 + 0] ; exp_id
    mov     r11d, [r10 + MC5_RB_ROUTER_IDS_W * 4 + rax * 8 + 4] ; weight (f32)

    mov     edi, [rsp + 104]            ; moe_base_idx
    add     edi, r9d                    ; flat_idx
    call    eng_strata_lookup
    test    eax, eax
    js      .is_miss

    ; --- HIT ---
    mov     edi, [rsp + 84]
    inc     dword [rsp + 84]
    mov     ecx, edi
    shl     ecx, 4
    mov     [r10 + MC5_RB_HIT_LIST_B + rcx + 0], r12d
    mov     [r10 + MC5_RB_HIT_LIST_B + rcx + 4], edi
    mov     [r10 + MC5_RB_HIT_LIST_B + rcx + 8], eax
    mov     [r10 + MC5_RB_HIT_LIST_B + rcx + 12], r11d
    jmp     .classify_next

.is_miss:
    ; --- MISS ---
    mov     eax, [rsp + 88]
    inc     dword [rsp + 88]
    imul    rax, MC5_MJOB_SIZE
    lea     rdi, [g_miss_jobs]
    add     rdi, rax

    mov     [rdi + MC5_MJOB_BATCH_IDX], r12d
    mov     eax, [rsp + 64]
    mov     [rdi + MC5_MJOB_LAYER_IDX], eax
    mov     [rdi + MC5_MJOB_EXP_ID], r9d
    mov     [rdi + MC5_MJOB_WEIGHT], r11d

    mov     eax, [rsp + 104]
    add     eax, r9d
    imul    rax, MC5_EXP_STRIDE_B
    mov     [rdi + MC5_MJOB_EXP_OFF], rax
    mov     qword [rdi + MC5_MJOB_RESERVED], 0

    mov     edi, edx                    ; miss_cnt
    mov     esi, MC5_K_PROMO_FILL
    mov     edx, MC5_K_PROMO_FULL
    call    eng_strata_promo_cap
    mov     ecx, [rsp + 92]
    cmp     ecx, eax
    jae     .classify_next
    xor     esi, esi
.dup_chk:
    cmp     esi, ecx
    jae     .add_promo
    cmp     [rsp + 112 + rsi * 4], r9d
    je      .classify_next
    inc     esi
    jmp     .dup_chk
.add_promo:
    mov     [rsp + 112 + rcx * 4], r9d
    inc     dword [rsp + 92]

.classify_next:
    inc     r13d
    cmp     r13d, MC5_N_EXPERTS_USED
    jb      .classify_k
    inc     r12d
    jmp     .classify_b

.classify_done:
    ; 9. OVERLAP: Submit GPU shared_expert + mc5_moe_q2_0 (hits -> add_flag=1 onto ARENA_X) ASYNC
    ;             || Run CPU mc5_cpu_moe_run_misses -> RB_CPU_MISS_Y_B
    ;    cmd_moe ALWAYS runs so shared_expert executes even when n_hits == 0.
    mov     r14, [rbx + MC5S_CMD_DEC_B1] ; cmd_moe
    mov     rdi, r14
    call    eng_vk_cmd_begin
    test    rax, rax
    js      .fail

    ; Upload hit_list -> MC5_ARENA_HIT_LIST first (if n_hits > 0) so all compute dispatches run back-to-back
    cmp     dword [rsp + 84], 0
    je      .moe_shared_expert

    mov     eax, [rsp + 84]
    shl     rax, 4                      ; n_hits * 16 bytes
    mov     rdi, r14
    mov     rsi, [rbx + MC5S_READBACK_BUF]
    mov     edx, MC5_RB_HIT_LIST_B
    mov     rcx, [rbx + MC5S_ARENA_BUF]
    mov     r8d, MC5_ARENA_HIT_LIST * 4
    mov     r9, rax
    call    eng_vk_cmd_copy

    mov     rdi, r14
    mov     esi, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     edx, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     ecx, VK_ACCESS_TRANSFER_WRITE_BIT
    mov     r8d, VK_ACCESS_SHADER_RW_BITS
    call    vkrt_barrier

.moe_shared_expert:
    ; 9a. Shared expert (ALWAYS runs): Q4_0 gate_up (1024x2048) -> SwiGLU (512) -> Q4_0 down (2048x512) -> += X
    mov     rdi, r14
    mov     esi, [r15 + MC5_LD_W_SH_GU]
    mov     edx, MC5_ARENA_XN
    mov     ecx, MC5_ARENA_SH_GU
    mov     r8d, MC5_SH_GU_DIM          ; N = 1024
    mov     r9d, MC5_DIM                ; K = 2048
    sub     rsp, 16
    mov     eax, [rsp + 68 + 16]
    mov     [rsp + 0], eax
    call    eng_vk_dispatch_q4_gemm
    add     rsp, 16

    mov     rdi, r14
    mov     esi, MC5_ARENA_SH_GU
    mov     edx, MC5_ARENA_SH_H
    mov     ecx, MC5_MOE_FFN            ; N = 512
    mov     r8d, [rsp + 68]
    call    mc5_dispatch_swiglu

    mov     rdi, r14
    mov     esi, [r15 + MC5_LD_W_SH_DOWN]
    mov     edx, MC5_ARENA_SH_H
    mov     ecx, MC5_ARENA_X
    mov     r8d, MC5_DIM                ; N = 2048
    mov     r9d, MC5_MOE_FFN            ; K = 512
    sub     rsp, 16
    mov     eax, [rsp + 68 + 16]
    or      eax, 0x80000000             ; add_residual = 1
    mov     [rsp + 0], eax
    call    eng_vk_dispatch_q4_gemm
    add     rsp, 16

    ; 9b. GPU routed hits (only if n_hits > 0)
    cmp     dword [rsp + 84], 0
    je      .submit_cmd_moe

    ; mc5_moe_q2_0 Mode 0: gate_up + SwiGLU (dispatch: 512, n_hits, 1)
    mov     dword [rsp + 0], 0                  ; mode = 0
    mov     dword [rsp + 4], MC5_ARENA_XN       ; x_off
    mov     dword [rsp + 8], MC5_ARENA_MOE_HIDDEN ; y_off
    mov     dword [rsp + 12], 0                 ; slot_idx (unused)
    mov     dword [rsp + 16], MC5_MOE_FFN       ; N = 512
    mov     dword [rsp + 20], MC5_DIM           ; K = 2048
    mov     dword [rsp + 24], 0                 ; add_flag
    mov     dword [rsp + 28], 0                 ; weight
    mov     dword [rsp + 32], MC5_ARENA_HIT_LIST ; hit_list_off
    mov     eax, [rsp + 84]
    mov     [rsp + 36], eax                     ; n_hits
    mov     dword [rsp + 40], MC5_DIM           ; x_stride = 2048
    mov     dword [rsp + 44], MC5_MOE_FFN       ; y_stride = 512

    mov     rdi, r14
    mov     esi, P_MOE_Q2_0
    mov     rdx, rsp
    mov     ecx, 48
    mov     r8d, MC5_MOE_FFN                    ; gx = 512
    mov     r9d, eax                            ; gy = n_hits
    call    eng_vk_dispatch

    ; mc5_moe_q2_0 Mode 1: down + accum DIRECTLY onto ARENA_X (add_flag = 1!)
    ; Dispatch: (2048, B, 1)
    mov     dword [rsp + 0], 1                  ; mode = 1
    mov     dword [rsp + 4], MC5_ARENA_MOE_HIDDEN ; x_off
    mov     dword [rsp + 8], MC5_ARENA_X        ; y_off = ARENA_X directly!
    mov     dword [rsp + 16], MC5_DIM           ; N = 2048
    mov     dword [rsp + 20], MC5_MOE_FFN       ; K = 512
    mov     dword [rsp + 24], 1                 ; add_flag = 1 (+= ARENA_X)
    mov     dword [rsp + 40], MC5_MOE_FFN       ; x_stride = 512
    mov     dword [rsp + 44], MC5_DIM           ; y_stride = 2048

    mov     rdi, r14
    mov     esi, P_MOE_Q2_0
    mov     rdx, rsp
    mov     ecx, 48
    mov     r8d, MC5_DIM                        ; gx = 2048
    mov     r9d, [rsp + 68]                     ; gy = B
    call    eng_vk_dispatch

.submit_cmd_moe:
    mov     rdi, r14
    call    vkEndCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .fail

    ; Async submit (DO NOT WAIT YET — overlap with CPU misses!)
    mov     rdi, r14
    call    eng_vk_submit_async
    test    rax, rax
    js      .fail
    ; Immediately run CPU misses on 4-thread pool -> writes directly to RB_CPU_MISS_Y_B
    cmp     dword [rsp + 88], 0
    je      .no_cpu_misses

    call    sys_clock_ns
    mov     [eng_prof_t0], rax

    lea     rdi, [g_miss_jobs]
    mov     esi, [rsp + 88]
    mov     rdx, [rbx + MC5S_EXP_HOST_PTR]
    mov     r10, [rbx + MC5S_READBACK_PTR]
    lea     rcx, [r10 + MC5_RB_MOE_X_CPU_B]
    lea     r8,  [r10 + MC5_RB_CPU_MISS_Y_B]
    mov     r9d, [rsp + 68]
    call    eng_cpu_moe_run_misses

    call    sys_clock_ns
    sub     rax, [eng_prof_t0]
    add     [eng_prof_cpu_miss_ns], rax

.no_cpu_misses:
    call    sys_clock_ns
    mov     [eng_prof_t0], rax

    ; Always wait for cmd_moe (shared_expert + optional GPU hits)
    call    eng_vk_wait_fence
    test    rax, rax
    js      .fail

.gpu_hits_done:
    call    sys_clock_ns
    mov     rdx, rax
    sub     rax, [eng_prof_t0]
    add     [eng_prof_gpu_wait_ns], rax
    mov     [eng_prof_t0], rdx

    ; 10. ZERO-COPY GPU MERGE (if n_misses > 0):
    ;     mc5_vec_add(mode=1, dst=ARENA_X, src_a=RB_CPU_MISS_Y_F, N=2048, B)
    ;     Submit async while CPU copies promoted experts -> staging_buf in parallel!
    cmp     dword [rsp + 88], 0
    je      .layer_ok                   ; 100% GPU hits -> ARENA_X already complete!

    mov     r14, [rbx + MC5S_CMD_DEC_B4] ; cmd_post
    mov     rdi, r14
    call    eng_vk_cmd_begin
    test    rax, rax
    js      .fail

    mov     rdi, r14
    mov     esi, 1                      ; mode = 1 (arena[dst] += readback[src_a])
    mov     edx, MC5_ARENA_X
    mov     ecx, MC5_RB_CPU_MISS_Y_F    ; float offset of RB_CPU_MISS_Y_B
    mov     r8d, MC5_DIM                ; N = 2048
    mov     r9d, [rsp + 68]             ; B
    call    mc5_dispatch_vec_add

    mov     rdi, r14
    call    vkEndCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .fail

    mov     rdi, r14
    call    eng_vk_submit_async
    test    rax, rax
    js      .fail

    ; 11. Prepare & enqueue Strata DMA promotions via shared strata_cache
    xor     r12d, r12d                  ; p = 0..n_promos-1
.prep_promo_loop:
    cmp     r12d, [rsp + 92]
    jae     .prep_promo_done
    mov     edi, [rsp + 104]            ; moe_base_idx
    add     edi, [rsp + 112 + r12 * 4]  ; flat_idx
    mov     esi, r12d                   ; promo_idx
    call    eng_strata_stage_promo
    inc     r12d
    jmp     .prep_promo_loop
.prep_promo_done:

    call    eng_vk_wait_fence
    test    rax, rax
    js      .fail

    call    sys_clock_ns
    sub     rax, [eng_prof_t0]
    add     [eng_prof_promo_dma_ns], rax

.layer_ok:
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
; int64 mc5_vk_forward_batch(const uint32 *tok_ids [rdi],
;                            const uint32 *positions [rsi],
;                            uint64 B [rdx],
;                            uint32 *out_tokens [rcx],
;                            float *out_logits_or_null [r8])
; Full 28-layer MiniCPM5MoEForCausalLM forward pass + output_norm +
; lm_head argmax (and optional raw logits copy). Returns 0 on success, <0 error.
; ============================================================================
mc5_vk_forward_batch:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Frame layout (120B; 8B ret + 6 pushes + 120B = 176B -> 16B aligned):
    ;   [rsp +  0 .. 63] : push_constant scratch (64B)
    ;   [rsp + 64]       : uint64 ptr_out_tokens
    ;   [rsp + 72]       : uint64 ptr_out_logits_or_null
    ;   [rsp + 80]       : uint32 B
    ;   [rsp + 84]       : uint32 n_splits
    ;   [rsp + 88]       : uint32 n_pairs (LM head WG count)
    ;   [rsp + 92]       : uint32 pad
    sub     rsp, 120

    lea     rbx, [g_mc5]
    test    rdx, rdx
    jz      .err_args
    cmp     rdx, [rbx + MC5S_N_SLOTS]
    ja      .err_args

    mov     r12, rdi                    ; ptr_tok_ids
    mov     r13, rsi                    ; ptr_positions
    mov     [rsp + 80], edx             ; B
    mov     [rsp + 64], rcx             ; ptr_out_tokens
    mov     [rsp + 72], r8              ; ptr_out_logits

    call    sys_clock_ns
    mov     [eng_prof_t0], rax

    ; 1. Populate RB_META_IDS (tok_ids, pos_ids, seq_ids) and find max_pos
    mov     r10, [rbx + MC5S_READBACK_PTR]
    xor     eax, eax                    ; b = 0
    xor     ebp, ebp                    ; max_pos = 0
.meta_loop:
    cmp     eax, [rsp + 80]
    jae     .meta_done
    mov     ecx, [r12 + rax * 4]
    mov     [r10 + MC5_RB_META_IDS_B + MC5_ARENA_TOK_IDS * 4 + rax * 4], ecx
    mov     ecx, [r13 + rax * 4]
    mov     [r10 + MC5_RB_META_IDS_B + MC5_ARENA_POS_IDS * 4 + rax * 4], ecx
    cmp     ecx, ebp
    cmova   ebp, ecx                    ; max_pos = max(max_pos, pos[b])
    mov     [r10 + MC5_RB_META_IDS_B + MC5_ARENA_SEQ_IDS * 4 + rax * 4], eax
    inc     eax
    jmp     .meta_loop
.meta_done:

    ; Select FlashDecoding Split-K count based on max_pos & B:
    ;   < 256 -> 1; < 4096 -> 8; >= 4096 -> 16 (or 64 when B == 1; 1*32*64*132 = 270,336 <= 1,044,480 floats)
    mov     eax, 1
    cmp     ebp, 256
    jb      .splits_ok
    mov     eax, 8
    cmp     ebp, 4096
    jb      .splits_ok
    mov     eax, 16
    cmp     dword [rsp + 80], 1
    jne     .splits_ok
    mov     eax, 64
.splits_ok:
    mov     [rsp + 84], eax             ; n_splits

    ; 2. BF16 token_embd CPU lookup -> RB_X_IO_B (uploaded to ARENA_X in layer 0)
    mov     rdi, [rbx + MC5S_EMB_HOST_PTR]
    mov     rsi, r12
    mov     edx, [rsp + 80]
    lea     rcx, [r10 + MC5_RB_X_IO_B]
    mov     r8d, MC5_DIM
    call    eng_cpu_bf16_embed_lookup

    call    sys_clock_ns
    sub     rax, [eng_prof_t0]
    add     [eng_prof_other_ns], rax

    ; 3. Run all 28 layers (l = 0 dense, l = 1..27 MoE)
    xor     r12d, r12d                  ; l = 0..27
.layer_loop:
    mov     edi, r12d                   ; layer
    mov     esi, [rsp + 80]             ; B
    mov     edx, [rsp + 84]             ; n_splits
    call    mc5_run_layer
    test    rax, rax
    js      .fail
    inc     r12d
    cmp     r12d, MC5_N_LAYERS
    jb      .layer_loop

    call    sys_clock_ns
    mov     [eng_prof_t0], rax

    ; 4. Final Output CB: flush last layer's pending promos -> output_norm -> lm_head + argmax
    mov     r14, [rbx + MC5S_CMD_PREFILL]
    mov     rdi, r14
    call    eng_vk_cmd_begin
    test    rax, rax
    js      .fail

    mov     rdi, r14
    call    eng_strata_flush_promos
    test    eax, eax
    jz      .no_final_promo_bar
    mov     rdi, r14
    mov     esi, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     edx, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     ecx, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT
    mov     r8d, VK_ACCESS_SHADER_RW_BITS | VK_ACCESS_TRANSFER_WRITE_BIT
    call    vkrt_barrier
.no_final_promo_bar:

    ; Final RMSNorm: ARENA_X -> ARENA_XN (w_output_norm)
    mov     rdi, r14
    mov     esi, MC5_ARENA_X
    mov     edx, MC5_ARENA_XN
    mov     ecx, [rbx + MC5S_W_OUTPUT_NORM_W]
    mov     r8d, [rsp + 80]
    call    mc5_dispatch_rmsnorm

    ; Optional full logits dump via q4_gemm -> staging_buf (if out_logits != NULL)
    cmp     qword [rsp + 72], 0
    je      .skip_full_logits

    mov     rdi, r14
    mov     esi, [rbx + MC5S_W_OUTPUT_W]
    mov     edx, MC5_ARENA_XN
    mov     ecx, MC5_ARENA_LOGITS
    mov     r8d, MC5_VOCAB_SIZE         ; N = 130560
    mov     r9d, MC5_DIM                ; K = 2048
    sub     rsp, 16
    mov     eax, [rsp + 80 + 16]
    mov     [rsp + 0], eax
    call    eng_vk_dispatch_q4_gemm
    add     rsp, 16

    mov     rdi, r14
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     ecx, VK_ACCESS_SHADER_WRITE_BIT
    mov     r8d, VK_ACCESS_TRANSFER_READ_BIT
    call    vkrt_barrier

    mov     eax, [rsp + 80]
    imul    r9, rax, MC5_VOCAB_SIZE * 4
    mov     rdi, r14
    mov     rsi, [rbx + MC5S_ARENA_BUF]
    mov     edx, MC5_ARENA_LOGITS * 4
    mov     rcx, [rbx + MC5S_STAGING_BUF]
    xor     r8d, r8d
    call    eng_vk_cmd_copy

.skip_full_logits:
    ; Fused LM-Head + WG Argmax over MC5_VOCAB_SIZE (130560) -> ARENA_ARGMAX_PAIRS
    mov     eax, [rbx + MC5S_W_OUTPUT_W]
    mov     [rsp + 0], eax                  ; w_off
    mov     dword [rsp + 4], MC5_ARENA_XN   ; x_off
    mov     dword [rsp + 8], MC5_ARENA_ARGMAX_PAIRS ; y_off (pairs)
    mov     dword [rsp + 12], MC5_VOCAB_SIZE ; N = 130560
    mov     dword [rsp + 16], MC5_DIM       ; K = 2048
    mov     edx, [rsp + 80]
    mov     [rsp + 20], edx                 ; batch = B
    mov     dword [rsp + 24], MC5_DIM       ; x_stride = 2048

    cmp     edx, 1
    jbe     .lm_b1
    cmp     edx, 4
    jbe     .lm_b4
    ; B = 5..8 -> P_LMHEAD_B8 (16 rows/WG -> 8160 WGs)
    mov     esi, P_LMHEAD_B8
    mov     r8d, (MC5_VOCAB_SIZE + 15) / 16
    jmp     .lm_go
.lm_b4:
    ; B = 2..4 -> P_LMHEAD_B4 (32 rows/WG -> 4080 WGs)
    mov     esi, P_LMHEAD_B4
    mov     r8d, (MC5_VOCAB_SIZE + 31) / 32
    jmp     .lm_go
.lm_b1:
    ; B = 1 -> P_LMHEAD_B1 (16 rows/WG -> 8160 WGs)
    mov     esi, P_LMHEAD_B1
    mov     r8d, (MC5_VOCAB_SIZE + 15) / 16
.lm_go:
    mov     [rsp + 88], r8d                 ; save n_pairs
    lea     eax, [r8d * 2]
    mov     [rsp + 28], eax                 ; y_stride = n_pairs * 2

    mov     rdi, r14
    mov     rdx, rsp
    mov     ecx, 32
    mov     r9d, 1
    call    eng_vk_dispatch

    ; Final Batched Pair Argmax -> readback_buf[0..B-1]
    mov     dword [rsp + 0], MC5_ARENA_ARGMAX_PAIRS
    mov     eax, [rsp + 88]
    mov     [rsp + 4], eax                  ; n_pairs
    mov     eax, [rsp + 80]
    mov     [rsp + 8], eax                  ; batch = B

    mov     rdi, r14
    mov     esi, P_ARGMAX_PAIRS
    mov     rdx, rsp
    mov     ecx, 12
    mov     r8d, eax                        ; gx = B
    mov     r9d, 1
    call    eng_vk_dispatch

    mov     rdi, r14
    call    vkEndCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .fail

    mov     rdi, rbx
    mov     rsi, r14
    call    vkrt_submit_wait
    test    rax, rax
    js      .fail

    call    sys_clock_ns
    sub     rax, [eng_prof_t0]
    add     [eng_prof_lm_head_ns], rax

    ; Copy argmax tokens -> ptr_out_tokens (if non-NULL)
    mov     rdi, [rsp + 64]
    test    rdi, rdi
    jz      .skip_out_toks
    mov     rsi, [rbx + MC5S_READBACK_PTR]
    mov     ecx, [rsp + 80]
    rep     movsd
.skip_out_toks:

    ; Copy full logits staging_ptr -> ptr_out_logits (if non-NULL)
    mov     rdi, [rsp + 72]
    test    rdi, rdi
    jz      .ok
    mov     rsi, [rbx + MC5S_STAGING_PTR]
    mov     eax, [rsp + 80]
    imul    rcx, rax, MC5_VOCAB_SIZE        ; dwords
    rep     movsd

.ok:
    xor     eax, eax
    jmp     .done
.err_args:
    mov     rax, -2
    jmp     .done
.fail:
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

; ============================================================================
; Embedded SPIR-V Shaders (8 shared vk_*.spv + 6 MiniCPM5 mc5_*.spv)
; ============================================================================
section .rodata
align 8
mc5_spv_table:
    dq spv_rmsnorm       - mc5_spv_table, spv_rmsnorm_end       - spv_rmsnorm       ; 0: P_RMSNORM
    dq spv_q4_gemm_b1    - mc5_spv_table, spv_q4_gemm_b1_end    - spv_q4_gemm_b1    ; 1: P_Q4_GEMM_B1
    dq spv_q4_gemm_b4    - mc5_spv_table, spv_q4_gemm_b4_end    - spv_q4_gemm_b4    ; 2: P_Q4_GEMM_B4
    dq spv_q4_gemm_b8    - mc5_spv_table, spv_q4_gemm_b8_end    - spv_q4_gemm_b8    ; 3: P_Q4_GEMM_B8
    dq spv_lmhead_b1     - mc5_spv_table, spv_lmhead_b1_end     - spv_lmhead_b1     ; 4: P_LMHEAD_B1
    dq spv_lmhead_b4     - mc5_spv_table, spv_lmhead_b4_end     - spv_lmhead_b4     ; 5: P_LMHEAD_B4
    dq spv_lmhead_b8     - mc5_spv_table, spv_lmhead_b8_end     - spv_lmhead_b8     ; 6: P_LMHEAD_B8
    dq spv_argmax_pairs  - mc5_spv_table, spv_argmax_pairs_end  - spv_argmax_pairs  ; 7: P_ARGMAX_PAIRS
    dq spv_rope_kv       - mc5_spv_table, spv_rope_kv_end       - spv_rope_kv       ; 8: P_ROPE_KV
    dq spv_gqa_attn      - mc5_spv_table, spv_gqa_attn_end      - spv_gqa_attn      ; 9: P_GQA_ATTN
    dq spv_swiglu        - mc5_spv_table, spv_swiglu_end        - spv_swiglu        ; 10: P_SWIGLU
    dq spv_moe_router    - mc5_spv_table, spv_moe_router_end    - spv_moe_router    ; 11: P_MOE_ROUTER
    dq spv_moe_q2_0      - mc5_spv_table, spv_moe_q2_0_end      - spv_moe_q2_0      ; 12: P_MOE_Q2_0
    dq spv_vec_add       - mc5_spv_table, spv_vec_add_end       - spv_vec_add       ; 13: P_VEC_ADD

align 4
spv_rmsnorm:        incbin "build/engine/vk/shaders/vk_rmsnorm.spv"
spv_rmsnorm_end:
align 4
spv_q4_gemm_b1:     incbin "build/engine/vk/shaders/vk_q4_gemm_b1.spv"
spv_q4_gemm_b1_end:
align 4
spv_q4_gemm_b4:     incbin "build/engine/vk/shaders/vk_q4_gemm_b4.spv"
spv_q4_gemm_b4_end:
align 4
spv_q4_gemm_b8:     incbin "build/engine/vk/shaders/vk_q4_gemm_b8.spv"
spv_q4_gemm_b8_end:
align 4
spv_lmhead_b1:      incbin "build/engine/vk/shaders/vk_lmhead_argmax_b1.spv"
spv_lmhead_b1_end:
align 4
spv_lmhead_b4:      incbin "build/engine/vk/shaders/vk_lmhead_argmax_b4.spv"
spv_lmhead_b4_end:
align 4
spv_lmhead_b8:      incbin "build/engine/vk/shaders/vk_lmhead_argmax_b8.spv"
spv_lmhead_b8_end:
align 4
spv_argmax_pairs:   incbin "build/engine/vk/shaders/vk_argmax_pairs.spv"
spv_argmax_pairs_end:
align 4
spv_rope_kv:        incbin "build/graphs/minicpm5/shaders/mc5_rope_kv.spv"
spv_rope_kv_end:
align 4
spv_gqa_attn:       incbin "build/graphs/minicpm5/shaders/mc5_gqa_attn.spv"
spv_gqa_attn_end:
align 4
spv_swiglu:         incbin "build/engine/vk/shaders/vk_swiglu_packed.spv"
spv_swiglu_end:
align 4
spv_moe_router:     incbin "build/graphs/minicpm5/shaders/mc5_moe_router.spv"
spv_moe_router_end:
align 4
spv_moe_q2_0:       incbin "build/graphs/minicpm5/shaders/mc5_moe_q2_0.spv"
spv_moe_q2_0_end:
align 4
spv_vec_add:        incbin "build/engine/vk/shaders/vk_vec_add.spv"
spv_vec_add_end:

; ============================================================================
; Uninitialized Engine State & Strata CLOCK-2bit Cache
; ============================================================================
section .bss
alignb 64
g_mc5:                  resb MC5S_STRUCT_SIZE
alignb 64
g_miss_jobs:            resb MC5_MAX_BATCH * MC5_N_EXPERTS_USED * MC5_MJOB_SIZE

section .note.GNU-stack noalloc noexec nowrite progbits
