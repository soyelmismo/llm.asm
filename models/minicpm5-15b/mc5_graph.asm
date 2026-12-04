; ============================================================================
; mc5_graph.asm — Pure x86-64 NASM Vulkan 1.3 + Strata Engine for
;                 MiniCPM5-15B-A2.5B (MiniCPM5MoEForCausalLM: 28 layers =
;                 1 dense + 27 MoE, 32Q/2KV GQA hd=128, NeoX RoPE theta=5e6,
;                 Q4_0/Q2_0 KV Cache, FlashDecoding Split-K + 1-pass Prefill,
;                 Strata CLOCK-2bit hot-expert VRAM cache + CPU/GPU MoE
;                 overlap + Expert-Grouped MoE + fused miss merge + KV paging)
; Zero C, zero C++, zero libc, strict AVX1 (no AVX2/FMA/F16C/BMI1/BMI2).
; ============================================================================

bits 64
default rel

%include "mc5_constants.inc"
%include "vk_dispatch.inc"
%include "strata_cache.inc"
%include "cpu_common.inc"

; --- External shared Vulkan runtime (engine/vk/vk_runtime.asm) ---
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
extern vkrt_create_pipelines
extern vkrt_destroy_compute_resources
extern vkrt_create_cached_mapped_buffer
extern vkrt_setup_compute_pipelines
extern eng_spv_vk_rmsnorm, eng_spv_vk_rmsnorm_size
extern eng_spv_vk_q4_gemm_b1, eng_spv_vk_q4_gemm_b1_size
extern eng_spv_vk_q4_gemm_b4, eng_spv_vk_q4_gemm_b4_size
extern eng_spv_vk_q4_gemm_b8, eng_spv_vk_q4_gemm_b8_size
extern eng_spv_vk_q4_gemm_b32, eng_spv_vk_q4_gemm_b32_size
extern eng_spv_vk_lmhead_argmax_b1, eng_spv_vk_lmhead_argmax_b1_size
extern eng_spv_vk_lmhead_argmax_b4, eng_spv_vk_lmhead_argmax_b4_size
extern eng_spv_vk_lmhead_argmax_b8, eng_spv_vk_lmhead_argmax_b8_size
extern eng_spv_vk_argmax_pairs, eng_spv_vk_argmax_pairs_size
extern eng_spv_vk_swiglu_packed, eng_spv_vk_swiglu_packed_size
extern eng_spv_vk_vec_add, eng_spv_vk_vec_add_size

; --- External libvulkan.so.1 symbols (via PLT) ---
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

; --- Shared engine/cpu & engine/vk symbols ---
extern eng_cpu_pool_init
extern eng_cpu_pool_free
extern eng_tp_dispatch_wait
extern eng_tp_get_n_threads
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
extern eng_vk_dispatch_lmhead_argmax

extern eng_strata_init
extern eng_strata_reset
extern eng_strata_classify_batch
extern eng_strata_stage_promos_batch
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
global mc5_vk_step_batch
global mc5_vk_prefill_chunk
global mc5_vk_kv_page_bytes
global mc5_vk_export_kv
global mc5_vk_import_kv
global mc5_vk_copy_kv_slot

; --- Local pipeline indices (14 primary + ENG_PIPE_Q4_GEMM_B32 at slot 21) ---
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

; --- Readback word/float offsets derived from mc5_constants.inc (1024-word strides) ---
%define MC5_RB_POS_IDS_W        ((MC5_RB_META_IDS_B >> 2) + MC5_ARENA_POS_IDS) ; 124928
%define MC5_RB_SEQ_IDS_W        ((MC5_RB_META_IDS_B >> 2) + MC5_ARENA_SEQ_IDS) ; 125952
%define MC5_RB_CPU_MISS_Y_F     (MC5_RB_CPU_MISS_Y_B >> 2)                     ; 4456448

; --- Vulkan host barrier flags (for KV export/import) ---
%define MC5_VK_STAGE_HOST_BIT       0x00004000
%define MC5_VK_ACCESS_HOST_READ_BIT 0x00002000
%define MC5_VK_ACCESS_HOST_WRITE_BIT 0x00004000

; --- Strata VRAM budget & promotion tuning ---
%define MC5_VRAM_BUDGET_BYTES   3292528640  ; 3140 MiB device buffers -> <= 3420 MiB peak VRAM
%define MC5_MIN_STRATA_SLOTS    32
%define MC5_CAP_STRATA_SLOTS    MC5_MAX_STRATA_SLOTS
%define MC5_DEFAULT_MAX_SEQ     32768
%define MC5_MAX_PENDING_PROMOS  8
%define MC5_K_PROMO_FILL        8           ; max DMA promotions per layer while filling cache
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
    mov     r15, rcx                    ; batch_size (n_slots)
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

    ; Sanitize max_seq_per_stream & n_slots
    test    r14, r14
    jnz     .seq_ok
    mov     r14, MC5_DEFAULT_MAX_SEQ
.seq_ok:
    test    r15, r15
    jnz     .bs_ok
    mov     r15, 1
.bs_ok:
    cmp     r15, MC5_MAX_SLOTS
    jbe     .bs_cap
    mov     r15, MC5_MAX_SLOTS
.bs_cap:

    ; Zero g_mc5 state & pending miss merge flag
    lea     rbx, [g_mc5]
    ZERO_MEM rbx, MC5S_STRUCT_SIZE
    mov     dword [g_pending_miss_merge], 0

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
    ;   kv_layer_stride_w = n_slots * kv_seq_stride_w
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

    ; Arena total bytes (23,905,792 B = 22.80 MiB, phase-aliased for B <= 128)
    mov     qword [rbx + MC5S_ARENA_TOTAL_BYTES], MC5_ARENA_TOTAL_BYTES

    ; Dynamic Strata hot expert cache slot count + 16 prefill scratch slots:
    ;   total_slots  = clamp(floor((3140 MiB - (weights + kv + arena)) / 1769472),
    ;                        32 + 16, 1480)
    ;   strata_slots = total_slots - 16 (slots 0..strata_slots-1)
    ;   scratch bank 0 = [strata_slots..strata_slots+7], bank 1 = [strata_slots+8..strata_slots+15]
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
    cmp     rax, MC5_MIN_STRATA_SLOTS + MC5_PREFILL_SCRATCH_SLOTS
    jae     .strata_ok
.strata_min:
    mov     rax, MC5_MIN_STRATA_SLOTS + MC5_PREFILL_SCRATCH_SLOTS
.strata_ok:
    mov     rcx, rax
    sub     rcx, MC5_PREFILL_SCRATCH_SLOTS
    mov     [rbx + MC5S_STRATA_SLOTS], rcx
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

    ; 3c. Binding 2: readback_buf (8.00 MiB HOST_VISIBLE | HOST_COHERENT | HOST_CACHED)
    mov     rdi, rbx
    mov     rsi, MC5_RB_TOTAL_BYTES
    mov     edx, VK_BUF_USAGE_ARENA
    lea     rcx, [rbx + MC5S_READBACK_BUF]
    call    vkrt_create_cached_mapped_buffer
    test    rax, rax
    js      .fail

    ; 3d. Binding 3: kv_buf (DEVICE_LOCAL, STORAGE | TRANSFER_SRC | TRANSFER_DST)
    mov     rdi, rbx
    mov     rsi, [rbx + MC5S_KV_TOTAL_BYTES]
    mov     edx, VK_BUF_USAGE_ARENA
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

    ; 3f. Persistent 32 MiB staging_buf (HOST_VISIBLE | HOST_COHERENT WC, SRC|DST — bank 0)
    mov     rdi, rbx
    mov     rsi, MC5_STAGING_BYTES
    mov     edx, VK_BUF_USAGE_XFER
    lea     rcx, [rbx + MC5S_STAGING_BUF]
    lea     r8,  [rbx + MC5S_STAGING_MEM]
    lea     r9,  [rbx + MC5S_STAGING_PTR]
    call    vkrt_create_mapped_buffer
    test    rax, rax
    js      .fail

    ; 3g. Persistent 32 MiB staging_buf2 (HOST_VISIBLE | HOST_COHERENT WC, SRC|DST — bank 1)
    mov     rdi, rbx
    mov     rsi, MC5_STAGING_BYTES
    mov     edx, VK_BUF_USAGE_XFER
    lea     rcx, [rbx + MC5S_STAGING_BUF2]
    lea     r8,  [rbx + MC5S_STAGING_MEM2]
    lea     r9,  [rbx + MC5S_STAGING_PTR2]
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

    ; 5-7. Descriptor set (5 bindings), pipeline layout (64B PC) & 14 primary pipelines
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

    mov     rdx, rsp
    sub     rsp, 16
    mov     dword [rsp + 0], P_COUNT
    lea     rax, [rbx + MC5S_PIPELINES]
    mov     [rsp + 8], rax
    mov     rdi, rbx
    lea     rsi, [rbx + MC5S_DSL]
    mov     ecx, MC5_NUM_BINDINGS
    mov     r8d, MC5_PUSH_CONST_SIZE
    lea     r9,  [mc5_spv_table]
    call    vkrt_setup_compute_pipelines
    add     rsp, 16
    test    rax, rax
    js      .fail

    ; 7a. Register extended ENG_PIPE_Q4_GEMM_B32 (slot 21 of MC5S_PIPELINES[24])
    mov     rdi, rbx
    mov     rsi, [rbx + MC5S_PLAYOUT]
    lea     rdx, [mc5_spv_b32_entry]
    mov     ecx, 1
    lea     r8,  [rbx + MC5S_PIPELINES + ENG_PIPE_Q4_GEMM_B32 * 8]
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

    mov     rdi, rbx
    lea     rsi, [rbx + MC5S_PIPELINES]
    mov     edx, MC5_MAX_PIPELINES      ; destroys slots 0..13 + slot 21 (skips NULLs)
    lea     rcx, [rbx + MC5S_DSL]
    call    vkrt_destroy_compute_resources

    ; Destroy 7 buffers in reverse creation order
    mov     rdi, rbx
    lea     rsi, [rbx + MC5S_STAGING_BUF2]
    lea     rdx, [rbx + MC5S_STAGING_MEM2]
    lea     rcx, [rbx + MC5S_STAGING_PTR2]
    call    vkrt_destroy_buffer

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
; uint64 mc5_vk_kv_page_bytes(uint32 n_toks [edi])
; Returns exact KV byte footprint across all 28 layers:
;   n_toks * MC5S_KV_TOK_STRIDE_W * 4 * 28
; ============================================================================
mc5_vk_kv_page_bytes:
    mov     eax, edi                    ; zero-extend uint32 n_toks -> uint64
    lea     rcx, [g_mc5]
    imul    rax, [rcx + MC5S_KV_TOK_STRIDE_W]
    imul    rax, MC5_N_LAYERS * 4       ; * 112
    ret

; ============================================================================
; int64 mc5_vk_export_kv(uint32 seq_id [edi], uint32 pos_start [esi],
;                        uint32 n_toks [edx], void *dst_ram [rcx])
; int64 mc5_vk_import_kv(uint32 seq_id [edi], uint32 pos_start [esi],
;                        uint32 n_toks [edx], const void *src_ram [rcx])
; Copies 28 contiguous per-layer KV slices between MC5S_KV_BUF and host RAM:
;   - export (is_import=0): via 8 MiB HOST_CACHED MC5S_READBACK_BUF (fast CPU reads)
;   - import (is_import=1): via 32 MiB WC MC5S_STAGING_BUF (fast CPU writes)
; ============================================================================
mc5_vk_export_kv:
    xor     r8d, r8d                    ; is_import = 0
    jmp     _mc5_vk_xfer_kv

mc5_vk_import_kv:
    mov     r8d, 1                      ; is_import = 1

_mc5_vk_xfer_kv:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Frame (72B; 8B ret + 6 pushes + 72B = 128B -> 16B aligned):
    ;   [rsp +  0] : uint64 tok_b
    ;   [rsp +  8] : uint64 layer_stride_b
    ;   [rsp + 16] : uint64 seq_off_b
    ;   [rsp + 24] : uint64 max_blk_toks
    ;   [rsp + 32] : uint64 layer_chunk_b
    ;   [rsp + 40] : uint64 block_total_b
    ;   [rsp + 48] : uint64 pos_off_b
    ;   [rsp + 56] : uint32 is_import
    ;   [rsp + 60] : uint32 blk_toks
    ;   [rsp + 64] : uint64 pad
    sub     rsp, 72

    lea     rbx, [g_mc5]
    test    edx, edx
    jz      .ok
    test    rcx, rcx
    jz      .err_args

    mov     eax, edi                    ; seq_id
    cmp     rax, [rbx + MC5S_N_SLOTS]
    jae     .err_args
    mov     r9d, esi                    ; pos_start
    mov     r10d, edx                   ; n_toks
    add     r9, r10
    cmp     r9, [rbx + MC5S_CAP_PER_SLOT]
    ja      .err_args

    mov     [rsp + 56], r8d             ; is_import
    mov     r12, [rbx + MC5S_CMD_DEC_B8] ; aux cmd buffer
    test    r12, r12
    jz      .fail

    mov     r13, rcx                    ; cur_ram
    mov     r14d, esi                   ; cur_pos (zero-extended)
    mov     r15d, edx                   ; rem_toks (zero-extended)

    ; Precompute strides & max_blk_toks = floor(buf_bytes / (tok_b * 28))
    ; (export uses MC5S_READBACK_BUF = 8 MiB HOST_CACHED; import uses MC5S_STAGING_BUF = 32 MiB WC)
    mov     rcx, [rbx + MC5S_KV_TOK_STRIDE_W]
    shl     rcx, 2
    mov     [rsp + 0], rcx              ; tok_b

    mov     rax, [rbx + MC5S_KV_LAYER_STRIDE_W]
    shl     rax, 2
    mov     [rsp + 8], rax              ; layer_stride_b

    mov     rax, [rbx + MC5S_KV_SEQ_STRIDE_W]
    shl     rax, 2
    mov     ebp, edi                    ; seq_id (zero-extended)
    imul    rax, rbp
    mov     [rsp + 16], rax             ; seq_off_b

    imul    rcx, MC5_N_LAYERS           ; bytes per token across all 28 layers
    mov     rax, MC5_RB_TOTAL_BYTES
    mov     rdx, MC5_STAGING_BYTES
    cmp     dword [rsp + 56], 0
    cmovne  rax, rdx
    xor     edx, edx
    div     rcx                         ; rax = max_blk_toks
    test    rax, rax
    jz      .fail
    mov     [rsp + 24], rax             ; max_blk_toks

.blk_lp:
    test    r15, r15
    jz      .ok

    mov     rax, [rsp + 24]             ; max_blk_toks
    cmp     r15, rax
    cmovb   rax, r15                    ; blk_toks = min(rem_toks, max_blk_toks)
    mov     [rsp + 60], eax

    imul    rax, [rsp + 0]              ; layer_chunk_b = blk_toks * tok_b
    mov     [rsp + 32], rax
    imul    rax, MC5_N_LAYERS           ; block_total_b = layer_chunk_b * 28
    mov     [rsp + 40], rax

    mov     rax, r14                    ; cur_pos
    imul    rax, [rsp + 0]              ; pos_off_b = cur_pos * tok_b
    mov     [rsp + 48], rax

    cmp     dword [rsp + 56], 0
    je      .do_export

    ; --- IMPORT: cur_ram -> STAGING_PTR, then 28 VkBufferCopy STAGING -> KV ---
    mov     rdi, [rbx + MC5S_STAGING_PTR]
    mov     rsi, r13
    mov     rcx, [rsp + 40]             ; block_total_b
    mov     rdx, rcx
    shr     rcx, 3
    rep     movsq
    mov     ecx, edx
    and     ecx, 7
    rep     movsb

    mov     rdi, r12
    call    eng_vk_cmd_begin
    test    rax, rax
    js      .fail

    mov     rdi, r12
    mov     esi, MC5_VK_STAGE_HOST_BIT
    mov     edx, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     ecx, MC5_VK_ACCESS_HOST_WRITE_BIT
    mov     r8d, VK_ACCESS_TRANSFER_READ_BIT
    call    vkrt_barrier

    xor     ebp, ebp                    ; l = 0..27
.imp_layer_lp:
    cmp     ebp, MC5_N_LAYERS
    jae     .imp_layers_done

    mov     rdx, rbp
    imul    rdx, [rsp + 32]             ; src_off = l * layer_chunk_b
    mov     r8, rbp
    imul    r8, [rsp + 8]               ; l * layer_stride_b
    add     r8, [rsp + 16]              ; + seq_off_b
    add     r8, [rsp + 48]              ; + pos_off_b

    mov     rdi, r12
    mov     rsi, [rbx + MC5S_STAGING_BUF]
    mov     rcx, [rbx + MC5S_KV_BUF]
    mov     r9,  [rsp + 32]             ; layer_chunk_b
    call    eng_vk_cmd_copy

    inc     ebp
    jmp     .imp_layer_lp
.imp_layers_done:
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
    jmp     .blk_next

.do_export:
    ; --- EXPORT: 28 VkBufferCopy KV -> STAGING, submit_wait, then STAGING_PTR -> cur_ram ---
    mov     rdi, r12
    call    eng_vk_cmd_begin
    test    rax, rax
    js      .fail

    mov     rdi, r12
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     ecx, VK_ACCESS_SHADER_WRITE_BIT
    mov     r8d, VK_ACCESS_TRANSFER_READ_BIT
    call    vkrt_barrier

    xor     ebp, ebp                    ; l = 0..27
.exp_layer_lp:
    cmp     ebp, MC5_N_LAYERS
    jae     .exp_layers_done

    mov     rdx, rbp
    imul    rdx, [rsp + 8]              ; l * layer_stride_b
    add     rdx, [rsp + 16]             ; + seq_off_b
    add     rdx, [rsp + 48]             ; + pos_off_b
    mov     r8, rbp
    imul    r8, [rsp + 32]              ; dst_off = l * layer_chunk_b

    mov     rdi, r12
    mov     rsi, [rbx + MC5S_KV_BUF]
    mov     rcx, [rbx + MC5S_READBACK_BUF]
    mov     r9,  [rsp + 32]             ; layer_chunk_b
    call    eng_vk_cmd_copy

    inc     ebp
    jmp     .exp_layer_lp
.exp_layers_done:
    mov     rdi, r12
    mov     esi, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     edx, MC5_VK_STAGE_HOST_BIT
    mov     ecx, VK_ACCESS_TRANSFER_WRITE_BIT
    mov     r8d, MC5_VK_ACCESS_HOST_READ_BIT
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

    mov     rdi, r13                    ; cur_ram
    mov     rsi, [rbx + MC5S_READBACK_PTR]
    mov     rcx, [rsp + 40]             ; block_total_b
    mov     rdx, rcx
    shr     rcx, 3
    rep     movsq
    mov     ecx, edx
    and     ecx, 7
    rep     movsb

.blk_next:
    mov     eax, [rsp + 60]             ; blk_toks
    add     r14, rax                    ; cur_pos += blk_toks
    sub     r15, rax                    ; rem_toks -= blk_toks
    add     r13, [rsp + 40]             ; cur_ram += block_total_b
    jmp     .blk_lp

.ok:
    xor     eax, eax
    jmp     .done
.err_args:
    mov     rax, -2
    jmp     .done
.fail:
    mov     rax, -1
.done:
    add     rsp, 72
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; int64 mc5_vk_copy_kv_slot(uint32 dst_seq [edi], uint32 src_seq [esi],
;                           uint32 n_toks [edx])
; Copies n_toks across all 28 layers directly inside MC5S_KV_BUF in 1 submit.
; ============================================================================
mc5_vk_copy_kv_slot:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                     ; 8B ret + 6 pushes + 24B = 80B -> 16B aligned
                                        ; [rsp + 0]: layer_stride_b
                                        ; [rsp + 8]: copy_bytes

    lea     rbx, [g_mc5]
    mov     eax, edi                    ; dst_seq
    cmp     rax, [rbx + MC5S_N_SLOTS]
    jae     .err_args
    mov     ecx, esi                    ; src_seq
    cmp     rcx, [rbx + MC5S_N_SLOTS]
    jae     .err_args
    mov     r8d, edx                    ; n_toks
    cmp     r8, [rbx + MC5S_CAP_PER_SLOT]
    ja      .err_args

    test    edx, edx
    jz      .ok
    cmp     edi, esi
    je      .ok

    mov     r12, [rbx + MC5S_CMD_DEC_B8] ; aux cmd buffer
    test    r12, r12
    jz      .fail

    mov     r13, [rbx + MC5S_KV_SEQ_STRIDE_W]
    shl     r13, 2                      ; seq_stride_b
    mov     r14, r13
    imul    r14, rcx                    ; r14 = src_seq_b
    mov     r15, r13
    imul    r15, rax                    ; r15 = dst_seq_b

    mov     rax, [rbx + MC5S_KV_LAYER_STRIDE_W]
    shl     rax, 2
    mov     [rsp + 0], rax              ; layer_stride_b

    mov     rax, [rbx + MC5S_KV_TOK_STRIDE_W]
    shl     rax, 2
    imul    rax, r8                     ; copy_bytes = n_toks * tok_b
    mov     [rsp + 8], rax

    mov     rdi, r12
    call    eng_vk_cmd_begin
    test    rax, rax
    js      .fail

    mov     rdi, r12
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     ecx, VK_ACCESS_SHADER_WRITE_BIT
    mov     r8d, VK_ACCESS_TRANSFER_READ_BIT
    call    vkrt_barrier

    xor     ebp, ebp                    ; l = 0..27
.copy_lp:
    cmp     ebp, MC5_N_LAYERS
    jae     .copy_done

    mov     rax, rbp
    imul    rax, [rsp + 0]              ; l * layer_stride_b
    lea     rdx, [rax + r14]            ; src_off
    lea     r8,  [rax + r15]            ; dst_off

    mov     rdi, r12
    mov     rsi, [rbx + MC5S_KV_BUF]
    mov     rcx, rsi
    mov     r9,  [rsp + 8]              ; copy_bytes
    call    eng_vk_cmd_copy

    inc     ebp
    jmp     .copy_lp
.copy_done:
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
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Internal: uint32 mc5_group_hits_cpu(uint32 n_hits [edi], uint32 B [esi])
; Groups raw hits in g_hit_tmp[0..n_hits-1] by vram_slot in O(n_hits + n_active):
;   - Writes sorted_hits[0..n_hits-1]    -> readback_ptr + MC5_RB_HIT_LIST_B
;   - Writes group_desc[0..n_groups-1]   -> readback_ptr + MC5_RB_GROUP_DESC_B
;     (each entry {vram_slot, start_idx, count(1..16), 0})
;   - Writes tok_hits[0..B-1][17]        -> readback_ptr + MC5_RB_TOK_HITS_B
;     (entry b: [cnt, hit_idx_0, ..., hit_idx_{cnt-1}])
; Returns n_groups in eax. Leaves g_grp_count[] zeroed.
; ============================================================================
mc5_group_hits_cpu:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8                      ; 6 pushes + 8B -> 16B aligned

    lea     rax, [g_mc5]
    mov     r10, [rax + MC5S_READBACK_PTR]
    lea     r12, [g_hit_tmp]            ; raw hit_list (16B/entry)
    lea     r13, [r10 + MC5_RB_TOK_HITS_B]
    lea     r14, [g_grp_count]          ; u32[MC5_MAX_STRATA_SLOTS], zeroed
    lea     r15, [g_grp_active]         ; u32[MC5_MAX_PREFILL_BATCH * MC5_N_EXPERTS_USED]

    ; Step A: zero tok_hits[b][0] (cnt) for b = 0..B-1
    xor     ecx, ecx
    mov     rax, r13
.zero_tok:
    mov     dword [rax], 0
    add     rax, 68                     ; 17 * 4 bytes
    inc     ecx
    cmp     ecx, esi
    jb      .zero_tok

    ; Step B (Pass 1): build tok_hits[b] and count hits per vram_slot
    xor     ebx, ebx                    ; n_active = 0
    xor     ecx, ecx                    ; i = 0
.pass1:
    cmp     ecx, edi
    jae     .pass1_done
    mov     rax, rcx
    shl     rax, 4                      ; i * 16
    mov     edx, [r12 + rax + 0]        ; b_idx
    mov     r8d, [r12 + rax + 4]        ; hit_idx
    mov     r9d, [r12 + rax + 8]        ; vram_slot

    ; Append hit_idx to tok_hits[b_idx]
    imul    rdx, rdx, 68
    add     rdx, r13
    mov     r11d, [rdx]                 ; cnt
    cmp     r11d, MC5_N_EXPERTS_USED
    jae     .tok_full
    mov     [rdx + 4 + r11 * 4], r8d
    inc     r11d
    mov     [rdx], r11d
.tok_full:
    ; Increment g_grp_count[vram_slot]
    mov     edx, [r14 + r9 * 4]
    test    edx, edx
    jnz     .slot_seen
    mov     [r15 + rbx * 4], r9d        ; record active slot
    inc     ebx
.slot_seen:
    inc     edx
    mov     [r14 + r9 * 4], edx

    inc     ecx
    jmp     .pass1
.pass1_done:

    ; Step C (Pass 2): emit group_desc[] (split counts > 16) & init g_grp_write[]
    lea     rbp, [r10 + MC5_RB_GROUP_DESC_B]
    lea     r11, [g_grp_write]
    xor     eax, eax                    ; n_groups = 0
    xor     r8d, r8d                    ; cur_start = 0
    xor     ecx, ecx                    ; u = 0
.pass2:
    cmp     ecx, ebx
    jae     .pass2_done
    mov     r9d, [r15 + rcx * 4]        ; vram_slot
    mov     edx, [r14 + r9 * 4]         ; cnt (> 0)
    mov     dword [r14 + r9 * 4], 0     ; self-clean g_grp_count[slot]
    mov     [r11 + r9 * 4], r8d         ; g_grp_write[slot] = cur_start

.split_lp:
    mov     r10d, 16
    cmp     edx, r10d
    cmovb   r10d, edx                   ; take = min(rem, 16)
    mov     [rbp + 0], r9d              ; vram_slot
    mov     [rbp + 4], r8d              ; start_idx
    mov     [rbp + 8], r10d             ; count (1..16)
    mov     dword [rbp + 12], 0
    add     rbp, 16
    inc     eax                         ; n_groups++
    add     r8d, r10d                   ; cur_start += take
    sub     edx, r10d                   ; rem -= take
    jnz     .split_lp

    inc     ecx
    jmp     .pass2
.pass2_done:

    ; Step D (Pass 3): scatter g_hit_tmp[0..n_hits-1] -> RB_HIT_LIST_B (sorted_hits)
    mov     ebx, eax                    ; save n_groups
    lea     rax, [g_mc5]
    mov     rbp, [rax + MC5S_READBACK_PTR]
    add     rbp, MC5_RB_HIT_LIST_B
    xor     ecx, ecx                    ; i = 0
.pass3:
    cmp     ecx, edi
    jae     .pass3_done
    mov     rax, rcx
    shl     rax, 4                      ; i * 16
    mov     r9d, [r12 + rax + 8]        ; vram_slot
    mov     edx, [r11 + r9 * 4]         ; dst_idx
    inc     dword [r11 + r9 * 4]
    shl     rdx, 4
    mov     r8,  [r12 + rax + 0]
    mov     r10, [r12 + rax + 8]
    mov     [rbp + rdx + 0], r8
    mov     [rbp + rdx + 8], r10
    inc     ecx
    jmp     .pass3
.pass3_done:

    mov     eax, ebx                    ; return n_groups
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Internal: uint32 mc5_group_misses_cpu(uint32 n_misses [edi],
;                                       uint32 n_hits [esi],
;                                       uint32 B [edx])
; Groups g_miss_jobs[0..n_misses-1] by exp_id (0..159) into waves of 8 experts:
;   - Appends hit_idx = n_hits + m to unified tok_hits[0..B-1][17] in RB_TOK_HITS_B
;   - Emits wave-ordered sorted miss hits  -> readback_ptr + MC5_RB_WAVE_HITS_B
;   - Emits wave-ordered group_desc        -> readback_ptr + MC5_RB_WAVE_GDESC_B
;     (with cur_slot = scratch_base + (w&1)*8 + (u&7), start_idx relative to wave)
;   - Populates g_miss_exp_off[0..n_miss_exps-1] and g_wave_{g,h}_{start,cnt}[w]
; Returns n_miss_exps in eax. Leaves g_miss_cnt[] zeroed.
; ============================================================================
mc5_group_misses_cpu:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Frame (40B; 8B ret + 6 pushes + 40B = 96B -> 16B aligned):
    ;   [rsp +  0] : uint32 n_misses
    ;   [rsp +  4] : uint32 n_hits
    ;   [rsp +  8] : uint32 scratch_base
    ;   [rsp + 12] : uint32 n_miss_exps
    ;   [rsp + 16] : uint32 g_total
    ;   [rsp + 20] : uint32 h_total
    ;   [rsp + 24] : uint32 wave_h_base
    ;   [rsp + 28] : uint32 cur_w
    ;   [rsp + 32] : uint64 rb_ptr
    sub     rsp, 40

    mov     [rsp + 0], edi              ; n_misses
    mov     [rsp + 4], esi              ; n_hits
    lea     rax, [g_mc5]
    mov     rcx, [rax + MC5S_STRATA_SLOTS]
    mov     [rsp + 8], ecx              ; scratch_base
    mov     r10, [rax + MC5S_READBACK_PTR]
    mov     [rsp + 32], r10             ; rb_ptr

    lea     r12, [g_miss_jobs]          ; 32B/entry
    lea     r13, [r10 + MC5_RB_TOK_HITS_B]
    lea     r14, [g_miss_cnt]           ; u32[160], zeroed
    lea     r15, [g_miss_active]        ; u32[160]
    lea     rbp, [g_miss_exp_off]       ; u64[160]

    ; Pass 1: append hit_idx = n_hits + m to tok_hits[b] & count per exp_id
    xor     ebx, ebx                    ; n_miss_exps = 0
    xor     ecx, ecx                    ; m = 0
.mpass1:
    cmp     ecx, [rsp + 0]
    jae     .mpass1_done
    mov     rax, rcx
    shl     rax, 5                      ; m * 32
    mov     edx, [r12 + rax + MC5_MJOB_BATCH_IDX]
    mov     r9d, [r12 + rax + MC5_MJOB_EXP_ID]
    mov     r8d, [rsp + 4]              ; n_hits
    add     r8d, ecx                    ; hit_idx = n_hits + m

    ; Append hit_idx to tok_hits[b_idx]
    imul    rdx, rdx, 68
    add     rdx, r13
    mov     r11d, [rdx]                 ; cnt
    cmp     r11d, MC5_N_EXPERTS_USED
    jae     .mtok_full
    mov     [rdx + 4 + r11 * 4], r8d
    inc     r11d
    mov     [rdx], r11d
.mtok_full:
    ; Increment g_miss_cnt[exp_id]
    mov     edx, [r14 + r9 * 4]
    test    edx, edx
    jnz     .mexp_seen
    mov     [r15 + rbx * 4], r9d        ; g_miss_active[n_miss_exps] = exp_id
    mov     r10, [r12 + rax + MC5_MJOB_EXP_OFF]
    mov     [rbp + rbx * 8], r10        ; g_miss_exp_off[n_miss_exps] = exp_off
    inc     ebx
.mexp_seen:
    inc     edx
    mov     [r14 + r9 * 4], edx

    inc     ecx
    jmp     .mpass1
.mpass1_done:
    mov     [rsp + 12], ebx             ; n_miss_exps

    ; Pass 2: emit wave-grouped group_desc[] (16 experts/wave, split counts > 16) & init g_miss_write[]
    mov     r10, [rsp + 32]             ; rb_ptr
    lea     rbp, [r10 + MC5_RB_WAVE_GDESC_B]
    lea     r11, [g_miss_write]
    mov     dword [rsp + 16], 0         ; g_total = 0
    mov     dword [rsp + 20], 0         ; h_total = 0
    mov     dword [rsp + 24], 0         ; wave_h_base = 0
    xor     ecx, ecx                    ; u = 0
.mpass2:
    cmp     ecx, ebx                    ; u < n_miss_exps
    jae     .mpass2_done

    mov     eax, ecx
    shr     eax, 4                      ; w = u >> 4 (16 experts/wave)
    mov     [rsp + 28], eax             ; cur_w

    test    ecx, 15
    jnz     .msame_wave
    ; Initialize wave w descriptors
    lea     rdx, [g_wave_g_start]
    mov     r8d, [rsp + 16]             ; g_total
    mov     [rdx + rax * 4], r8d
    lea     rdx, [g_wave_g_cnt]
    mov     dword [rdx + rax * 4], 0
    lea     rdx, [g_wave_h_start]
    mov     r8d, [rsp + 20]             ; h_total
    mov     [rdx + rax * 4], r8d
    mov     [rsp + 24], r8d             ; wave_h_base = h_total
    lea     rdx, [g_wave_h_cnt]
    mov     dword [rdx + rax * 4], 0
.msame_wave:
    mov     r9d, [r15 + rcx * 4]        ; exp_id
    mov     edx, [r14 + r9 * 4]         ; cnt (> 0)
    mov     dword [r14 + r9 * 4], 0     ; self-clean g_miss_cnt[exp_id]
    mov     r8d, [rsp + 20]             ; h_total
    mov     [r11 + r9 * 4], r8d         ; g_miss_write[exp_id] = h_total

    mov     eax, [rsp + 28]             ; cur_w
    lea     r10, [g_wave_h_cnt]
    add     [r10 + rax * 4], edx        ; g_wave_h_cnt[w] += cnt

    ; scratch_slot = scratch_base + ((w & 1) * 16) + (u & 15)
    mov     esi, eax
    and     esi, 1
    shl     esi, 4
    mov     r10d, ecx
    and     r10d, 15
    add     esi, r10d
    add     esi, [rsp + 8]              ; esi = scratch_slot

.msplit_lp:
    mov     r10d, 16
    cmp     edx, r10d
    cmovb   r10d, edx                   ; take = min(rem, 16)
    mov     r8d, [rsp + 20]             ; h_total
    mov     r9d, r8d
    sub     r9d, [rsp + 24]             ; rel_start = h_total - wave_h_base
    mov     [rbp + 0], esi              ; cur_slot = scratch_slot
    mov     [rbp + 4], r9d              ; start_idx (relative to wave)
    mov     [rbp + 8], r10d             ; count (1..16)
    mov     dword [rbp + 12], 0
    add     rbp, 16

    inc     dword [rsp + 16]            ; g_total++
    mov     eax, [rsp + 28]             ; cur_w
    lea     r9, [g_wave_g_cnt]
    inc     dword [r9 + rax * 4]        ; g_wave_g_cnt[w]++

    add     r8d, r10d
    mov     [rsp + 20], r8d             ; h_total += take
    sub     edx, r10d                   ; rem -= take
    jnz     .msplit_lp

    inc     ecx
    jmp     .mpass2
.mpass2_done:

    ; Pass 3: scatter g_miss_jobs[0..n_misses-1] -> RB_WAVE_HITS_B (16B entries)
    mov     rbp, [rsp + 32]             ; rb_ptr
    add     rbp, MC5_RB_WAVE_HITS_B
    mov     r13d, [rsp + 0]             ; n_misses
    mov     r14d, [rsp + 4]             ; n_hits
    xor     ecx, ecx                    ; m = 0
.mpass3:
    cmp     ecx, r13d
    jae     .mpass3_done
    mov     rax, rcx
    shl     rax, 5                      ; m * 32
    mov     r9d, [r12 + rax + MC5_MJOB_EXP_ID]
    mov     edx, [r11 + r9 * 4]         ; dst_idx
    inc     dword [r11 + r9 * 4]
    shl     rdx, 4                      ; dst_idx * 16

    mov     r8d, [r12 + rax + MC5_MJOB_BATCH_IDX]
    lea     r10d, [r14d + ecx]          ; hit_idx = n_hits + m
    mov     [rbp + rdx + 0], r8d        ; b_idx
    mov     [rbp + rdx + 4], r10d       ; hit_idx
    mov     [rbp + rdx + 8], r9d        ; exp_id
    mov     r8d, [r12 + rax + MC5_MJOB_WEIGHT]
    mov     [rbp + rdx + 12], r8d       ; weight

    inc     ecx
    jmp     .mpass3
.mpass3_done:

    mov     eax, [rsp + 12]             ; return n_miss_exps
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Internal: void mc5_copy_wave_worker(uint64 tid [rdi])
; Worker callback for eng_tp_dispatch_wait: copies contiguous expert slice
; [tid*n/T .. (tid+1)*n/T) into WC staging using AVX1 vmovdqu + vmovntdq.
; Preserves all callee-saved registers.
; ============================================================================
mc5_copy_wave_worker:
    mov     r8d, [g_copy_n_threads]     ; T (1..4)
    mov     r9d, [g_copy_n_exps]        ; n (4..16)
    mov     rax, rdi
    imul    rax, r9
    xor     edx, edx
    div     r8
    mov     r10, rax                    ; e_begin = (tid * n) / T
    lea     rax, [rdi + 1]
    imul    rax, r9
    xor     edx, edx
    div     r8
    mov     r11, rax                    ; e_end = ((tid + 1) * n) / T
    cmp     r10, r11
    jae     .wdone

    mov     rax, r10
    imul    rax, MC5_EXP_STRIDE_B
    mov     rdi, [g_copy_dst]
    add     rdi, rax                    ; dst = g_copy_dst + e_begin * STRIDE
    lea     r8, [g_mc5]
    mov     r8, [r8 + MC5S_EXP_HOST_PTR]
    lea     r9, [g_miss_exp_off]
    mov     eax, [g_copy_exp_start]
    lea     r9, [r9 + rax * 8]          ; &g_miss_exp_off[exp_start]
.wexp_lp:
    mov     rsi, [r9 + r10 * 8]         ; exp_off
    add     rsi, r8                     ; src = exp_host_ptr + exp_off
    mov     rcx, MC5_EXP_STRIDE_B >> 7  ; 13824 * 128 B = 1,769,472 B
.wcopy_lp:
    vmovdqu ymm0, [rsi]
    vmovdqu ymm1, [rsi + 32]
    vmovdqu ymm2, [rsi + 64]
    vmovdqu ymm3, [rsi + 96]
    vmovntdq [rdi], ymm0
    vmovntdq [rdi + 32], ymm1
    vmovntdq [rdi + 64], ymm2
    vmovntdq [rdi + 96], ymm3
    add     rsi, 128
    add     rdi, 128
    dec     rcx
    jnz     .wcopy_lp
    inc     r10
    cmp     r10, r11
    jb      .wexp_lp
    sfence
    vzeroupper
.wdone:
    ret

; ============================================================================
; Internal: void mc5_copy_wave_experts(void *dst_staging [rdi],
;                                      uint32 exp_start [esi],
;                                      uint32 wave_n_exps [edx])
; Copies wave_n_exps (1..16) experts from MC5S_EXP_HOST_PTR + g_miss_exp_off[]
; to 4096B-aligned WC dst_staging using AVX1 non-temporal stores (vmovntdq,
; 128 B/iter, zero RFO on DDR3, followed by sfence + vzeroupper).
; Dispatches across all CPU threads via eng_tp_dispatch_wait when wave_n_exps >= 4.
; Preserves all callee-saved registers.
; ============================================================================
mc5_copy_wave_experts:
    test    edx, edx
    jz      .done
    cmp     edx, 4
    jb      .single_thread

    mov     [g_copy_dst], rdi
    mov     [g_copy_exp_start], esi
    mov     [g_copy_n_exps], edx
    sub     rsp, 8                      ; 16B align before call
    call    eng_tp_get_n_threads
    cmp     eax, 1
    jbe     .fallback_single
    mov     [g_copy_n_threads], eax
    lea     rdi, [mc5_copy_wave_worker]
    call    eng_tp_dispatch_wait
    add     rsp, 8
    ret

.fallback_single:
    add     rsp, 8
    mov     rdi, [g_copy_dst]
    mov     esi, [g_copy_exp_start]
    mov     edx, [g_copy_n_exps]

.single_thread:
    lea     r8, [g_mc5]
    mov     r8, [r8 + MC5S_EXP_HOST_PTR] ; base host ptr
    lea     r9, [g_miss_exp_off]
    mov     eax, esi                    ; zero-extended exp_start
    lea     r9, [r9 + rax * 8]          ; &g_miss_exp_off[exp_start]
    xor     r10d, r10d                  ; e = 0
.exp_lp:
    cmp     r10d, edx
    jae     .exp_done
    mov     rsi, [r9 + r10 * 8]         ; exp_off
    add     rsi, r8                     ; src = exp_host_ptr + exp_off
    mov     rcx, MC5_EXP_STRIDE_B >> 7  ; 13824 * 128 B = 1,769,472 B
.copy_lp:
    vmovdqu ymm0, [rsi]
    vmovdqu ymm1, [rsi + 32]
    vmovdqu ymm2, [rsi + 64]
    vmovdqu ymm3, [rsi + 96]
    vmovntdq [rdi], ymm0
    vmovntdq [rdi + 32], ymm1
    vmovntdq [rdi + 64], ymm2
    vmovntdq [rdi + 96], ymm3
    add     rsi, 128
    add     rdi, 128
    dec     rcx
    jnz     .copy_lp
    inc     r10d
    jmp     .exp_lp
.exp_done:
    sfence
    vzeroupper
.done:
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
;                               uint32 n_splits [edx], uint32 skip_final_ffn [ecx])
; Executes one MiniCPM5 layer (l = 0 dense, l = 1..27 MoE with Strata overlap
; and fused next-layer CPU-miss merge).
; Invariant: ARENA_X holds current hidden state [B, 2048] on GPU (plus optional
; deferred RB_CPU_MISS_Y_F merge when g_pending_miss_merge != 0).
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
    ;   [rsp +  68]        : uint32 B (1..1024)
    ;   [rsp +  72]        : uint32 n_splits (1, 8, 16, or 64)
    ;   [rsp +  76]        : uint32 kv_layer_off_w (layer * kv_layer_stride_w)
    ;   [rsp +  80]        : uint32 phys_moe_layer (layer - 1, 0..26)
    ;   [rsp +  84]        : uint32 n_hits
    ;   [rsp +  88]        : uint32 n_misses
    ;   [rsp +  92]        : uint32 n_promos
    ;   [rsp +  96]        : uint64 x_bytes (B * 2048 * 4)
    ;   [rsp + 104]        : uint32 moe_base_idx (phys_moe_layer * 160)
    ;   [rsp + 108]        : uint32 n_groups (when B >= 8)
    ;   [rsp + 112 .. 143] : uint32 promo_exp_ids[8]
    ;   [rsp + 144]        : uint32 skip_final_ffn (layer 27 with compute_logits==0)
    ;   [rsp + 148]        : uint32 n_miss_exps (when B >= 16)
    ;   [rsp + 152]        : uint32 n_waves (when B >= 16)
    ;   [rsp + 156]        : uint32 cur_wave (w)
    ;   [rsp + 160]        : uint32 wave_n_exps
    ;   [rsp + 164]        : uint32 pad
    sub     rsp, 168

    lea     rbx, [g_mc5]
    mov     [rsp + 64], edi             ; layer
    mov     [rsp + 68], esi             ; B
    mov     [rsp + 72], edx             ; n_splits
    mov     [rsp + 144], ecx            ; skip_final_ffn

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

    ; 0c. Fused deferred CPU-miss merge from previous MoE layer (eliminates cmd_post wait!)
    cmp     dword [g_pending_miss_merge], 0
    je      .skip_pending_merge
    mov     dword [g_pending_miss_merge], 0
    mov     rdi, r14
    mov     esi, 1                      ; mode = 1 (ARENA_X += RB_CPU_MISS_Y_F)
    mov     edx, MC5_ARENA_X
    mov     ecx, MC5_RB_CPU_MISS_Y_F
    mov     r8d, MC5_DIM
    mov     r9d, [rsp + 68]             ; B
    call    mc5_dispatch_vec_add
.skip_pending_merge:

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

    ; 3b. Early exit on layer 27 when compute_logits == 0 && out_logits == NULL:
    ;     KV cache for layer 27 is already written; skip Attention + Wo + MoE!
    cmp     dword [rsp + 144], 0
    je      .do_gqa_attn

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

.do_gqa_attn:
    ; 4. Causal GQA Attention + Fused * sigmoid(attn_gate)
    ;    When n_splits == 1: 1-pass fused mode=2 (0 Split-K scratch, 1 dispatch!)
    ;    When n_splits >  1: 2-phase FlashDecoding Split-K (mode=0 -> mode=1)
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
    mov     ecx, [rsp + 68]
    mov     [rsp + 44], ecx             ; batch = B

    cmp     eax, 1
    jne     .gqa_splitk

    ; 1-pass fused attention (mode = 2): Dispatch (16, 1, B)
    mov     dword [rsp + 40], 2         ; mode = 2 (1-pass fused + inv RHT + gate)
    mov     rdi, r14
    mov     esi, P_GQA_ATTN
    mov     rdx, rsp
    mov     ecx, 48
    mov     r8d, 16                     ; gx = 16 (2 heads/WG)
    mov     r9d, 1                      ; gy = 1
    sub     rsp, 16
    mov     eax, [rsp + 68 + 16]
    mov     [rsp + 0], eax              ; gz = B
    call    eng_vk_dispatch_3d
    add     rsp, 16
    jmp     .gqa_done

.gqa_splitk:
    ; Phase 0 (mode=0): Dispatch (16, n_splits, B)
    mov     dword [rsp + 40], 0         ; mode = 0 (partial Split-K)
    mov     rdi, r14
    mov     esi, P_GQA_ATTN
    mov     rdx, rsp
    mov     ecx, 48
    mov     r8d, 16                     ; gx = 16
    mov     r9d, [rsp + 72]             ; gy = n_splits
    sub     rsp, 16
    mov     eax, [rsp + 68 + 16]
    mov     [rsp + 0], eax              ; gz = B
    call    eng_vk_dispatch_3d
    add     rsp, 16

    ; Phase 1 (mode=1): Merge Split-K + * sigmoid(gate) -> ARENA_ATT_OUT
    ; Dispatch (32, 1, B)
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

.gqa_done:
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
    ; --- LAYERS 1..27: ROUTER + COPY XN->RB_MOE_X_CPU (shared_expert runs in async cmd_moe) ---

    ; 7b. Fused MoE Router GEMV + Sigmoid + Bias + Top-16 -> readback_buf[MC5_RB_ROUTER_IDS_W]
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

    ; 7c. Copy ARENA_XN -> RB_MOE_X_CPU_B for CPU miss execution (decode B < 16 only!)
    cmp     dword [rsp + 68], 16
    jae     .skip_copy_xn_cpu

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
.skip_copy_xn_cpu:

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

    mov     r10, [rbx + MC5S_READBACK_PTR]
    sub     rsp, ESCL_STRUCT_SIZE
    lea     rax, [r10 + MC5_RB_ROUTER_IDS_W * 4]
    mov     [rsp + ESCL_IDS_PTR], rax
    lea     rax, [r10 + MC5_RB_ROUTER_IDS_W * 4 + 4]
    mov     [rsp + ESCL_WEIGHTS_PTR], rax

    ; If B >= 8, write raw hits to g_hit_tmp (for CPU grouping); else directly to RB_HIT_LIST_B
    lea     rax, [r10 + MC5_RB_HIT_LIST_B]
    lea     rcx, [g_hit_tmp]
    cmp     dword [rsp + ESCL_STRUCT_SIZE + 68], 8
    cmovae  rax, rcx
    mov     [rsp + ESCL_HIT_LIST_PTR], rax

    lea     rax, [g_miss_jobs]
    mov     [rsp + ESCL_MISS_JOBS_PTR], rax
    lea     rax, [rsp + ESCL_STRUCT_SIZE + 112]
    mov     [rsp + ESCL_PROMO_IDS_PTR], rax
    mov     eax, [rsp + ESCL_STRUCT_SIZE + 68]
    mov     [rsp + ESCL_B], eax
    mov     dword [rsp + ESCL_K_USED], MC5_N_EXPERTS_USED
    mov     dword [rsp + ESCL_ROUTER_STRIDE], 8
    mov     eax, [rsp + ESCL_STRUCT_SIZE + 104]
    mov     [rsp + ESCL_BASE_IDX], eax
    mov     eax, [rsp + ESCL_STRUCT_SIZE + 64]
    mov     [rsp + ESCL_LAYER_VAL], eax

    ; Strata prefill policy: B >= 128 -> k_fill=0, k_full=0 (zero blocking promo memcpy/DMA);
    ; 16 <= B < 128 -> k_fill=MC5_K_PROMO_FILL, k_full=0
    mov     eax, MC5_K_PROMO_FILL | (MC5_K_PROMO_FULL << 16)
    mov     ecx, MC5_K_PROMO_FILL
    cmp     dword [rsp + ESCL_STRUCT_SIZE + 68], 16
    cmovae  eax, ecx
    xor     ecx, ecx
    cmp     dword [rsp + ESCL_STRUCT_SIZE + 68], 128
    cmovae  eax, ecx
    mov     [rsp + ESCL_K_FILL_FULL], eax

    mov     rdi, rsp
    lea     rsi, [rsp + ESCL_STRUCT_SIZE + 84]  ; [n_hits, n_misses, n_promos]
    call    eng_strata_classify_batch
    add     rsp, ESCL_STRUCT_SIZE

    ; 8b. When B >= 8: group hits by vram_slot on CPU (O(n_hits + n_active))
    ;     When B >= 16: always build unified tok_hits[B][17] (hits + misses) and wave tables
    mov     dword [rsp + 108], 0        ; n_groups = 0
    mov     dword [rsp + 148], 0        ; n_miss_exps = 0
    cmp     dword [rsp + 68], 8
    jb      .start_cmd_moe
    cmp     dword [rsp + 68], 16
    jae     .group_prefill
    mov     edi, [rsp + 84]             ; n_hits
    test    edi, edi
    jz      .start_cmd_moe
    mov     esi, [rsp + 68]             ; B
    call    mc5_group_hits_cpu
    mov     [rsp + 108], eax            ; n_groups
    jmp     .start_cmd_moe

.group_prefill:
    mov     edi, [rsp + 84]             ; n_hits (may be 0; still zeroes tok_hits[0..B-1])
    mov     esi, [rsp + 68]             ; B
    call    mc5_group_hits_cpu
    mov     [rsp + 108], eax            ; n_groups
    mov     edi, [rsp + 88]             ; n_misses
    test    edi, edi
    jz      .start_cmd_moe
    mov     esi, [rsp + 84]             ; n_hits (base hit_idx for misses)
    mov     edx, [rsp + 68]             ; B
    call    mc5_group_misses_cpu
    mov     [rsp + 148], eax            ; n_miss_exps

.start_cmd_moe:
    ; 9. OVERLAP: Submit GPU shared_expert + mc5_moe_q2_0 (hits) ASYNC
    ;             || B < 16:  Run CPU eng_cpu_moe_run_misses -> RB_CPU_MISS_Y_B
    ;             || B >= 16: GPU-streamed double-buffered waves of 8 experts over PCIe 3.0 x16
    mov     r14, [rbx + MC5S_CMD_DEC_B1] ; cmd_moe
    mov     rdi, r14
    call    eng_vk_cmd_begin
    test    rax, rax
    js      .fail

    ; Upload hit_list (+ group_desc + tok_hits when B >= 8) -> MC5_ARENA_HIT_LIST
    cmp     dword [rsp + 84], 0
    jne     .upload_hits
    ; n_hits == 0: if B >= 16 && n_misses > 0, upload unified RB_TOK_HITS_B -> ARENA_TOK_HITS
    cmp     dword [rsp + 68], 16
    jb      .moe_shared_expert
    cmp     dword [rsp + 88], 0
    je      .moe_shared_expert
    mov     eax, [rsp + 68]             ; B
    imul    rax, rax, 68                ; B * 17 * 4
    mov     rdi, r14
    mov     rsi, [rbx + MC5S_READBACK_BUF]
    mov     edx, MC5_RB_TOK_HITS_B
    mov     rcx, [rbx + MC5S_ARENA_BUF]
    mov     r8d, MC5_ARENA_TOK_HITS * 4
    mov     r9,  rax
    call    eng_vk_cmd_copy
    jmp     .hit_upload_barrier

.upload_hits:
    cmp     dword [rsp + 68], 8
    jae     .copy_grouped_tables
    mov     eax, [rsp + 84]
    shl     rax, 4                      ; n_hits * 16 bytes
    jmp     .do_copy_hits
.copy_grouped_tables:
    ; Single contiguous copy covers RB_HIT_LIST_B + RB_GROUP_DESC_B + RB_TOK_HITS_B[0..B-1]
    mov     eax, [rsp + 68]             ; B
    imul    rax, rax, 68                ; B * 17 * 4
    add     rax, MC5_RB_TOK_HITS_B - MC5_RB_HIT_LIST_B
.do_copy_hits:
    mov     rdi, r14
    mov     rsi, [rbx + MC5S_READBACK_BUF]
    mov     edx, MC5_RB_HIT_LIST_B
    mov     rcx, [rbx + MC5S_ARENA_BUF]
    mov     r8d, MC5_ARENA_HIT_LIST * 4
    mov     r9, rax
    call    eng_vk_cmd_copy

.hit_upload_barrier:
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

    cmp     dword [rsp + 68], 8
    jae     .moe_gpu_grouped

    ; --- B < 8: Legacy Mode 0 (gate_up + SwiGLU) -> Mode 1 (down + accum onto ARENA_X) ---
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

    mov     dword [rsp + 0], 1                  ; mode = 1
    mov     dword [rsp + 4], MC5_ARENA_MOE_HIDDEN ; x_off
    mov     dword [rsp + 8], MC5_ARENA_X        ; y_off = ARENA_X directly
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
    jmp     .submit_cmd_moe

.moe_gpu_grouped:
    ; --- B >= 8: Expert-Grouped Mode 2 -> Mode 3 -> Mode 4 ---
    ; Mode 2: Expert-grouped gate_up + SwiGLU (gx=16, gy=n_groups)
    mov     dword [rsp + 0], 2                  ; mode = 2
    mov     dword [rsp + 4], MC5_ARENA_XN       ; x_off
    mov     dword [rsp + 8], MC5_ARENA_MOE_HIDDEN ; y_off
    mov     dword [rsp + 12], MC5_ARENA_GROUP_DESC ; slot_idx = group_desc_off
    mov     dword [rsp + 16], MC5_MOE_FFN       ; N = 512
    mov     dword [rsp + 20], MC5_DIM           ; K = 2048
    mov     dword [rsp + 24], 0                 ; add_flag
    mov     dword [rsp + 28], 0                 ; weight
    mov     dword [rsp + 32], MC5_ARENA_HIT_LIST ; sorted_hits_off
    mov     eax, [rsp + 108]
    mov     [rsp + 36], eax                     ; n_groups
    mov     dword [rsp + 40], MC5_DIM           ; x_stride = 2048
    mov     dword [rsp + 44], MC5_MOE_FFN       ; y_stride = 512

    mov     rdi, r14
    mov     esi, P_MOE_Q2_0
    mov     rdx, rsp
    mov     ecx, 48
    mov     r8d, (MC5_MOE_FFN + 31) >> 5        ; gx = 16
    mov     r9d, eax                            ; gy = n_groups
    call    eng_vk_dispatch

    ; Mode 3: Expert-grouped down -> MC5_ARENA_MOE_DOWN_TMP (gx=64, gy=n_groups)
    mov     dword [rsp + 0], 3                  ; mode = 3
    mov     dword [rsp + 4], MC5_ARENA_MOE_HIDDEN ; x_off
    mov     dword [rsp + 8], MC5_ARENA_MOE_DOWN_TMP ; y_off
    mov     dword [rsp + 12], MC5_ARENA_GROUP_DESC ; group_desc_off
    mov     dword [rsp + 16], MC5_DIM           ; N = 2048
    mov     dword [rsp + 20], MC5_MOE_FFN       ; K = 512
    mov     dword [rsp + 24], 0                 ; add_flag
    mov     dword [rsp + 28], 0                 ; weight
    mov     dword [rsp + 32], MC5_ARENA_HIT_LIST ; sorted_hits_off
    mov     eax, [rsp + 108]
    mov     [rsp + 36], eax                     ; n_groups
    mov     dword [rsp + 40], MC5_MOE_FFN       ; x_stride = 512
    mov     dword [rsp + 44], MC5_DIM           ; y_stride = 2048

    mov     rdi, r14
    mov     esi, P_MOE_Q2_0
    mov     rdx, rsp
    mov     ecx, 48
    mov     r8d, (MC5_DIM + 31) >> 5            ; gx = 64
    mov     r9d, eax                            ; gy = n_groups
    call    eng_vk_dispatch

    ; Defer Mode 4 to the last GPU-streamed wave when B >= 16 && n_misses > 0
    cmp     dword [rsp + 68], 16
    jb      .emit_cmd_moe_mode4
    cmp     dword [rsp + 88], 0
    jne     .submit_cmd_moe

.emit_cmd_moe_mode4:
    ; Mode 4: Deterministic reduction MOE_DOWN_TMP -> ARENA_X (add_flag=1, gx=32, gy=B)
    mov     dword [rsp + 0], 4                  ; mode = 4
    mov     dword [rsp + 4], MC5_ARENA_MOE_DOWN_TMP ; x_off
    mov     dword [rsp + 8], MC5_ARENA_X        ; y_off = ARENA_X
    mov     dword [rsp + 12], 0                 ; slot_idx (unused)
    mov     dword [rsp + 16], MC5_DIM           ; N = 2048
    mov     dword [rsp + 20], 0                 ; K (unused)
    mov     dword [rsp + 24], 1                 ; add_flag = 1 (+= ARENA_X)
    mov     dword [rsp + 28], 0                 ; weight (unused)
    mov     dword [rsp + 32], MC5_ARENA_TOK_HITS ; tok_hits_off
    mov     eax, [rsp + 68]
    mov     [rsp + 36], eax                     ; n_hits = B
    mov     dword [rsp + 40], MC5_DIM           ; x_stride = 2048
    mov     dword [rsp + 44], MC5_DIM           ; y_stride = 2048

    mov     rdi, r14
    mov     esi, P_MOE_Q2_0
    mov     rdx, rsp
    mov     ecx, 48
    mov     r8d, MC5_DIM / 64                   ; gx = 32
    mov     r9d, eax                            ; gy = B
    call    eng_vk_dispatch

.submit_cmd_moe:
    mov     rdi, r14
    call    vkEndCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .fail

    ; Async submit (DO NOT WAIT YET — overlap with CPU misses or wave 0 staging copy!)
    mov     rdi, r14
    call    eng_vk_submit_async
    test    rax, rax
    js      .fail

    ; Branch: B >= 16 uses GPU-streamed double-buffered waves (0 CPU MoE!)
    cmp     dword [rsp + 68], 16
    jae     .prefill_stream_check

    ; --- DECODE (B < 16): Run CPU misses on 4-thread pool -> RB_CPU_MISS_Y_B ---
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

    call    sys_clock_ns
    mov     rdx, rax
    sub     rax, [eng_prof_t0]
    add     [eng_prof_gpu_wait_ns], rax
    mov     [eng_prof_t0], rdx

    ; 10. Defer zero-copy GPU merge (P_VEC_ADD mode 1) into the start of next layer's
    ;     cmd_main (or Final Output CB after layer 27) — eliminates 26-27 fence waits!
    cmp     dword [rsp + 88], 0
    je      .layer_ok

    mov     dword [g_pending_miss_merge], 1
    jmp     .stage_promos

.prefill_stream_check:
    ; --- PREFILL (B >= 16): GPU-streamed double-buffered waves of 8 experts over PCIe 3.0 x16 ---
    cmp     dword [rsp + 88], 0
    je      .no_cpu_misses              ; 100% cache hit: mode 4 already ran in cmd_moe!

    call    sys_clock_ns
    mov     [eng_prof_t0], rax

    mov     eax, [rsp + 148]            ; n_miss_exps (> 0)
    add     eax, MC5_PREFILL_WAVE_EXPS - 1
    shr     eax, 4                      ; n_waves = ceil(n_miss_exps / 16)
    mov     [rsp + 152], eax            ; n_waves
    mov     dword [rsp + 156], 0        ; cur_wave = 0

.wave_lp:
    mov     r12d, [rsp + 156]           ; w
    cmp     r12d, [rsp + 152]           ; w < n_waves
    jae     .wave_loop_done

    ; exp_start = w * 16; wave_n_exps = min(16, n_miss_exps - exp_start)
    mov     esi, r12d
    shl     esi, 4
    mov     edx, [rsp + 148]
    sub     edx, esi
    cmp     edx, MC5_PREFILL_WAVE_EXPS
    jbe     .wave_cnt_ok
    mov     edx, MC5_PREFILL_WAVE_EXPS
.wave_cnt_ok:
    mov     [rsp + 160], edx            ; wave_n_exps

    ; 1. CPU AVX1 non-temporal copy of wave w experts -> staging_ptr[w & 1]
    ;    (overlaps with GPU executing cmd_moe for w==0 or cmd_wave[(w-1)&1] for w>0)
    mov     rdi, [rbx + MC5S_STAGING_PTR]
    test    r12d, 1
    jz      .wave_stg_ptr_ok
    mov     rdi, [rbx + MC5S_STAGING_PTR2]
.wave_stg_ptr_ok:
    call    mc5_copy_wave_experts

    ; 2. Wait for previous GPU CB (cmd_moe if w==0, else wave[w-1])
    call    eng_vk_wait_fence
    test    rax, rax
    js      .fail

    ; 3. Record & submit ASYNC cmd_wave[w & 1] (bank 0 = DEC_B4, bank 1 = DEC_B8)
    mov     r14, [rbx + MC5S_CMD_DEC_B4]
    test    r12d, 1
    jz      .wave_cb_ok
    mov     r14, [rbx + MC5S_CMD_DEC_B8]
.wave_cb_ok:
    mov     rdi, r14
    call    eng_vk_cmd_begin
    test    rax, rax
    js      .fail

    ; 3a. DMA staging_buf[w & 1] -> expert_cache_buf[(scratch_base + (w&1)*8) * EXP_STRIDE_B]
    mov     rsi, [rbx + MC5S_STAGING_BUF]
    test    r12d, 1
    jz      .wave_sbuf_ok
    mov     rsi, [rbx + MC5S_STAGING_BUF2]
.wave_sbuf_ok:
    mov     r8, [rbx + MC5S_STRATA_SLOTS]
    test    r12d, 1
    jz      .wave_dst_slot_ok
    add     r8, MC5_PREFILL_WAVE_EXPS
.wave_dst_slot_ok:
    imul    r8, MC5_EXP_STRIDE_B
    mov     r9d, [rsp + 160]            ; wave_n_exps (zero-extended)
    imul    r9, MC5_EXP_STRIDE_B
    mov     rdi, r14
    xor     edx, edx                    ; src_off = 0
    mov     rcx, [rbx + MC5S_EXP_CACHE_BUF]
    call    eng_vk_cmd_copy

    ; 3b. Copy wave_sorted_hits -> ARENA_HIT_LIST
    lea     rax, [g_wave_h_start]
    mov     edx, [rax + r12 * 4]
    shl     rdx, 4
    add     rdx, MC5_RB_WAVE_HITS_B
    lea     rax, [g_wave_h_cnt]
    mov     r9d, [rax + r12 * 4]
    shl     r9, 4
    mov     rdi, r14
    mov     rsi, [rbx + MC5S_READBACK_BUF]
    mov     rcx, [rbx + MC5S_ARENA_BUF]
    mov     r8d, MC5_ARENA_HIT_LIST * 4
    call    eng_vk_cmd_copy

    ; 3c. Copy wave_group_desc -> ARENA_GROUP_DESC
    lea     rax, [g_wave_g_start]
    mov     edx, [rax + r12 * 4]
    shl     rdx, 4
    add     rdx, MC5_RB_WAVE_GDESC_B
    lea     rax, [g_wave_g_cnt]
    mov     r9d, [rax + r12 * 4]
    shl     r9, 4
    mov     rdi, r14
    mov     rsi, [rbx + MC5S_READBACK_BUF]
    mov     rcx, [rbx + MC5S_ARENA_BUF]
    mov     r8d, MC5_ARENA_GROUP_DESC * 4
    call    eng_vk_cmd_copy

    ; 3d. Barrier TRANSFER -> COMPUTE
    mov     rdi, r14
    mov     esi, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     edx, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     ecx, VK_ACCESS_TRANSFER_WRITE_BIT
    mov     r8d, VK_ACCESS_SHADER_RW_BITS
    call    vkrt_barrier

    ; 3e. P_MOE_Q2_0 mode = 2 (gx = 16, gy = wave_n_groups) + trailing compute barrier
    lea     rax, [g_wave_g_cnt]
    mov     r13d, [rax + r12 * 4]       ; wave_n_groups
    mov     dword [rsp + 0], 2                  ; mode = 2
    mov     dword [rsp + 4], MC5_ARENA_XN       ; x_off
    mov     dword [rsp + 8], MC5_ARENA_MOE_HIDDEN ; y_off
    mov     dword [rsp + 12], MC5_ARENA_GROUP_DESC ; group_desc_off
    mov     dword [rsp + 16], MC5_MOE_FFN       ; N = 512
    mov     dword [rsp + 20], MC5_DIM           ; K = 2048
    mov     dword [rsp + 24], 0                 ; add_flag
    mov     dword [rsp + 28], 0                 ; weight
    mov     dword [rsp + 32], MC5_ARENA_HIT_LIST ; sorted_hits_off
    mov     [rsp + 36], r13d                    ; n_groups
    mov     dword [rsp + 40], MC5_DIM           ; x_stride = 2048
    mov     dword [rsp + 44], MC5_MOE_FFN       ; y_stride = 512

    mov     rdi, r14
    mov     esi, P_MOE_Q2_0
    mov     rdx, rsp
    mov     ecx, 48
    mov     r8d, (MC5_MOE_FFN + 31) >> 5        ; gx = 16
    mov     r9d, r13d                           ; gy = wave_n_groups
    call    eng_vk_dispatch

    ; 3f. P_MOE_Q2_0 mode = 3 (gx = 64, gy = wave_n_groups, y_off = MOE_DOWN_TMP) + compute barrier
    mov     dword [rsp + 0], 3                  ; mode = 3
    mov     dword [rsp + 4], MC5_ARENA_MOE_HIDDEN ; x_off
    mov     dword [rsp + 8], MC5_ARENA_MOE_DOWN_TMP ; y_off
    mov     dword [rsp + 12], MC5_ARENA_GROUP_DESC ; group_desc_off
    mov     dword [rsp + 16], MC5_DIM           ; N = 2048
    mov     dword [rsp + 20], MC5_MOE_FFN       ; K = 512
    mov     dword [rsp + 24], 0                 ; add_flag
    mov     dword [rsp + 28], 0                 ; weight
    mov     dword [rsp + 32], MC5_ARENA_HIT_LIST ; sorted_hits_off
    mov     [rsp + 36], r13d                    ; n_groups
    mov     dword [rsp + 40], MC5_MOE_FFN       ; x_stride = 512
    mov     dword [rsp + 44], MC5_DIM           ; y_stride = 2048

    mov     rdi, r14
    mov     esi, P_MOE_Q2_0
    mov     rdx, rsp
    mov     ecx, 48
    mov     r8d, (MC5_DIM + 31) >> 5            ; gx = 64
    mov     r9d, r13d                           ; gy = wave_n_groups
    call    eng_vk_dispatch

    ; 3g. Last wave: P_MOE_Q2_0 mode = 4 (gx = 32, gy = B, add_flag = 1, y_off = ARENA_X)
    lea     eax, [r12d + 1]
    cmp     eax, [rsp + 152]
    jne     .wave_submit

    mov     dword [rsp + 0], 4                  ; mode = 4
    mov     dword [rsp + 4], MC5_ARENA_MOE_DOWN_TMP ; x_off
    mov     dword [rsp + 8], MC5_ARENA_X        ; y_off = ARENA_X
    mov     dword [rsp + 12], 0                 ; slot_idx (unused)
    mov     dword [rsp + 16], MC5_DIM           ; N = 2048
    mov     dword [rsp + 20], 0                 ; K (unused)
    mov     dword [rsp + 24], 1                 ; add_flag = 1 (+= ARENA_X)
    mov     dword [rsp + 28], 0                 ; weight (unused)
    mov     dword [rsp + 32], MC5_ARENA_TOK_HITS ; unified tok_hits_off
    mov     eax, [rsp + 68]
    mov     [rsp + 36], eax                     ; n_hits = B
    mov     dword [rsp + 40], MC5_DIM           ; x_stride = 2048
    mov     dword [rsp + 44], MC5_DIM           ; y_stride = 2048

    mov     rdi, r14
    mov     esi, P_MOE_Q2_0
    mov     rdx, rsp
    mov     ecx, 48
    mov     r8d, MC5_DIM / 64                   ; gx = 32
    mov     r9d, eax                            ; gy = B
    call    eng_vk_dispatch

.wave_submit:
    mov     rdi, r14
    call    vkEndCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .fail

    mov     rdi, r14
    call    eng_vk_submit_async
    test    rax, rax
    js      .fail

    inc     dword [rsp + 156]
    jmp     .wave_lp

.wave_loop_done:
    ; Wait for the last wave to finish on GPU
    call    eng_vk_wait_fence
    test    rax, rax
    js      .fail

    call    sys_clock_ns
    mov     rdx, rax
    sub     rax, [eng_prof_t0]
    add     [eng_prof_gpu_wait_ns], rax
    mov     [eng_prof_t0], rdx

.stage_promos:
    ; 11. Stage Strata DMA promotions into staging_buf (flushed at start of next cmd_main)
    mov     edx, [rsp + 92]             ; n_promos
    test    edx, edx
    jz      .layer_ok
    mov     edi, [rsp + 104]            ; moe_base_idx
    lea     rsi, [rsp + 112]            ; promo_ids
    call    eng_strata_stage_promos_batch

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
; int64 mc5_vk_prefill_chunk(uint32 seq_id [edi], const uint32 *toks [rsi],
;                            uint32 start_pos [edx], uint32 count [ecx],
;                            uint32 need_last_logits [r8d], uint32 *out_tok [r9])
; Processes `count` tokens for `seq_id` in chunks of up to 64 tokens.
; Intermediate chunks run with compute_logits=0 (skipping layer-27 MoE + final CB).
; If need_last_logits != 0, the final chunk computes output_norm + lmhead_argmax
; ONLY on the last token (B - 1) and writes *out_tok.
; ============================================================================
mc5_vk_prefill_chunk:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Frame (24B; 8B ret + 6 pushes + 24B = 80B -> 16B aligned):
    ;   [rsp + 0] : uint32 need_last_logits
    ;   [rsp + 8] : uint64 out_tok
    sub     rsp, 24

    lea     rbx, [g_mc5]
    test    ecx, ecx
    jz      .ok
    test    rsi, rsi
    jz      .err_args

    mov     eax, edi                    ; seq_id
    cmp     rax, [rbx + MC5S_N_SLOTS]
    jae     .err_args
    mov     r10d, edx                   ; start_pos
    mov     r11d, ecx                   ; count
    add     r10, r11
    cmp     r10, [rbx + MC5S_CAP_PER_SLOT]
    ja      .err_args

    mov     [rsp + 0], r8d              ; need_last_logits
    mov     [rsp + 8], r9               ; out_tok
    mov     r12, rsi                    ; cur_toks
    mov     r13d, edx                   ; cur_pos
    mov     r14d, ecx                   ; remaining

    ; Fill g_pf_seq_arr[0..MC5_MAX_PREFILL_BATCH-1] with seq_id
    lea     rcx, [g_pf_seq_arr]
    xor     eax, eax
.fill_seq:
    mov     [rcx + rax * 4], edi
    inc     eax
    cmp     eax, MC5_MAX_PREFILL_BATCH
    jb      .fill_seq

.chunk_lp:
    test    r14d, r14d
    jz      .ok

    mov     r15d, MC5_MAX_PREFILL_BATCH
    cmp     r14d, r15d
    cmovb   r15d, r14d                  ; chunk = min(remaining, 1024)

    ; Fill g_pf_pos_arr[0..chunk-1] with cur_pos + i
    lea     rcx, [g_pf_pos_arr]
    xor     eax, eax
.fill_pos:
    lea     edx, [r13d + eax]
    mov     [rcx + rax * 4], edx
    inc     eax
    cmp     eax, r15d
    jb      .fill_pos

    ; compute_logits = (is_last_chunk && need_last_logits != 0) ? 2 : 0
    xor     r8d, r8d
    cmp     r14d, r15d
    jne     .do_chunk
    cmp     dword [rsp + 0], 0
    je      .do_chunk
    mov     r8d, 2                      ; mode 2: last token only (B - 1)

.do_chunk:
    mov     rdi, r12                    ; tok_ids
    lea     rsi, [g_pf_seq_arr]         ; seq_ids = g_pf_seq_arr
    lea     rdx, [g_pf_pos_arr]         ; positions = g_pf_pos_arr
    mov     ecx, r15d                   ; B = chunk
    mov     r9,  [rsp + 8]              ; out_tok
    xor     r10d, r10d                  ; out_logits = NULL
    call    _mc5_vk_batch_common
    test    rax, rax
    js      .done

    mov     eax, r15d
    shl     rax, 2
    add     r12, rax                    ; cur_toks += chunk * 4
    add     r13d, r15d                  ; cur_pos += chunk
    sub     r14d, r15d                  ; remaining -= chunk
    jmp     .chunk_lp

.ok:
    xor     eax, eax
    jmp     .done
.err_args:
    mov     rax, -2
.done:
    add     rsp, 24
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
; int64 mc5_vk_step_batch(const uint32 *tok_ids [rdi],
;                         const uint32 *seq_ids [rsi],
;                         const uint32 *positions [rdx],
;                         uint32 B [ecx],
;                         uint32 compute_logits [r8d],
;                         uint32 *out_tokens [r9])
; Internal compute_logits values:
;   0 = skip final output_norm + lm_head + argmax (and layer 27 MoE if out_logits==NULL)
;   1 = compute full batch output_norm + lm_head + argmax (requires B <= MC5_MAX_SLOTS)
;   2 = compute output_norm + lm_head + argmax ONLY on last token B-1 (for prefill_chunk)
; ============================================================================
mc5_vk_forward_batch:
    mov     r10, r8                     ; out_logits_or_null
    mov     r9,  rcx                    ; out_tokens
    mov     rcx, rdx                    ; B (full 64-bit)
    mov     rdx, rsi                    ; positions
    xor     esi, esi                    ; seq_ids = NULL (identity 0..B-1)
    mov     r8d, 1                      ; compute_logits = 1
    jmp     _mc5_vk_batch_common

mc5_vk_step_batch:
    mov     ecx, ecx                    ; zero-extend uint32 B -> uint64
    xor     r10d, r10d                  ; out_logits = NULL

_mc5_vk_batch_common:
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
    ;   [rsp + 88]       : uint32 n_pairs (reserved)
    ;   [rsp + 92]       : uint32 compute_logits (0, 1, or 2)
    sub     rsp, 120

    lea     rbx, [g_mc5]
    test    rcx, rcx
    jz      .err_args
    cmp     rcx, MC5_MAX_PREFILL_BATCH
    ja      .err_args

    ; Full-batch logits/argmax only supported for B <= MC5_MAX_SLOTS (8)
    cmp     rcx, MC5_MAX_SLOTS
    jbe     .b_mode_ok
    test    r10, r10
    jnz     .err_args
    cmp     r8d, 1
    je      .err_args
.b_mode_ok:

    mov     r12, rdi                    ; ptr_tok_ids
    mov     r14, rsi                    ; ptr_seq_ids (or NULL)
    mov     r13, rdx                    ; ptr_positions
    mov     [rsp + 80], ecx             ; B
    mov     [rsp + 92], r8d             ; compute_logits
    mov     [rsp + 64], r9              ; ptr_out_tokens
    mov     [rsp + 72], r10             ; ptr_out_logits
    mov     dword [g_pending_miss_merge], 0

    ; 1. Populate RB_META_IDS (tok_ids, pos_ids, seq_ids; 64-word strides) and find max_pos
    mov     r10, [rbx + MC5S_READBACK_PTR]
    mov     r11, [rbx + MC5S_N_SLOTS]
    xor     eax, eax                    ; b = 0
    xor     ebp, ebp                    ; max_pos = 0
.meta_loop:
    cmp     eax, [rsp + 80]
    jae     .meta_done
    mov     ecx, [r12 + rax * 4]
    mov     [r10 + MC5_RB_META_IDS_B + MC5_ARENA_TOK_IDS * 4 + rax * 4], ecx
    mov     ecx, [r13 + rax * 4]
    cmp     rcx, [rbx + MC5S_CAP_PER_SLOT]
    jae     .err_args
    mov     [r10 + MC5_RB_META_IDS_B + MC5_ARENA_POS_IDS * 4 + rax * 4], ecx
    cmp     ecx, ebp
    cmova   ebp, ecx                    ; max_pos = max(max_pos, pos[b])
    mov     edx, eax                    ; default seq_id = b
    test    r14, r14
    jz      .check_seq_id
    mov     edx, [r14 + rax * 4]        ; explicit seq_ids[b] (zero-extended)
.check_seq_id:
    cmp     rdx, r11
    jae     .err_args
    mov     [r10 + MC5_RB_META_IDS_B + MC5_ARENA_SEQ_IDS * 4 + rax * 4], edx
    inc     eax
    jmp     .meta_loop
.meta_done:

    call    sys_clock_ns
    mov     [eng_prof_t0], rax
    mov     r10, [rbx + MC5S_READBACK_PTR]

    ; Select FlashDecoding Split-K count based on B & max_pos:
    ;   B >= 16 -> 1 (1-pass fused mode=2: avoids SPLITK_SCRATCH overflow & saturates 32 CUs)
    ;   max_pos < 256 -> 1; < 4096 -> 8; >= 4096 -> 16 (or 64 when B == 1)
    mov     eax, 1
    cmp     dword [rsp + 80], 16
    jae     .splits_ok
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
    xor     ecx, ecx                    ; skip_final_ffn = 0
    cmp     r12d, MC5_N_LAYERS - 1
    jne     .call_layer
    cmp     dword [rsp + 92], 0
    jne     .call_layer
    cmp     qword [rsp + 72], 0
    jne     .call_layer
    mov     ecx, 1                      ; layer 27 & no logits needed -> skip MoE!
.call_layer:
    mov     edi, r12d                   ; layer
    mov     esi, [rsp + 80]             ; B
    mov     edx, [rsp + 84]             ; n_splits
    call    mc5_run_layer
    test    rax, rax
    js      .fail
    inc     r12d
    cmp     r12d, MC5_N_LAYERS
    jb      .layer_loop

    ; Skip Final Output CB completely when compute_logits == 0 && out_logits == NULL
    cmp     dword [rsp + 92], 0
    jne     .run_final_cb
    cmp     qword [rsp + 72], 0
    je      .ok

.run_final_cb:
    call    sys_clock_ns
    mov     [eng_prof_t0], rax

    ; 4. Final Output CB: flush promos -> deferred miss merge -> output_norm -> lm_head + argmax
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

    ; Fused deferred CPU-miss merge from layer 27 (if any)
    cmp     dword [g_pending_miss_merge], 0
    je      .no_final_miss_merge
    mov     dword [g_pending_miss_merge], 0
    mov     rdi, r14
    mov     esi, 1                      ; mode = 1 (ARENA_X += RB_CPU_MISS_Y_F)
    mov     edx, MC5_ARENA_X
    mov     ecx, MC5_RB_CPU_MISS_Y_F
    mov     r8d, MC5_DIM
    mov     r9d, [rsp + 80]             ; B
    call    mc5_dispatch_vec_add
.no_final_miss_merge:

    ; Branch: last-token-only mode (compute_logits == 2 && out_logits == NULL)
    cmp     dword [rsp + 92], 2
    jne     .do_full_batch_logits

    ; Compute output_norm + lmhead_argmax ONLY on last token (B - 1)
    mov     esi, [rsp + 80]             ; B
    dec     esi                         ; B - 1
    imul    esi, esi, MC5_DIM
    add     esi, MC5_ARENA_X            ; in_off = ARENA_X + (B - 1) * 2048
    mov     rdi, r14
    mov     edx, MC5_ARENA_XN
    mov     ecx, [rbx + MC5S_W_OUTPUT_NORM_W]
    mov     r8d, 1                      ; B_lm = 1
    call    mc5_dispatch_rmsnorm

    mov     rdi, r14
    mov     esi, [rbx + MC5S_W_OUTPUT_W]
    mov     edx, MC5_ARENA_XN
    mov     ecx, MC5_ARENA_ARGMAX_PAIRS
    mov     r8d, MC5_VOCAB_SIZE
    mov     r9d, MC5_DIM
    sub     rsp, 16
    mov     dword [rsp + 0], 1          ; B_lm = 1
    call    eng_vk_dispatch_lmhead_argmax
    add     rsp, 16
    jmp     .final_submit

.do_full_batch_logits:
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
    ; Fused LM-Head + WG Argmax over MC5_VOCAB_SIZE (130560) -> ARENA_ARGMAX_PAIRS -> readback[0..B-1]
    mov     rdi, r14
    mov     esi, [rbx + MC5S_W_OUTPUT_W]
    mov     edx, MC5_ARENA_XN
    mov     ecx, MC5_ARENA_ARGMAX_PAIRS
    mov     r8d, MC5_VOCAB_SIZE
    mov     r9d, MC5_DIM
    sub     rsp, 16
    mov     eax, [rsp + 80 + 16]
    mov     [rsp + 0], eax
    call    eng_vk_dispatch_lmhead_argmax
    add     rsp, 16

.final_submit:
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

    ; Copy argmax tokens -> ptr_out_tokens
    mov     eax, [rsp + 92]
    test    eax, eax
    jz      .skip_out_toks
    mov     rdi, [rsp + 64]
    test    rdi, rdi
    jz      .skip_out_toks
    mov     rsi, [rbx + MC5S_READBACK_PTR]
    mov     ecx, 1
    cmp     eax, 2                      ; last-token-only mode copies 1 uint32
    je      .copy_out_toks
    mov     ecx, [rsp + 80]             ; full-batch mode copies B uint32s
.copy_out_toks:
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
; Embedded SPIR-V Shaders (8 shared vk_*.spv + 4 MiniCPM5 mc5_*.spv + B32)
; ============================================================================
section .rodata
align 8
mc5_spv_table:
    dq eng_spv_vk_rmsnorm,          eng_spv_vk_rmsnorm_size          ; 0: P_RMSNORM
    dq eng_spv_vk_q4_gemm_b1,       eng_spv_vk_q4_gemm_b1_size       ; 1: P_Q4_GEMM_B1
    dq eng_spv_vk_q4_gemm_b4,       eng_spv_vk_q4_gemm_b4_size       ; 2: P_Q4_GEMM_B4
    dq eng_spv_vk_q4_gemm_b8,       eng_spv_vk_q4_gemm_b8_size       ; 3: P_Q4_GEMM_B8
    dq eng_spv_vk_lmhead_argmax_b1, eng_spv_vk_lmhead_argmax_b1_size ; 4: P_LMHEAD_B1
    dq eng_spv_vk_lmhead_argmax_b4, eng_spv_vk_lmhead_argmax_b4_size ; 5: P_LMHEAD_B4
    dq eng_spv_vk_lmhead_argmax_b8, eng_spv_vk_lmhead_argmax_b8_size ; 6: P_LMHEAD_B8
    dq eng_spv_vk_argmax_pairs,     eng_spv_vk_argmax_pairs_size     ; 7: P_ARGMAX_PAIRS
    dq spv_rope_kv,                 spv_rope_kv_end    - spv_rope_kv    ; 8: P_ROPE_KV
    dq spv_gqa_attn,                spv_gqa_attn_end   - spv_gqa_attn   ; 9: P_GQA_ATTN
    dq eng_spv_vk_swiglu_packed,    eng_spv_vk_swiglu_packed_size    ; 10: P_SWIGLU
    dq spv_moe_router,              spv_moe_router_end - spv_moe_router ; 11: P_MOE_ROUTER
    dq spv_moe_q2_0,                spv_moe_q2_0_end   - spv_moe_q2_0   ; 12: P_MOE_Q2_0
    dq eng_spv_vk_vec_add,          eng_spv_vk_vec_add_size          ; 13: P_VEC_ADD

align 8
mc5_spv_b32_entry:
    dq eng_spv_vk_q4_gemm_b32,      eng_spv_vk_q4_gemm_b32_size      ; 21: ENG_PIPE_Q4_GEMM_B32

align 4
spv_rope_kv:        incbin "mc5_rope_kv.spv"
spv_rope_kv_end:
align 4
spv_gqa_attn:       incbin "mc5_gqa_attn.spv"
spv_gqa_attn_end:
align 4
spv_moe_router:     incbin "mc5_moe_router.spv"
spv_moe_router_end:
align 4
spv_moe_q2_0:       incbin "mc5_moe_q2_0.spv"
spv_moe_q2_0_end:

; ============================================================================
; Uninitialized Engine State & Grouping / Miss-Job Scratch Buffers
; ============================================================================
section .bss
alignb 64
g_mc5:                  resb MC5S_STRUCT_SIZE
alignb 64
g_miss_jobs:            resb MC5_MAX_PREFILL_BATCH * MC5_N_EXPERTS_USED * MC5_MJOB_SIZE
alignb 64
g_hit_tmp:              resb MC5_MAX_PREFILL_BATCH * MC5_N_EXPERTS_USED * 16
alignb 64
g_grp_count:            resd MC5_MAX_STRATA_SLOTS
alignb 64
g_grp_write:            resd MC5_MAX_STRATA_SLOTS
alignb 64
g_grp_active:           resd MC5_MAX_PREFILL_BATCH * MC5_N_EXPERTS_USED
alignb 64
g_miss_cnt:             resd MC5_N_EXPERTS
alignb 64
g_miss_write:           resd MC5_N_EXPERTS
alignb 64
g_miss_active:          resd MC5_N_EXPERTS
alignb 64
g_miss_exp_off:         resq MC5_N_EXPERTS
alignb 64
g_wave_g_start:         resd 24
g_wave_g_cnt:           resd 24
g_wave_h_start:         resd 24
g_wave_h_cnt:           resd 24
alignb 64
g_copy_dst:             resq 1
g_copy_exp_start:       resd 1
g_copy_n_exps:          resd 1
g_copy_n_threads:       resd 1
alignb 64
g_pf_seq_arr:           resd MC5_MAX_PREFILL_BATCH
alignb 64
g_pf_pos_arr:           resd MC5_MAX_PREFILL_BATCH
alignb 4
g_pending_miss_merge:   resd 1

section .note.GNU-stack noalloc noexec nowrite progbits
