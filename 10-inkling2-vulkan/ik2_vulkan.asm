; ============================================================================
; ik2_vulkan.asm — Pure x86-64 NASM Vulkan 1.3 Engine for Inkling-2-Mini
;                  (inkling2_loop: 24 physical -> 48 effective layers,
;                   32K Q4_0 KV cache, B=1..8 batched decode/prefill,
;                   Strata CLOCK-2bit hot-expert VRAM cache + CPU/GPU MoE overlap)
; Zero C, zero C++, zero libc, strict AVX1 (no AVX2/FMA/F16C).
;
; External CPU worker ABI (provided by 10-inkling2-vulkan/ik2_cpu_q2_0.asm):
;   int64 ik2_cpu_pool_init(uint64 n_threads [rdi])
;   void  ik2_cpu_pool_free(void)
;   void  ik2_cpu_bf16_embed_lookup(const void *emb_base [rdi],
;                                   const uint32 *tok_ids [rsi],
;                                   uint64 B [rdx], float *dst_f32 [rcx])
;   int64 ik2_cpu_moe_run_misses(const Ik2MissJob *jobs [rdi], uint64 n_misses [rsi],
;                                const void *moe_experts_base [rdx],
;                                const float *x_f32 [rcx], float *y_out_f32 [r8],
;                                uint64 B [r9])
;
; Ik2MissJob struct (32 bytes, 8B aligned — matches ik2_cpu_q2_0.asm):
;   +0  uint32 b_idx              (0..B-1)
;   +4  uint32 phys_layer         (0..23)
;   +8  uint32 exp_id             (0..127)
;   +12 float  weight             (router w_norm)
;   +16 uint64 expert_byte_offset ((phys_layer*128 + exp_id) * 2239488)
;   +24 uint64 reserved           (0)
; ============================================================================

bits 64
default rel

%include "ik2_constants.inc"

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

; --- External CPU MoE & BF16 embedding pool (ik2_cpu_q2_0.asm) ---
extern ik2_cpu_pool_init
extern ik2_cpu_pool_free
extern ik2_cpu_moe_run_misses
extern ik2_cpu_bf16_embed_lookup
extern sys_clock_ns

; --- Exported System V AMD64 ABI symbols ---
global ik2_vk_init
global ik2_vk_free
global ik2_vk_reset_kv
global ik2_vk_forward_batch
global ik2_vk_get_stats
global ik2_vk_prof_reset
global ik2_vk_prof_get

; --- Local pipeline indices (16 compiled SPIR-V shaders) ---
%define P_RMSNORM               0
%define P_Q4_GEMM_B1            1
%define P_Q4_GEMM_B4            2
%define P_Q4_GEMM_B8            3
%define P_LMHEAD_B1             4
%define P_LMHEAD_B4             5
%define P_LMHEAD_B8             6
%define P_ARGMAX_PAIRS          7
%define P_ATTNRES_MIX           8
%define P_LOOP_CTRL             9
%define P_SHORTCONV             10
%define P_QKV_CLIP_KV           11
%define P_REL_GQA_ATTN          12
%define P_F32_GEMV              13
%define P_MOE_ROUTER            14
%define P_MOE_Q2_0              15
%define P_COUNT                 16

; --- Readback buffer layout (512 KiB HOST_VISIBLE | HOST_COHERENT, binding 2) ---
%define RB_TOTAL_BYTES          524288      ; 512 KiB
%define RB_ARGMAX_W             0           ; +0x00000: [8] u32 argmax tokens
%define RB_ROUTER_IDS_W         64          ; +0x00100: [64] u32 router top-8 IDs
%define RB_ROUTER_W_W           128         ; +0x00200: [64] f32 router top-8 weights
%define RB_HIT_LIST_B           0x00300     ; 64 * 16 B = 1024 B hit_list entries
%define RB_META_IDS_B           0x00800     ; 48 * 4 B = 192 B (tok_ids, pos_ids, seq_ids)
%define RB_X_IO_B               0x01000     ; 8 * 2304 * 4 = 73728 B
%define RB_MOE_X_CPU_B          0x14000     ; 8 * 2304 * 4 = 73728 B
%define RB_CPU_MISS_Y_B         0x28000     ; 8 * 2304 * 4 = 73728 B
%define RB_CUR_CPU_B            0x3C000     ; 8 * 2304 * 4 = 73728 B
%define RB_FFN_INP_CPU_B        0x50000     ; 8 * 2304 * 4 = 73728 B
%define RB_PRELUDE_CPU_B        0x64000     ; 8 * 2304 * 4 = 73728 B

; --- Arena scratch alias for hit_list (reuses unused logits region during MoE) ---
%define ARENA_HIT_LIST          ARENA_SPLITK_SCRATCH

; --- Strata VRAM budget & promotion tuning ---
%define IK2_VRAM_BUDGET_BYTES   2831155200  ; 2700 MiB device buffers -> <= 3450 MiB peak VRAM
%define IK2_MAX_PENDING_PROMOS  8
%define PPROMO_STAGING_OFF      0           ; uint64
%define PPROMO_DST_OFF          8           ; uint64
%define PPROMO_SIZE             16          ; uint64
%define PPROMO_STRIDE           32          ; 32 B/entry (power-of-2 indexing)
%define IK2_MIN_STRATA_SLOTS    64
%define IK2_K_PROMO_FILL        2           ; max DMA promotions per layer while filling cache
%define IK2_K_PROMO_FULL        1           ; max DMA promotions per layer once cache is full
%define IK2_CPU_THREADS         4

; --- Ik2MissJob offsets (32 bytes, matches ik2_cpu_q2_0.asm) ---
%define MJOB_BATCH_IDX          0
%define MJOB_LAYER_PHYS         4
%define MJOB_EXP_ID             8
%define MJOB_WEIGHT             12
%define MJOB_EXP_OFF            16
%define MJOB_RESERVED           24
%define MJOB_SIZE               32

; --- Floating-point bit constants ---
%define F32_INV_SQRT_2304       0x3CAAAAAB  ; 1.0 / 48.0 = 0.020833334f
%define F32_NORM_EPS_1E20       0x1E3CE508  ; 1.0e-20f

; --- ShortConv channel float offsets within 19968-float per-layer-per-stream state ---
%define CONV_OFF_K              0           ; 0 * 3
%define CONV_OFF_V              3072        ; 1024 * 3
%define CONV_OFF_ATTN_POST      6144        ; 2048 * 3
%define CONV_OFF_FFN_POST       13056       ; 4352 * 3

section .text

; ============================================================================
; int64 ik2_vk_init(void *mmap_base [rdi], uint64 mmap_size [rsi],
;                   uint64 max_seq [rdx], uint64 batch_size [rcx])
; Returns 0 on success, <0 on error.
; ============================================================================
ik2_vk_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56                     ; 8B ret + 6 pushes (48B) + 56B = 112B -> 16B aligned

    mov     r12, rdi                    ; mmap_base
    mov     r13, rsi                    ; mmap_size
    mov     r14, rdx                    ; max_seq (total_ctx)
    mov     r15, rcx                    ; batch_size (n_slots)

    ; Validate pointers & header
    test    r12, r12
    jz      .err_args
    cmp     r13, IK2_HEADER_BYTES + IK2_N_PHYS_LAYERS * IK2_LD_SIZE
    jb      .err_args
    cmp     dword [r12 + IK2_HDR_MAGIC], IK2_MAGIC
    jne     .err_args
    cmp     dword [r12 + IK2_HDR_VERSION], IK2_VERSION
    jne     .err_args

    ; Sanitize max_seq & batch_size
    test    r14, r14
    jnz     .seq_ok
    mov     r14, IK2_FULL_CAP
.seq_ok:
    cmp     r14, IK2_FULL_CAP
    jbe     .seq_cap
    mov     r14, IK2_FULL_CAP
.seq_cap:
    test    r15, r15
    jnz     .bs_ok
    mov     r15, 1
.bs_ok:
    cmp     r15, IK2_MAX_BATCH
    jbe     .bs_cap
    mov     r15, IK2_MAX_BATCH
.bs_cap:

    ; Zero g_ik2 state
    lea     rbx, [g_ik2]
    ZERO_MEM rbx, IK2S_STRUCT_SIZE

    ; Populate host model pointers & header fields
    mov     [rbx + IK2S_MMAP_BASE], r12
    mov     [rbx + IK2S_MMAP_SIZE], r13
    mov     rax, [r12 + IK2_HDR_OFF_LAYER_TABLE]
    add     rax, r12
    mov     [rbx + IK2S_LAYER_DESCS], rax

    mov     rax, [r12 + IK2_HDR_OFF_WEIGHTS_GPU]
    add     rax, r12
    mov     [rbx + IK2S_GPU_SRC_PTR], rax
    mov     rax, [r12 + IK2_HDR_WEIGHTS_GPU_BYTES]
    mov     [rbx + IK2S_GPU_BYTES], rax

    mov     rax, [r12 + IK2_HDR_OFF_TOKEN_EMBD]
    add     rax, r12
    mov     [rbx + IK2S_EMB_HOST_PTR], rax
    mov     rax, IK2_VOCAB_SIZE * IK2_DIM * 2
    mov     [rbx + IK2S_EMB_HOST_BYTES], rax

    mov     rax, [r12 + IK2_HDR_OFF_MOE_EXPERTS]
    add     rax, r12
    mov     [rbx + IK2S_EXP_HOST_PTR], rax
    mov     rax, IK2_N_PHYS_LAYERS * IK2_N_EXPERTS
    imul    rax, IK2_EXP_STRIDE_B
    mov     [rbx + IK2S_EXP_HOST_BYTES], rax

    mov     [rbx + IK2S_N_SLOTS], r15
    mov     [rbx + IK2S_TOTAL_CTX], r14

    ; cap_full = max_seq / batch_size (min 1)
    mov     rax, r14
    xor     edx, edx
    div     r15
    test    rax, rax
    jnz     .cap_ok
    mov     rax, 1
.cap_ok:
    mov     [rbx + IK2S_CAP_FULL], rax
    mov     rbp, rax                    ; rbp = cap_full

    ; Cache global offsets & float hyperparams from header
    mov     rax, [r12 + IK2_HDR_W_TOK_EMBD_NORM]
    mov     [rbx + IK2S_W_TOK_EMBD_NORM], rax
    mov     rax, [r12 + IK2_HDR_W_OUTPUT]
    mov     [rbx + IK2S_W_OUTPUT], rax
    mov     rax, [r12 + IK2_HDR_W_OUTPUT_NORM]
    mov     [rbx + IK2S_W_OUTPUT_NORM], rax
    mov     rax, [r12 + IK2_HDR_W_OUTPUT_RES_Q]
    mov     [rbx + IK2S_W_OUTPUT_RES_Q], rax

    mov     eax, [r12 + IK2_HDR_RMS_EPS]
    mov     [rbx + IK2S_RMS_EPS], eax
    mov     eax, [r12 + IK2_HDR_EXP_W_SCALE]
    mov     [rbx + IK2S_EXP_W_SCALE], eax
    mov     eax, [r12 + IK2_HDR_SITU_BETA]
    mov     [rbx + IK2S_SITU_BETA], eax
    mov     eax, [r12 + IK2_HDR_SITU_LIN_BETA]
    mov     [rbx + IK2S_SITU_LIN_BETA], eax
    mov     eax, [r12 + IK2_HDR_SOFTCAP]
    mov     [rbx + IK2S_SOFTCAP], eax
    mov     eax, [r12 + IK2_HDR_QK_CLIP]
    mov     [rbx + IK2S_QK_CLIP], eax
    mov     eax, [r12 + IK2_HDR_REL_CLIP]
    mov     [rbx + IK2S_REL_CLIP], eax
    mov     eax, [r12 + IK2_HDR_LOG_SCALE_ALPHA]
    mov     [rbx + IK2S_LOG_SCALE_ALPHA], eax
    mov     eax, [r12 + IK2_HDR_FLAGS]
    mov     [rbx + IK2S_HDR_FLAGS_CACHE], eax
    mov     eax, [r12 + IK2_HDR_EOS_ID]
    mov     [rbx + IK2S_EOS_ID], eax
    mov     eax, [r12 + IK2_HDR_N_PHYS_LAYERS]
    mov     [rbx + IK2S_N_PHYS_LAYERS], eax
    mov     eax, [r12 + IK2_HDR_N_EFF_LAYERS]
    mov     [rbx + IK2S_N_EFF_LAYERS], eax
    mov     dword [rbx + IK2S_CONV_SLOT_FLOATS], IK2_CONV_STATE_FLOATS

    ; KV cache geometry (288 u32/tok, 40 SWA + 8 FULL effective layers)
    mov     rax, IK2_SWA_CAP * 288
    mov     [rbx + IK2S_SWA_SEQ_STRIDE_W], rax
    imul    rcx, rbp, 288
    mov     [rbx + IK2S_FULL_SEQ_STRIDE_W], rcx

    ; full_kv_base_w = 40 * n_slots * swa_seq_stride_w
    imul    r8, r15, 40
    imul    r8, rax
    mov     [rbx + IK2S_FULL_KV_BASE_W], r8

    ; kv_total_bytes = (full_kv_base_w + 8 * n_slots * full_seq_stride_w) * 4
    imul    r9, r15, 8
    imul    r9, rcx
    add     r9, r8
    shl     r9, 2
    mov     [rbx + IK2S_KV_TOTAL_BYTES], r9

    ; Precompute g_kv_layer_off_w[0..47] (word offset in kv_buf for each effective layer il)
    ; il -> ip: il < 24 ? il : 6 + (il - 24) % 12
    xor     r10d, r10d                  ; il = 0..47
    xor     r11d, r11d                  ; swa_idx = 0..39
    xor     ebp, ebp                    ; full_idx = 0..7
    mov     r8, [rbx + IK2S_LAYER_DESCS]
    lea     r9, [g_kv_layer_off_w]
.kv_tab_loop:
    mov     eax, r10d
    cmp     eax, 24
    jb      .kv_ip_ready
    sub     eax, 24
    cmp     eax, 12
    jb      .kv_ip_add6
    sub     eax, 12
.kv_ip_add6:
    add     eax, 6
.kv_ip_ready:
    imul    rax, IK2_LD_SIZE
    mov     edx, [r8 + rax + IK2_LD_FLAGS]
    test    edx, IK2_LFLAG_IS_FULL
    jnz     .kv_is_full
    ; SWA: swa_idx * n_slots * swa_seq_stride_w
    mov     eax, r11d
    imul    rax, r15
    imul    rax, [rbx + IK2S_SWA_SEQ_STRIDE_W]
    mov     [r9 + r10 * 4], eax
    inc     r11d
    jmp     .kv_tab_next
.kv_is_full:
    ; FULL: full_kv_base_w + full_idx * n_slots * full_seq_stride_w
    mov     eax, ebp
    imul    rax, r15
    imul    rax, [rbx + IK2S_FULL_SEQ_STRIDE_W]
    add     rax, [rbx + IK2S_FULL_KV_BASE_W]
    mov     [r9 + r10 * 4], eax
    inc     ebp
.kv_tab_next:
    inc     r10d
    cmp     r10d, IK2_N_EFF_LAYERS
    jb      .kv_tab_loop

    ; Dynamic arena_buf size: ARENA_BASE_BYTES + n_slots * ARENA_CONV_BYTES_PER_STREAM
    imul    rax, r15, ARENA_CONV_BYTES_PER_STREAM
    mov     [rbx + IK2S_CONV_STATE_BYTES], rax
    add     rax, ARENA_BASE_BYTES
    mov     [rbx + IK2S_ARENA_TOTAL_BYTES], rax

    ; Dynamic Strata hot expert cache slot count:
    ; strata_slots = floor((IK2_VRAM_BUDGET_BYTES - (weights + arena + kv)) / IK2_EXP_STRIDE_B)
    mov     rcx, [rbx + IK2S_GPU_BYTES]
    add     rcx, [rbx + IK2S_ARENA_TOTAL_BYTES]
    add     rcx, [rbx + IK2S_KV_TOTAL_BYTES]
    mov     rax, IK2_VRAM_BUDGET_BYTES
    sub     rax, rcx
    jc      .strata_min
    xor     edx, edx
    mov     rcx, IK2_EXP_STRIDE_B
    div     rcx
    cmp     rax, IK2_MAX_STRATA_SLOTS
    jbe     .strata_check_min
    mov     rax, IK2_MAX_STRATA_SLOTS
.strata_check_min:
    cmp     rax, IK2_MIN_STRATA_SLOTS
    jae     .strata_ok
.strata_min:
    mov     rax, IK2_MIN_STRATA_SLOTS
.strata_ok:
    mov     [rbx + IK2S_STRATA_SLOTS], rax
    imul    rax, IK2_EXP_STRIDE_B
    mov     [rbx + IK2S_STRATA_BYTES], rax

    ; Account total device VRAM
    mov     rax, [rbx + IK2S_GPU_BYTES]
    add     rax, [rbx + IK2S_ARENA_TOTAL_BYTES]
    add     rax, [rbx + IK2S_KV_TOTAL_BYTES]
    add     rax, [rbx + IK2S_STRATA_BYTES]
    mov     [rbx + IK2S_VRAM_TOTAL_BYTES], rax

    ; 1. Initialize shared Vulkan 1.3 runtime
    mov     rdi, rbx
    call    vkrt_init
    test    rax, rax
    js      .fail

    ; 2. Allocate 4 command buffers (PREFILL=main, DEC_B1=moe, DEC_B4=post, DEC_B8=aux)
    mov     rdi, rbx
    mov     esi, 4
    lea     rdx, [rbx + IK2S_CMD_PREFILL]
    call    vkrt_alloc_cmd_bufs
    test    rax, rax
    js      .fail

    ; 3. Create Vulkan buffers
    ; 3a. Binding 0: weights_buf (DEVICE_LOCAL)
    mov     rdi, rbx
    mov     rsi, [rbx + IK2S_GPU_BYTES]
    mov     edx, VK_BUF_USAGE_WEIGHTS
    mov     ecx, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
    lea     r8, [rbx + IK2S_WEIGHTS_BUF]
    lea     r9, [rbx + IK2S_WEIGHTS_MEM]
    call    vkrt_create_buffer
    test    rax, rax
    js      .fail

    ; 3b. Binding 1: arena_buf (DEVICE_LOCAL)
    mov     rdi, rbx
    mov     rsi, [rbx + IK2S_ARENA_TOTAL_BYTES]
    mov     edx, VK_BUF_USAGE_ARENA
    mov     ecx, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
    lea     r8, [rbx + IK2S_ARENA_BUF]
    lea     r9, [rbx + IK2S_ARENA_MEM]
    call    vkrt_create_buffer
    test    rax, rax
    js      .fail

    ; 3c. Binding 2: readback_buf (HOST_VISIBLE | HOST_COHERENT, STORAGE|SRC|DST)
    mov     rdi, rbx
    ; Prefer HOST_VISIBLE | HOST_COHERENT | HOST_CACHED (0x000E) for fast CPU reads
    mov     qword [rbx + IK2S_READBACK_PTR], 0
    mov     rsi, RB_TOTAL_BYTES
    mov     edx, VK_BUF_USAGE_ARENA
    mov     ecx, 0x0000000E
    lea     r8, [rbx + IK2S_READBACK_BUF]
    lea     r9, [rbx + IK2S_READBACK_MEM]
    call    vkrt_create_buffer
    test    rax, rax
    jns     .rb_map
    mov     rdi, rbx
    mov     rsi, RB_TOTAL_BYTES
    mov     edx, VK_BUF_USAGE_ARENA
    mov     ecx, VK_MEMORY_HOST_VIS_COH
    lea     r8, [rbx + IK2S_READBACK_BUF]
    lea     r9, [rbx + IK2S_READBACK_MEM]
    call    vkrt_create_buffer
    test    rax, rax
    js      .fail
.rb_map:
    mov     rdi, [rbx + VKCTX_DEVICE]
    mov     rsi, [rbx + IK2S_READBACK_MEM]
    xor     edx, edx
    mov     rcx, VK_WHOLE_SIZE
    xor     r8d, r8d
    lea     r9, [rbx + IK2S_READBACK_PTR]
    call    vkMapMemory wrt ..plt
    test    eax, eax
    jnz     .fail

    ; 3d. Binding 3: kv_buf (DEVICE_LOCAL)
    mov     rdi, rbx
    mov     rsi, [rbx + IK2S_KV_TOTAL_BYTES]
    mov     edx, VK_BUF_USAGE_KV
    mov     ecx, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
    lea     r8, [rbx + IK2S_KV_BUF]
    lea     r9, [rbx + IK2S_KV_MEM]
    call    vkrt_create_buffer
    test    rax, rax
    js      .fail

    ; 3e. Binding 4: expert_cache_buf (DEVICE_LOCAL, Strata hot cache)
    mov     rdi, rbx
    mov     rsi, [rbx + IK2S_STRATA_BYTES]
    mov     edx, VK_BUF_USAGE_WEIGHTS
    mov     ecx, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
    lea     r8, [rbx + IK2S_EXP_CACHE_BUF]
    lea     r9, [rbx + IK2S_EXP_CACHE_MEM]
    call    vkrt_create_buffer
    test    rax, rax
    js      .fail

    ; 3f. Persistent 16 MiB staging_buf (HOST_VISIBLE | HOST_COHERENT, SRC|DST)
    mov     rdi, rbx
    mov     rsi, IK2_STAGING_BYTES
    mov     edx, VK_BUF_USAGE_XFER
    lea     rcx, [rbx + IK2S_STAGING_BUF]
    lea     r8, [rbx + IK2S_STAGING_MEM]
    lea     r9, [rbx + IK2S_STAGING_PTR]
    call    vkrt_create_mapped_buffer
    test    rax, rax
    js      .fail

    ; 4. Upload dense weights_buf in <= 64 MiB chunks
    mov     rdi, rbx
    mov     rsi, [rbx + IK2S_CMD_PREFILL]
    mov     rdx, [rbx + IK2S_WEIGHTS_BUF]
    xor     ecx, ecx
    mov     r8, [rbx + IK2S_GPU_SRC_PTR]
    mov     r9, [rbx + IK2S_GPU_BYTES]
    call    vkrt_upload_chunked
    test    rax, rax
    js      .fail

    ; 5. Descriptor set (5 bindings: 0=weights, 1=arena, 2=readback, 3=kv, 4=expert_cache)
    mov     rax, [rbx + IK2S_WEIGHTS_BUF]
    mov     [rsp + 0], rax
    mov     rax, [rbx + IK2S_ARENA_BUF]
    mov     [rsp + 8], rax
    mov     rax, [rbx + IK2S_READBACK_BUF]
    mov     [rsp + 16], rax
    mov     rax, [rbx + IK2S_KV_BUF]
    mov     [rsp + 24], rax
    mov     rax, [rbx + IK2S_EXP_CACHE_BUF]
    mov     [rsp + 32], rax

    mov     rdi, rbx
    mov     rsi, rsp
    mov     edx, IK2_NUM_BINDINGS
    lea     rcx, [rbx + IK2S_DSL]
    lea     r8, [rbx + IK2S_DPOOL]
    lea     r9, [rbx + IK2S_DSET]
    call    vkrt_setup_descriptors
    test    rax, rax
    js      .fail

    ; 6. Pipeline layout (1 DSL, 64B push constants)
    mov     rdi, rbx
    mov     rsi, [rbx + IK2S_DSL]
    mov     edx, IK2_PUSH_CONST_SIZE
    lea     rcx, [rbx + IK2S_PLAYOUT]
    call    vkrt_create_pipeline_layout
    test    rax, rax
    js      .fail

    ; 7. Create all 16 compute pipelines
    mov     rdi, rbx
    mov     rsi, [rbx + IK2S_PLAYOUT]
    lea     rdx, [ik2_spv_table]
    mov     ecx, P_COUNT
    lea     r8, [rbx + IK2S_PIPELINES]
    call    vkrt_create_pipelines
    test    rax, rax
    js      .fail

    ; 8. Initialize Strata CLOCK-2bit tables in .bss
    call    ik2_strata_reset

    ; 9. Zero KV cache & ShortConv recurrent state
    call    ik2_vk_reset_kv
    test    rax, rax
    js      .fail

    ; 10. Initialize 4-thread CPU MoE worker pool
    mov     edi, IK2_CPU_THREADS
    call    ik2_cpu_pool_init
    test    rax, rax
    js      .fail

    xor     eax, eax
    jmp     .done

.err_args:
    mov     rax, -2
    jmp     .done
.fail:
    call    ik2_vk_free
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
; void ik2_vk_free(void)
; Tears down CPU pool and all Vulkan resources in reverse order.
; ============================================================================
ik2_vk_free:
    push    rbx
    push    r12
    sub     rsp, 8                      ; 16B aligned

    call    ik2_cpu_pool_free

    lea     rbx, [g_ik2]
    mov     r12, [rbx + VKCTX_DEVICE]
    test    r12, r12
    jz      .free_ctx

    mov     rdi, r12
    call    vkDeviceWaitIdle wrt ..plt

    ; Destroy 16 compute pipelines
    mov     rdi, rbx
    lea     rsi, [rbx + IK2S_PIPELINES]
    mov     edx, P_COUNT
    call    vkrt_destroy_pipelines

    ; Destroy pipeline layout
    mov     rsi, [rbx + IK2S_PLAYOUT]
    test    rsi, rsi
    jz      .no_playout
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyPipelineLayout wrt ..plt
    mov     qword [rbx + IK2S_PLAYOUT], 0
.no_playout:

    ; Destroy descriptor pool
    mov     rsi, [rbx + IK2S_DPOOL]
    test    rsi, rsi
    jz      .no_dpool
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyDescriptorPool wrt ..plt
    mov     qword [rbx + IK2S_DPOOL], 0
    mov     qword [rbx + IK2S_DSET], 0
.no_dpool:

    ; Destroy descriptor set layout
    mov     rsi, [rbx + IK2S_DSL]
    test    rsi, rsi
    jz      .no_dsl
    mov     rdi, r12
    xor     edx, edx
    call    vkDestroyDescriptorSetLayout wrt ..plt
    mov     qword [rbx + IK2S_DSL], 0
.no_dsl:

    ; Destroy 6 buffers in reverse creation order
    mov     rdi, rbx
    lea     rsi, [rbx + IK2S_STAGING_BUF]
    lea     rdx, [rbx + IK2S_STAGING_MEM]
    lea     rcx, [rbx + IK2S_STAGING_PTR]
    call    vkrt_destroy_buffer

    mov     rdi, rbx
    lea     rsi, [rbx + IK2S_EXP_CACHE_BUF]
    lea     rdx, [rbx + IK2S_EXP_CACHE_MEM]
    xor     ecx, ecx
    call    vkrt_destroy_buffer

    mov     rdi, rbx
    lea     rsi, [rbx + IK2S_KV_BUF]
    lea     rdx, [rbx + IK2S_KV_MEM]
    xor     ecx, ecx
    call    vkrt_destroy_buffer

    mov     rdi, rbx
    lea     rsi, [rbx + IK2S_READBACK_BUF]
    lea     rdx, [rbx + IK2S_READBACK_MEM]
    lea     rcx, [rbx + IK2S_READBACK_PTR]
    call    vkrt_destroy_buffer

    mov     rdi, rbx
    lea     rsi, [rbx + IK2S_ARENA_BUF]
    lea     rdx, [rbx + IK2S_ARENA_MEM]
    xor     ecx, ecx
    call    vkrt_destroy_buffer

    mov     rdi, rbx
    lea     rsi, [rbx + IK2S_WEIGHTS_BUF]
    lea     rdx, [rbx + IK2S_WEIGHTS_MEM]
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
; int64 ik2_vk_reset_kv(void)
; Zeroes kv_buf and ARENA_CONV_STATE in arena_buf via vkCmdFillBuffer.
; ============================================================================
ik2_vk_reset_kv:
    push    rbx
    push    r12
    sub     rsp, 40                     ; 2 pushes + 40B -> 16B aligned

    lea     rbx, [g_ik2]
    mov     r12, [rbx + IK2S_CMD_DEC_B8] ; aux cmd buffer
    test    r12, r12
    jz      .fail

    mov     rdi, r12
    call    ik2_cmd_begin
    test    rax, rax
    js      .fail

    ; Zero kv_buf
    mov     rdi, r12
    mov     rsi, [rbx + IK2S_KV_BUF]
    xor     edx, edx
    mov     rcx, [rbx + IK2S_KV_TOTAL_BYTES]
    xor     r8d, r8d
    call    vkCmdFillBuffer wrt ..plt

    ; Zero ARENA_CONV_STATE
    mov     rdi, r12
    mov     rsi, [rbx + IK2S_ARENA_BUF]
    mov     rdx, ARENA_CONV_STATE * 4
    mov     rcx, [rbx + IK2S_CONV_STATE_BYTES]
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
    add     rsp, 40
    pop     r12
    pop     rbx
    ret

; ============================================================================
; void ik2_vk_get_stats(uint64 *ptr_stats [rdi])
; Writes [hits, misses, promotions, slots_total] as 4 uint64s.
; ============================================================================
ik2_vk_get_stats:
    test    rdi, rdi
    jz      .ret
    mov     rax, [g_strata_hits]
    mov     [rdi + 0], rax
    mov     rax, [g_strata_misses]
    mov     [rdi + 8], rax
    mov     rax, [g_strata_promotions]
    mov     [rdi + 16], rax
    lea     rcx, [g_ik2]
    mov     rax, [rcx + IK2S_STRATA_SLOTS]
    mov     [rdi + 24], rax
.ret:
    ret

; ============================================================================
; void ik2_vk_prof_reset(void)
; ============================================================================
ik2_vk_prof_reset:
    xor     eax, eax
    mov     [g_prof_pre_moe_ns], rax
    mov     [g_prof_cpu_miss_ns], rax
    mov     [g_prof_gpu_wait_ns], rax
    mov     [g_prof_promo_dma_ns], rax
    mov     [g_prof_lm_head_ns], rax
    mov     [g_prof_other_ns], rax
    ret

; ============================================================================
; void ik2_vk_prof_get(uint64 *out6 [rdi])
; ============================================================================
ik2_vk_prof_get:
    mov     rax, [g_prof_pre_moe_ns]
    mov     [rdi + 0], rax
    mov     rax, [g_prof_cpu_miss_ns]
    mov     [rdi + 8], rax
    mov     rax, [g_prof_gpu_wait_ns]
    mov     [rdi + 16], rax
    mov     rax, [g_prof_promo_dma_ns]
    mov     [rdi + 24], rax
    mov     rax, [g_prof_lm_head_ns]
    mov     [rdi + 32], rax
    mov     rax, [g_prof_other_ns]
    mov     [rdi + 40], rax
    ret

; ============================================================================
; Internal: void ik2_strata_reset(void)
; Clears Strata CLOCK-2bit metadata tables in .bss.
; ============================================================================
ik2_strata_reset:
    ; slot_table[24][128] = -1 (int16) -> 3072 * 2 = 6144 bytes = 0xFF
    lea     rdi, [g_slot_table]
    mov     eax, 0xFF
    mov     ecx, IK2_N_PHYS_LAYERS * IK2_N_EXPERTS * 2
    rep     stosb

    ; slot_owner[1024] = 0xFFFF (uint16) -> 2048 bytes = 0xFF
    lea     rdi, [g_slot_owner]
    mov     eax, 0xFF
    mov     ecx, IK2_MAX_STRATA_SLOTS * 2
    rep     stosb

    ; clock_bits[1024] = 0
    lea     rdi, [g_clock_bits]
    xor     eax, eax
    mov     ecx, IK2_MAX_STRATA_SLOTS
    rep     stosb

    ; miss_cnt[24][128] = 0 -> 3072 bytes
    lea     rdi, [g_miss_cnt]
    xor     eax, eax
    mov     ecx, IK2_N_PHYS_LAYERS * IK2_N_EXPERTS
    rep     stosb

    mov     dword [g_clock_hand], 0
    mov     dword [g_strata_slots_used], 0
    mov     qword [g_strata_hits], 0
    mov     qword [g_strata_misses], 0
    mov     qword [g_strata_promotions], 0
    mov     dword [g_pending_promo_cnt], 0
    ret

; ============================================================================
; Internal: uint32 ik2_strata_evict_and_assign(uint32 layer_phys [edi], uint32 exp_id [esi])
; CLOCK-2bit eviction + assignment. Returns allocated VRAM slot index in eax.
; ============================================================================
ik2_strata_evict_and_assign:
    push    rbx
    lea     rbx, [g_ik2]
    mov     r8d, [rbx + IK2S_STRATA_SLOTS] ; n_slots
    mov     ecx, [g_clock_hand]
    lea     r9, [g_clock_bits]
.scan:
    movzx   eax, byte [r9 + rcx]
    test    eax, eax
    jz      .found
    dec     eax
    mov     [r9 + rcx], al
    inc     ecx
    cmp     ecx, r8d
    jb      .scan
    xor     ecx, ecx
    jmp     .scan
.found:
    ; ecx = victim slot; advance clock_hand
    lea     edx, [ecx + 1]
    cmp     edx, r8d
    jb      .hand_ok
    xor     edx, edx
.hand_ok:
    mov     [g_clock_hand], edx

    ; Clear previous owner in slot_table if occupied; else count newly filled slot
    lea     r10, [g_slot_owner]
    movzx   eax, word [r10 + rcx * 2]
    cmp     eax, 0xFFFF
    jne     .evict_old_owner
    inc     dword [g_strata_slots_used]
    jmp     .no_old_owner
.evict_old_owner:
    lea     r11, [g_slot_table]
    mov     word [r11 + rax * 2], -1
.no_old_owner:
    ; Assign new owner = (layer_phys << 7) | exp_id
    mov     eax, edi
    shl     eax, 7
    or      eax, esi
    mov     [r10 + rcx * 2], ax
    lea     r11, [g_slot_table]
    mov     [r11 + rax * 2], cx
    mov     byte [r9 + rcx], 1          ; initial CLOCK refcount = 1
    ; Reset miss_cnt[layer_phys][exp_id] upon promotion
    lea     r11, [g_miss_cnt]
    mov     byte [r11 + rax], 0
    inc     qword [g_strata_promotions]

    mov     eax, ecx
    pop     rbx
    ret

; ============================================================================
; Internal: int64 ik2_cmd_begin(VkCommandBuffer cmd [rdi])
; Resets cmd and begins recording with ONE_TIME_SUBMIT_BIT.
; ============================================================================
ik2_cmd_begin:
    push    rbx
    sub     rsp, 32                     ; 1 push + 32B -> 16B aligned
    mov     rbx, rdi

    xor     esi, esi
    call    vkResetCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .fail

    ZERO_MEM rsp, VK_CMD_BUF_BI_SIZE
    mov     dword [rsp + VK_CMD_BUF_BI_STYPE], VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
    mov     dword [rsp + VK_CMD_BUF_BI_FLAGS], VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    mov     rdi, rbx
    mov     rsi, rsp
    call    vkBeginCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .fail

    ; Bind descriptor set 0 once for all dispatches in this CB
    lea     rax, [g_ik2]
    mov     rdi, rbx                    ; cmd
    mov     esi, VK_PIPELINE_BIND_POINT_COMPUTE
    mov     rdx, [rax + IK2S_PLAYOUT]
    xor     ecx, ecx                    ; firstSet = 0
    mov     r8d, 1                      ; descriptorSetCount = 1
    lea     r9, [rax + IK2S_DSET]       ; pDescriptorSets
    sub     rsp, 16
    mov     qword [rsp + 0], 0          ; dynamicOffsetCount = 0
    mov     qword [rsp + 8], 0          ; pDynamicOffsets = NULL
    call    vkCmdBindDescriptorSets wrt ..plt
    add     rsp, 16

    xor     eax, eax
    jmp     .done
.fail:
    mov     rax, -1
.done:
    add     rsp, 32
    pop     rbx
    ret

; ============================================================================
; Internal: void ik2_cmd_copy(VkCommandBuffer cmd [rdi], VkBuffer src [rsi],
;                             uint64 src_off [rdx], VkBuffer dst [rcx],
;                             uint64 dst_off [r8], uint64 size [r9])
; ============================================================================
ik2_cmd_copy:
    sub     rsp, 40                     ; 24B VkBufferCopy + 16B align
    mov     [rsp + VK_BUF_COPY_SRC_OFF], rdx
    mov     [rsp + VK_BUF_COPY_DST_OFF], r8
    mov     [rsp + VK_BUF_COPY_COPY_SIZE], r9
    ; vkCmdCopyBuffer(cmd, src, dst, 1, &region)
    mov     rdx, rcx                    ; dst
    mov     ecx, 1                      ; regionCount
    mov     r8, rsp                     ; pRegions
    call    vkCmdCopyBuffer wrt ..plt
    add     rsp, 40
    ret

; ============================================================================
; Internal: void ik2_flush_pending_promos(VkCommandBuffer cmd [rdi])
; Emits vkCmdCopyBuffer(staging_buf -> expert_cache_buf) for all queued
; Strata promotions in g_pending_promos and resets g_pending_promo_cnt = 0.
; Caller must emit a TRANSFER_WRITE -> SHADER_READ barrier afterwards.
; ============================================================================
ik2_flush_pending_promos:
    mov     eax, [g_pending_promo_cnt]
    test    eax, eax
    jz      .ret_fast
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8                      ; 4 pushes + 8B -> 16B aligned
    mov     r14, rdi                    ; cmd
    lea     rbx, [g_ik2]
    mov     r13d, eax                   ; count
    xor     r12d, r12d                  ; idx = 0
.lp:
    cmp     r12d, r13d
    jae     .done
    mov     rax, r12
    shl     rax, 5                      ; * PPROMO_STRIDE (32)
    lea     r10, [g_pending_promos]
    add     r10, rax
    mov     rdi, r14                    ; cmd
    mov     rsi, [rbx + IK2S_STAGING_BUF]
    mov     rdx, [r10 + PPROMO_STAGING_OFF]
    mov     rcx, [rbx + IK2S_EXP_CACHE_BUF]
    mov     r8,  [r10 + PPROMO_DST_OFF]
    mov     r9,  [r10 + PPROMO_SIZE]
    call    ik2_cmd_copy
    inc     r12d
    jmp     .lp
.done:
    mov     dword [g_pending_promo_cnt], 0
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
.ret_fast:
    ret

; ============================================================================
; Internal: void ik2_dispatch(VkCommandBuffer cmd [rdi], uint32 pipe_idx [esi],
;                             const void *pc [rdx], uint32 pc_bytes [ecx],
;                             uint32 gx [r8d], uint32 gy [r9d])
; Binds pipeline, pushes constants, dispatches (gx, gy, 1), and inserts
; a compute->compute memory barrier.
; ============================================================================
ik2_dispatch:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbx, rdi                    ; cmd
    mov     r12d, esi                   ; pipe_idx
    mov     r13, rdx                    ; pc
    mov     r14d, ecx                   ; pc_bytes
    mov     r15d, r8d                   ; gx
    push    r9                          ; save gy
    sub     rsp, 8                      ; align stack to 16B (entry rsp%16==8, 6 pushes + 8B)

    ; vkCmdBindPipeline(cmd, COMPUTE, g_ik2.pipelines[pipe_idx])
    lea     rax, [g_ik2]
    mov     rdi, rbx
    mov     esi, VK_PIPELINE_BIND_POINT_COMPUTE
    mov     rdx, [rax + IK2S_PIPELINES + r12 * 8]
    call    vkCmdBindPipeline wrt ..plt

    ; vkCmdPushConstants(cmd, playout, COMPUTE_BIT, 0, pc_bytes, pc)
    lea     rax, [g_ik2]
    mov     rdi, rbx
    mov     rsi, [rax + IK2S_PLAYOUT]
    mov     edx, VK_SHADER_STAGE_COMPUTE_BIT
    xor     ecx, ecx
    mov     r8d, r14d
    mov     r9, r13
    call    vkCmdPushConstants wrt ..plt

    ; vkCmdDispatch(cmd, gx, gy, 1)
    mov     rdi, rbx
    mov     esi, r15d
    mov     edx, [rsp + 8]              ; gy
    mov     ecx, 1
    call    vkCmdDispatch wrt ..plt

    ; Compute barrier
    mov     rdi, rbx
    call    vkrt_barrier_compute

    add     rsp, 8
    pop     r9
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; Internal: void ik2_dispatch_q4_gemm(VkCommandBuffer cmd [rdi], uint32 w_off [esi],
;                                     uint32 x_off [edx], uint32 y_off [ecx],
;                                     uint32 N [r8d], uint32 K [r9d],
;                                     uint32 B [rsp+8])
; Selects B1 / B4 / B8 pipeline, computes grid x, dispatches + barrier.
; ============================================================================
ik2_dispatch_q4_gemm:
    mov     eax, [rsp + 8]              ; B
    push    rbx
    push    r12
    sub     rsp, 40                     ; 2 pushes + 40B -> 16B aligned (32B PC + 8B pad)

    mov     rbx, rdi                    ; cmd
    mov     [rsp + 0], esi              ; w_off
    mov     [rsp + 4], edx              ; x_off
    mov     [rsp + 8], ecx              ; y_off
    mov     [rsp + 12], r8d             ; N
    mov     [rsp + 16], r9d             ; K
    mov     [rsp + 20], eax             ; batch = B
    mov     [rsp + 24], r9d             ; x_stride = K
    mov     [rsp + 28], r8d             ; y_stride = N

    cmp     eax, 1
    jbe     .use_b1
    cmp     eax, 4
    jbe     .use_b4
    ; B = 5..8 -> P_Q4_GEMM_B8 (16 rows/WG)
    mov     esi, P_Q4_GEMM_B8
    lea     r8d, [r8d + 15]
    shr     r8d, 4
    jmp     .go
.use_b4:
    ; B = 2..4 -> P_Q4_GEMM_B4 (32 rows/WG)
    mov     esi, P_Q4_GEMM_B4
    lea     r8d, [r8d + 31]
    shr     r8d, 5
    jmp     .go
.use_b1:
    ; B = 1 -> P_Q4_GEMM_B1 (16 rows/WG)
    mov     esi, P_Q4_GEMM_B1
    lea     r8d, [r8d + 15]
    shr     r8d, 4
.go:
    mov     rdi, rbx
    mov     rdx, rsp
    mov     ecx, 32
    mov     r9d, 1
    call    ik2_dispatch

    add     rsp, 40
    pop     r12
    pop     rbx
    ret

; ============================================================================
; Internal: void ik2_dispatch_rmsnorm(VkCommandBuffer cmd [rdi], uint32 in_off [esi],
;                                     uint32 out_off [edx], uint32 w_off [ecx],
;                                     uint32 B [r8d])
; Dispatches vk_rmsnorm (dim=2304, mode=0, eps=g_ik2.rms_eps).
; ============================================================================
ik2_dispatch_rmsnorm:
    sub     rsp, 56                     ; 40B PC + 16B align
    lea     rax, [g_ik2]
    mov     [rsp + 0], esi              ; in_f_off
    mov     [rsp + 4], edx              ; out_f_off
    mov     [rsp + 8], ecx              ; w_f_off
    mov     dword [rsp + 12], IK2_DIM   ; dim = 2304
    mov     [rsp + 16], r8d             ; batch
    mov     dword [rsp + 20], 0         ; mode = 0 (write)
    mov     r9d, [rax + IK2S_RMS_EPS]
    mov     [rsp + 24], r9d             ; eps
    mov     dword [rsp + 28], 0         ; scalar
    mov     dword [rsp + 32], 0         ; w2_f_off
    mov     dword [rsp + 36], 0         ; xn_f_off

    mov     esi, P_RMSNORM
    mov     rdx, rsp
    mov     ecx, 40
    mov     r9d, 1
    call    ik2_dispatch                ; gx = r8d = B, gy = 1

    add     rsp, 56
    ret

; ============================================================================
; Internal: void ik2_dispatch_f32_gemv(VkCommandBuffer cmd [rdi], uint32 w_off [esi],
;                                      uint32 x_off [edx], uint32 y_off [ecx],
;                                      uint32 N [r8d], uint32 B [r9d])
; Dispatches ik2_f32_gemv (K=2304, dispatch=(N, B, 1)).
; ============================================================================
ik2_dispatch_f32_gemv:
    sub     rsp, 40                     ; 32B PC + 8B align
    mov     [rsp + 0], esi              ; w_off
    mov     [rsp + 4], edx              ; x_off
    mov     [rsp + 8], ecx              ; y_off
    mov     [rsp + 12], r8d             ; N
    mov     dword [rsp + 16], IK2_DIM   ; K = 2304
    mov     [rsp + 20], r9d             ; batch = B
    mov     dword [rsp + 24], IK2_DIM   ; x_stride = 2304
    mov     [rsp + 28], r8d             ; y_stride = N

    mov     esi, P_F32_GEMV
    mov     rdx, rsp
    mov     ecx, 32
    ; gx = r8d = N, gy = r9d = B
    call    ik2_dispatch

    add     rsp, 40
    ret

; ============================================================================
; Internal: void ik2_dispatch_loop_ctrl(VkCommandBuffer cmd [rdi], uint32 w_down [esi],
;                                       uint32 w_fg [edx], uint32 cur_off [ecx],
;                                       uint32 msg_off [r8d], uint32 out_off [r9d],
;                                       uint32 B [rsp+8])
; Runs ik2_loop_ctrl mode 0 (down-64) + mode 1 (fg+tanh+blend).
; ============================================================================
ik2_dispatch_loop_ctrl:
    mov     eax, [rsp + 8]              ; B
    push    rbx
    push    r12
    push    r13
    sub     rsp, 48                     ; 3 pushes + 48B -> 16B aligned (40B PC + 8B pad)

    mov     rbx, rdi                    ; cmd
    mov     r12d, edx                   ; w_fg
    mov     r13d, eax                   ; B

    lea     r10, [g_ik2]
    mov     r11d, [r10 + IK2S_RMS_EPS]

    ; Mode 0: down-64 (dispatch: 64, B, 1)
    mov     [rsp + 0], esi              ; w_off = w_down
    mov     [rsp + 4], ecx              ; cur_off
    mov     [rsp + 8], r8d              ; msg_off
    mov     dword [rsp + 12], ARENA_CTRL_H ; h_off
    mov     [rsp + 16], r9d             ; out_off
    mov     dword [rsp + 20], IK2_DIM   ; dim = 2304
    mov     dword [rsp + 24], IK2_LOOP_RANK ; rank = 64
    mov     [rsp + 28], r13d            ; batch = B
    mov     dword [rsp + 32], 0         ; mode = 0
    mov     [rsp + 36], r11d            ; eps

    mov     rdi, rbx
    mov     esi, P_LOOP_CTRL
    mov     rdx, rsp
    mov     ecx, 40
    mov     r8d, IK2_LOOP_RANK          ; gx = 64
    mov     r9d, r13d                   ; gy = B
    call    ik2_dispatch

    ; Mode 1: fg + tanh + blend (dispatch: 36, B, 1)
    mov     [rsp + 0], r12d             ; w_off = w_fg
    mov     dword [rsp + 32], 1         ; mode = 1

    mov     rdi, rbx
    mov     esi, P_LOOP_CTRL
    mov     rdx, rsp
    mov     ecx, 40
    mov     r8d, (IK2_DIM + 63) / 64    ; gx = 36
    mov     r9d, r13d                   ; gy = B
    call    ik2_dispatch

    add     rsp, 48
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; Internal: void ik2_cpu_vec_add(float *dst [rdi], const float *a [rsi],
;                                const float *b [rdx], uint64 n_floats [rcx])
; Strict AVX1 (256-bit FP vmovups + vaddps, multiple of 8 floats).
; ============================================================================
ik2_cpu_vec_add:
    xor     eax, eax
.loop32:
    lea     r8, [rax + 32]
    cmp     r8, rcx
    ja      .loop8
    vmovups ymm0, [rsi + rax * 4]
    vmovups ymm1, [rsi + rax * 4 + 32]
    vmovups ymm2, [rsi + rax * 4 + 64]
    vmovups ymm3, [rsi + rax * 4 + 96]
    vaddps  ymm0, ymm0, [rdx + rax * 4]
    vaddps  ymm1, ymm1, [rdx + rax * 4 + 32]
    vaddps  ymm2, ymm2, [rdx + rax * 4 + 64]
    vaddps  ymm3, ymm3, [rdx + rax * 4 + 96]
    vmovups [rdi + rax * 4], ymm0
    vmovups [rdi + rax * 4 + 32], ymm1
    vmovups [rdi + rax * 4 + 64], ymm2
    vmovups [rdi + rax * 4 + 96], ymm3
    add     rax, 32
    jmp     .loop32
.loop8:
    lea     r8, [rax + 8]
    cmp     r8, rcx
    ja      .done
    vmovups ymm0, [rsi + rax * 4]
    vaddps  ymm0, ymm0, [rdx + rax * 4]
    vmovups [rdi + rax * 4], ymm0
    add     rax, 8
    jmp     .loop8
.done:
    vzeroupper
    ret

; ============================================================================
; Internal: int64 ik2_submit_async(VkCommandBuffer cmd [rdi])
; Resets fence and submits cmd WITHOUT waiting (for GPU-hits || CPU-misses).
; ============================================================================
ik2_submit_async:
    push    rbx
    push    r12
    sub     rsp, 88                     ; 2 pushes + 88B -> 16B aligned (72B SubmitInfo + 8B cmd + 8B pad)

    lea     rbx, [g_ik2]
    mov     r12, rdi
    mov     [rsp + 72], r12

    ; vkResetFences(device, 1, &fence)
    mov     rdi, [rbx + VKCTX_DEVICE]
    mov     esi, 1
    lea     rdx, [rbx + VKCTX_FENCE]
    call    vkResetFences wrt ..plt
    test    eax, eax
    jnz     .fail

    ; VkSubmitInfo
    ZERO_MEM rsp, VK_SUBMIT_INFO_SIZE
    mov     dword [rsp + VK_SUBMIT_INFO_STYPE], VK_STRUCTURE_TYPE_SUBMIT_INFO
    mov     dword [rsp + VK_SUBMIT_INFO_CMD_COUNT], 1
    lea     rax, [rsp + 72]
    mov     [rsp + VK_SUBMIT_INFO_P_CMDS], rax

    ; vkQueueSubmit(queue, 1, &si, fence)
    mov     rdi, [rbx + VKCTX_QUEUE]
    mov     esi, 1
    mov     rdx, rsp
    mov     rcx, [rbx + VKCTX_FENCE]
    call    vkQueueSubmit wrt ..plt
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
; Internal: int64 ik2_wait_fence(void)
; Waits indefinitely on g_ik2.vkctx.fence.
; ============================================================================
ik2_wait_fence:
    sub     rsp, 8
    lea     rax, [g_ik2]
    mov     rdi, [rax + VKCTX_DEVICE]
    mov     esi, 1
    lea     rdx, [rax + VKCTX_FENCE]
    mov     ecx, 1                      ; waitAll = VK_TRUE
    mov     r8, VK_TIMEOUT_INF
    call    vkWaitForFences wrt ..plt
    add     rsp, 8
    test    eax, eax
    jnz     .fail
    xor     eax, eax
    ret
.fail:
    mov     rax, -1
    ret

; ============================================================================
; Internal: int64 ik2_run_layer(uint32 il [edi], uint32 ip [esi],
;                               uint32 has_msg [edx], uint32 B [ecx])
; Executes one complete Inkling-2-Mini effective layer (Attention + AttnRes +
; LoopCtrl + ShortConv + RelGQA + Strata MoE overlap + FFN ShortConv + Residual).
; Invariant on entry: RB_CUR_CPU holds current hidden state `cur` [B, 2304],
;                     g_cur_n_blocks holds current `n_blocks` (0..4).
; Invariant on exit:  RB_CUR_CPU holds updated layer output `cur` [B, 2304],
;                     g_cur_n_blocks updated if ip % 6 == 0.
; ============================================================================
ik2_run_layer:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Frame layout (168B; 8B ret + 6 pushes + 168B = 224B -> 16B aligned):
    ;   [rsp +  0 ..  63] : push_constant scratch (64 B)
    ;   [rsp + 64]        : uint32 il
    ;   [rsp + 68]        : uint32 ip
    ;   [rsp + 72]        : uint32 has_msg
    ;   [rsp + 76]        : uint32 B
    ;   [rsp + 80]        : uint32 lflags
    ;   [rsp + 84]        : uint32 conv_il_base (ARENA_CONV_STATE + il * n_slots * 19968)
    ;   [rsp + 88]        : uint32 kv_layer_off_w
    ;   [rsp + 92]        : uint32 n_hits
    ;   [rsp + 96]        : uint32 n_misses
    ;   [rsp + 100]       : uint32 n_promos
    ;   [rsp + 104]       : uint64 x_bytes (B * 2304 * 4)
    ;   [rsp + 112]       : uint32 xn_q_off
    ;   [rsp + 116]       : uint32 xn_k_off
    ;   [rsp + 120]       : uint32 xn_v_off
    ;   [rsp + 124]       : uint32 pad
    ;   [rsp + 128 .. 143]: uint32 promo_exp_ids[4]
    ;   [rsp + 144 .. 159]: uint32 promo_slots[4]
    sub     rsp, 168

    lea     rbx, [g_ik2]
    mov     [rsp + 64], edi             ; il
    mov     [rsp + 68], esi             ; ip
    mov     [rsp + 72], edx             ; has_msg
    mov     [rsp + 76], ecx             ; B

    ; r15 = &LayerDesc[ip]
    mov     eax, esi
    imul    rax, IK2_LD_SIZE
    add     rax, [rbx + IK2S_LAYER_DESCS]
    mov     r15, rax
    mov     eax, [r15 + IK2_LD_FLAGS]
    mov     [rsp + 80], eax             ; lflags

    ; conv_il_base = ARENA_CONV_STATE + il * n_slots * 19968
    mov     eax, edi
    imul    rax, [rbx + IK2S_N_SLOTS]
    imul    rax, IK2_CONV_STATE_FLOATS
    add     eax, ARENA_CONV_STATE
    mov     [rsp + 84], eax

    ; kv_layer_off_w = g_kv_layer_off_w[il]
    lea     rax, [g_kv_layer_off_w]
    mov     eax, [rax + rdi * 4]
    mov     [rsp + 88], eax

    ; x_bytes = B * 2304 * 4
    mov     eax, ecx
    imul    rax, IK2_DIM * 4
    mov     [rsp + 104], rax

    call    sys_clock_ns
    mov     [g_prof_t0], rax

    ; r14 = cmd_main (IK2S_CMD_PREFILL)
    mov     r14, [rbx + IK2S_CMD_PREFILL]
    mov     rdi, r14
    call    ik2_cmd_begin
    test    rax, rax
    js      .fail

    ; 0. Flush any pending Strata DMA promotions from previous layer (staging_buf -> expert_cache_buf)
    mov     rdi, r14
    call    ik2_flush_pending_promos

    ; 1. Upload RB_CUR_CPU -> ARENA_X and copy ARENA_X -> ARENA_INPSA
    mov     rdi, r14
    mov     rsi, [rbx + IK2S_READBACK_BUF]
    mov     edx, RB_CUR_CPU_B
    mov     rcx, [rbx + IK2S_ARENA_BUF]
    mov     r8d, ARENA_X * 4
    mov     r9, [rsp + 104]
    call    ik2_cmd_copy

    mov     rdi, r14
    mov     rsi, [rbx + IK2S_READBACK_BUF]
    mov     edx, RB_CUR_CPU_B
    mov     rcx, [rbx + IK2S_ARENA_BUF]
    mov     r8d, ARENA_INPSA * 4
    mov     r9, [rsp + 104]
    call    ik2_cmd_copy

    mov     rdi, r14
    mov     esi, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     edx, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     ecx, VK_ACCESS_TRANSFER_WRITE_BIT
    mov     r8d, VK_ACCESS_SHADER_RW_BITS
    call    vkrt_barrier

    ; 2. If has_msg != 0 (pass 1 or 2 in core loop): compute 4 cross-pass messages
    ;    ARENA_MSGS[0..3] = mix(bank=[ARENA_BANK+0], cur=ARENA_BANK+18432, w_loop_msg_q)
    cmp     dword [rsp + 72], 0
    je      .skip_msg_mix

    mov     dword [rsp + 0], ARENA_BANK          ; blocks_off
    mov     dword [rsp + 4], IK2_MAX_BATCH * IK2_DIM ; block_stride = 18432
    mov     dword [rsp + 8], ARENA_BANK + 18432  ; cur_off = bank_out
    mov     eax, [r15 + IK2_LD_W_LOOP_MSG_Q]
    mov     [rsp + 12], eax                      ; q_off
    mov     dword [rsp + 16], ARENA_MSGS         ; out_off
    mov     dword [rsp + 20], 18432              ; out_q_stride
    mov     dword [rsp + 24], 1                  ; n_blocks = 1
    mov     dword [rsp + 28], 4                  ; n_q = 4
    mov     dword [rsp + 32], IK2_DIM            ; dim = 2304
    mov     eax, [rsp + 76]
    mov     [rsp + 36], eax                      ; batch = B
    mov     edx, [rbx + IK2S_RMS_EPS]
    mov     [rsp + 40], edx                      ; eps
    mov     dword [rsp + 44], F32_INV_SQRT_2304  ; inv_sqrt_d = 1/48

    mov     rdi, r14
    mov     esi, P_ATTNRES_MIX
    mov     rdx, rsp
    mov     ecx, 48
    mov     r8d, eax                             ; gx = B
    mov     r9d, 1
    call    ik2_dispatch

.skip_msg_mix:
    ; 3. Attention input AttnRes Mix (if HAS_ATTN_RES_Q)
    test    dword [rsp + 80], IK2_LFLAG_HAS_ATTN_RES_Q
    jz      .no_attn_res_mix

    mov     dword [rsp + 0], ARENA_BLOCKS        ; blocks_off
    mov     dword [rsp + 4], 18432               ; block_stride
    mov     dword [rsp + 8], ARENA_X             ; cur_off
    mov     eax, [r15 + IK2_LD_W_ATTN_RES_Q]
    mov     [rsp + 12], eax                      ; q_off
    mov     dword [rsp + 16], ARENA_MIX_Q        ; out_off
    mov     dword [rsp + 20], 18432              ; out_q_stride
    mov     eax, [g_cur_n_blocks]
    mov     [rsp + 24], eax                      ; n_blocks
    mov     eax, 1
    test    dword [rsp + 80], IK2_LFLAG_IS_FULL
    jz      .attn_mix_nq_ok
    mov     eax, 3
.attn_mix_nq_ok:
    mov     [rsp + 28], eax                      ; n_q (1 SWA, 3 FULL)
    mov     dword [rsp + 32], IK2_DIM
    mov     eax, [rsp + 76]
    mov     [rsp + 36], eax
    mov     edx, [rbx + IK2S_RMS_EPS]
    mov     [rsp + 40], edx
    mov     dword [rsp + 44], F32_INV_SQRT_2304

    mov     rdi, r14
    mov     esi, P_ATTNRES_MIX
    mov     rdx, rsp
    mov     ecx, 48
    mov     r8d, eax
    mov     r9d, 1
    call    ik2_dispatch

.no_attn_res_mix:
    ; 4. Loop controllers for Q, K, V (if has_msg != 0)
    cmp     dword [rsp + 72], 0
    je      .skip_qkv_ctrl

    ; For SWA: ARENA_MIX_Q has the single mixed state; write K->ARENA_MIX_K, V->ARENA_MIX_V, Q->ARENA_MIX_Q
    ; For FULL: ARENA_MIX_Q/K/V already have 3 distinct states; update each in-place
    mov     eax, ARENA_MIX_K
    test    dword [rsp + 80], IK2_LFLAG_IS_FULL
    jnz     .ctrl_k_cur_ok
    mov     eax, ARENA_MIX_Q
.ctrl_k_cur_ok:
    ; K controller (ctrl 1)
    mov     rdi, r14
    mov     esi, [r15 + IK2_LD_W_K_DOWN]
    mov     edx, [r15 + IK2_LD_W_K_FG]
    mov     ecx, eax                             ; cur_off
    mov     r8d, ARENA_MSGS + 18432              ; msg_off (ctrl 1)
    mov     r9d, ARENA_MIX_K                     ; out_off
    sub     rsp, 16
    mov     eax, [rsp + 76 + 16]
    mov     [rsp + 0], eax
    call    ik2_dispatch_loop_ctrl
    add     rsp, 16

    ; V controller (ctrl 2)
    mov     eax, ARENA_MIX_V
    test    dword [rsp + 80], IK2_LFLAG_IS_FULL
    jnz     .ctrl_v_cur_ok
    mov     eax, ARENA_MIX_Q
.ctrl_v_cur_ok:
    mov     rdi, r14
    mov     esi, [r15 + IK2_LD_W_V_DOWN]
    mov     edx, [r15 + IK2_LD_W_V_FG]
    mov     ecx, eax
    mov     r8d, ARENA_MSGS + 36864              ; msg_off (ctrl 2)
    mov     r9d, ARENA_MIX_V
    sub     rsp, 16
    mov     eax, [rsp + 76 + 16]
    mov     [rsp + 0], eax
    call    ik2_dispatch_loop_ctrl
    add     rsp, 16

    ; Q controller (ctrl 0) -> ARENA_MIX_Q
    mov     rdi, r14
    mov     esi, [r15 + IK2_LD_W_Q_DOWN]
    mov     edx, [r15 + IK2_LD_W_Q_FG]
    mov     ecx, ARENA_MIX_Q
    mov     r8d, ARENA_MSGS                      ; msg_off (ctrl 0)
    mov     r9d, ARENA_MIX_Q
    sub     rsp, 16
    mov     eax, [rsp + 76 + 16]
    mov     [rsp + 0], eax
    call    ik2_dispatch_loop_ctrl
    add     rsp, 16

.skip_qkv_ctrl:
    ; 5. Attention input RMSNorms -> ARENA_XN (+0, +18432, +36864)
    test    dword [rsp + 80], IK2_LFLAG_IS_FULL
    jnz     .norm_full
    cmp     dword [rsp + 72], 0
    jne     .norm_swa_msg

    ; SWA without messages: single RMSNorm (in = HAS_ATTN_RES_Q ? ARENA_MIX_Q : ARENA_X)
    mov     esi, ARENA_X
    test    dword [rsp + 80], IK2_LFLAG_HAS_ATTN_RES_Q
    jz      .norm_swa_in_ok
    mov     esi, ARENA_MIX_Q
.norm_swa_in_ok:
    mov     rdi, r14
    mov     edx, ARENA_XN
    mov     ecx, [r15 + IK2_LD_W_ATTN_NORM]
    mov     r8d, [rsp + 76]
    call    ik2_dispatch_rmsnorm
    mov     dword [rsp + 112], ARENA_XN
    mov     dword [rsp + 116], ARENA_XN
    mov     dword [rsp + 120], ARENA_XN
    jmp     .norm_done

.norm_swa_msg:
    ; SWA with messages: 3 separate RMSNorms using w_attn_norm
    mov     rdi, r14
    mov     esi, ARENA_MIX_Q
    mov     edx, ARENA_XN
    mov     ecx, [r15 + IK2_LD_W_ATTN_NORM]
    mov     r8d, [rsp + 76]
    call    ik2_dispatch_rmsnorm

    mov     rdi, r14
    mov     esi, ARENA_MIX_K
    mov     edx, ARENA_XN + 18432
    mov     ecx, [r15 + IK2_LD_W_ATTN_NORM]
    mov     r8d, [rsp + 76]
    call    ik2_dispatch_rmsnorm

    mov     rdi, r14
    mov     esi, ARENA_MIX_V
    mov     edx, ARENA_XN + 36864
    mov     ecx, [r15 + IK2_LD_W_ATTN_NORM]
    mov     r8d, [rsp + 76]
    call    ik2_dispatch_rmsnorm
    mov     dword [rsp + 112], ARENA_XN
    mov     dword [rsp + 116], ARENA_XN + 18432
    mov     dword [rsp + 120], ARENA_XN + 36864
    jmp     .norm_done

.norm_full:
    ; FULL: 3 separate input norms (q_inp_norm, k_inp_norm, v_inp_norm)
    mov     rdi, r14
    mov     esi, ARENA_MIX_Q
    mov     edx, ARENA_XN
    mov     ecx, [r15 + IK2_LD_W_Q_INP_NORM]
    mov     r8d, [rsp + 76]
    call    ik2_dispatch_rmsnorm

    mov     rdi, r14
    mov     esi, ARENA_MIX_K
    mov     edx, ARENA_XN + 18432
    mov     ecx, [r15 + IK2_LD_W_K_INP_NORM]
    mov     r8d, [rsp + 76]
    call    ik2_dispatch_rmsnorm

    mov     rdi, r14
    mov     esi, ARENA_MIX_V
    mov     edx, ARENA_XN + 36864
    mov     ecx, [r15 + IK2_LD_W_V_INP_NORM]
    mov     r8d, [rsp + 76]
    call    ik2_dispatch_rmsnorm
    mov     dword [rsp + 112], ARENA_XN
    mov     dword [rsp + 116], ARENA_XN + 18432
    mov     dword [rsp + 120], ARENA_XN + 36864

.norm_done:
    ; 6. Projections: Q, K, V, R, Gate (Q4_0) + Sinks (+ dyn_K/V if FULL) (FP32)
    ; Q [B, 3072]
    mov     rdi, r14
    mov     esi, [r15 + IK2_LD_W_ATTN_Q]
    mov     edx, [rsp + 112]
    mov     ecx, ARENA_Q
    mov     r8d, IK2_Q_DIM
    mov     r9d, IK2_DIM
    sub     rsp, 16
    mov     eax, [rsp + 76 + 16]
    mov     [rsp + 0], eax
    call    ik2_dispatch_q4_gemm
    add     rsp, 16

    ; K [B, 1024]
    mov     rdi, r14
    mov     esi, [r15 + IK2_LD_W_ATTN_K]
    mov     edx, [rsp + 116]
    mov     ecx, ARENA_K
    mov     r8d, IK2_KV_DIM
    mov     r9d, IK2_DIM
    sub     rsp, 16
    mov     eax, [rsp + 76 + 16]
    mov     [rsp + 0], eax
    call    ik2_dispatch_q4_gemm
    add     rsp, 16

    ; V [B, 1024]
    mov     rdi, r14
    mov     esi, [r15 + IK2_LD_W_ATTN_V]
    mov     edx, [rsp + 120]
    mov     ecx, ARENA_V
    mov     r8d, IK2_KV_DIM
    mov     r9d, IK2_DIM
    sub     rsp, 16
    mov     eax, [rsp + 76 + 16]
    mov     [rsp + 0], eax
    call    ik2_dispatch_q4_gemm
    add     rsp, 16

    ; R [B, 384]
    mov     rdi, r14
    mov     esi, [r15 + IK2_LD_W_ATTN_REL]
    mov     edx, [rsp + 112]
    mov     ecx, ARENA_R
    mov     r8d, IK2_REL_DIM
    mov     r9d, IK2_DIM
    sub     rsp, 16
    mov     eax, [rsp + 76 + 16]
    mov     [rsp + 0], eax
    call    ik2_dispatch_q4_gemm
    add     rsp, 16

    ; Gate [B, 3072]
    mov     rdi, r14
    mov     esi, [r15 + IK2_LD_W_ATTN_GATE]
    mov     edx, [rsp + 112]
    mov     ecx, ARENA_GATE
    mov     r8d, IK2_Q_DIM
    mov     r9d, IK2_DIM
    sub     rsp, 16
    mov     eax, [rsp + 76 + 16]
    mov     [rsp + 0], eax
    call    ik2_dispatch_q4_gemm
    add     rsp, 16

    ; Sinks [B, 24]
    mov     rdi, r14
    mov     esi, [r15 + IK2_LD_W_SINK_PROJ]
    mov     edx, [rsp + 112]
    mov     ecx, ARENA_SINKS
    mov     r8d, IK2_N_HEADS
    mov     r9d, [rsp + 76]
    call    ik2_dispatch_f32_gemv

    ; If FULL: dyn_K [B, 32] and dyn_V [B, 32]
    test    dword [rsp + 80], IK2_LFLAG_IS_FULL
    jz      .skip_dyn_kv

    mov     rdi, r14
    mov     esi, [r15 + IK2_LD_W_K_CONV_PROJ]
    mov     edx, [rsp + 116]
    mov     ecx, ARENA_DYN_K
    mov     r8d, 32
    mov     r9d, [rsp + 76]
    call    ik2_dispatch_f32_gemv

    mov     rdi, r14
    mov     esi, [r15 + IK2_LD_W_V_CONV_PROJ]
    mov     edx, [rsp + 120]
    mov     ecx, ARENA_DYN_V
    mov     r8d, 32
    mov     r9d, [rsp + 76]
    call    ik2_dispatch_f32_gemv

.skip_dyn_kv:
    ; 7. Causal ShortConv on K (C=1024, ch_off=0) and V (C=1024, ch_off=1024)
    mov     eax, [rsp + 80]
    and     eax, IK2_LFLAG_IS_FULL              ; has_dyn = is_full (0 or 1)

    ; ShortConv K
    mov     dword [rsp + 0], ARENA_K             ; in_off
    mov     dword [rsp + 4], ARENA_K             ; out_off
    mov     edx, [rsp + 84]
    add     edx, CONV_OFF_K
    mov     [rsp + 8], edx                       ; state_off
    mov     dword [rsp + 12], IK2_CONV_STATE_FLOATS
    mov     dword [rsp + 16], ARENA_SEQ_IDS
    mov     edx, [r15 + IK2_LD_W_K_CONV]
    mov     [rsp + 20], edx                      ; w_conv_off
    mov     dword [rsp + 24], ARENA_DYN_K        ; dyn_off
    mov     dword [rsp + 28], IK2_KV_DIM         ; C = 1024
    mov     edx, [rsp + 76]
    mov     [rsp + 32], edx                      ; batch = B
    mov     [rsp + 36], eax                      ; has_dyn

    mov     rdi, r14
    mov     esi, P_SHORTCONV
    mov     rdx, rsp
    mov     ecx, 40
    mov     r8d, IK2_KV_DIM / 64                 ; gx = 16
    mov     r9d, [rsp + 76]                      ; gy = B
    call    ik2_dispatch

    ; ShortConv V
    mov     dword [rsp + 0], ARENA_V
    mov     dword [rsp + 4], ARENA_V
    mov     edx, [rsp + 84]
    add     edx, CONV_OFF_V
    mov     [rsp + 8], edx
    mov     edx, [r15 + IK2_LD_W_V_CONV]
    mov     [rsp + 20], edx
    mov     dword [rsp + 24], ARENA_DYN_V

    mov     rdi, r14
    mov     esi, P_SHORTCONV
    mov     rdx, rsp
    mov     ecx, 40
    mov     r8d, IK2_KV_DIM / 64                 ; gx = 16
    mov     r9d, [rsp + 76]                      ; gy = B
    call    ik2_dispatch

    ; 8. ik2_qkv_clip_kv (dispatch: 64, B, 1)
    mov     dword [rsp + 0], ARENA_Q
    mov     dword [rsp + 4], ARENA_K
    mov     dword [rsp + 8], ARENA_V
    mov     dword [rsp + 12], ARENA_R
    mov     eax, [r15 + IK2_LD_W_Q_CLIP]
    mov     [rsp + 16], eax
    mov     eax, [r15 + IK2_LD_W_REL_CLIP]
    mov     [rsp + 20], eax
    mov     dword [rsp + 24], ARENA_POS_IDS
    mov     dword [rsp + 28], ARENA_SEQ_IDS
    mov     eax, [rsp + 88]
    mov     [rsp + 32], eax                      ; kv_layer_off
    test    dword [rsp + 80], IK2_LFLAG_IS_FULL
    jnz     .qkv_full_params
    ; SWA params
    mov     eax, [rbx + IK2S_SWA_SEQ_STRIDE_W]
    mov     [rsp + 36], eax                      ; seq_stride_w
    mov     dword [rsp + 40], IK2_SWA_CAP        ; cap_pos = 1032
    mov     dword [rsp + 44], 1                  ; is_swa = 1
    jmp     .qkv_clip_go
.qkv_full_params:
    mov     eax, [rbx + IK2S_FULL_SEQ_STRIDE_W]
    mov     [rsp + 36], eax
    mov     eax, [rbx + IK2S_CAP_FULL]
    mov     [rsp + 40], eax
    mov     dword [rsp + 44], 0                  ; is_swa = 0
.qkv_clip_go:
    mov     eax, [rbx + IK2S_QK_CLIP]
    mov     [rsp + 48], eax
    mov     eax, [rbx + IK2S_REL_CLIP]
    mov     [rsp + 52], eax

    mov     rdi, r14
    mov     esi, P_QKV_CLIP_KV
    mov     rdx, rsp
    mov     ecx, 56
    mov     r8d, 64                              ; gx = 64
    mov     r9d, [rsp + 76]                      ; gy = B
    call    ik2_dispatch

    ; 9. ik2_rel_gqa_attn (dispatch: 24, B, 1) -> ARENA_ATT_OUT
    mov     dword [rsp + 0], ARENA_Q
    mov     dword [rsp + 4], ARENA_R
    mov     dword [rsp + 8], ARENA_SINKS
    mov     dword [rsp + 12], ARENA_GATE
    mov     dword [rsp + 16], ARENA_ATT_OUT
    mov     eax, [r15 + IK2_LD_W_REL_BIAS]
    mov     [rsp + 20], eax
    mov     dword [rsp + 24], ARENA_POS_IDS
    mov     dword [rsp + 28], ARENA_SEQ_IDS
    mov     eax, [rsp + 88]
    mov     [rsp + 32], eax                      ; kv_layer_off
    test    dword [rsp + 80], IK2_LFLAG_IS_FULL
    jnz     .gqa_full_params
    mov     eax, [rbx + IK2S_SWA_SEQ_STRIDE_W]
    mov     [rsp + 36], eax
    mov     dword [rsp + 40], IK2_SWA_CAP
    mov     dword [rsp + 44], 1
    jmp     .gqa_go
.gqa_full_params:
    mov     eax, [rbx + IK2S_FULL_SEQ_STRIDE_W]
    mov     [rsp + 36], eax
    mov     eax, [rbx + IK2S_CAP_FULL]
    mov     [rsp + 40], eax
    mov     dword [rsp + 44], 0
.gqa_go:
    mov     rdi, r14
    mov     esi, P_REL_GQA_ATTN
    mov     rdx, rsp
    mov     ecx, 48
    mov     r8d, IK2_N_HEADS                     ; gx = 24
    mov     r9d, [rsp + 76]                      ; gy = B
    call    ik2_dispatch

    ; 10. Wo projection: ARENA_ATT_OUT [B, 3072] -> ARENA_X [B, 2304]
    mov     rdi, r14
    mov     esi, [r15 + IK2_LD_W_ATTN_OUT]
    mov     edx, ARENA_ATT_OUT
    mov     ecx, ARENA_X
    mov     r8d, IK2_DIM
    mov     r9d, IK2_Q_DIM
    sub     rsp, 16
    mov     eax, [rsp + 76 + 16]
    mov     [rsp + 0], eax
    call    ik2_dispatch_q4_gemm
    add     rsp, 16

    ; 11. ShortConv attn_post_conv (in-place ARENA_X, C=2304, ch_off=2048, has_dyn=0)
    mov     dword [rsp + 0], ARENA_X
    mov     dword [rsp + 4], ARENA_X
    mov     eax, [rsp + 84]
    add     eax, CONV_OFF_ATTN_POST
    mov     [rsp + 8], eax
    mov     dword [rsp + 12], IK2_CONV_STATE_FLOATS
    mov     dword [rsp + 16], ARENA_SEQ_IDS
    mov     eax, [r15 + IK2_LD_W_ATTN_POST_C]
    mov     [rsp + 20], eax
    mov     dword [rsp + 24], 0
    mov     dword [rsp + 28], IK2_DIM
    mov     eax, [rsp + 76]
    mov     [rsp + 32], eax
    mov     dword [rsp + 36], 0

    mov     rdi, r14
    mov     esi, P_SHORTCONV
    mov     rdx, rsp
    mov     ecx, 40
    mov     r8d, IK2_DIM / 64                    ; gx = 36
    mov     r9d, [rsp + 76]
    call    ik2_dispatch

    ; 12. Block boundary vs residual add:
    ;     if (ip % 6 == 0): blocks.push_back(inpSA); ffn_inp = cur (no add!)
    ;     else:             cur = inpSA + cur; ffn_inp = cur
    mov     eax, [rsp + 68]                      ; ip
    xor     edx, edx
    mov     ecx, 6
    div     ecx
    test    edx, edx
    jnz     .attn_residual_add

    ; --- Block boundary (ip % 6 == 0) ---
    ; Copy ARENA_INPSA -> ARENA_BLOCKS + n_blocks * 18432 (in GPU), n_blocks++
    ; Also copy ARENA_X -> RB_FFN_INP_CPU (so CPU has ffn_inp for post-FFN residual!)
    mov     rdi, r14
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     ecx, VK_ACCESS_SHADER_WRITE_BIT
    mov     r8d, VK_ACCESS_TRANSFER_READ_BIT
    call    vkrt_barrier

    mov     eax, [g_cur_n_blocks]
    imul    r8, rax, 18432 * 4
    add     r8, ARENA_BLOCKS * 4
    inc     eax
    mov     [g_cur_n_blocks], eax

    mov     rdi, r14
    mov     rsi, [rbx + IK2S_ARENA_BUF]
    mov     edx, ARENA_INPSA * 4
    mov     rcx, rsi
    mov     r9, [rsp + 104]
    call    ik2_cmd_copy

    mov     rdi, r14
    mov     rsi, [rbx + IK2S_ARENA_BUF]
    mov     edx, ARENA_X * 4
    mov     rcx, [rbx + IK2S_READBACK_BUF]
    mov     r8d, RB_FFN_INP_CPU_B
    mov     r9, [rsp + 104]
    call    ik2_cmd_copy

    mov     rdi, r14
    mov     esi, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     edx, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     ecx, VK_ACCESS_TRANSFER_WRITE_BIT
    mov     r8d, VK_ACCESS_SHADER_RW_BITS
    call    vkrt_barrier
    jmp     .ffn_pre_moe

.attn_residual_add:
    ; --- Non-boundary (ip % 6 != 0): cur = inpSA + attn_out via CPU AVX1 ---
    mov     rdi, r14
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     ecx, VK_ACCESS_SHADER_WRITE_BIT
    mov     r8d, VK_ACCESS_TRANSFER_READ_BIT
    call    vkrt_barrier

    mov     rdi, r14
    mov     rsi, [rbx + IK2S_ARENA_BUF]
    mov     edx, ARENA_X * 4
    mov     rcx, [rbx + IK2S_READBACK_BUF]
    mov     r8d, RB_X_IO_B
    mov     r9, [rsp + 104]
    call    ik2_cmd_copy

    mov     rdi, r14
    call    vkEndCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .fail

    mov     rdi, rbx
    mov     rsi, r14
    call    vkrt_submit_wait
    test    rax, rax
    js      .fail

    ; RB_FFN_INP_CPU = RB_CUR_CPU (inpSA) + RB_X_IO (attn_out)
    mov     r10, [rbx + IK2S_READBACK_PTR]
    lea     rdi, [r10 + RB_FFN_INP_CPU_B]
    lea     rsi, [r10 + RB_CUR_CPU_B]
    lea     rdx, [r10 + RB_X_IO_B]
    mov     rcx, [rsp + 104]
    shr     rcx, 2                               ; n_floats = B * 2304
    call    ik2_cpu_vec_add

    ; Begin CB1b: upload RB_FFN_INP_CPU -> ARENA_X
    mov     rdi, r14
    call    ik2_cmd_begin
    test    rax, rax
    js      .fail

    mov     rdi, r14
    mov     rsi, [rbx + IK2S_READBACK_BUF]
    mov     edx, RB_FFN_INP_CPU_B
    mov     rcx, [rbx + IK2S_ARENA_BUF]
    mov     r8d, ARENA_X * 4
    mov     r9, [rsp + 104]
    call    ik2_cmd_copy

    mov     rdi, r14
    mov     esi, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     edx, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     ecx, VK_ACCESS_TRANSFER_WRITE_BIT
    mov     r8d, VK_ACCESS_SHADER_RW_BITS
    call    vkrt_barrier

.ffn_pre_moe:
    ; 13. FFN AttnRes Mix: mix(blocks, ARENA_X, w_ffn_res_q) -> ARENA_MOE_X
    mov     dword [rsp + 0], ARENA_BLOCKS
    mov     dword [rsp + 4], 18432
    mov     dword [rsp + 8], ARENA_X
    mov     eax, [r15 + IK2_LD_W_FFN_RES_Q]
    mov     [rsp + 12], eax
    mov     dword [rsp + 16], ARENA_MOE_X
    mov     dword [rsp + 20], 18432
    mov     eax, [g_cur_n_blocks]
    mov     [rsp + 24], eax
    mov     dword [rsp + 28], 1                  ; n_q = 1
    mov     dword [rsp + 32], IK2_DIM
    mov     eax, [rsp + 76]
    mov     [rsp + 36], eax
    mov     edx, [rbx + IK2S_RMS_EPS]
    mov     [rsp + 40], edx
    mov     dword [rsp + 44], F32_INV_SQRT_2304

    mov     rdi, r14
    mov     esi, P_ATTNRES_MIX
    mov     rdx, rsp
    mov     ecx, 48
    mov     r8d, eax
    mov     r9d, 1
    call    ik2_dispatch

    ; 14. FFN Loop Controller (if has_msg != 0, ctrl 3)
    cmp     dword [rsp + 72], 0
    je      .skip_ffn_ctrl

    mov     rdi, r14
    mov     esi, [r15 + IK2_LD_W_FFN_DOWN]
    mov     edx, [r15 + IK2_LD_W_FFN_FG]
    mov     ecx, ARENA_MOE_X
    mov     r8d, ARENA_MSGS + 55296              ; 3 * 18432 (ctrl 3)
    mov     r9d, ARENA_MOE_X
    sub     rsp, 16
    mov     eax, [rsp + 76 + 16]
    mov     [rsp + 0], eax
    call    ik2_dispatch_loop_ctrl
    add     rsp, 16

.skip_ffn_ctrl:
    ; 15. FFN RMSNorm: ARENA_MOE_X -> ARENA_MOE_X (w_ffn_norm)
    mov     rdi, r14
    mov     esi, ARENA_MOE_X
    mov     edx, ARENA_MOE_X
    mov     ecx, [r15 + IK2_LD_W_FFN_NORM]
    mov     r8d, [rsp + 76]
    call    ik2_dispatch_rmsnorm

    ; 16. Router GEMV (128, B, 1) + Router Top-8 Sigmoid+Bias (1, B, 1) -> readback_buf
    mov     rdi, r14
    mov     esi, [r15 + IK2_LD_W_ROUTER_W]
    mov     edx, ARENA_MOE_X
    mov     ecx, ARENA_MOE_ROUTER
    mov     r8d, IK2_N_EXPERTS
    mov     r9d, [rsp + 76]
    call    ik2_dispatch_f32_gemv

    mov     dword [rsp + 0], ARENA_MOE_ROUTER
    mov     eax, [r15 + IK2_LD_W_ROUTER_B]
    mov     [rsp + 4], eax
    mov     dword [rsp + 8], ARENA_MOE_IDS
    mov     dword [rsp + 12], ARENA_MOE_W
    mov     dword [rsp + 16], RB_ROUTER_IDS_W
    mov     dword [rsp + 20], RB_ROUTER_W_W
    mov     dword [rsp + 24], IK2_N_EXPERTS
    mov     dword [rsp + 28], IK2_N_EXPERTS_USED
    mov     eax, [rsp + 76]
    mov     [rsp + 32], eax
    mov     edx, [rbx + IK2S_EXP_W_SCALE]
    mov     [rsp + 36], edx
    mov     dword [rsp + 40], F32_NORM_EPS_1E20

    mov     rdi, r14
    mov     esi, P_MOE_ROUTER
    mov     rdx, rsp
    mov     ecx, 44
    mov     r8d, 1
    mov     r9d, eax                             ; gy = B
    call    ik2_dispatch

    ; Mirror ARENA_MOE_X -> RB_MOE_X_CPU for CPU miss execution
    mov     rdi, r14
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     ecx, VK_ACCESS_SHADER_WRITE_BIT
    mov     r8d, VK_ACCESS_TRANSFER_READ_BIT
    call    vkrt_barrier

    mov     rdi, r14
    mov     rsi, [rbx + IK2S_ARENA_BUF]
    mov     edx, ARENA_MOE_X * 4
    mov     rcx, [rbx + IK2S_READBACK_BUF]
    mov     r8d, RB_MOE_X_CPU_B
    mov     r9, [rsp + 104]
    call    ik2_cmd_copy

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
    sub     rax, [g_prof_t0]
    add     [g_prof_pre_moe_ns], rax

    ; 17. Strata CLOCK-2bit lookup: classify B * 8 experts into GPU hits & CPU misses
    mov     dword [rsp + 92], 0                  ; n_hits = 0
    mov     dword [rsp + 96], 0                  ; n_misses = 0
    mov     dword [rsp + 100], 0                 ; n_promos = 0

    mov     r10, [rbx + IK2S_READBACK_PTR]
    lea     r11, [g_slot_table]
    mov     eax, [rsp + 68]                      ; ip (0..23)
    shl     eax, 7                               ; ip * 128
    lea     r11, [r11 + rax * 2]                 ; &slot_table[ip][0]

    xor     r12d, r12d                           ; b = 0..B-1
.classify_b:
    cmp     r12d, [rsp + 76]
    jae     .classify_done
    xor     r13d, r13d                           ; k = 0..7
.classify_k:
    mov     eax, r12d
    shl     eax, 3
    add     eax, r13d                            ; idx = b*8 + k
    mov     ecx, [r10 + RB_ROUTER_IDS_W * 4 + rax * 4] ; exp_id
    mov     edx, [r10 + RB_ROUTER_W_W * 4 + rax * 4]   ; weight (f32 bits)

    movsx   esi, word [r11 + rcx * 2]            ; slot (-1 = miss, >=0 = hit)
    test    esi, esi
    js      .is_miss

    ; --- HIT ---
    inc     qword [g_strata_hits]
    ; Saturating increment clock_bits[slot] (max 3)
    lea     rdi, [g_clock_bits]
    movzx   eax, byte [rdi + rsi]
    cmp     eax, 3
    jae     .clk_maxed
    inc     eax
    mov     [rdi + rsi], al
.clk_maxed:
    ; Append {b, hit_idx, slot, weight} to RB_HIT_LIST
    mov     eax, [rsp + 92]                      ; hit_idx
    inc     dword [rsp + 92]
    shl     eax, 4                               ; * 16 bytes
    mov     [r10 + RB_HIT_LIST_B + rax + 0], r12d
    mov     edi, [rsp + 92]
    dec     edi
    mov     [r10 + RB_HIT_LIST_B + rax + 4], edi
    mov     [r10 + RB_HIT_LIST_B + rax + 8], esi
    mov     [r10 + RB_HIT_LIST_B + rax + 12], edx
    jmp     .classify_next

.is_miss:
    ; --- MISS ---
    inc     qword [g_strata_misses]
    mov     eax, [rsp + 96]                      ; miss_idx
    inc     dword [rsp + 96]
    imul    rax, MJOB_SIZE
    lea     rdi, [g_miss_jobs]
    add     rdi, rax

    ; expert_byte_offset = (ip * 128 + exp_id) * IK2_EXP_STRIDE_B
    mov     [rdi + MJOB_BATCH_IDX], r12d
    mov     eax, [rsp + 68]
    mov     [rdi + MJOB_LAYER_PHYS], eax
    mov     [rdi + MJOB_EXP_ID], ecx
    mov     [rdi + MJOB_WEIGHT], edx
    shl     eax, 7
    add     eax, ecx
    imul    rax, IK2_EXP_STRIDE_B
    mov     [rdi + MJOB_EXP_OFF], rax
    mov     qword [rdi + MJOB_RESERVED], 0

    ; Frequency counter: saturating increment g_miss_cnt[ip * 128 + exp_id]
    mov     eax, [rsp + 68]
    shl     eax, 7
    add     eax, ecx                             ; flat_idx = ip * 128 + exp_id
    lea     rdi, [g_miss_cnt]
    movzx   edx, byte [rdi + rax]
    cmp     edx, 255
    jae     .mcnt_sat
    inc     edx
    mov     [rdi + rax], dl
.mcnt_sat:
    ; Strata promotion policy:
    ;   Warm-fill (slots_used < n_slots): up to min(IK2_K_PROMO_FILL, n_slots - slots_used) promos/layer
    ;   Full cache (slots_used >= n_slots): 2-hit gate (miss_cnt >= 2) & cap = IK2_K_PROMO_FULL (1)
    mov     eax, [rbx + IK2S_STRATA_SLOTS]
    sub     eax, [g_strata_slots_used]
    jbe     .promo_full_cache
    mov     esi, IK2_K_PROMO_FILL
    cmp     eax, esi
    cmovb   esi, eax
    jmp     .promo_cap_ready
.promo_full_cache:
    cmp     edx, 2
    jb      .classify_next
    mov     esi, IK2_K_PROMO_FULL
.promo_cap_ready:
    mov     eax, [rsp + 100]
    cmp     eax, esi
    jae     .classify_next
    ; Check duplicate in promo_exp_ids[0..n_promos-1]
    xor     esi, esi
.dup_chk:
    cmp     esi, eax
    jae     .add_promo
    cmp     [rsp + 128 + rsi * 4], ecx
    je      .classify_next
    inc     esi
    jmp     .dup_chk
.add_promo:
    mov     [rsp + 128 + rax * 4], ecx
    inc     dword [rsp + 100]

.classify_next:
    inc     r13d
    cmp     r13d, IK2_N_EXPERTS_USED
    jb      .classify_k
    inc     r12d
    jmp     .classify_b

.classify_done:
    ; 18. OVERLAP: Submit GPU ik2_moe_q2_0 (hits) async || Run CPU ik2_cpu_moe_run_misses
    cmp     dword [rsp + 92], 0
    je      .no_gpu_hits

    mov     r14, [rbx + IK2S_CMD_DEC_B1]         ; cmd_moe
    mov     rdi, r14
    call    ik2_cmd_begin
    test    rax, rax
    js      .fail

    ; Upload hit_list -> ARENA_HIT_LIST
    mov     eax, [rsp + 92]
    shl     rax, 4                               ; n_hits * 16 bytes
    mov     rdi, r14
    mov     rsi, [rbx + IK2S_READBACK_BUF]
    mov     edx, RB_HIT_LIST_B
    mov     rcx, [rbx + IK2S_ARENA_BUF]
    mov     r8d, ARENA_HIT_LIST * 4
    mov     r9, rax
    call    ik2_cmd_copy

    mov     rdi, r14
    mov     esi, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     edx, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     ecx, VK_ACCESS_TRANSFER_WRITE_BIT
    mov     r8d, VK_ACCESS_SHADER_RW_BITS
    call    vkrt_barrier

    ; ik2_moe_q2_0 Mode 0: gate_up + SiTU (dispatch: 1152, n_hits, 1)
    mov     dword [rsp + 0], 0                   ; mode = 0
    mov     dword [rsp + 4], ARENA_MOE_X         ; x_off
    mov     dword [rsp + 8], ARENA_MOE_HIDDEN    ; y_off
    mov     dword [rsp + 12], 0                  ; slot_idx (unused)
    mov     dword [rsp + 16], IK2_FFN_DIM        ; N = 1152
    mov     dword [rsp + 20], IK2_DIM            ; K = 2304
    mov     dword [rsp + 24], 0                  ; add_flag
    mov     dword [rsp + 28], 0                  ; weight
    mov     dword [rsp + 32], ARENA_HIT_LIST     ; hit_list_off
    mov     eax, [rsp + 92]
    mov     [rsp + 36], eax                      ; n_hits
    mov     dword [rsp + 40], IK2_DIM            ; x_stride = 2304
    mov     dword [rsp + 44], IK2_FFN_DIM        ; y_stride = 1152

    mov     rdi, r14
    mov     esi, P_MOE_Q2_0
    mov     rdx, rsp
    mov     ecx, 48
    mov     r8d, IK2_FFN_DIM                     ; gx = 1152
    mov     r9d, eax                             ; gy = n_hits
    call    ik2_dispatch

    ; ik2_moe_q2_0 Mode 1: down + accum (dispatch: 2304, B, 1)
    mov     dword [rsp + 0], 1                   ; mode = 1
    mov     dword [rsp + 4], ARENA_MOE_HIDDEN    ; x_off
    mov     dword [rsp + 8], ARENA_MOE_OUT       ; y_off
    mov     dword [rsp + 16], IK2_DIM            ; N = 2304
    mov     dword [rsp + 20], IK2_FFN_DIM        ; K = 1152
    mov     dword [rsp + 24], 0                  ; add_flag = 0 (overwrite)
    mov     dword [rsp + 40], IK2_FFN_DIM        ; x_stride = 1152
    mov     dword [rsp + 44], IK2_DIM            ; y_stride = 2304

    mov     rdi, r14
    mov     esi, P_MOE_Q2_0
    mov     rdx, rsp
    mov     ecx, 48
    mov     r8d, IK2_DIM                         ; gx = 2304
    mov     r9d, [rsp + 76]                      ; gy = B
    call    ik2_dispatch

    ; Fast path (100% GPU hits, n_misses == 0, n_promos == 0):
    ; ARENA_MOE_OUT is already in VRAM with compute barrier from ik2_dispatch.
    ; Chain ffn_post_conv directly in the same CB — skip readback, extra submit/wait, and re-upload!
    cmp     dword [rsp + 96], 0
    jne     .has_misses_readback
    call    sys_clock_ns
    mov     [g_prof_t0], rax
    jmp     .dispatch_ffn_post_conv
.has_misses_readback:

    ; Copy ARENA_MOE_OUT -> RB_X_IO for host merge with CPU misses
    mov     rdi, r14
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     ecx, VK_ACCESS_SHADER_WRITE_BIT
    mov     r8d, VK_ACCESS_TRANSFER_READ_BIT
    call    vkrt_barrier

    mov     rdi, r14
    mov     rsi, [rbx + IK2S_ARENA_BUF]
    mov     edx, ARENA_MOE_OUT * 4
    mov     rcx, [rbx + IK2S_READBACK_BUF]
    mov     r8d, RB_X_IO_B
    mov     r9, [rsp + 104]
    call    ik2_cmd_copy

    mov     rdi, r14
    call    vkEndCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .fail

    ; Async submit (DO NOT WAIT YET!)
    mov     rdi, r14
    call    ik2_submit_async
    test    rax, rax
    js      .fail

.no_gpu_hits:
    ; Immediately run CPU misses on 4-thread pool while GPU executes hits!
    cmp     dword [rsp + 96], 0
    je      .no_cpu_misses

    call    sys_clock_ns
    mov     [g_prof_t0], rax

    lea     rdi, [g_miss_jobs]
    mov     esi, [rsp + 96]
    mov     rdx, [rbx + IK2S_EXP_HOST_PTR]
    mov     r10, [rbx + IK2S_READBACK_PTR]
    lea     rcx, [r10 + RB_MOE_X_CPU_B]
    lea     r8,  [r10 + RB_CPU_MISS_Y_B]
    mov     r9d, [rsp + 76]
    call    ik2_cpu_moe_run_misses

    call    sys_clock_ns
    sub     rax, [g_prof_t0]
    add     [g_prof_cpu_miss_ns], rax

.no_cpu_misses:
    call    sys_clock_ns
    mov     [g_prof_t0], rax
    ; Wait for GPU hits if submitted
    cmp     dword [rsp + 92], 0
    je      .merge_only_cpu

    call    ik2_wait_fence
    test    rax, rax
    js      .fail

    ; Merge CPU misses into RB_X_IO (if any misses occurred)
    cmp     dword [rsp + 96], 0
    je      .moe_merged
    mov     r10, [rbx + IK2S_READBACK_PTR]
    lea     rdi, [r10 + RB_X_IO_B]
    lea     rsi, [r10 + RB_X_IO_B]
    lea     rdx, [r10 + RB_CPU_MISS_Y_B]
    mov     rcx, [rsp + 104]
    shr     rcx, 2
    call    ik2_cpu_vec_add
    jmp     .moe_merged

.merge_only_cpu:
    mov     r10, [rbx + IK2S_READBACK_PTR]
    lea     rdi, [r10 + RB_X_IO_B]
    cmp     dword [rsp + 96], 0
    je      .zero_moe_out
    lea     rsi, [r10 + RB_CPU_MISS_Y_B]
    mov     rcx, [rsp + 104]
    shr     rcx, 3
    rep     movsq
    jmp     .moe_merged
.zero_moe_out:
    xor     eax, eax
    mov     rcx, [rsp + 104]
    shr     rcx, 3
    rep     stosq

.moe_merged:
    call    sys_clock_ns
    mov     rdx, rax
    sub     rax, [g_prof_t0]
    add     [g_prof_gpu_wait_ns], rax
    mov     [g_prof_t0], rdx

    ; 19. CB3 (cmd_post): upload merged MoE -> ffn_post_conv -> readback (promo DMA pipelined to next CB)
    mov     r14, [rbx + IK2S_CMD_DEC_B4]         ; cmd_post
    mov     rdi, r14
    call    ik2_cmd_begin
    test    rax, rax
    js      .fail

    mov     rdi, r14
    mov     rsi, [rbx + IK2S_READBACK_BUF]
    mov     edx, RB_X_IO_B
    mov     rcx, [rbx + IK2S_ARENA_BUF]
    mov     r8d, ARENA_MOE_OUT * 4
    mov     r9, [rsp + 104]
    call    ik2_cmd_copy

    mov     rdi, r14
    mov     esi, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     edx, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     ecx, VK_ACCESS_TRANSFER_WRITE_BIT
    mov     r8d, VK_ACCESS_SHADER_RW_BITS
    call    vkrt_barrier

.dispatch_ffn_post_conv:
    ; ShortConv ffn_post_conv (in-place ARENA_MOE_OUT, C=2304, ch_off=4352, has_dyn=0)
    mov     dword [rsp + 0], ARENA_MOE_OUT
    mov     dword [rsp + 4], ARENA_MOE_OUT
    mov     eax, [rsp + 84]
    add     eax, CONV_OFF_FFN_POST
    mov     [rsp + 8], eax
    mov     dword [rsp + 12], IK2_CONV_STATE_FLOATS
    mov     dword [rsp + 16], ARENA_SEQ_IDS
    mov     eax, [r15 + IK2_LD_W_FFN_POST_C]
    mov     [rsp + 20], eax
    mov     dword [rsp + 24], 0
    mov     dword [rsp + 28], IK2_DIM
    mov     eax, [rsp + 76]
    mov     [rsp + 32], eax
    mov     dword [rsp + 36], 0

    mov     rdi, r14
    mov     esi, P_SHORTCONV
    mov     rdx, rsp
    mov     ecx, 40
    mov     r8d, IK2_DIM / 64                    ; gx = 36
    mov     r9d, [rsp + 76]
    call    ik2_dispatch

    ; Compute -> transfer barrier
    mov     rdi, r14
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     ecx, VK_ACCESS_SHADER_WRITE_BIT
    mov     r8d, VK_ACCESS_TRANSFER_READ_BIT
    call    vkrt_barrier

    ; Copy ARENA_MOE_OUT -> RB_X_IO
    mov     rdi, r14
    mov     rsi, [rbx + IK2S_ARENA_BUF]
    mov     edx, ARENA_MOE_OUT * 4
    mov     rcx, [rbx + IK2S_READBACK_BUF]
    mov     r8d, RB_X_IO_B
    mov     r9, [rsp + 104]
    call    ik2_cmd_copy

    mov     rdi, r14
    call    vkEndCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .fail

    ; Submit ffn_post_conv CB async so CPU can copy promo experts -> staging_buf in parallel
    mov     rdi, r14
    call    ik2_submit_async
    test    rax, rax
    js      .fail

    ; 20. Prepare & enqueue Strata DMA promotions (staging_buf copy on CPU; GPU copy deferred to next CB)
    xor     r12d, r12d                           ; p = 0..n_promos-1
.prep_promo_loop:
    cmp     r12d, [rsp + 100]
    jae     .prep_promo_done
    mov     edi, [rsp + 68]                      ; ip
    mov     esi, [rsp + 128 + r12 * 4]           ; exp_id
    call    ik2_strata_evict_and_assign          ; eax = dst_slot
    mov     [rsp + 144 + r12 * 4], eax           ; promo_slots[p]

    ; memcpy(staging_ptr + p * STRIDE, exp_host_ptr + ((ip*128 + exp_id) * STRIDE), STRIDE)
    mov     eax, [rsp + 68]
    shl     eax, 7
    add     eax, [rsp + 128 + r12 * 4]
    imul    rax, IK2_EXP_STRIDE_B
    add     rax, [rbx + IK2S_EXP_HOST_PTR]
    mov     rsi, rax

    mov     rax, r12
    imul    rax, IK2_EXP_STRIDE_B                ; staging_off
    mov     r8, rax                              ; save staging_off
    add     rax, [rbx + IK2S_STAGING_PTR]
    mov     rdi, rax
    mov     ecx, IK2_EXP_STRIDE_B / 128          ; 17496 * 128 B = 2,239,488 B exact
.staging_avx_lp:
    vmovdqu ymm0, [rsi]
    vmovdqu ymm1, [rsi + 32]
    vmovdqu ymm2, [rsi + 64]
    vmovdqu ymm3, [rsi + 96]
    vmovdqu [rdi], ymm0
    vmovdqu [rdi + 32], ymm1
    vmovdqu [rdi + 64], ymm2
    vmovdqu [rdi + 96], ymm3
    add     rsi, 128
    add     rdi, 128
    dec     ecx
    jnz     .staging_avx_lp
    vzeroupper

    ; Enqueue (staging_off, dst_slot_byte_off, IK2_EXP_STRIDE_B) in g_pending_promos
    mov     edx, [g_pending_promo_cnt]
    cmp     edx, IK2_MAX_PENDING_PROMOS
    jae     .prep_promo_next
    mov     rax, rdx
    shl     rax, 5                               ; * PPROMO_STRIDE (32)
    lea     r10, [g_pending_promos]
    add     r10, rax
    mov     [r10 + PPROMO_STAGING_OFF], r8
    mov     eax, [rsp + 144 + r12 * 4]
    imul    rax, IK2_EXP_STRIDE_B
    mov     [r10 + PPROMO_DST_OFF], rax
    mov     qword [r10 + PPROMO_SIZE], IK2_EXP_STRIDE_B
    inc     edx
    mov     [g_pending_promo_cnt], edx
.prep_promo_next:
    inc     r12d
    jmp     .prep_promo_loop
.prep_promo_done:

    call    ik2_wait_fence
    test    rax, rax
    js      .fail

    ; 21. Final FFN residual add: RB_CUR_CPU = RB_FFN_INP_CPU + RB_X_IO
    mov     r10, [rbx + IK2S_READBACK_PTR]
    lea     rdi, [r10 + RB_CUR_CPU_B]
    lea     rsi, [r10 + RB_FFN_INP_CPU_B]
    lea     rdx, [r10 + RB_X_IO_B]
    mov     rcx, [rsp + 104]
    shr     rcx, 2
    call    ik2_cpu_vec_add

    call    sys_clock_ns
    sub     rax, [g_prof_t0]
    cmp     dword [rsp + 96], 0
    je      .prof_fast_gpu
    add     [g_prof_promo_dma_ns], rax
    jmp     .prof_rl_done
.prof_fast_gpu:
    add     [g_prof_gpu_wait_ns], rax
.prof_rl_done:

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
; int64 ik2_vk_forward_batch(const uint32 *tok_ids [rdi],
;                            const uint32 *positions [rsi],
;                            uint64 B [rdx],
;                            uint32 *out_tokens [rcx],
;                            float *out_logits_or_null [r8])
; Full 48-layer inkling2_loop forward pass + output_res_q + output_norm +
; lm_head argmax (and optional raw logits copy). Returns 0 on success, <0 error.
; ============================================================================
ik2_vk_forward_batch:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Stack layout (120B; 8B ret + 6 pushes + 120B = 176B -> 16B aligned):
    ;   [rsp +  0 .. 63] : push_constant scratch (64B)
    ;   [rsp + 64]       : uint64 ptr_out_tokens
    ;   [rsp + 72]       : uint64 ptr_out_logits_or_null
    ;   [rsp + 80]       : uint64 x_bytes (B * 2304 * 4)
    ;   [rsp + 88]       : uint32 B
    ;   [rsp + 92]       : uint32 n_pairs (LM head WG count)
    sub     rsp, 120

    lea     rbx, [g_ik2]
    test    rdx, rdx
    jz      .err_args
    cmp     rdx, [rbx + IK2S_N_SLOTS]
    ja      .err_args

    mov     r12, rdi                             ; ptr_tok_ids
    mov     r13, rsi                             ; ptr_positions
    mov     [rsp + 88], edx                      ; B
    mov     [rsp + 64], rcx                      ; ptr_out_tokens
    mov     [rsp + 72], r8                       ; ptr_out_logits
    mov     eax, edx
    imul    rax, IK2_DIM * 4
    mov     [rsp + 80], rax                      ; x_bytes

    call    sys_clock_ns
    mov     [g_prof_t0], rax

    ; 1. Populate RB_META_IDS: tok_ids[0..B-1], pos_ids[0..B-1], seq_ids[0..B-1]
    mov     r10, [rbx + IK2S_READBACK_PTR]
    xor     eax, eax
.meta_loop:
    cmp     eax, [rsp + 88]
    jae     .meta_done
    mov     ecx, [r12 + rax * 4]
    mov     [r10 + RB_META_IDS_B + ARENA_TOK_IDS * 4 + rax * 4], ecx
    mov     ecx, [r13 + rax * 4]
    mov     [r10 + RB_META_IDS_B + ARENA_POS_IDS * 4 + rax * 4], ecx
    mov     [r10 + RB_META_IDS_B + ARENA_SEQ_IDS * 4 + rax * 4], eax
    inc     eax
    jmp     .meta_loop
.meta_done:

    ; 2. BF16 token_embd CPU lookup -> RB_X_IO
    mov     rdi, [rbx + IK2S_EMB_HOST_PTR]
    mov     rsi, r12
    mov     edx, [rsp + 88]
    lea     rcx, [r10 + RB_X_IO_B]
    call    ik2_cpu_bf16_embed_lookup

    ; 3. Initial GPU CB: upload meta_ids + x_in, run tok_embd_norm, mirror -> RB_CUR_CPU
    mov     r14, [rbx + IK2S_CMD_PREFILL]
    mov     rdi, r14
    call    ik2_cmd_begin
    test    rax, rax
    js      .fail

    mov     rdi, r14
    mov     rsi, [rbx + IK2S_READBACK_BUF]
    mov     edx, RB_META_IDS_B
    mov     rcx, [rbx + IK2S_ARENA_BUF]
    xor     r8d, r8d
    mov     r9d, 48 * 4                          ; 192 B (tok/pos/seq)
    call    ik2_cmd_copy

    mov     rdi, r14
    mov     rsi, [rbx + IK2S_READBACK_BUF]
    mov     edx, RB_X_IO_B
    mov     rcx, [rbx + IK2S_ARENA_BUF]
    mov     r8d, ARENA_X * 4
    mov     r9, [rsp + 80]
    call    ik2_cmd_copy

    mov     rdi, r14
    mov     esi, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     edx, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     ecx, VK_ACCESS_TRANSFER_WRITE_BIT
    mov     r8d, VK_ACCESS_SHADER_RW_BITS
    call    vkrt_barrier

    ; tok_embd_norm (ARENA_X -> ARENA_X)
    mov     rdi, r14
    mov     esi, ARENA_X
    mov     edx, ARENA_X
    mov     ecx, [rbx + IK2S_W_TOK_EMBD_NORM]
    mov     r8d, [rsp + 88]
    call    ik2_dispatch_rmsnorm

    mov     rdi, r14
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     ecx, VK_ACCESS_SHADER_WRITE_BIT
    mov     r8d, VK_ACCESS_TRANSFER_READ_BIT
    call    vkrt_barrier

    mov     rdi, r14
    mov     rsi, [rbx + IK2S_ARENA_BUF]
    mov     edx, ARENA_X * 4
    mov     rcx, [rbx + IK2S_READBACK_BUF]
    mov     r8d, RB_CUR_CPU_B
    mov     r9, [rsp + 80]
    call    ik2_cmd_copy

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
    sub     rax, [g_prof_t0]
    add     [g_prof_other_ns], rax

    ; 4. Pre-loop: physical/effective layers 0..5 (n_blocks starts at 0)
    mov     dword [g_cur_n_blocks], 0
    xor     r12d, r12d                           ; ip = 0..5
.pre_loop:
    mov     edi, r12d                            ; il = ip
    mov     esi, r12d                            ; ip
    xor     edx, edx                             ; has_msg = 0
    mov     ecx, [rsp + 88]                      ; B
    call    ik2_run_layer
    test    rax, rax
    js      .fail
    inc     r12d
    cmp     r12d, IK2_LOOP_START
    jb      .pre_loop

    ; Save prelude = cur (RB_CUR_CPU -> RB_PRELUDE_CPU)
    mov     r10, [rbx + IK2S_READBACK_PTR]
    lea     rdi, [r10 + RB_PRELUDE_CPU_B]
    lea     rsi, [r10 + RB_CUR_CPU_B]
    mov     rcx, [rsp + 80]
    shr     rcx, 3
    rep     movsq

    ; 5. Core loop: 3 passes over physical layers 6..17
    xor     ebp, ebp                             ; pass = 0, 1, 2
.pass_loop:
    test    ebp, ebp
    jz      .pass_ready

    ; For pass > 0:
    ;   bank[0]    = blocks[2] (ARENA_BLOCKS + 2*18432 -> ARENA_BANK + 0)
    ;   bank_out   = cur       (RB_CUR_CPU -> ARENA_BANK + 18432)
    ;   cur        = prelude   (RB_PRELUDE_CPU -> RB_CUR_CPU)
    ;   n_blocks   = 1         (blocks = prelude_blocks = [B0])
    mov     r14, [rbx + IK2S_CMD_DEC_B8]         ; aux cmd
    mov     rdi, r14
    call    ik2_cmd_begin
    test    rax, rax
    js      .fail

    mov     rdi, r14
    mov     rsi, [rbx + IK2S_ARENA_BUF]
    mov     edx, (ARENA_BLOCKS + 2 * 18432) * 4
    mov     rcx, rsi
    mov     r8d, ARENA_BANK * 4
    mov     r9, [rsp + 80]
    call    ik2_cmd_copy

    mov     rdi, r14
    mov     rsi, [rbx + IK2S_READBACK_BUF]
    mov     edx, RB_CUR_CPU_B
    mov     rcx, [rbx + IK2S_ARENA_BUF]
    mov     r8d, (ARENA_BANK + 18432) * 4
    mov     r9, [rsp + 80]
    call    ik2_cmd_copy

    mov     rdi, r14
    call    vkEndCommandBuffer wrt ..plt
    test    eax, eax
    jnz     .fail

    mov     rdi, rbx
    mov     rsi, r14
    call    vkrt_submit_wait
    test    rax, rax
    js      .fail

    ; Restore cur = prelude and n_blocks = 1
    mov     r10, [rbx + IK2S_READBACK_PTR]
    lea     rdi, [r10 + RB_CUR_CPU_B]
    lea     rsi, [r10 + RB_PRELUDE_CPU_B]
    mov     rcx, [rsp + 80]
    shr     rcx, 3
    rep     movsq
    mov     dword [g_cur_n_blocks], 1

.pass_ready:
    mov     r12d, IK2_LOOP_START                 ; ip = 6..17
.core_loop:
    ; il = (pass == 0) ? ip : (24 + (pass - 1) * 12 + (ip - 6))
    mov     edi, r12d
    test    ebp, ebp
    jz      .il_ok
    lea     eax, [ebp - 1]
    imul    eax, 12
    add     eax, 24 - 6
    add     eax, r12d
    mov     edi, eax
.il_ok:
    mov     esi, r12d                            ; ip
    xor     edx, edx
    test    ebp, ebp
    setnz   dl                                   ; has_msg = (pass > 0)
    mov     ecx, [rsp + 88]                      ; B
    call    ik2_run_layer
    test    rax, rax
    js      .fail

    inc     r12d
    cmp     r12d, IK2_LOOP_END
    jb      .core_loop

    inc     ebp
    cmp     ebp, IK2_LOOP_COUNT
    jb      .pass_loop

    ; 6. Post-loop: physical/effective layers 18..23 (has_msg = 0)
    mov     r12d, IK2_LOOP_END                   ; ip = 18..23
.post_loop:
    mov     edi, r12d                            ; il = ip
    mov     esi, r12d                            ; ip
    xor     edx, edx                             ; has_msg = 0
    mov     ecx, [rsp + 88]                      ; B
    call    ik2_run_layer
    test    rax, rax
    js      .fail
    inc     r12d
    cmp     r12d, IK2_N_PHYS_LAYERS
    jb      .post_loop

    call    sys_clock_ns
    mov     [g_prof_t0], rax

    ; 7. Final Output CB: flush last layer's pending promos + upload cur -> output_res_q mix -> output_norm -> lm_head + argmax
    mov     r14, [rbx + IK2S_CMD_PREFILL]
    mov     rdi, r14
    call    ik2_cmd_begin
    test    rax, rax
    js      .fail

    mov     rdi, r14
    call    ik2_flush_pending_promos

    mov     rdi, r14
    mov     rsi, [rbx + IK2S_READBACK_BUF]
    mov     edx, RB_CUR_CPU_B
    mov     rcx, [rbx + IK2S_ARENA_BUF]
    mov     r8d, ARENA_X * 4
    mov     r9, [rsp + 80]
    call    ik2_cmd_copy

    mov     rdi, r14
    mov     esi, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     edx, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     ecx, VK_ACCESS_TRANSFER_WRITE_BIT
    mov     r8d, VK_ACCESS_SHADER_RW_BITS
    call    vkrt_barrier

    ; Output AttnRes Mix: mix(blocks[0..3], ARENA_X, w_output_res_q) -> ARENA_MIX_Q
    mov     dword [rsp + 0], ARENA_BLOCKS
    mov     dword [rsp + 4], 18432
    mov     dword [rsp + 8], ARENA_X
    mov     eax, [rbx + IK2S_W_OUTPUT_RES_Q]
    mov     [rsp + 12], eax
    mov     dword [rsp + 16], ARENA_MIX_Q
    mov     dword [rsp + 20], 18432
    mov     eax, [g_cur_n_blocks]                ; 4
    mov     [rsp + 24], eax
    mov     dword [rsp + 28], 1
    mov     dword [rsp + 32], IK2_DIM
    mov     eax, [rsp + 88]
    mov     [rsp + 36], eax
    mov     edx, [rbx + IK2S_RMS_EPS]
    mov     [rsp + 40], edx
    mov     dword [rsp + 44], F32_INV_SQRT_2304

    mov     rdi, r14
    mov     esi, P_ATTNRES_MIX
    mov     rdx, rsp
    mov     ecx, 48
    mov     r8d, eax
    mov     r9d, 1
    call    ik2_dispatch

    ; Final RMSNorm: ARENA_MIX_Q -> ARENA_XN (w_output_norm)
    mov     rdi, r14
    mov     esi, ARENA_MIX_Q
    mov     edx, ARENA_XN
    mov     ecx, [rbx + IK2S_W_OUTPUT_NORM]
    mov     r8d, [rsp + 88]
    call    ik2_dispatch_rmsnorm

    ; Optional full logits dump via q4_gemm -> staging_buf (if out_logits != NULL)
    cmp     qword [rsp + 72], 0
    je      .skip_full_logits

    mov     rdi, r14
    mov     esi, [rbx + IK2S_W_OUTPUT]
    mov     edx, ARENA_XN
    mov     ecx, ARENA_LOGITS
    mov     r8d, IK2_VOCAB_UNPADDED
    mov     r9d, IK2_DIM
    sub     rsp, 16
    mov     eax, [rsp + 88 + 16]
    mov     [rsp + 0], eax
    call    ik2_dispatch_q4_gemm
    add     rsp, 16

    mov     rdi, r14
    mov     esi, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     edx, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     ecx, VK_ACCESS_SHADER_WRITE_BIT
    mov     r8d, VK_ACCESS_TRANSFER_READ_BIT
    call    vkrt_barrier

    mov     eax, [rsp + 88]
    imul    r9, rax, IK2_VOCAB_UNPADDED * 4
    mov     rdi, r14
    mov     rsi, [rbx + IK2S_ARENA_BUF]
    mov     edx, ARENA_LOGITS * 4
    mov     rcx, [rbx + IK2S_STAGING_BUF]
    xor     r8d, r8d
    call    ik2_cmd_copy

    mov     rdi, r14
    mov     esi, VK_PIPELINE_STAGE_TRANSFER_BIT
    mov     edx, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
    mov     ecx, VK_ACCESS_TRANSFER_READ_BIT
    mov     r8d, VK_ACCESS_SHADER_WRITE_BIT
    call    vkrt_barrier

.skip_full_logits:
    ; Fused LM-Head + WG Argmax over IK2_VOCAB_UNPADDED (200058) -> ARENA_LOGITS
    mov     eax, [rbx + IK2S_W_OUTPUT]
    mov     [rsp + 0], eax                       ; w_off
    mov     dword [rsp + 4], ARENA_XN            ; x_off
    mov     dword [rsp + 8], ARENA_LOGITS        ; y_off (pairs)
    mov     dword [rsp + 12], IK2_VOCAB_UNPADDED ; N = 200058
    mov     dword [rsp + 16], IK2_DIM            ; K = 2304
    mov     edx, [rsp + 88]
    mov     [rsp + 20], edx                      ; batch = B
    mov     dword [rsp + 24], IK2_DIM            ; x_stride = 2304

    cmp     edx, 1
    jbe     .lm_b1
    cmp     edx, 4
    jbe     .lm_b4
    ; B = 5..8 -> P_LMHEAD_B8 (16 rows/WG -> 12504 WGs)
    mov     esi, P_LMHEAD_B8
    mov     r8d, (IK2_VOCAB_UNPADDED + 15) / 16
    jmp     .lm_go
.lm_b4:
    ; B = 2..4 -> P_LMHEAD_B4 (32 rows/WG -> 6252 WGs)
    mov     esi, P_LMHEAD_B4
    mov     r8d, (IK2_VOCAB_UNPADDED + 31) / 32
    jmp     .lm_go
.lm_b1:
    ; B = 1 -> P_LMHEAD_B1 (16 rows/WG -> 12504 WGs)
    mov     esi, P_LMHEAD_B1
    mov     r8d, (IK2_VOCAB_UNPADDED + 15) / 16
.lm_go:
    mov     [rsp + 92], r8d                      ; save n_pairs
    lea     eax, [r8d * 2]
    mov     [rsp + 28], eax                      ; y_stride = n_pairs * 2

    mov     rdi, r14
    mov     rdx, rsp
    mov     ecx, 32
    mov     r9d, 1
    call    ik2_dispatch

    ; Final Batched Pair Argmax -> readback_buf[0..B-1]
    mov     dword [rsp + 0], ARENA_LOGITS
    mov     eax, [rsp + 92]
    mov     [rsp + 4], eax
    mov     eax, [rsp + 88]
    mov     [rsp + 8], eax

    mov     rdi, r14
    mov     esi, P_ARGMAX_PAIRS
    mov     rdx, rsp
    mov     ecx, 12
    mov     r8d, eax                             ; gx = B
    mov     r9d, 1
    call    ik2_dispatch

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
    sub     rax, [g_prof_t0]
    add     [g_prof_lm_head_ns], rax

    ; Copy argmax tokens -> ptr_out_tokens (if non-NULL)
    mov     rdi, [rsp + 64]
    test    rdi, rdi
    jz      .skip_out_toks
    mov     rsi, [rbx + IK2S_READBACK_PTR]
    mov     ecx, [rsp + 88]
    rep     movsd
.skip_out_toks:

    ; Copy full logits staging_ptr -> ptr_out_logits (if non-NULL)
    mov     rdi, [rsp + 72]
    test    rdi, rdi
    jz      .ok
    mov     rsi, [rbx + IK2S_STAGING_PTR]
    mov     eax, [rsp + 88]
    imul    rcx, rax, IK2_VOCAB_UNPADDED         ; dwords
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
; Embedded SPIR-V Shaders (8 shared vk_*.spv + 8 Inkling-2-Mini ik2_*.spv)
; ============================================================================
section .rodata
align 8
ik2_spv_table:
    dq spv_rmsnorm       - ik2_spv_table, spv_rmsnorm_end       - spv_rmsnorm       ; 0: P_RMSNORM
    dq spv_q4_gemm_b1    - ik2_spv_table, spv_q4_gemm_b1_end    - spv_q4_gemm_b1    ; 1: P_Q4_GEMM_B1
    dq spv_q4_gemm_b4    - ik2_spv_table, spv_q4_gemm_b4_end    - spv_q4_gemm_b4    ; 2: P_Q4_GEMM_B4
    dq spv_q4_gemm_b8    - ik2_spv_table, spv_q4_gemm_b8_end    - spv_q4_gemm_b8    ; 3: P_Q4_GEMM_B8
    dq spv_lmhead_b1     - ik2_spv_table, spv_lmhead_b1_end     - spv_lmhead_b1     ; 4: P_LMHEAD_B1
    dq spv_lmhead_b4     - ik2_spv_table, spv_lmhead_b4_end     - spv_lmhead_b4     ; 5: P_LMHEAD_B4
    dq spv_lmhead_b8     - ik2_spv_table, spv_lmhead_b8_end     - spv_lmhead_b8     ; 6: P_LMHEAD_B8
    dq spv_argmax_pairs  - ik2_spv_table, spv_argmax_pairs_end  - spv_argmax_pairs  ; 7: P_ARGMAX_PAIRS
    dq spv_attn_res_mix  - ik2_spv_table, spv_attn_res_mix_end  - spv_attn_res_mix  ; 8: P_ATTNRES_MIX
    dq spv_loop_ctrl     - ik2_spv_table, spv_loop_ctrl_end     - spv_loop_ctrl     ; 9: P_LOOP_CTRL
    dq spv_shortconv     - ik2_spv_table, spv_shortconv_end     - spv_shortconv     ; 10: P_SHORTCONV
    dq spv_qkv_clip_kv   - ik2_spv_table, spv_qkv_clip_kv_end   - spv_qkv_clip_kv   ; 11: P_QKV_CLIP_KV
    dq spv_rel_gqa_attn  - ik2_spv_table, spv_rel_gqa_attn_end  - spv_rel_gqa_attn  ; 12: P_REL_GQA_ATTN
    dq spv_f32_gemv      - ik2_spv_table, spv_f32_gemv_end      - spv_f32_gemv      ; 13: P_F32_GEMV
    dq spv_moe_router    - ik2_spv_table, spv_moe_router_end    - spv_moe_router    ; 14: P_MOE_ROUTER
    dq spv_moe_q2_0      - ik2_spv_table, spv_moe_q2_0_end      - spv_moe_q2_0      ; 15: P_MOE_Q2_0

align 4
spv_rmsnorm:        incbin "build/vk/shaders/vk_rmsnorm.spv"
spv_rmsnorm_end:
align 4
spv_q4_gemm_b1:     incbin "build/vk/shaders/vk_q4_gemm_b1.spv"
spv_q4_gemm_b1_end:
align 4
spv_q4_gemm_b4:     incbin "build/vk/shaders/vk_q4_gemm_b4.spv"
spv_q4_gemm_b4_end:
align 4
spv_q4_gemm_b8:     incbin "build/vk/shaders/vk_q4_gemm_b8.spv"
spv_q4_gemm_b8_end:
align 4
spv_lmhead_b1:      incbin "build/vk/shaders/vk_lmhead_argmax_b1.spv"
spv_lmhead_b1_end:
align 4
spv_lmhead_b4:      incbin "build/vk/shaders/vk_lmhead_argmax_b4.spv"
spv_lmhead_b4_end:
align 4
spv_lmhead_b8:      incbin "build/vk/shaders/vk_lmhead_argmax_b8.spv"
spv_lmhead_b8_end:
align 4
spv_argmax_pairs:   incbin "build/vk/shaders/vk_argmax_pairs.spv"
spv_argmax_pairs_end:
align 4
spv_attn_res_mix:   incbin "build/inkling2/shaders/ik2_attn_res_mix.spv"
spv_attn_res_mix_end:
align 4
spv_loop_ctrl:      incbin "build/inkling2/shaders/ik2_loop_ctrl.spv"
spv_loop_ctrl_end:
align 4
spv_shortconv:      incbin "build/inkling2/shaders/ik2_shortconv.spv"
spv_shortconv_end:
align 4
spv_qkv_clip_kv:    incbin "build/inkling2/shaders/ik2_qkv_clip_kv.spv"
spv_qkv_clip_kv_end:
align 4
spv_rel_gqa_attn:   incbin "build/inkling2/shaders/ik2_rel_gqa_attn.spv"
spv_rel_gqa_attn_end:
align 4
spv_f32_gemv:       incbin "build/inkling2/shaders/ik2_f32_gemv.spv"
spv_f32_gemv_end:
align 4
spv_moe_router:     incbin "build/inkling2/shaders/ik2_moe_router.spv"
spv_moe_router_end:
align 4
spv_moe_q2_0:       incbin "build/inkling2/shaders/ik2_moe_q2_0.spv"
spv_moe_q2_0_end:

; ============================================================================
; Uninitialized Engine State & Strata CLOCK-2bit Cache (< 16 KiB)
; ============================================================================
section .bss
alignb 64
g_ik2:                  resb IK2S_STRUCT_SIZE

alignb 64
g_slot_table:           resw IK2_N_PHYS_LAYERS * IK2_N_EXPERTS  ; 24 * 128 * 2 = 6144 B
g_slot_owner:           resw IK2_MAX_STRATA_SLOTS               ; 1024 * 2 = 2048 B
g_clock_bits:           resb IK2_MAX_STRATA_SLOTS               ; 1024 B
g_clock_hand:           resd 1
g_cur_n_blocks:         resd 1
g_strata_slots_used:    resd 1
alignb 64
g_miss_cnt:             resb IK2_N_PHYS_LAYERS * IK2_N_EXPERTS  ; 24 * 128 = 3072 B

alignb 8
g_strata_hits:          resq 1
g_strata_misses:        resq 1
g_strata_promotions:    resq 1

alignb 64
g_pending_promos:       resb IK2_MAX_PENDING_PROMOS * PPROMO_STRIDE ; 8 * 32 = 256 B
g_pending_promo_cnt:    resd 1

alignb 64
g_kv_layer_off_w:       resd IK2_N_EFF_LAYERS                   ; 48 * 4 = 192 B
alignb 64
g_miss_jobs:            resb IK2_MAX_BATCH * IK2_N_EXPERTS_USED * MJOB_SIZE ; 64 * 32 = 2048 B

alignb 8
g_prof_pre_moe_ns:      resq 1
g_prof_cpu_miss_ns:     resq 1
g_prof_gpu_wait_ns:     resq 1
g_prof_promo_dma_ns:    resq 1
g_prof_lm_head_ns:      resq 1
g_prof_other_ns:        resq 1
g_prof_t0:              resq 1
